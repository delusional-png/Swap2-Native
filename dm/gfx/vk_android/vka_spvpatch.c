// SPIR-V rewrites the replay makes at pipeline time (plain C, no Vulkan: unit-tested on the Mac by dm/host/tests/t_android_spvpatch.c).
//
// vka_spv_vin_retype: vertex inputs fed integer formats. The translator declares every vertex input a vec4 of floats (the library's vin_types say float for all of
// Donkey Kong Bananza's 65,846 inputs) and a shader that uses one as integer bits bit-casts it. On Maxwell an attribute of an integer format (UINT8 … SINT32) puts the
// integer, widened by its own sign, into the 32-bit register the shader reads, so those bits are what the bit-cast must see (bone indices, packed data). Vulkan gives a float
// input only a float, normalized or scaled format, and a USCALED stand-in hands the shader the bits of 5.0 instead of 5. So for a pipeline whose integer attributes feed float
// inputs, the vertex module is rewritten: those inputs become uvec4 / ivec4 (Input variables of the integer vector type), and each load of one, or of a component through an
// access chain, is followed by an OpBitcast back to the float type the body expects. The bits are then Maxwell's, and the attribute keeps its own integer format.
// nvn_mtl.m reaches the same bits by converting such attributes on the CPU into float32 bits (vconv_int); the Apple chain's dmsh_vin is the reverse case (integer inputs fed float formats).
#include "vka_spvpatch.h"

int vka_spv_mesh_fragment(uint32_t *w, size_t *nw) {
    if (!w || !nw || *nw < 5 || w[0] != 0x07230203) return 0;
    // Validate before mutation; callers can safely reject a malformed module.
    for (size_t i = 5; i < *nw;) {
        uint32_t n = w[i] >> 16;
        if (!n || n > *nw - i) return 0;
        i += n;
    }
    // Integer inputs may already be Flat. Drop PerPrimitive in that case rather
    // than introducing a duplicate decoration (including member decorations).
    for (size_t i = 5; i < *nw; i += w[i] >> 16) {
        uint32_t n = w[i] >> 16, op = w[i] & 65535;
        unsigned d = op == 71 && n >= 3 ? 2 : op == 72 && n >= 4 ? 3 : 0;
        if (!d || w[i+d] != 5271) continue;
        int flat = 0;
        for (size_t j = 5; j < *nw; j += w[j] >> 16) {
            if ((w[j] & 65535) != op || (w[j] >> 16) != n || w[j+d] != 14) continue;
            if (w[j+1] == w[i+1] && (d == 2 || w[j+2] == w[i+2])) { flat = 1; break; }
        }
        // An invalid sentinel is internal only, removed below.
        w[i+d] = flat ? UINT32_MAX : 14;
    }
    size_t dst = 5;
    for (size_t i = 5; i < *nw;) {
        uint32_t n = w[i] >> 16, op = w[i] & 65535;
        if (!n || n > *nw - i) return 0;
        int drop = op == 17 && n == 2 && w[i + 1] == 5283;
        if ((op == 71 && n >= 3 && w[i+2] == UINT32_MAX) || (op == 72 && n >= 4 && w[i+3] == UINT32_MAX)) drop = 1;
        if (op == 10 && n == 6 && w[i + 1] == 0x5f565053 && w[i + 2] == 0x5f545845 &&
            w[i + 3] == 0x6873656d && w[i + 4] == 0x6168735f && w[i + 5] == 0x00726564) drop = 1;
        if (!drop) {
            // The output stage already duplicates each primitive's value on its corners.
            // Flat interpolation is also correct for integer fragment inputs.
            for (uint32_t k = 0; k < n; k++) w[dst + k] = w[i + k];
            dst += n;
        }
        i += n;
    }
    *nw = dst; return 1;
}
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

enum { OpExtInst = 12, OpName = 5, OpMemberName = 6, OpEntryPoint = 15, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32, OpFunction = 54,
       OpVariable = 59, OpLoad = 61, OpAccessChain = 65, OpInBoundsAccessChain = 66, OpDecorate = 71, OpMemberDecorate = 72, OpBitcast = 124,
       OpDecorateId = 332, OpDecorateString = 5632, OpMemberDecorateString = 5633 };
enum { DecLocation = 30, SCInput = 1 };

typedef struct { uint32_t *w; size_t n, cap; } vec_t;
static int put(vec_t *v, uint32_t x) {
    if (v->n == v->cap) { size_t c = v->cap ? 2 * v->cap : 4096; uint32_t *p = realloc(v->w, c * 4); if (!p) return 0; v->w = p; v->cap = c; }
    v->w[v->n++] = x; return 1;
}
static int put_n(vec_t *v, const uint32_t *x, size_t n) { for (size_t i = 0; i < n; i++) if (!put(v, x[i])) return 0; return 1; }

uint32_t *vka_spv_vin_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL; vec_t o = {0};   // cls[id]: 0 untouched, 1 a retyped input or a chain into one, as uint, 2 as int (bit 4: the id is a pointer to a vec4)
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!(cls = calloc(bound, 4))) { snprintf(err, errn, "out of memory"); return NULL; }
    if ((umask | smask) == 0 || (umask & smask)) FAIL("no input, or an input both uint and int");
    // Pass 1: locations, the types, the Input variables
    uint32_t *loc = calloc(bound, 4); if (!loc) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_u32 = 0, t_i32 = 0, t_v4f = 0, t_v4u = 0, t_v4i = 0, p_in_v4f = 0;
    uint32_t p_in[2][2] = {{0}};   // [uint/int][scalar/vec4] Input pointers that exist
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(loc); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32) t_f32 = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4) {
            if (w[i + 2] == t_f32 && t_f32) t_v4f = w[i + 1]; else if (w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1]; else if (w[i + 2] == t_i32 && t_i32) t_v4i = w[i + 1]; }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCInput) {
            uint32_t t = w[i + 3];
            if (t == t_v4f && t) p_in_v4f = w[i + 1];
            for (int c = 0; c < 2; c++) { if (t == (c ? t_i32 : t_u32) && t) p_in[c][0] = w[i + 1]; if (t == (c ? t_v4i : t_v4u) && t) p_in[c][1] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!t_f32 || !t_v4f || !p_in_v4f) { free(loc); FAIL("no vec4 float input type"); }
    // New ids for the types the module lacks
    uint32_t nb = bound;
    int need_c[2] = {(umask != 0), (smask != 0)};
    uint32_t t_s[2] = {t_u32, t_i32}, t_v[2] = {t_v4u, t_v4i};
    uint32_t mk_s[2] = {0}, mk_v[2] = {0}, mk_p[2][2] = {{0}};
    for (int c = 0; c < 2; c++) if (need_c[c]) {
        if (!t_s[c]) t_s[c] = mk_s[c] = nb++;
        if (!t_v[c]) t_v[c] = mk_v[c] = nb++;
        if (!p_in[c][0]) p_in[c][0] = mk_p[c][0] = nb++;
        if (!p_in[c][1]) p_in[c][1] = mk_p[c][1] = nb++;
    }
    // The input variables to retype: Location in a mask, type pointer-to-vec4-float
    uint32_t moved[32]; int nmoved = 0, found = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCInput && w[i + 2] < bound && w[i + 1] == p_in_v4f) {
            uint32_t id = w[i + 2], l = loc[id];
            if (l < 32 && ((umask | smask) >> l & 1)) { cls[id] = (umask >> l & 1 ? 1 : 2) | 16; if (nmoved < 32) moved[nmoved++] = id; found |= 1u << l; }
        }
        i += len;
    }
    free(loc);
    if ((uint32_t)found != (umask | smask)) FAIL("inputs %#x are not vec4 float Input variables", (umask | smask) & ~(uint32_t)found);
    // Pass 2: copy, retyping. The globals up to the first function, minus the moved variables; then the new types and the variables; then the functions
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) if (need_c[c]) {
                if (mk_s[c]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_s[c], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_v[c]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v[c], t_s[c], 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][0]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][0], SCInput, t_s[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][1]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][1], SCInput, t_v[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_in[(cls[moved[k]] & 3) - 1][1], moved[k], SCInput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t rt = w[i + 1], r = w[i + 2];
            // The chain's result: a component (pointer to float) or the vector itself (no index)
            if (r >= bound) FAIL("bad id");
            int vec = len == 4;
            if (!vec && len != 5) FAIL("an access chain of %u indexes into a retyped input", len - 4);
            (void)rt;
            cls[r] = (uint32_t)(c + 1) | (vec ? 16 : 0);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_in[c][vec];
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1, vec = (cls[w[i + 3]] & 16) != 0;
            uint32_t ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = vec ? t_v[c] : t_s[c]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        // Any other use of a retyped variable or chain (a call argument, a copy): not understood, refused. Debug names, decorations and the entry point's interface are fine
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]] && op != OpVariable) FAIL("opcode %u uses a retyped input (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_subgroup_single: subgroup operations in a stage the device has none for. The Adreno 840 lists subgroup operations for the fragment and compute stages only
// (VkPhysicalDeviceSubgroupProperties::supportedStages 0xf0), and the translator emits them wherever the Maxwell code votes or shuffles: in Donkey Kong Bananza four geometry
// shaders (the terrain's culling shader 5d537f7630ec3671 among them) count each warp's surviving triangles with a ballot, let one lane add them to the chunk's indirect draw
// record and hand the base to the others with a shuffle. The driver takes the module and gives no meaningful lanes, so triangles were dropped or written over each other:
// black holes in the cave walls. Rewritten as subgroups of one invocation, which every warp-level algorithm must already handle (a warp with one active lane): the
// invocation's id is 0, the subgroup size 1, a ballot is its predicate in bit 0, the equal / less-or-equal / greater-or-equal masks are bit 0, the less / greater masks 0,
// a shuffle or broadcast returns its own value, all / any return the predicate, all-equal and elect true. Ballot counts, finds and inverse ballots are refused (none met)
enum { OpTypeBool = 20, OpConstantTrue = 41, OpConstant = 43, OpConstantComposite = 44, OpCompositeConstruct = 80, OpCopyObject = 83, OpSelect = 169,
       OpGNUElect = 333, OpGNUAll = 334, OpGNUAny = 335, OpGNUAllEqual = 336, OpGNUBroadcast = 337, OpGNUBroadcastFirst = 338, OpGNUBallot = 339,
       OpGNUShuffle = 345, OpGNUShuffleXor = 346, OpGNUShuffleUp = 347, OpGNUShuffleDown = 348 };
enum { DecBuiltIn = 11, BISubgroupSize = 36, BISubgroupLocalInvocationId = 41, BIEq = 4416, BIGe = 4417, BIGt = 4418, BILe = 4419, BILt = 4420 };
static int bi_kind(uint32_t b) {   // 1 = value 0 (id, lt, gt), 2 = value 1 (size, eq, le, ge), 0 = not a subgroup built-in
    switch (b) { case BISubgroupLocalInvocationId: case BILt: case BIGt: return 1; case BISubgroupSize: case BIEq: case BILe: case BIGe: return 2; default: return 0; }
}
uint32_t *vka_spv_subgroup_single(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { CapOp = 17, CapGroupNonUniform = 61, CapGroupNonUniformQuad = 68, SGSubgroupMaxSize = 37, SGSubgroupId = 40 };   // PEANUTS
    uint8_t *bi = NULL, *bi_keep = NULL, *chain = NULL; int32_t *cval = NULL; vec_t o = {0}; *changed = 0;   // PEANUTS: bi_keep
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], nb = bound;
    bi = calloc(bound, 1); bi_keep = calloc(bound, 1); chain = calloc(bound, 1); cval = malloc((size_t)bound * 4);   // PEANUTS: bi_keep
    if (!bi || !bi_keep || !chain || !cval) FAIL("out of memory");   // PEANUTS
    for (uint32_t i = 0; i < bound; i++) cval[i] = -1;
    uint32_t t_u32 = 0, t_v4u = 0, t_bool = 0; size_t first_fn = nw; int any = 0, keep_sg = 0;   // PEANUTS: keep_sg
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        // PEANUTS begin: track subgroup built-ins or unrewritten ops so GroupNonUniform* capabilities are kept only when still used
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 1] < bound) {
            if (bi_kind(w[i + 3])) bi[w[i + 1]] = (uint8_t)bi_kind(w[i + 3]) | (w[i + 3] >= BIEq ? 4 : 0);   // bit 2: a vec4 mask
            else if (w[i + 3] >= SGSubgroupMaxSize && w[i + 3] <= SGSubgroupId) keep_sg = 1;
        }
        // PEANUTS end
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && !w[i + 3]) t_u32 = w[i + 1];
        else if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4 && w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1];
        else if (op == OpConstant && len >= 4 && w[i + 2] < bound) cval[w[i + 2]] = (int32_t)w[i + 3];
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        else if (op >= OpGNUElect && op <= OpGNUShuffleDown) any = 1;
        // PEANUTS begin
        else if ((op >= 340 && op <= 344) || (op >= 349 && op <= 366)) keep_sg = 1;
        if (i >= first_fn && op != OpLoad && op != OpAccessChain && op != OpInBoundsAccessChain) {
            for (uint32_t k = 1; k < len; k++) if (w[i + k] < bound && bi[w[i + k]]) bi_keep[w[i + k]] = 1;
        }
        // PEANUTS end
        i += len;
    }
    for (uint32_t i = 0; i < bound && !any; i++) any = bi[i] != 0;
    if (!any) { free(bi); free(bi_keep); free(chain); free(cval); return NULL; }   // nothing to do // PEANUTS
    if (!t_u32) FAIL("no 32-bit unsigned type");
    uint32_t mk_v4 = t_v4u ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_v4u) t_v4u = mk_v4; if (!t_bool) t_bool = mk_bool;
    uint32_t c0 = nb++, c1 = nb++, cv0 = nb++, cv1 = nb++, ctrue = nb++;   // uint 0, uint 1, uvec4(0), uvec4(1, 0, 0, 0), true
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        // PEANUTS begin: strip GroupNonUniform* capabilities and dead rewritten subgroup built-in variable / decorations / entry-point interface IDs
        if (!keep_sg && op == CapOp && len >= 2 && w[i + 1] >= CapGroupNonUniform && w[i + 1] <= CapGroupNonUniformQuad) { i += len; continue; }
        if (i < first_fn) {
            if ((op == OpName || op == OpDecorate || op == OpDecorateId || op == OpDecorateString) && len >= 2 && w[i + 1] < bound && bi[w[i + 1]] && !bi_keep[w[i + 1]]) { i += len; continue; }
            if (op == OpVariable && len >= 4 && w[i + 2] < bound && bi[w[i + 2]] && !bi_keep[w[i + 2]]) { i += len; continue; }
            if (op == OpEntryPoint && len >= 4) {
                size_t at = o.n; uint32_t k = 3;
                while (k < len && (w[i + k] & 0xff000000u) && (w[i + k] & 0xff) && (w[i + k] >> 8 & 0xff) && (w[i + k] >> 16 & 0xff)) k++;
                k++; if (k > len) k = len;
                if (!put(&o, w[i]) || !put_n(&o, w + i + 1, k - 1)) FAIL("out of memory");
                for (uint32_t j = k; j < len; j++) if (!(w[i + j] < bound && bi[w[i + j]] && !bi_keep[w[i + j]])) if (!put(&o, w[i + j])) FAIL("out of memory");
                o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
                i += len; continue;
            }
        }
        // PEANUTS end
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
            if (mk_v4) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v4, t_u32, 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1, 7u << 16 | OpConstantComposite, t_v4u, cv0, c0, c0, c0, c0,
                            7u << 16 | OpConstantComposite, t_v4u, cv1, c1, c0, c0, c0, 3u << 16 | OpConstantTrue, t_bool, ctrue};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (i >= first_fn) {
            if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && bi[w[i + 3]]) {   // a component of a mask
                if (len != 5 || w[i + 4] >= bound || cval[w[i + 4]] < 0) FAIL("an access chain into a subgroup mask with a non-constant index");
                int k = bi[w[i + 3]] & 3; chain[w[i + 2]] = (uint8_t)(k == 2 && cval[w[i + 4]] == 0 ? 2 : 1);   // bit 0 only for eq / le / ge
                i += len; continue;   // dropped: its loads become constants
            }
            if (op == OpLoad && len >= 4 && w[i + 3] < bound && (bi[w[i + 3]] || chain[w[i + 3]])) {
                uint32_t v = chain[w[i + 3]] ? (chain[w[i + 3]] == 2 ? c1 : c0) : (bi[w[i + 3]] & 4) ? ((bi[w[i + 3]] & 3) == 2 ? cv1 : cv0) : ((bi[w[i + 3]] & 3) == 2 ? c1 : c0);
                uint32_t x[4] = {4u << 16 | OpCopyObject, w[i + 1], w[i + 2], v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
            if (op >= OpGNUElect && op <= OpGNUShuffleDown) {
                uint32_t rt = w[i + 1], r = w[i + 2], v;
                switch (op) {
                case OpGNUElect: case OpGNUAllEqual: v = ctrue; break;
                case OpGNUAll: case OpGNUAny: case OpGNUBroadcast: case OpGNUBroadcastFirst: case OpGNUShuffle: case OpGNUShuffleXor: case OpGNUShuffleUp: case OpGNUShuffleDown:
                    if (len < 5) FAIL("short subgroup instruction %u", op);
                    v = w[i + 4]; break;
                case OpGNUBallot: {
                    if (len < 5 || rt != t_v4u) FAIL("a ballot of an unexpected type");
                    uint32_t tmp = nb++;
                    uint32_t x[] = {6u << 16 | OpSelect, t_u32, tmp, w[i + 4], c1, c0, 7u << 16 | OpCompositeConstruct, t_v4u, r, tmp, c0, c0, c0};
                    if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
                    i += len; *changed = 1; continue; }
                default: FAIL("subgroup instruction %u not rewritten", op);
                }
                uint32_t x[4] = {4u << 16 | OpCopyObject, rt, r, v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(bi); free(bi_keep); free(chain); free(cval);   // PEANUTS
    *out_nw = o.n; return o.w;
fail:
    free(bi); free(bi_keep); free(chain); free(cval); free(o.w);   // PEANUTS
    return NULL;
#undef FAIL
}

// vka_spv_gs_claim: a geometry shader that writes memory, made to write it once per primitive. The Adreno 840 runs a geometry shader several times for each primitive (three
// times for a triangle in and three vertices out, counted with an atomic add per gl_PrimitiveIDIn), each run executing the whole body: whatever the shader writes to memory
// is written that many times. Donkey Kong Bananza's terrain culling shader 5d537f7630ec3671 added each surviving triangle 3 times to its chunk's indirect draw record and wrote
// its indices 3 times, past the chunk's index buffer into the next chunk's: black holes in the cave walls. Vulkan says nothing of how many times a geometry shader runs, so the
// module claims its primitive first: one word per primitive in a storage buffer the replay binds at set 0 binding `binding` (VKA_GS_CLAIM_BINDING, zeroed for each draw), set by an atomic exchange
// at gl_PrimitiveIDIn; only the run that finds it 0 writes memory. Every store and copy into Uniform / StorageBuffer / PhysicalStorageBuffer / Image memory, image write and
// atomic is put under that condition (its block split around it); the other runs see an atomic's result as the memory's value (a compare-exchange its comparator, so a
// compare-exchange loop ends). What the shader emits is left alone: every run emits as before. Returns the count of memory writes (0: nothing to do, *out NULL), -1 with err
// on failure; with out and a count above 0, the rewritten module (malloc'd, *out_nw words)
enum { OpUndef = 1, OpExecutionMode = 16, OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypeForwardPointer = 39,
       OpFunctionEnd = 56, OpFunctionParameter = 55, OpImageTexelPointer = 60, OpStore = 62, OpCopyMemory = 63, OpCopyMemorySized = 64, OpPtrAccessChain = 67,
       OpInBoundsPtrAccessChain = 70, OpImageWrite = 99, OpConvertUToPtr = 120, OpIEqual = 170, OpPhi = 245, OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248,
       OpBranch = 249, OpBranchConditional = 250, OpSwitch = 251, OpKill = 252, OpReturn = 253, OpReturnValue = 254, OpUnreachable = 255, OpTerminateInvocation = 4416,
       OpAtomicStore = 228, OpAtomicExchange = 229, OpAtomicCompareExchange = 230, OpAtomicCompareExchangeWeak = 231, OpAtomicXor = 242,
       OpAtomicFMinEXT = 5614, OpAtomicFMaxEXT = 5615, OpAtomicFAddEXT = 6035, OpDecorationGroup = 73, OpGroupDecorate = 74, OpGroupMemberDecorate = 75 };
enum { SCUniform = 2, SCPrivate = 6, SCImage = 11, SCStorageBuffer = 12, SCPhysicalStorageBuffer = 5349, DecBufferBlock = 3, DecArrayStride = 6, DecOffset = 35,
       DecBinding = 33, DecDescriptorSet = 34, BIPrimitiveId = 7 };
static int sc_mem(uint32_t sc) { return sc == SCUniform || sc == SCImage || sc == SCStorageBuffer || sc == SCPhysicalStorageBuffer; }
static int is_term(uint32_t op) { return op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpKill || op == OpReturn || op == OpReturnValue || op == OpUnreachable || op == OpTerminateInvocation; }
static int is_annot(uint32_t op) { return op == OpDecorate || op == OpMemberDecorate || op == OpDecorationGroup || op == OpGroupDecorate || op == OpGroupMemberDecorate || op == OpDecorateId || op == OpDecorateString || op == OpMemberDecorateString; }
// One pass of the rewrite, run twice: the first records in rec where each split block of the input ends, the second gives that to the phis (last) that name such a block
// as their parent (the new ids are the same in both passes)
static int claim_pass(const uint32_t *w, size_t nw, uint32_t binding, const uint32_t *last, uint32_t *rec, vec_t *o, int *found, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    // From SPIR-V 1.4 (a module vka_spv_no_int64 moved to 1.5) the claim buffer is a Block in the StorageBuffer class (BufferBlock is gone) and the entry point lists it and the
    // guard variable (every global it uses); before, a BufferBlock in the Uniform class (from Banana Native v0.3.52 #613)
    const int v14 = w[1] >= 0x10400; const uint32_t scb = v14 ? SCStorageBuffer : SCUniform, blk = v14 ? 2u /* Block */ : DecBufferBlock;
    uint32_t *psc = calloc(bound, 4), *ty = calloc(bound, 4);   // psc[pointer type]: storage class + 1; ty[id]: the type of a pointer-valued id
    if (!psc || !ty) FAIL("out of memory");
    uint32_t t_bool = 0, t_u32 = 0, t_i32 = 0, p_in_i32 = 0, p_priv_bool = 0, p_uni_u32 = 0, main_fn = 0, prim_var = 0;
    size_t first_fn = nw, first_annot = nw, ep_at = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) psc[w[i + 1]] = w[i + 2] + 1;
        if (op == OpTypePointer && len >= 4) {
            if (w[i + 2] == SCInput && w[i + 3] && w[i + 3] == t_i32) p_in_i32 = w[i + 1];
            if (w[i + 2] == SCPrivate && w[i + 3] && w[i + 3] == t_bool) p_priv_bool = w[i + 1];
            if (w[i + 2] == scb && w[i + 3] && w[i + 3] == t_u32) p_uni_u32 = w[i + 1];
        }
        else if ((op == OpVariable || op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpConvertUToPtr ||
                  op == OpBitcast || op == OpCopyObject || op == OpImageTexelPointer || op == OpFunctionParameter) && len >= 3 && w[i + 2] < bound) ty[w[i + 2]] = w[i + 1];
        if (op == OpTypeBool) t_bool = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpEntryPoint && len >= 3) { if (main_fn) FAIL("more than one entry point"); main_fn = w[i + 2]; ep_at = i; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPrimitiveId) prim_var = w[i + 1];
        else if (op == OpExecutionMode && len >= 4 && w[i + 2] == 0 && w[i + 3] > 1) FAIL("%u invocations a primitive: they would share its claim", w[i + 3]);   // Invocations
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!main_fn || first_fn == nw || !t_u32) FAIL("no entry point, function or 32-bit unsigned type");
    if (first_annot > first_fn) first_annot = first_fn;
    if (prim_var && (!p_in_i32 || ty[prim_var] != p_in_i32)) FAIL("a PrimitiveId input that is not a 32-bit int");
    // New ids: types missing, the claim buffer's types and variable, the constants, the guard variable
    uint32_t mk_bool = t_bool ? 0 : nb++, mk_i32 = t_i32 ? 0 : nb++; if (!t_bool) t_bool = mk_bool; if (!t_i32) t_i32 = mk_i32;
    uint32_t mk_pin = p_in_i32 && !mk_i32 ? 0 : nb++, mk_ppb = p_priv_bool && !mk_bool ? 0 : nb++, mk_pu = p_uni_u32 ? 0 : nb++;
    if (mk_pin) p_in_i32 = mk_pin; if (mk_ppb) p_priv_bool = mk_ppb; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t mk_prim = prim_var ? 0 : nb++; if (!prim_var) prim_var = mk_prim;
    uint32_t rta = nb++, st = nb++, pst = nb++, cvar = nb++, c0 = nb++, c1 = nb++, gvar = nb++;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0; int in_fn = 0, in_main_entry = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == ep_at) {   // the PrimitiveId input joins the interface, and from 1.4 the claim buffer and the guard
            size_t at = o->n;
            if (!put_n(o, in, len) || (mk_prim && !put(o, prim_var)) || (v14 && (!put(o, cvar) || !put(o, gvar)))) FAIL("out of memory");
            o->w[at] = (uint32_t)(o->n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, blk, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, cvar, DecDescriptorSet, 0, 4u << 16 | OpDecorate, cvar, DecBinding, binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (mk_prim) { uint32_t y[] = {4u << 16 | OpDecorate, mk_prim, DecBuiltIn, BIPrimitiveId}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
        }
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_i32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_i32, 32, 1}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pin) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pin, SCInput, t_i32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_ppb) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_ppb, SCPrivate, t_bool}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, scb, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_prim) { uint32_t x[] = {4u << 16 | OpVariable, p_in_i32, mk_prim, SCInput}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, scb, st,
                            4u << 16 | OpVariable, pst, cvar, scb, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpVariable, p_priv_bool, gvar, SCPrivate};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (op == OpFunction) { in_fn = 1; in_main_entry = w[i + 2] == main_fn ? 1 : 0; }
        else if (op == OpFunctionEnd) in_fn = 0;
        if (op == OpLabel) { cur = cur_orig = w[i + 1]; if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (in_main_entry == 1 && op != OpVariable && cur) {   // the claim, after the entry block's variables
            uint32_t pid = nb++, ptr = nb++, old = nb++, first = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_i32, pid, prim_var, 6u << 16 | OpAccessChain, p_uni_u32, ptr, cvar, c0, pid,
                            7u << 16 | OpAtomicExchange, t_u32, old, ptr, c1, c0, c1, 5u << 16 | OpIEqual, t_bool, first, old, c0, 3u << 16 | OpStore, gvar, first};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            in_main_entry = 2;
        }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        #define SC(id) ((id) < bound && ty[id] < bound && psc[ty[id]] ? psc[ty[id]] - 1 : 0u)
        int drop = 0, atomic = 0;
        if (in_fn && (op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == OpAtomicStore) && len >= 2 && sc_mem(SC(in[1]))) drop = 1;
        else if (in_fn && op == OpImageWrite) drop = 1;
        else if (in_fn && ((op >= OpAtomicExchange && op <= OpAtomicXor) || op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT || op == OpAtomicFAddEXT) && len >= 4 && sc_mem(SC(in[3]))) atomic = 1;
        if (drop || atomic) {
            (*found)++;
            for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) FAIL("a memory write in a loop header block"); if (is_term(oj)) break; j += w[j] >> 16; }
            uint32_t g = nb++, a = nb++, l = nb++, fb = 0;
            if (atomic) {
                uint32_t sc = SC(in[3]);
                if ((op == OpAtomicCompareExchange || op == OpAtomicCompareExchangeWeak) && len >= 9) fb = in[8];
                else { fb = nb++;
                    if (sc == SCImage) { uint32_t x[] = {3u << 16 | OpUndef, in[1], fb}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
                    else if (sc == SCPhysicalStorageBuffer) { uint32_t x[] = {6u << 16 | OpLoad, in[1], fb, in[3], 2, 4}; if (!put_n(o, x, 6)) FAIL("out of memory"); }   // Aligned 4
                    else { uint32_t x[] = {4u << 16 | OpLoad, in[1], fb, in[3]}; if (!put_n(o, x, 4)) FAIL("out of memory"); } }
            }
            uint32_t x[] = {4u << 16 | OpLoad, t_bool, g, gvar, 3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, g, a, l, 2u << 16 | OpLabel, a};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (atomic) { uint32_t r = in[2]; if (!put(o, in[0]) || !put(o, in[1]) || !put(o, nb) || !put_n(o, in + 3, len - 3)) FAIL("out of memory");
                uint32_t ra = nb++, y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l, 7u << 16 | OpPhi, in[1], r, ra, a, fb, cur};
                if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory"); }
            else { if (!put_n(o, in, len)) FAIL("out of memory"); uint32_t y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
            cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
            i += len; continue;
        }
        #undef SC
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
    o->w[3] = nb;
    free(psc); free(ty);
    return 0;
fail:
    free(psc); free(ty);
    return -1;
#undef FAIL
}
int vka_spv_gs_claim(const uint32_t *w, size_t nw, uint32_t binding, uint32_t **out, size_t *out_nw, char *err, size_t errn) {
    if (out) *out = NULL;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return -1; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0}; int found = 0;
    if (!rec) { snprintf(err, errn, "out of memory"); return -1; }
    if (claim_pass(w, nw, binding, NULL, rec, &o, &found, err, errn)) { free(rec); free(o.w); return -1; }
    if (found && out) {
        free(o.w); o = (vec_t){0}; int f2 = 0;
        if (claim_pass(w, nw, binding, rec, NULL, &o, &f2, err, errn)) { free(rec); free(o.w); return -1; }
        *out = o.w; *out_nw = o.n; o.w = NULL;
    }
    free(rec); free(o.w);
    return found;
}

// vka_spv_fout_retype: float colour outputs drawn into integer targets. On Maxwell / Ampere a colour output is a 32-bit register per component and the target's format decides
// how its bits are read: a pixel shader the translator types as float (its outputs computed with float instructions, or moved through float registers) still writes the bits
// it holds into a UINT / SINT target. Vulkan leaves a float output to an integer attachment undefined, and the library's MOD_UINT / MOD_UINT_MIXED variants exist only for
// shaders whose outputs come from integer bits or constants (vk_android_build.py ps_variants). So for a pipeline where a float output meets an integer attachment, the module's
// Output variables at those locations (a float or a float vector) become the unsigned / signed integer type of as many components, each store into one (whole, or a component
// through an access chain) stores the OpBitcast of its value, and each load of one is bit-cast back. The bits reach the target unchanged, as on the Switch.
// Mario Kart World's fragment dcb0504c844f1ecc (DrivePassShaderDefault, paired with task-less mesh programs: by their shape ShadingRateWrite) writes its UINT target 0 this way
enum { SCOutput = 3 };
uint32_t *vka_spv_fout_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL, *loc = NULL, *ty = NULL; vec_t o = {0};   // cls[id]: 1 uint / 2 int, bit 4 the whole variable (else a component chain); ty: for each float type id its components (1..4), 0 none
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if ((umask | smask) == 0 || (umask & smask)) { snprintf(err, errn, "no output, or an output both uint and int"); return NULL; }
    if (!(cls = calloc(bound, 4)) || !(loc = calloc(bound, 4)) || !(ty = calloc(bound, 4))) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_int[2] = {0}, t_ivec[2][5] = {{0}}, p_out_int[2][5] = {{0}};   // [uint/int][components]; the existing types
    uint32_t *ptee = calloc(bound, 4); if (!ptee) FAIL("out of memory");                // Output pointer type → its pointee
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(ptee); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) t_int[w[i + 3] ? 1 : 0] = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) ty[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) if (w[i + 2] == t_int[c] && t_int[c]) t_ivec[c][w[i + 3]] = w[i + 1];
        }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) {
            ptee[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) { if (w[i + 3] == t_int[c] && t_int[c]) p_out_int[c][1] = w[i + 1]; for (int n = 2; n <= 4; n++) if (w[i + 3] == t_ivec[c][n] && t_ivec[c][n]) p_out_int[c][n] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The output variables to retype: Location in a mask, a pointer to a float or float vector
    uint32_t moved[32], mcomp[32]; int nmoved = 0; uint32_t found = 0, need[2] = {0};   // need[c]: bit n = the integer type of n components (and its pointers) is used
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 32 && ((umask | smask) >> l & 1)) {
                if (!n) { free(ptee); FAIL("output %u is not a float or float vector", l); }
                if (len > 4) { free(ptee); FAIL("output %u has an initializer", l); }   // (the translator emits none; re-emitted without it, unwritten components would change)
                if (nmoved == 32) { free(ptee); FAIL("too many outputs"); }
                int c = umask >> l & 1 ? 0 : 1;
                cls[id] = (uint32_t)(c + 1) | 16; mcomp[nmoved] = n; moved[nmoved++] = id;
                found |= 1u << l; need[c] |= 1u << n | 2u;   // (the scalar for component chains)
            }
        }
        i += len;
    }
    free(ptee);
    if (found != (umask | smask)) FAIL("outputs %#x are not float Output variables", (umask | smask) & ~found);
    // New ids for the types the module lacks
    uint32_t nb = bound, mk_t[2][5] = {{0}}, mk_p[2][5] = {{0}};
    for (int c = 0; c < 2; c++) for (int n = 1; n <= 4; n++) if (need[c] >> n & 1) {
        if (!t_ivec[c][n]) t_ivec[c][n] = mk_t[c][n] = nb++;
        if (!p_out_int[c][n]) p_out_int[c][n] = mk_p[c][n] = nb++;
    }
    if ((need[0] && !t_ivec[0][1]) || (need[1] && !t_ivec[1][1])) FAIL("no scalar type");
    // Pass 2: copy, retyping (the new types and the moved variables go right before the first function, as in vka_spv_vin_retype)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_t[c][1]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_t[c][1], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_t[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_t[c][n], t_ivec[c][1], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 1; n <= 4; n++) if (mk_p[c][n]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][n], SCOutput, t_ivec[c][n]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_out_int[(cls[moved[k]] & 3) - 1][mcomp[k]], moved[k], SCOutput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t r = w[i + 2];
            if (r >= bound) FAIL("bad id");
            if (len != 5 || !(cls[w[i + 3]] & 16)) FAIL("an access chain of %u indexes into a retyped output", len - 4);
            cls[r] = (uint32_t)(c + 1);   // a component: pointer to the integer scalar
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_out_int[c][1];
            i += len; continue;
        }
        if (op == OpStore && len >= 3 && w[i + 1] < bound && cls[w[i + 1]]) {
            uint32_t p = w[i + 1], c = (cls[p] & 3) - 1, n = 1;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            uint32_t tmp = nb++;
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][n], tmp, w[i + 2]}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 2] = tmp;
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            uint32_t p = w[i + 3], c = (cls[p] & 3) - 1, n = 1, ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][n]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped output (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls); free(loc); free(ty);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(loc); free(ty); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_img_retype: images bound to integer textures. Ampere's formatted surface operations (SULD.P / SUST.P) convert each texel by the format of the descriptor bound
// at run time, so the numeric class of what they read and write is the bound texture's, not the instruction's: an R32_UINT image hands the register its integer bits.
// The translator declares their image a float one of format Unknown (ShaderProperties.GetTextureFormat answers Unknown when the host can load formatless images, and
// Unknown's component type is FP32); its binary forms (SULD.D / SUST.D) and atomics already get integer formats. Its texture reads (TEX / TLD / TLD4) are the same: the
// texture unit returns an integer texture's texels as their integer values whatever the instruction, while DeclareSamplers gives every sampled texture a float sampled
// type. Vulkan refuses a float image over a view of an integer format (VUID-vkCmdDispatch-format-07752 / 07753), so id_view (vka_tex.c) leaves such a binding unbound.
// For a dispatch that binds an integer texture there, the module is rewritten: those image variables (selected by descriptor set and binding) take an OpTypeImage of
// the same shape whose sampled type is the 32-bit unsigned or signed integer.
// - A storage image (Sampled = 2) takes the concrete format of the bound view when the caller knows one (else Unknown); each OpImageRead / OpImageSparseRead of it reads
//   the integer vector and bit-casts it back to the float type the body expects, each OpImageWrite bit-casts its texel to the integer vector. A texel pointer (an
//   atomic) on it is refused (the translator gives atomics integer formats).
// - A sampled image (Sampled = 1: a variable of the OpTypeSampledImage of one, the translator's combined form, or of the image itself, its separate form, which
//   OpSampledImage pairs with a sampler) keeps format Unknown; its OpTypeSampledImage is made again. Each fetch, sample and gather of it (and their sparse forms)
//   returns the integer vector and is bit-cast back to the float result. A depth comparison (the Dref operations, which Vulkan defines on float images only) is refused.
//   Vulkan has no linear filtering of integer formats: the replay binds the guest sampler's nearest twin over such a view (vka_tex.c sampler_of)
// Arrays of either are retyped as a whole. The bits are those the hardware's register holds for an integer descriptor. Size and level queries are left alone.
// Mario Kart World's DrivePassShaderDefault compute shaders 20cedaf80534819b (R32_UINT) and 2c04affed9c64d35 (R8_UINT) bind storage images this way every frame, and
// d57cc8d2d94e662d samples an R8_UINT texture
enum { OpCapability = 17, OpTypeImage = 25, OpTypeSampledImage = 27, OpTypeArray = 28, OpVectorShuffle = 79, OpCompositeExtract = 81, OpCompositeInsert = 82,
       OpSampledImage = 86, OpImageFetch = 95, OpImageRead = 98, OpImage = 100, OpImageQueryLod = 105, OpImageSparseFetch = 313, OpImageSparseRead = 320,
       OpLine = 8, OpControlBarrier = 224, OpMemoryBarrier = 225 };
enum { SCUniformConstant = 0, CapStorageImageExtendedFormats = 49 };
// The integer class of a SPIR-V Image Format: 1 unsigned (Rgba32ui 30 ... R8ui 39), 2 signed (Rgba32i 21 ... R8i 29), 0 a float one or Unknown, -1 the 64-bit ones (Int64ImageEXT)
static int img_fmt_class(uint32_t f) { return f >= 21 && f <= 29 ? 2 : f >= 30 && f <= 39 ? 1 : f == 40 || f == 41 ? -1 : 0; }
// Formats past the Shader capability's (Rgba32f ... Rgba8Snorm, Rgba32i ... R32i, Rgba32ui ... R32ui) need StorageImageExtendedFormats
static int img_fmt_ext(uint32_t f) { return f && !(f <= 5) && !(f >= 21 && f <= 24) && !(f >= 30 && f <= 33); }
// An image instruction whose image (or sampled image) is word 3: 1 its result is the texel (retyped: the integer vector, bit-cast back), 2 the same inside a sparse
// result struct, 3 a depth comparison (refused), 4 a query (left alone), 0 none of these. *simg: it takes a sampled image (else an image)
static int img_op(uint32_t op, int *simg) {
    *simg = 1;
    switch (op) {
    case 87: case 88: case 91: case 92: case 96: return 1;                      // OpImageSample{Implicit,Explicit}Lod, OpImageSampleProj{Implicit,Explicit}Lod, OpImageGather
    case 305: case 306: case 309: case 310: case 314: return 2;                 // their sparse forms (OpImageSparseSample..., OpImageSparseGather)
    case 89: case 90: case 93: case 94: case 97: case 307: case 308: case 311: case 312: case 315: return 3;   // the Dref ones
    case OpImageQueryLod: return 4;
    }
    *simg = 0;
    switch (op) {
    case OpImageFetch: case OpImageRead: return 1;
    case OpImageSparseFetch: case OpImageSparseRead: return 2;
    case 101: case 102: case 103: case 104: case 106: case 107: return 4;    // OpImageQueryFormat, Order, SizeLod, Size, Levels, Samples
    }
    return 0;
}
// Word k of a function-body instruction may be an id (the literal operands that could pass for one left out, as vk_android_spv.py maybe_ids)
static int maybe_id(const uint32_t *in, uint32_t k) {
    uint32_t op = in[0] & 0xffff, len = in[0] >> 16;
    if (op == OpExtInst) return k != 4;
    if (op == OpCompositeExtract) return k <= 3;
    if (op == OpCompositeInsert || op == OpVectorShuffle) return k <= 4;
    if (op == OpSwitch) return k <= 2 || (k >= 4 && k % 2 == 0);
    uint32_t mask_at = 0;   // image sample / fetch / gather / read / write (and their sparse forms): the image operands mask
    switch (op) {
    case 87: case 88: case 91: case 92: case 95: case 98: case 305: case 306: case 309: case 310: case 313: case 320: mask_at = 5; break;
    case 89: case 90: case 93: case 94: case 96: case 97: case 307: case 308: case 311: case 312: case 314: case 315: mask_at = 6; break;
    case 99: mask_at = 4; break;
    }
    return !(mask_at && k == mask_at && len > mask_at);
}
// Instructions with no result type whose word 2 may name an id defined further on (the value types are taken first come: a definition precedes its other uses)
static int no_result(uint32_t op) {
    return op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == OpImageWrite || op == OpAtomicStore || op == OpLine || op == OpControlBarrier || op == OpMemoryBarrier
        || op == OpLabel || op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpSelectionMerge || op == OpLoopMerge || op == OpReturnValue;
}
uint32_t *vka_spv_img_retype(const uint32_t *w, size_t nw, const vka_spv_imgsel *sel, int nsel, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    // tag[id]: selection + 1 | what the id is (a pointer to the array, to one element; an image; a sampled image)
    enum { MAXS = 16, TG_PARR = 1 << 8, TG_PIMG = 2 << 8, TG_IMG = 3 << 8, TG_SIMG = 4 << 8 };
    uint32_t *dset = NULL, *dbind = NULL, *def = NULL, *vty = NULL, *tag = NULL; uint8_t *tk = NULL, *tn = NULL; vec_t o = {0};
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    if (nsel <= 0 || nsel > MAXS) { snprintf(err, errn, "%d images to retype (1 to %d)", nsel, MAXS); return NULL; }
    uint32_t bound = w[3];
    dset = malloc((size_t)bound * 4); dbind = malloc((size_t)bound * 4); def = calloc(bound, 4); vty = calloc(bound, 4); tag = calloc(bound, 4); tk = calloc(bound, 1); tn = calloc(bound, 1);
    if (!dset || !dbind || !def || !vty || !tag || !tk || !tn) FAIL("out of memory");
    memset(dset, 0xff, (size_t)bound * 4); memset(dbind, 0xff, (size_t)bound * 4);
    // Pass 1: decorations, the 32-bit scalar and vector types (tk: 1 float, 2 uint, 3 int; tn: components), where each type and global variable is defined (def), each value's type (vty)
    uint32_t t_int[2] = {0}, t_ivec[2][5] = {{0}}; int ext_cap = 0; size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (op == OpCapability && len >= 2 && w[i + 1] == CapStorageImageExtendedFormats) ext_cap = 1;
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3]; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 1] < bound && w[i + 2] == 32) { tk[w[i + 1]] = 1; tn[w[i + 1]] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 1] < bound && w[i + 2] == 32) { int c = w[i + 3] ? 1 : 0; tk[w[i + 1]] = (uint8_t)(2 + c); tn[w[i + 1]] = 1; t_int[c] = w[i + 1]; }
        else if (op == OpTypeVector && len >= 4 && w[i + 1] < bound && w[i + 2] < bound && tk[w[i + 2]] && tn[w[i + 2]] == 1 && w[i + 3] >= 2 && w[i + 3] <= 4) {
            tk[w[i + 1]] = tk[w[i + 2]]; tn[w[i + 1]] = (uint8_t)w[i + 3];
            if (tk[w[i + 2]] >= 2) t_ivec[tk[w[i + 2]] - 2][w[i + 3]] = w[i + 1];
        }
        if (i < first_fn) {
            if (op >= 19 && op <= 39 && len >= 2 && w[i + 1] < bound) def[w[i + 1]] = (uint32_t)i;   // OpTypeVoid ... OpTypeForwardPointer
            else if (op == OpVariable && len >= 4 && w[i + 2] < bound) { def[w[i + 2]] = (uint32_t)i; vty[w[i + 2]] = w[i + 1]; }
            else if (((op >= 41 && op <= 46) || (op >= 48 && op <= 52) || op == OpUndef) && len >= 3 && w[i + 2] < bound && !vty[w[i + 2]]) vty[w[i + 2]] = w[i + 1];
        } else if (len >= 3 && !no_result(op) && w[i + 2] < bound && !vty[w[i + 2]]) vty[w[i + 2]] = w[i + 1];
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The selected variables: UniformConstant pointers to a float storage image of format Unknown, a float sampled image (or the OpTypeSampledImage of one), or an array of them.
    // nimg / nsimg: the new image / sampled image type; elem: the type of one element (nsimg for the combined form, else nimg); pvar, pelem: pointers to the variable's type, to one element
    struct { uint32_t var, img, arr, cls, fmt, nimg, nsimg, elem, narr, pvar, pelem; int smp, comb, mk_img, mk_simg; } s[MAXS];
    memset(s, 0, sizeof s);
    for (int k = 0; k < nsel; k++) {
        uint32_t c = sel[k].cls, f = sel[k].fmt;
        if ((c != 1 && c != 2) || img_fmt_class(f) < 0 || (f && img_fmt_class(f) != (int)c)) FAIL("set %u binding %u: class %u with image format %u", sel[k].set, sel[k].binding, c, f);
        uint32_t v = 0;
        for (uint32_t id = 1; id < bound && !v; id++)
            if (dset[id] == sel[k].set && dbind[id] == sel[k].binding && def[id] && (w[def[id]] & 0xffff) == OpVariable && w[def[id] + 3] == SCUniformConstant) v = id;
        if (!v) FAIL("no image variable at set %u binding %u", sel[k].set, sel[k].binding);
        for (int j = 0; j < k; j++) if (s[j].var == v) FAIL("set %u binding %u named twice", sel[k].set, sel[k].binding);
        uint32_t pt = w[def[v] + 1];
        if (pt >= bound || !def[pt] || (w[def[pt]] & 0xffff) != OpTypePointer || (w[def[pt]] >> 16) < 4) FAIL("set %u binding %u: the variable's type is not a pointer", sel[k].set, sel[k].binding);
        uint32_t t = w[def[pt] + 3], arr = 0, comb = 0;
        if (t < bound && def[t] && ((w[def[t]] & 0xffff) == OpTypeArray || (w[def[t]] & 0xffff) == OpTypeRuntimeArray) && (w[def[t]] >> 16) >= 3) { arr = t; t = w[def[t] + 2]; }
        if (t < bound && def[t] && (w[def[t]] & 0xffff) == OpTypeSampledImage && (w[def[t]] >> 16) >= 3) { comb = 1; t = w[def[t] + 2]; }
        if (t >= bound || !def[t] || (w[def[t]] & 0xffff) != OpTypeImage || (w[def[t]] >> 16) < 9) FAIL("set %u binding %u is not an image", sel[k].set, sel[k].binding);
        const uint32_t *ti = w + def[t];
        int smp = ti[7] == 1;
        if (ti[2] >= bound || tk[ti[2]] != 1 || tn[ti[2]] != 1 || ti[8] != 0 || (comb && !smp) || (!smp && ti[7] != 2))
            FAIL("set %u binding %u is not a float storage or sampled image of format Unknown (sampled type %u, sampled %u, format %u)", sel[k].set, sel[k].binding, ti[2], ti[7], ti[8]);
        if (smp && f) FAIL("set %u binding %u: a sampled image keeps format Unknown (format %u asked)", sel[k].set, sel[k].binding, f);
        s[k].var = v; s[k].img = t; s[k].arr = arr; s[k].cls = c; s[k].fmt = f; s[k].smp = smp; s[k].comb = (int)comb;
        tag[v] = (uint32_t)(k + 1) | (arr ? TG_PARR : TG_PIMG);
    }
    // Pass 1b: the function bodies, following the variables through access chains, loads, copies, OpSampledImage and OpImage to the image operations; the integer types those need
    uint32_t need[2] = {0};                                                  // bit n: the integer type of n components
    struct { uint32_t orig, c, nid; } sp[MAXS]; int nsp = 0;                 // sparse results' structs, made again with an integer texel
    #define TAGGED(x) ((x) < bound && tag[x])
    #define KIND(x) (tag[x] & ~0xffu)
    for (size_t i = first_fn; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && TAGGED(in[3])) {
            if (KIND(in[3]) != TG_PARR || len != 5) FAIL("an access chain of %u indexes into a retyped image", len - 4);
            if (in[2] < bound) tag[in[2]] = (tag[in[3]] & 0xff) | TG_PIMG;
            continue;
        }
        if (op == OpLoad && len >= 4 && TAGGED(in[3])) {
            if (KIND(in[3]) != TG_PIMG) FAIL("a load of a whole array of retyped images");
            if (in[2] < bound) tag[in[2]] = (tag[in[3]] & 0xff) | (s[(tag[in[3]] & 0xff) - 1].comb ? TG_SIMG : TG_IMG);
            continue;
        }
        if (op == OpCopyObject && len == 4 && TAGGED(in[3])) { if (in[2] < bound) tag[in[2]] = tag[in[3]]; continue; }
        if (op == OpSampledImage && len == 5 && TAGGED(in[3])) {   // the separate form: the image with a sampler
            if (KIND(in[3]) != TG_IMG || !s[(tag[in[3]] & 0xff) - 1].smp || TAGGED(in[4])) FAIL("OpSampledImage of a retyped image that is not a sampled one");
            if (in[2] < bound) tag[in[2]] = (tag[in[3]] & 0xff) | TG_SIMG;
            continue;
        }
        if (op == OpImage && len == 4 && TAGGED(in[3])) {
            if (KIND(in[3]) != TG_SIMG) FAIL("OpImage of a retyped image");
            if (in[2] < bound) tag[in[2]] = (tag[in[3]] & 0xff) | TG_IMG;
            continue;
        }
        if (op == OpImageTexelPointer && len >= 4 && TAGGED(in[3])) FAIL("a texel pointer (an image atomic) on a retyped image");
        int simg = 0, kind = len >= 4 && TAGGED(in[3]) ? img_op(op, &simg) : 0;
        if (kind) {
            if (KIND(in[3]) != (simg ? TG_SIMG : TG_IMG)) FAIL("opcode %u takes a retyped image as %s", op, KIND(in[3]) == TG_SIMG || KIND(in[3]) == TG_IMG ? "the wrong kind of image" : "a pointer");
            if (kind == 3) FAIL("a depth comparison (opcode %u) on a retyped image", op);
            if (kind != 4) {
                uint32_t c = s[(tag[in[3]] & 0xff) - 1].cls - 1, rt = in[1], n;
                if (len < 5) FAIL("opcode %u of %u words", op, len);
                if (kind == 2) {
                    const uint32_t *st = rt < bound && def[rt] ? w + def[rt] : NULL;
                    if (!st || (st[0] & 0xffff) != OpTypeStruct || (st[0] >> 16) != 4 || st[3] >= bound || tk[st[3]] != 1) FAIL("a sparse image operation (opcode %u) of type %u", op, rt);
                    n = tn[st[3]];
                    int j; for (j = 0; j < nsp && !(sp[j].orig == rt && sp[j].c == c); j++) {}
                    if (j == nsp) { if (nsp == MAXS) FAIL("too many sparse result types"); sp[nsp].orig = rt; sp[nsp].c = c; nsp++; }
                } else {
                    if (rt >= bound || tk[rt] != 1) FAIL("an image operation (opcode %u) of type %u (not a float scalar or vector)", op, rt);
                    n = tn[rt];
                }
                need[c] |= 1u << n;
            }
            for (uint32_t k = 4; k < len; k++) if (maybe_id(in, k) && TAGGED(in[k])) FAIL("opcode %u takes a retyped image as another operand", op);
            continue;
        }
        if (op == OpImageWrite && len >= 4 && TAGGED(in[1])) {
            if (KIND(in[1]) != TG_IMG) FAIL("an image write through a pointer");
            uint32_t c = s[(tag[in[1]] & 0xff) - 1].cls - 1, tt = in[3] < bound ? vty[in[3]] : 0;
            if (!tt || tt >= bound || tk[tt] != 1) FAIL("an image write of a texel (id %u) not known as a float scalar or vector", in[3]);
            need[c] |= 1u << tn[tt];
            for (uint32_t k = 2; k < len; k++) if (maybe_id(in, k) && TAGGED(in[k])) FAIL("opcode %u takes a retyped image as another operand", op);
            continue;
        }
        for (uint32_t k = 1; k < len; k++) if (maybe_id(in, k) && TAGGED(in[k])) FAIL("opcode %u uses a retyped image (id %u)", op, in[k]);
    }
    #undef TAGGED
    // New ids: the integer types the module lacks, the images' new types, sampled image types, arrays, pointers and sparse result structs
    uint32_t nb = bound, mk_int[2] = {0}, mk_vec[2][5] = {{0}};
    for (int k = 0; k < nsel; k++) need[s[k].cls - 1] |= 2u;   // the scalar: the image's sampled type
    for (int c = 0; c < 2; c++) {
        if ((need[c] & 2u) && !t_int[c]) t_int[c] = t_ivec[c][1] = mk_int[c] = nb++;
        for (int n = 2; n <= 4; n++) if ((need[c] >> n & 1) && !t_ivec[c][n]) t_ivec[c][n] = mk_vec[c][n] = nb++;
    }
    for (int k = 0; k < nsel; k++) {
        const uint32_t *ti = w + def[s[k].img]; uint32_t tl = ti[0] >> 16, si = t_int[s[k].cls - 1];
        for (int j = 0; j < k && !s[k].nimg; j++) if (s[j].img == s[k].img && s[j].cls == s[k].cls && s[j].fmt == s[k].fmt) s[k].nimg = s[j].nimg;
        // An OpTypeImage of that shape (Dim, Depth, Arrayed, MS and Sampled: a storage image does not take a sampled texture's type, nor the reverse), class and format
        // already in the module (declaring a second one would be invalid)
        if (!s[k].nimg && !mk_int[s[k].cls - 1])
            for (size_t i = 5; i < first_fn && !s[k].nimg; i += w[i] >> 16)
                if ((w[i] & 0xffff) == OpTypeImage && (w[i] >> 16) == tl && w[i + 2] == si && w[i + 8] == s[k].fmt && !memcmp(w + i + 3, ti + 3, 5 * 4) && (tl <= 9 || !memcmp(w + i + 9, ti + 9, (tl - 9) * 4))) s[k].nimg = w[i + 1];
        if (!s[k].nimg) { s[k].nimg = nb++; s[k].mk_img = 1; }
        if (s[k].smp) {   // its OpTypeSampledImage: another selection's, the module's own (of an image type it had), or a new one
            for (int j = 0; j < k && !s[k].nsimg; j++) if (s[j].smp && s[j].nimg == s[k].nimg) s[k].nsimg = s[j].nsimg;
            if (!s[k].nsimg && s[k].nimg < bound)
                for (size_t i = 5; i < first_fn && !s[k].nsimg; i += w[i] >> 16) if ((w[i] & 0xffff) == OpTypeSampledImage && (w[i] >> 16) == 3 && w[i + 2] == s[k].nimg) s[k].nsimg = w[i + 1];
            if (!s[k].nsimg) { s[k].nsimg = nb++; s[k].mk_simg = 1; }
        }
        s[k].elem = s[k].comb ? s[k].nsimg : s[k].nimg;
        if (s[k].arr) { s[k].narr = nb++; s[k].pelem = nb++; }
        s[k].pvar = nb++;
    }
    for (int j = 0; j < nsp; j++) sp[j].nid = nb++;
    // Pass 2: copy, retyping. The capability first; the new types and the moved variables right before the first function (as in vka_spv_vin_retype); then the functions
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int want_ext = 0; for (int k = 0; k < nsel; k++) if (img_fmt_ext(s[k].fmt)) want_ext = 1;
    if (want_ext && !ext_cap) { uint32_t x[2] = {2u << 16 | OpCapability, CapStorageImageExtendedFormats}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_int[c]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_int[c], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_vec[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_vec[c][n], t_int[c], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nsel; k++) {
                if (s[k].mk_img) {
                    const uint32_t *ti = w + def[s[k].img];
                    if (!put_n(&o, ti, ti[0] >> 16)) FAIL("out of memory");
                    uint32_t *x = o.w + o.n - (ti[0] >> 16); x[1] = s[k].nimg; x[2] = t_int[s[k].cls - 1]; x[8] = s[k].fmt;
                }
                if (s[k].mk_simg) { uint32_t x[3] = {3u << 16 | OpTypeSampledImage, s[k].nsimg, s[k].nimg}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
                if (s[k].arr) {
                    const uint32_t *ta = w + def[s[k].arr];
                    if (!put_n(&o, ta, ta[0] >> 16)) FAIL("out of memory");   // OpTypeArray (its length) or OpTypeRuntimeArray, of the new element type
                    uint32_t *x = o.w + o.n - (ta[0] >> 16); x[1] = s[k].narr; x[2] = s[k].elem;
                    uint32_t y[8] = {4u << 16 | OpTypePointer, s[k].pvar, SCUniformConstant, s[k].narr, 4u << 16 | OpTypePointer, s[k].pelem, SCUniformConstant, s[k].elem};
                    if (!put_n(&o, y, 8)) FAIL("out of memory");
                } else { uint32_t y[4] = {4u << 16 | OpTypePointer, s[k].pvar, SCUniformConstant, s[k].elem}; if (!put_n(&o, y, 4)) FAIL("out of memory"); }
            }
            for (int j = 0; j < nsp; j++) {
                const uint32_t *st = w + def[sp[j].orig];
                uint32_t x[4] = {4u << 16 | OpTypeStruct, sp[j].nid, st[2], t_ivec[sp[j].c][tn[st[3]]]}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            }
            for (int k = 0; k < nsel; k++) { uint32_t x[4] = {4u << 16 | OpVariable, s[k].pvar, s[k].var, SCUniformConstant}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (i < first_fn) {
            if (op == OpVariable && len >= 4 && w[i + 2] < bound && tag[w[i + 2]] && s[(tag[w[i + 2]] & 0xff) - 1].var == w[i + 2]) { i += len; continue; }   // re-emitted above
            if (!put_n(&o, in, len)) FAIL("out of memory");
            i += len; continue;
        }
        #define SEL(x) (&s[(tag[x] & 0xff) - 1])
        int simg = 0, kind = len >= 5 && in[3] < bound && tag[in[3]] ? img_op(op, &simg) : 0;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && in[3] < bound && tag[in[3]]) {
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = SEL(in[3])->pelem;
        } else if (op == OpLoad && len >= 4 && in[3] < bound && tag[in[3]]) {
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = SEL(in[3])->elem;
        } else if (op == OpCopyObject && len == 4 && in[3] < bound && tag[in[3]]) {
            uint32_t g = KIND(in[3]);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - 3] = g == TG_IMG ? SEL(in[3])->nimg : g == TG_SIMG ? SEL(in[3])->nsimg : g == TG_PARR || !SEL(in[3])->arr ? SEL(in[3])->pvar : SEL(in[3])->pelem;
        } else if ((op == OpSampledImage || op == OpImage) && in[3] < bound && tag[in[3]]) {
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = op == OpSampledImage ? SEL(in[3])->nsimg : SEL(in[3])->nimg;
        } else if (kind == 1) {   // the texel as the integer vector, bit-cast back to the result id the body uses
            uint32_t c = SEL(in[3])->cls - 1, tmp = nb++;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][tn[in[1]]]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, in[1], in[2], tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
        } else if (kind == 2) {   // the same in a sparse result: the residency code and the bit-cast texel in the original struct
            uint32_t c = SEL(in[3])->cls - 1, rt = in[1], nid = 0; const uint32_t *st = w + def[rt];
            for (int j = 0; j < nsp; j++) if (sp[j].orig == rt && sp[j].c == c) nid = sp[j].nid;
            uint32_t tmp = nb++, code = nb++, itx = nb++, ftx = nb++;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = nid; o.w[o.n - len + 2] = tmp;
            uint32_t x[] = {5u << 16 | OpCompositeExtract, st[2], code, tmp, 0, 5u << 16 | OpCompositeExtract, t_ivec[c][tn[st[3]]], itx, tmp, 1,
                            4u << 16 | OpBitcast, st[3], ftx, itx, 5u << 16 | OpCompositeConstruct, rt, in[2], code, ftx};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
        } else if (op == OpImageWrite && len >= 4 && in[1] < bound && tag[in[1]]) {
            uint32_t c = SEL(in[1])->cls - 1, tmp = nb++;
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][tn[vty[in[3]]]], tmp, in[3]}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 3] = tmp;
        } else if (!put_n(&o, in, len)) FAIL("out of memory");
        #undef SEL
        i += len;
    }
    #undef KIND
    o.w[3] = nb;
    free(dset); free(dbind); free(def); free(vty); free(tag); free(tk); free(tn);
    *out_nw = o.n; return o.w;
fail:
    free(dset); free(dbind); free(def); free(vty); free(tag); free(tk); free(tn); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_pool_fb: texture-use feedback for the texture pool. A shader whose texture handle the translator could not trace to a slot reads the NVN texture pool, the
// update-after-bind sampled-image array at set 1 binding 0 (dmsh_abi_vk.h DMSH_VK_POOL_TEX_BINDING), at the handle's texture ID: agl / gsys lit materials read their
// lightmaps that way, from a handle in a material record in a storage buffer. The host cannot see those IDs (no draw binds them), so it could only make an image for every
// registered texture (DM_VK_EAGER_TEX=1: Ocarina of Time's 6,000 images, issue #97) or for none (the lightmaps read 0: black walls). With this rewrite the GPU says which:
// before each access chain into the pool it loads word id >> 5 of a storage buffer (set `fb_set` binding `fb_binding`, a Block of uint words) and, when bit id & 31 is
// clear, sets it with an atomic OR; vka_tex.c reads the bits back after each submission and makes the images of the IDs read. The same index read again in the same block
// gets no second test. In a loop header block (whose first instructions must stay the header's) the atomic OR is done without the test. The idea and the bitmap's layout
// follow Anka Native's texture-use feedback (MIT, copyright 2026 seedds and 2026 EddizEge: vk_android_spv.py tex_feedback), which rewrites the library's modules at build time; here
// the replay rewrites them at pipeline time, so no library changes. A pixel shader with a store loses its early depth test (its stores must not happen for fragments the
// test would kill): VKA_PFB_EARLY adds EarlyFragmentTests where that gives the same result, which the module decides here (no discard, demote or terminate, no depth, sample
// mask or stencil export, no other memory write; or one discard, the alpha test's under the alpha_spec constant, which the pipeline turns off) except for alpha to coverage
// and the alpha test, which the pipeline decides (vka_shader.c vka_shader_pfb_pick gives a pipeline that needs late tests the module without the mode).
// Ported unchanged from Banana Native v0.3.11 (eden/v0.3.11 dm/gfx/vk_android/vka_spvpatch.c), with the opcode names this file lacked prefixed PF_ and upstream's wider
// no_result as pf_no_result (this file's no_result, which vka_spv_img_retype uses, leaves out OpReturn, OpKill, OpFunctionEnd, OpNoLine, OpEmitVertex ...: taken as
// result-bearing here, their word 2 would overwrite the type of another id)
enum { PF_OpConstantNull = 46, PF_OpSpecConstant = 50, PF_DecSpecId = 1 };
static int pf_no_result(uint32_t op) {
    return op == OpStore || op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpReturn || op == OpReturnValue || op == OpKill || op == OpUnreachable
        || op == OpSelectionMerge || op == OpLoopMerge || op == OpLabel || op == OpCopyMemory || op == OpCopyMemorySized || op == OpImageWrite || op == OpAtomicStore
        || op == OpTerminateInvocation || op == OpFunctionEnd || op == 224 || op == 225 || op == 8 || op == 317 || op == 5380 || op == 218 || op == 219;
}
enum { PF_BitwiseAnd = 199, PF_ShiftRightLogical = 194, PF_ShiftLeftLogical = 196, PF_AtomicOr = 241, PF_Demote = 5380, PF_EarlyFragmentTests = 9, PF_DepthReplacing = 12,
       PF_BISampleMask = 20, PF_BIFragDepth = 22, PF_BIStencilRef = 5014, PF_Fragment = 4, PF_GLCompute = 5 };
// Word k of an instruction of opcode op (length len) is a literal, not an id, in the instructions a function body has that carry literals among ids (others: none)
static int pf_lit(uint32_t op, uint32_t k) {
    switch (op) {
    case OpExtInst: return k == 4;
    case OpLoad: return k >= 4;
    case OpStore: return k >= 3;
    case 79: return k >= 5;                         // OpVectorShuffle: its components
    case 81: return k >= 4;                         // OpCompositeExtract: its indices
    case 82: return k >= 5;                         // OpCompositeInsert
    case OpSelectionMerge: return k == 2;
    case OpLoopMerge: return k >= 3;
    case OpBranchConditional: return k >= 4;        // branch weights
    case OpSwitch: return k >= 3 && !((k - 3) & 1);
    case 87: case 88: case 91: case 92: case 95: case 98: return k == 5;   // image operands' mask (the operands after it are ids)
    case 89: case 90: case 93: case 94: case 96: case 97: return k == 6;
    default: return 0;
    }
}
static int pf_mem_write(uint32_t op) { return op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || (op >= 228 && op <= 242) || op == 5614 || op == 5615 || op == 6035; }
static int pf_pass(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, const uint32_t *last, uint32_t *rec, vec_t *o,
                   int *sites, int *early, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    uint32_t *psc = calloc(bound, 4), *rt = calloc(bound, 4), *dset = malloc(bound * 4), *dbind = malloc(bound * 4), *ity = calloc(bound, 4), *bi = calloc(bound, 4), *vsc = calloc(bound, 4);
    uint8_t *pool = calloc(bound, 1);
    if (!psc || !rt || !dset || !dbind || !ity || !bi || !vsc || !pool) FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    uint32_t t_u32 = 0, t_bool = 0, p_uni_u32 = 0, model = UINT32_MAX;
    const uint32_t scb = w[1] >= 0x10300 ? SCStorageBuffer : SCUniform, blk = w[1] >= 0x10300 ? 2u : DecBufferBlock;   // (1.3 on: StorageBuffer and Block; before: Uniform and BufferBlock)
    int vtx = 0, kill = 0, mem_writes = 0, has_early = 0, depth_mode = 0, nsites = 0, aspec = 0;
    size_t first_fn = nw, first_annot = nw, last_ep = nw;
    for (size_t i = 5; i < nw;) {   // what the rewrite needs: types, the pool's variables, the sites, and whether a pixel shader's tests can run early
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && len >= 3) { last_ep = i; if (model == UINT32_MAX) model = w[i + 1]; else if (model != w[i + 1]) FAIL("entry points of two execution models"); if (w[i + 1] >= 1 && w[i + 1] <= 3) vtx = 1; if (w[i + 1] == 0) vtx = 1; }
        else if (op == OpExecutionMode && len >= 3) { if (w[i + 2] == PF_EarlyFragmentTests) has_early = 1; if (w[i + 2] == PF_DepthReplacing || (w[i + 2] >= 14 && w[i + 2] <= 16)) depth_mode = 1; }
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBuiltIn) bi[w[i + 1]] = w[i + 3] + 1;
            else if (w[i + 2] == PF_DecSpecId && w[i + 3] == alpha_spec) aspec = 1;
        }
        else if (op == OpTypeInt && len >= 4 && w[i + 1] < bound) { ity[w[i + 1]] = w[i + 2] | (w[i + 3] ? 0x100u : 0); if (w[i + 2] == 32 && !w[i + 3] && !t_u32) t_u32 = w[i + 1]; }
        else if (op == OpTypeBool && len >= 2 && !t_bool) t_bool = w[i + 1];
        else if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) {
            psc[w[i + 1]] = w[i + 2] + 1;
            if (op == OpTypePointer && len >= 4 && w[i + 2] == scb && w[i + 3] && w[i + 3] == t_u32 && !p_uni_u32) p_uni_u32 = w[i + 1];
        }
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound) { rt[w[i + 2]] = w[i + 1]; vsc[w[i + 2]] = w[i + 3] + 1; if (dset[w[i + 2]] == set && dbind[w[i + 2]] == tex_binding) pool[w[i + 2]] = 1; }
        else if ((op == OpConstant || op == PF_OpSpecConstant || op == PF_OpConstantNull || op == OpUndef) && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (first_fn < nw) {   // a function's body
            if (op == OpKill || op == OpTerminateInvocation || op == PF_Demote) kill++;
            if (op == OpImageWrite) mem_writes = 1;
            else if (pf_mem_write(op) && len >= 2) { uint32_t p = op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == 228 ? w[i + 1] : len >= 4 ? w[i + 3] : 0;
                uint32_t sc = p < bound && rt[p] < bound && psc[rt[p]] ? psc[rt[p]] - 1 : SCUniform;   // (a pointer of unknown class: counted as memory)
                if (sc_mem(sc)) mem_writes = 1; }
            if (!pf_no_result(op) && op != OpLabel && op != OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            else if (op == OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            int site = (op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && pool[w[i + 3]];
            if (site) {
                if (len != 5) FAIL("a texture pool access chain with %u indices", len - 4);
                uint32_t x = w[i + 4], t = x < bound ? rt[x] : 0;
                if (!t || t >= bound || (ity[t] & 0xff) != 32) FAIL("a texture pool index that is not a 32-bit integer");
                nsites++;
            }
            for (uint32_t k = 1; k < len; k++) if (w[i + k] < bound && pool[w[i + k]] && !(site && k == 3) && !pf_lit(op, k)) FAIL("the texture pool used by opcode %u, not a one-index access chain", op);
        }
        i += len;
    }
    if (!nsites) { free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool); return 0; }
    if (model == UINT32_MAX || first_fn == nw) FAIL("no entry point or function");
    if (vtx && !(flags & VKA_PFB_VTX_STORES)) FAIL("a vertex-pipeline stage on a device without vertexPipelineStoresAndAtomics");
    int exports = depth_mode;
    for (uint32_t id = 1; id < bound; id++) if (bi[id] && vsc[id] == SCOutput + 1 && (bi[id] - 1 == PF_BIFragDepth || bi[id] - 1 == PF_BISampleMask || bi[id] - 1 == PF_BIStencilRef)) exports = 1;
    // Early tests give the result late ones do: kind 1 always, kind 2 when the alpha test is off (its one discard, under the alpha_spec constant, the only one), 0 never
    int kind = model != PF_Fragment || has_early || exports || mem_writes ? 0 : !kill ? 1 : kill == 1 && aspec ? 2 : 0;
    int add_early = (flags & VKA_PFB_EARLY) && kind;
    if (first_annot > first_fn) first_annot = first_fn;
    // New ids, in the same order in both passes: missing types, the buffer's types and variable, the constants; then each site's
    uint32_t mk_u32 = t_u32 ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_u32) t_u32 = mk_u32; if (!t_bool) t_bool = mk_bool;
    uint32_t mk_pu = p_uni_u32 && !mk_u32 ? 0 : nb++; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t rta = nb++, st = nb++, pst = nb++, fbv = nb++, c0 = nb++, c1 = nb++, c5 = nb++, c31 = nb++, cmask = nb++;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0, done[16]; int ndone = 0, in_fn = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (op == OpEntryPoint && w[1] >= 0x10400) {   // SPIR-V 1.4 on: every global variable the entry point uses is in its interface
            if (!put(o, (len + 1) << 16 | OpEntryPoint) || !put_n(o, in + 1, len - 1) || !put(o, fbv)) FAIL("out of memory");
            if (i == last_ep && add_early) { uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, blk, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, fbv, DecDescriptorSet, fb_set, 4u << 16 | OpDecorate, fbv, DecBinding, fb_binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (i == first_fn) {
            if (mk_u32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_u32, 32, 0}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, scb, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, scb, st,
                            4u << 16 | OpVariable, pst, fbv, scb, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpConstant, t_u32, c5, 5, 4u << 16 | OpConstant, t_u32, c31, 31, 4u << 16 | OpConstant, t_u32, cmask, 0xFFFFFu};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (op == OpFunction) in_fn = 1;
        else if (op == OpFunctionEnd) in_fn = 0;
        if (op == OpEntryPoint && i == last_ep && add_early) {   // (before 1.4: the mode after the last entry point)
            if (!put_n(o, in, len)) FAIL("out of memory");
            uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory");
            i += len; continue;
        }
        if (op == OpLabel) { cur = cur_orig = in[1]; ndone = 0; if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (in_fn && (op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && in[3] < bound && pool[in[3]]) {
            uint32_t x = in[4]; int seen = 0;
            for (int k = 0; k < ndone; k++) if (done[k] == x) seen = 1;
            if (!seen) {
                if (ndone < 16) done[ndone++] = x;
                (*sites)++;
                int header = 0;
                for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) header = 1; if (is_term(oj)) break; j += w[j] >> 16; }
                uint32_t iu = x;
                if (rt[x] != t_u32) { iu = nb++; uint32_t y[] = {4u << 16 | OpBitcast, t_u32, iu, x}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
                uint32_t m = nb++, wi = nb++, bt = nb++, bit = nb++, p = nb++;
                uint32_t y[] = {5u << 16 | PF_BitwiseAnd, t_u32, m, iu, cmask, 5u << 16 | PF_ShiftRightLogical, t_u32, wi, m, c5, 5u << 16 | PF_BitwiseAnd, t_u32, bt, m, c31,
                                5u << 16 | PF_ShiftLeftLogical, t_u32, bit, c1, bt, 6u << 16 | OpAccessChain, p_uni_u32, p, fbv, c0, wi};
                if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory");
                if (header) { uint32_t r = nb++, z[] = {7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit}; if (!put_n(o, z, 7)) FAIL("out of memory"); }   // (scope Device, semantics None)
                else {
                    uint32_t old = nb++, has = nb++, clr = nb++, a = nb++, l = nb++, r = nb++;
                    uint32_t z[] = {4u << 16 | OpLoad, t_u32, old, p, 5u << 16 | PF_BitwiseAnd, t_u32, has, old, bit, 5u << 16 | OpIEqual, t_bool, clr, has, c0,
                                    3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, clr, a, l, 2u << 16 | OpLabel, a,
                                    7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit, 2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l};
                    if (!put_n(o, z, sizeof z / 4)) FAIL("out of memory");
                    cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
                }
            }
        }
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
    (void)cur;
    o->w[3] = nb;
    if (early) *early = add_early ? kind : 0;
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return 1;
fail:
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return -1;
#undef FAIL
}
uint32_t *vka_spv_pool_fb(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, size_t *out_nw, int *sites, int *early, char *err, size_t errn) {
    int s0 = 0, e0 = 0; if (!sites) sites = &s0; if (!early) early = &e0;
    *sites = 0; *early = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0};
    if (!rec) { snprintf(err, errn, "out of memory"); return NULL; }
    int r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, NULL, rec, &o, sites, early, err, errn);
    if (r <= 0) { free(rec); free(o.w); *sites = 0; return NULL; }   // (0: no pool read, err empty)
    free(o.w); o = (vec_t){0}; *sites = 0;
    r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, rec, NULL, &o, sites, early, err, errn);
    free(rec);
    if (r <= 0) { free(o.w); *sites = 0; return NULL; }
    *out_nw = o.n;
    return o.w;
}
// Whether a pixel shader does nothing but write its colour outputs (vka_spvpatch.h vka_spv_fs_inert): the same reading as pf_pass's early-test kinds, without the pool
int vka_spv_fs_inert(const uint32_t *w, size_t nw, uint32_t alpha_spec) {
    if (!w || nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > (1u << 22)) return 0;
    uint32_t bound = w[3], model = UINT32_MAX;
    uint32_t *psc = calloc(bound, 4), *rt = calloc(bound, 4), *bi = calloc(bound, 4), *vsc = calloc(bound, 4);
    int r = 0, kill = 0, mem = 0, exports = 0, aspec = 0; size_t first_fn = nw;
    if (!psc || !rt || !bi || !vsc) goto out;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) goto out;
        if (op == OpEntryPoint && len >= 3) { if (model == UINT32_MAX) model = w[i + 1]; else if (model != w[i + 1]) goto out; }
        else if (op == OpExecutionMode && len >= 3 && (w[i + 2] == PF_DepthReplacing || (w[i + 2] >= 14 && w[i + 2] <= 16))) exports = 1;   // DepthReplacing, DepthGreater / Less / Unchanged
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecBuiltIn) bi[w[i + 1]] = w[i + 3] + 1; else if (w[i + 2] == PF_DecSpecId && w[i + 3] == alpha_spec) aspec = 1; }
        else if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) psc[w[i + 1]] = w[i + 2] + 1;
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound) { rt[w[i + 2]] = w[i + 1]; vsc[w[i + 2]] = w[i + 3] + 1; }
        else if ((op == OpConstant || op == PF_OpSpecConstant || op == PF_OpConstantNull || op == OpUndef) && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (first_fn < nw) {   // a function's body: discards, and writes to memory (a pointer of unknown class counts as memory)
            if (op == OpKill || op == OpTerminateInvocation || op == PF_Demote) kill++;
            if (op == OpImageWrite) mem = 1;
            else if (pf_mem_write(op) && len >= 2) {
                uint32_t p = op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == 228 ? w[i + 1] : len >= 4 ? w[i + 3] : 0;
                uint32_t sc = p < bound && rt[p] < bound && psc[rt[p]] ? psc[rt[p]] - 1 : SCUniform;
                if (sc_mem(sc)) mem = 1;
            }
            if (!pf_no_result(op) && op != OpLabel && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
        }
        i += len;
    }
    for (uint32_t id = 1; id < bound; id++) if (bi[id] && vsc[id] == SCOutput + 1 && (bi[id] - 1 == PF_BIFragDepth || bi[id] - 1 == PF_BISampleMask || bi[id] - 1 == PF_BIStencilRef)) exports = 1;
    r = model != PF_Fragment || first_fn == nw || exports || mem ? 0 : !kill ? 1 : kill == 1 && aspec ? 2 : 0;
out:
    free(psc); free(rt); free(bi); free(vsc);
    return r;
}

// vka_spv_array_len: a descriptor array declared longer than the device's table. The translator declares the texture pool as an array of 2^20 sampled images (and the
// sampler and image pools likewise, DMSH_VK_POOL_*_COUNT), which is the table's size on an Adreno. A device whose update-after-bind limits are lower gets a shorter table
// (vka_tex.c bindless_init: 499,680 on a Mali-G720), and a pipeline whose shader declares more elements than its layout binding holds is invalid
// (VUID-VkGraphicsPipelineCreateInfo-layout-07991): a driver may refuse it or read past the table. So every variable at (set, binding) whose type is an array of more than
// len elements gets an array type of len: a new OpConstant right before the OpTypeArray, which takes it as its length (the old constant may have other uses). Texture
// IDs at or past len were never in the table (vka_tex.c says so in red). NULL: nothing to change (no such variable, or none longer than len), or not SPIR-V
uint32_t *vka_spv_array_len(const uint32_t *w, size_t nw, uint32_t set, uint32_t binding, uint32_t len, size_t *out_nw) {
    if (nw < 5 || w[0] != 0x07230203u || !len) return NULL;
    uint32_t bound = w[3]; if (!bound || bound > (1u << 24)) return NULL;
    uint32_t *dset = malloc((size_t)bound * 4), *dbind = malloc((size_t)bound * 4), *pointee = calloc(bound, 4), *alen = calloc(bound, 4), *cval = calloc(bound, 4), *ctype = calloc(bound, 4);
    uint8_t *mark = calloc(bound, 1); uint32_t *out = NULL; size_t extra = 0;
    if (!dset || !dbind || !pointee || !alen || !cval || !ctype || !mark) goto done;
    memset(dset, 0xff, (size_t)bound * 4); memset(dbind, 0xff, (size_t)bound * 4);
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, n = w[i] >> 16; if (!n || i + n > nw) goto done;
        if (op == 71 && n == 4 && w[i + 1] < bound) { if (w[i + 2] == 34) dset[w[i + 1]] = w[i + 3]; else if (w[i + 2] == 33) dbind[w[i + 1]] = w[i + 3]; }   // OpDecorate DescriptorSet / Binding
        else if (op == 32 && n == 4 && w[i + 1] < bound) pointee[w[i + 1]] = w[i + 3];                                                                   // OpTypePointer
        else if (op == 28 && n == 4 && w[i + 1] < bound) alen[w[i + 1]] = w[i + 3];                                                                      // OpTypeArray
        else if (op == 43 && n == 4 && w[i + 2] < bound) { cval[w[i + 2]] = w[i + 3]; ctype[w[i + 2]] = w[i + 1]; }                                      // OpConstant (one word)
        i += n;
    }
    for (size_t i = 5; i < nw;) {   // OpVariable: its pointer's array type, when it is at (set, binding) and longer than len
        uint32_t op = w[i] & 0xffff, n = w[i] >> 16;
        if (op == 59 && n >= 4 && w[i + 2] < bound && dset[w[i + 2]] == set && dbind[w[i + 2]] == binding && w[i + 1] < bound) {
            uint32_t arr = pointee[w[i + 1]];
            if (arr && arr < bound && alen[arr] && alen[arr] < bound && ctype[alen[arr]] && cval[alen[arr]] > len && !mark[arr]) { mark[arr] = 1; extra += 4; }
        }
        i += n;
    }
    if (!extra) goto done;
    out = malloc((nw + extra) * 4); if (!out) goto done;
    memcpy(out, w, 5 * 4); size_t o = 5; uint32_t next = bound;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, n = w[i] >> 16;
        if (op == 28 && n == 4 && w[i + 1] < bound && mark[w[i + 1]]) {
            out[o++] = (4u << 16) | 43; out[o++] = ctype[w[i + 3]]; out[o++] = next; out[o++] = len;
            out[o++] = w[i]; out[o++] = w[i + 1]; out[o++] = w[i + 2]; out[o++] = next++;
        } else { memcpy(out + o, w + i, (size_t)n * 4); o += n; }
        i += n;
    }
    out[3] = next; *out_nw = o;
done:
    free(dset); free(dbind); free(pointee); free(alen); free(cval); free(ctype); free(mark);
    return out;
}

// vka_spv_gs_fill: a geometry shader that may end without emitting anything is made to emit one degenerate primitive instead (its vertices all at (0, 0, 0, -1), outside
// the clip volume: the primitive covers nothing), so every input primitive has an output. Adreno renders in tiles: a binning pass runs the vertex and geometry stages to
// sort the primitives into screen tiles, and the rendering pass runs them again. A geometry shader that decides by a float test whether to emit (Donkey Kong Bananza's
// terrain culling shader 5d537f7630ec3671 emits only front-facing, on-screen triangles that cover a pixel) can decide differently in the two passes for a triangle on the
// edge; with the camera inside the ground there are many, and Qualcomm's driver then draws stray triangles and stops the GPU for good (kgsl "possible gpu syncpoint
// deadlock"). With a degenerate primitive in place of none it does not (Banana Native, Odin 2 Portal, Adreno 740).
// Taken: one Geometry entry point, a points / line strip / triangle strip output whose OutputVertices holds one primitive, every OpEmitVertex / OpEndPrimitive in the entry
// function (no streams), gl_Position as member 0 of an Output block or a BuiltIn Position Output variable, a vec4 of 32-bit floats. A Private flag is cleared at the start of
// the entry function and set after each OpEmitVertex; before each OpReturn of the entry function, when it is still clear, the degenerate primitive is emitted (the other
// outputs as they are). NULL with err empty: nothing to do (not such a shader); with err: not rewritten.
// Adapted from Banana Native commit 0749171c (dm/gfx/vk_android/vka_spvpatch.c vka_spv_gs_fill, MIT), written against this file's helpers (it has no module table)
uint32_t *vka_spv_gs_fill(const uint32_t *w, size_t nw, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { GF_ModeOutputVertices = 26, GF_ModeOutputPoints = 27, GF_ModeOutputLineStrip = 28, GF_ModeOutputTriangleStrip = 29, GF_ExecGeometry = 3,
           GF_OpEmitVertex = 218, GF_OpEndPrimitive = 219, GF_OpEmitStreamVertex = 220, GF_OpEndStreamPrimitive = 221, GF_OpNoLine = 317, GF_OpTypeVoid = 19,
           GF_BIPosition = 0 };
    vec_t o = {0}, decl = {0}; uint8_t *posblk = NULL; uint32_t *dop = NULL, *da1 = NULL, *da2 = NULL;
    err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 24)) FAIL("not SPIR-V");
    uint32_t bound = w[3];
    // Per id, for the types and globals: the defining opcode and two operands (a type: its words 2 and 3; OpVariable: its result type and storage class).
    // posblk 1: a struct whose member 0 is BuiltIn Position; 2: an id decorated BuiltIn Position
    if (!(posblk = calloc(bound, 1)) || !(dop = calloc(bound, 4)) || !(da1 = calloc(bound, 4)) || !(da2 = calloc(bound, 4))) FAIL("out of memory");
    uint32_t ep = 0, ep_at = 0, neps = 0, nv = 0, maxv = 0, first_fn = 0, t_bool = 0, posvar_direct = 0;
    for (size_t i = 5; i < nw;) {   // (an OpExecutionMode comes after its OpEntryPoint: the entry point is known by then)
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction length");
        if (op == OpFunction) { first_fn = (uint32_t)i; break; }
        if (op == OpEntryPoint && len >= 3) { neps++; if (w[i + 1] == GF_ExecGeometry) { ep = w[i + 2]; ep_at = (uint32_t)i; } }
        if (op == OpExecutionMode && len >= 3 && ep && w[i + 1] == ep) {
            uint32_t m = w[i + 2];
            if (m == GF_ModeOutputVertices && len >= 4) maxv = w[i + 3];
            else if (m == GF_ModeOutputPoints) nv = 1; else if (m == GF_ModeOutputLineStrip) nv = 2; else if (m == GF_ModeOutputTriangleStrip) nv = 3;
        }
        if (op == OpMemberDecorate && len >= 5 && w[i + 2] == 0 && w[i + 3] == DecBuiltIn && w[i + 4] == GF_BIPosition && w[i + 1] < bound) posblk[w[i + 1]] = 1;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == GF_BIPosition && w[i + 1] < bound) posblk[w[i + 1]] = 2;
        if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        if (op >= GF_OpTypeVoid && op <= OpTypeForwardPointer && len >= 2 && w[i + 1] < bound) { uint32_t id = w[i + 1]; dop[id] = op; da1[id] = len >= 3 ? w[i + 2] : 0; da2[id] = len >= 4 ? w[i + 3] : 0; }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound) { uint32_t id = w[i + 2]; dop[id] = op; da1[id] = w[i + 1]; da2[id] = w[i + 3]; }
        i += len;
    }
    if (!ep || neps != 1 || !nv || maxv < nv || !first_fn) goto none;
    // The emits: all in the entry function, none to a stream
    uint32_t fn = 0, nemit = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction length");
        if (op == OpFunction && len >= 3) fn = w[i + 2];
        if (op == GF_OpEmitStreamVertex || op == GF_OpEndStreamPrimitive) goto none;
        if (op == GF_OpEmitVertex || op == GF_OpEndPrimitive) { if (fn != ep) goto none; nemit += op == GF_OpEmitVertex; }
        i += len;
    }
    if (!nemit) goto none;
    // gl_Position: an Output variable of a block with member 0 Position (a chain to member 0), or one decorated Position itself
    uint32_t posvar = 0, v4 = 0;
    for (uint32_t v = 1; v < bound && !posvar; v++) {
        if (dop[v] != OpVariable || da2[v] != SCOutput || da1[v] >= bound || dop[da1[v]] != OpTypePointer) continue;
        uint32_t t = da2[da1[v]];
        if (t < bound && dop[t] == OpTypeStruct && posblk[t] == 1) { posvar = v; v4 = da1[t]; }
        else if (posblk[v] == 2) { posvar = v; posvar_direct = 1; v4 = t; }
    }
    if (!posvar || v4 >= bound || dop[v4] != OpTypeVector || da2[v4] != 4) goto none;
    uint32_t t_f = da1[v4];
    if (t_f >= bound || dop[t_f] != OpTypeFloat || da1[t_f] != 32) goto none;
    // Declarations, before the first function: the module's own types where it has them (a second integer, boolean or pointer type of the same kind is invalid)
    uint32_t nb = bound, t_u = 0, p_priv = 0, p_out = 0;
    for (uint32_t t = 1; t < bound && !t_u; t++) if (dop[t] == OpTypeInt && da1[t] == 32 && da2[t] == 0) t_u = t;
    if (!t_u) { t_u = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, t_u, 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    if (!t_bool) { t_bool = nb++; uint32_t x[2] = {2u << 16 | OpTypeBool, t_bool}; if (!put_n(&decl, x, 2)) FAIL("out of memory"); }
    for (uint32_t t = 1; t < bound && !p_priv; t++) if (dop[t] == OpTypePointer && da1[t] == SCPrivate && da2[t] == t_u) p_priv = t;
    if (!p_priv) { p_priv = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_priv, SCPrivate, t_u}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    if (!posvar_direct) {
        for (uint32_t t = 1; t < bound && !p_out; t++) if (dop[t] == OpTypePointer && da1[t] == SCOutput && da2[t] == v4) p_out = t;
        if (!p_out) { p_out = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_out, SCOutput, v4}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    }
    uint32_t u0 = nb++, u1 = nb++, f0 = nb++, fm1 = nb++, dead = nb++, flag = nb++;
    { uint32_t x[] = {4u << 16 | OpConstant, t_u, u0, 0, 4u << 16 | OpConstant, t_u, u1, 1, 4u << 16 | OpConstant, t_f, f0, 0, 4u << 16 | OpConstant, t_f, fm1, 0xbf800000u,
                      7u << 16 | OpConstantComposite, v4, dead, f0, f0, f0, fm1, 4u << 16 | OpVariable, p_priv, flag, SCPrivate};
      if (!put_n(&decl, x, sizeof x / 4)) FAIL("out of memory"); }
    // Copy: the flag in the entry point's interface from SPIR-V 1.4 (every global there), the declarations before the first function, the entry function rewritten
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int in_ep = 0, cleared = 0, nret = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn && !put_n(&o, decl.w, decl.n)) FAIL("out of memory");
        if (i == ep_at && w[1] >= 0x10400) {
            size_t at = o.n; if (!put_n(&o, in, len) || !put(&o, flag)) FAIL("out of memory");
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (op == OpFunction && len >= 3) { in_ep = w[i + 2] == ep; cleared = 0; }
        if (in_ep && !cleared && op != OpFunction && op != OpFunctionParameter && op != OpLabel && op != OpVariable && op != OpLine && op != GF_OpNoLine) {
            uint32_t x[3] = {3u << 16 | OpStore, flag, u0}; if (!put_n(&o, x, 3)) FAIL("out of memory"); cleared = 1;
        }
        if (in_ep && op == OpReturn) {
            uint32_t ld = nb++, z = nb++, fill = nb++, merge = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_u, ld, flag, 5u << 16 | OpIEqual, t_bool, z, ld, u0, 3u << 16 | OpSelectionMerge, merge, 0,
                            4u << 16 | OpBranchConditional, z, fill, merge, 2u << 16 | OpLabel, fill};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
            for (uint32_t k = 0; k < nv; k++) {
                uint32_t dst = posvar;
                if (!posvar_direct) { dst = nb++; uint32_t c[5] = {5u << 16 | OpAccessChain, p_out, dst, posvar, u0}; if (!put_n(&o, c, 5)) FAIL("out of memory"); }
                uint32_t st[4] = {3u << 16 | OpStore, dst, dead, 1u << 16 | GF_OpEmitVertex}; if (!put_n(&o, st, 4)) FAIL("out of memory");
            }
            uint32_t y[] = {1u << 16 | GF_OpEndPrimitive, 2u << 16 | OpBranch, merge, 2u << 16 | OpLabel, merge};
            if (!put_n(&o, y, sizeof y / 4)) FAIL("out of memory");
            nret++;
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        if (in_ep && op == GF_OpEmitVertex) { uint32_t x[3] = {3u << 16 | OpStore, flag, u1}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
        i += len;
    }
    if (!nret) FAIL("no OpReturn in the entry function");
    o.w[3] = nb;
    free(decl.w); free(posblk); free(dop); free(da1); free(da2);
    *out_nw = o.n; return o.w;
none:
fail:
    free(decl.w); free(posblk); free(dop); free(da1); free(da2); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_shuffle_xor (from DroidPlay Core 8115593e, MIT, spv_shx.h): every OpGroupNonUniformShuffle as OpGroupNonUniformShuffleXor by lane ^ index. Qualcomm's shader
// compiler in its V@07xx drivers dies on the translator's shuffle (SIGSEGV at fault address 0x48 in libllvm-qgl.so inside vkCreate*Pipelines: a Retroid Pocket 5's
// Adreno 650 at V@0746, a Retroid Pocket G2's Adreno 735 at V@0762), and builds the same module once each shuffle is a ShuffleXor. lane ^ (lane ^ index) = index, so the
// same lane is read whatever the index: OpLoad of the SubgroupLocalInvocationId built-in, OpBitwiseXor with the index (an integer of 32 bits, as Shuffle's Id must be
// unsigned), ShuffleXor by the result with the shuffle's own type, scope and value. Needs the built-in's Input variable and a 32-bit unsigned type (every translated
// module with a shuffle has both: the translator computes the shuffle's lane from it); without them nothing is rewritten and err says why
uint32_t *vka_spv_shuffle_xor(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
    *sites = 0; err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t lane_dec = 0, lane = 0, tu = 0, bound = w[3]; int nsh = 0;
    for (int pass = 0; pass < 2; pass++)   // the decoration comes before the variable in a valid module, but a second pass costs nothing and holds for any order
        for (size_t i = 5; i < nw;) {
            uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
            if (!len || i + len > nw) { snprintf(err, errn, "bad instruction at word %zu", i); return NULL; }
            if (pass == 0) {
                if (op == OpDecorate && len >= 4 && x[2] == DecBuiltIn && x[3] == BISubgroupLocalInvocationId) lane_dec = x[1];
                else if (op == OpTypeInt && len == 4 && x[2] == 32 && x[3] == 0 && !tu) tu = x[1];
                else if (op == OpGNUShuffle) nsh++;
            } else if (op == 59 && len >= 4 && lane_dec && x[2] == lane_dec && x[3] == 1) lane = x[2];   // OpVariable %ptr %id Input
            i += len;
        }
    if (!nsh) return NULL;   // nothing to do
    if (!lane || !tu) { snprintf(err, errn, "%d shuffles but no %s", nsh, !lane ? "SubgroupLocalInvocationId Input variable" : "32-bit unsigned integer type"); return NULL; }
    if (bound + 2u * (uint32_t)nsh < bound) { snprintf(err, errn, "id bound overflow"); return NULL; }
    vec_t o = {0};
    if (!put_n(&o, w, 5)) goto oom;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i; i += len;
        if (op == OpGNUShuffle && len == 6) {   // OpGroupNonUniformShuffle %type %r %scope %value %index
            uint32_t l = bound++, m = bound++;
            uint32_t y[] = {4u << 16 | OpLoad, tu, l, lane,                                       // OpLoad %uint %l %lane
                            5u << 16 | 198, tu, m, l, x[5],                                       // OpBitwiseXor %uint %m %l %index
                            6u << 16 | OpGNUShuffleXor, x[1], x[2], x[3], x[4], m};               // OpGroupNonUniformShuffleXor %type %r %scope %value %m
            if (!put_n(&o, y, sizeof y / 4)) goto oom;
            (*sites)++;
            continue;
        }
        if (!put_n(&o, x, len)) goto oom;
    }
    if (!*sites) { free(o.w); snprintf(err, errn, "%d shuffles of an unexpected length", nsh); return NULL; }
    o.w[3] = bound;
    *out_nw = o.n; return o.w;
oom:
    free(o.w); snprintf(err, errn, "out of memory"); return NULL;
}

// vka_spv_shuffle_halves: each OpGroupNonUniformShuffle whose lane is (SubgroupLocalInvocationId & -32) | k, k a constant from 0 to 31 (or without the | k), as two
// OpGroupNonUniformBroadcast from the constant lanes k and 32 + k, the second taken where bit 32 of the shuffle's lane is set: the value of lane k of the invocation's own
// 32-lane half, as before, on a subgroup of 32 or 64 lanes. The translator writes Maxwell's SHFL.IDX of lane k (a warp of 32) this way on the library's 64-lane subgroups;
// Turnip has no arbitrary-index shuffle instruction and ir3 makes each such shuffle a loop of rotates, one pass per distinct (lane - index): up to 32 for this pattern.
// Ocarina of Time's foliage mesh programs read all 32 lanes of their half in a row (32 such shuffles each, 36 of its 520 task and mesh programs): their compute fallback
// went from 51.8 to 20.0 ms of a Kokiri frame on the Adreno 830 with Swap2-Turnip, the picture on 891.14 unchanged (the module's meaning is kept). Only for a subgroup of
// 64 lanes (lane 32 + k must exist where it is read). A broadcast's lane is a constant (OpConstant), as SPIR-V before 1.5 asks; a vector result needs SPIR-V 1.4's OpSelect
// with a scalar condition, so before 1.4 only scalar results are rewritten. Adds the GroupNonUniformBallot capability a broadcast needs when the module lacks it.
// A malloc'd copy (*out_nw words, *sites shuffles rewritten); NULL with err empty when no shuffle has the pattern, NULL with the reason in err when it cannot be rewritten
enum { SH_OpCapability = 17, SH_OpBitwiseOr = 197, SH_OpBitwiseAnd = 199, SH_OpINotEqual = 171, SH_CapGroupNonUniformBallot = 64 };
typedef struct { const uint32_t *w; uint32_t bound, lane; const uint32_t *def, *kof; const uint8_t *isconst; } sh_ctx;
static uint32_t sh_strip(const sh_ctx *c, uint32_t id) {   // through OpBitcast
    for (int n = 0; n < 16 && id < c->bound && c->def[id] && (c->w[c->def[id]] & 0xffff) == OpBitcast; n++) id = c->w[c->def[id] + 3];
    return id;
}
static int sh_is_lane(const sh_ctx *c, uint32_t id) {   // a load of the SubgroupLocalInvocationId input
    id = sh_strip(c, id);
    return id < c->bound && c->def[id] && (c->w[c->def[id]] & 0xffff) == OpLoad && c->w[c->def[id] + 3] == c->lane;
}
static int sh_const(const sh_ctx *c, uint32_t id, uint32_t *v) {
    id = sh_strip(c, id);
    if (id >= c->bound || !c->isconst[id]) return 0;
    *v = c->kof[id]; return 1;
}
static int sh_half(const sh_ctx *c, uint32_t id) {   // lane & -32, either operand order
    id = sh_strip(c, id); uint32_t v = 0;
    if (id >= c->bound || !c->def[id] || (c->w[c->def[id]] & 0xffff) != SH_OpBitwiseAnd) return 0;
    const uint32_t *x = c->w + c->def[id];
    return (sh_is_lane(c, x[3]) && sh_const(c, x[4], &v) && v == 0xffffffe0u) || (sh_is_lane(c, x[4]) && sh_const(c, x[3], &v) && v == 0xffffffe0u);
}
static int sh_lane_k(const sh_ctx *c, uint32_t idx) {   // k when idx is (lane & -32) | k, else -1
    uint32_t id = sh_strip(c, idx), k = 0;
    if (sh_half(c, id)) return 0;
    if (id >= c->bound || !c->def[id] || (c->w[c->def[id]] & 0xffff) != SH_OpBitwiseOr) return -1;
    const uint32_t *x = c->w + c->def[id];
    if (sh_half(c, x[3]) && sh_const(c, x[4], &k) && k < 32) return (int)k;
    if (sh_half(c, x[4]) && sh_const(c, x[3], &k) && k < 32) return (int)k;
    return -1;
}
uint32_t *vka_spv_shuffle_halves(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    *sites = 0; err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], nb = bound;
    uint32_t *def = NULL, *kof = NULL; uint8_t *isconst = NULL, *tyk = NULL; vec_t o = {0};
    def = calloc(bound, 4); kof = calloc(bound, 4); isconst = calloc(bound, 1); tyk = calloc(bound, 1);   // tyk: 1 a 32-bit scalar type, 2 a vector type, 3 another integer
    if (!def || !kof || !isconst || !tyk) FAIL("out of memory");
    uint32_t lane_dec = 0, lane = 0, t_u32 = 0, t_bool = 0; size_t first_fn = nw, last_cap = 0; int has_ballot = 0, nsh = 0;
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 5; i < nw;) {
            uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *x = w + i;
            if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
            if (pass == 0) {
                if (op == SH_OpCapability && len >= 2) { last_cap = i + len; if (x[1] == SH_CapGroupNonUniformBallot) has_ballot = 1; }
                else if (op == OpDecorate && len >= 4 && x[2] == DecBuiltIn && x[3] == BISubgroupLocalInvocationId) lane_dec = x[1];
                else if (op == OpTypeInt && len >= 4 && x[1] < bound) { tyk[x[1]] = x[2] == 32 ? 1 : 3; if (x[2] == 32 && !x[3] && !t_u32) t_u32 = x[1]; }
                else if (op == OpTypeFloat && len >= 3 && x[1] < bound) tyk[x[1]] = x[2] == 32 ? 1 : 3;
                else if (op == OpTypeVector && len >= 4 && x[1] < bound) tyk[x[1]] = 2;
                else if (op == OpTypeBool && len >= 2) t_bool = x[1];
                else if (op == OpFunction && first_fn == nw) first_fn = i;
                else if (op == OpGNUShuffle) nsh++;
            } else {
                if (op == OpVariable && len >= 4 && lane_dec && x[2] == lane_dec && x[3] == SCInput) lane = x[2];
                else if (op == OpConstant && len == 4 && x[2] < bound && x[1] < bound && tyk[x[1]] == 1) { isconst[x[2]] = 1; kof[x[2]] = x[3]; }   // a 32-bit scalar
                if ((op == OpLoad || op == OpBitcast || op == SH_OpBitwiseAnd || op == SH_OpBitwiseOr) && len >= 4 && x[2] < bound) def[x[2]] = (uint32_t)i;
            }
            i += len;
        }
    if (!nsh || !lane || !t_u32 || !last_cap) goto none;   // nothing of this shape
    sh_ctx c = {w, bound, lane, def, kof, isconst};
    int want[32] = {0};
    for (size_t i = first_fn; i < nw; i += w[i] >> 16) {
        if ((w[i] & 0xffff) != OpGNUShuffle || (w[i] >> 16) != 6 || w[i + 1] >= bound) continue;
        int k = sh_lane_k(&c, w[i + 5]);
        if (k < 0 || !(tyk[w[i + 1]] == 1 || (tyk[w[i + 1]] == 2 && w[1] >= 0x10400))) continue;
        want[k] = 1; (*sites)++;
    }
    if (!*sites) goto none;
    uint32_t mk_bool = t_bool ? 0 : nb++; if (!t_bool) t_bool = mk_bool;
    uint32_t c0 = nb++, c32 = nb++, ck[64] = {0};
    for (int k = 0; k < 32; k++) if (want[k]) { ck[k] = nb++; ck[k + 32] = nb++; }
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *x = w + i;
        if (i == last_cap && !has_ballot) { uint32_t y[2] = {2u << 16 | SH_OpCapability, SH_CapGroupNonUniformBallot}; if (!put_n(&o, y, 2)) FAIL("out of memory"); }
        if (i == first_fn) {
            if (mk_bool) { uint32_t y[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, y, 2)) FAIL("out of memory"); }
            uint32_t y[8] = {4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c32, 32}; if (!put_n(&o, y, 8)) FAIL("out of memory");
            for (uint32_t k = 0; k < 64; k++) if (ck[k]) { uint32_t z[4] = {4u << 16 | OpConstant, t_u32, ck[k], k}; if (!put_n(&o, z, 4)) FAIL("out of memory"); }
        }
        if (i >= first_fn && op == OpGNUShuffle && len == 6 && x[1] < bound) {
            int k = sh_lane_k(&c, x[5]);
            if (k >= 0 && (tyk[x[1]] == 1 || (tyk[x[1]] == 2 && w[1] >= 0x10400))) {
                uint32_t lo = nb++, hi = nb++, bit = nb++, cond = nb++;
                uint32_t y[] = {6u << 16 | OpGNUBroadcast, x[1], lo, x[3], x[4], ck[k],          // OpGroupNonUniformBroadcast %type %lo %scope %value %k
                                6u << 16 | OpGNUBroadcast, x[1], hi, x[3], x[4], ck[k + 32],     // ... from lane 32 + k
                                5u << 16 | SH_OpBitwiseAnd, t_u32, bit, x[5], c32,               // the shuffle's lane & 32
                                5u << 16 | SH_OpINotEqual, t_bool, cond, bit, c0,
                                6u << 16 | OpSelect, x[1], x[2], cond, hi, lo};                   // under the shuffle's own result id
                if (!put_n(&o, y, sizeof y / 4)) FAIL("out of memory");
                i += len; continue;
            }
        }
        if (!put_n(&o, x, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(def); free(kof); free(isconst); free(tyk);
    *out_nw = o.n; return o.w;
none:
    free(def); free(kof); free(isconst); free(tyk); *sites = 0;
    return NULL;
fail:
    free(def); free(kof); free(isconst); free(tyk); free(o.w); *sites = 0;
    return NULL;
#undef FAIL
}

// ---------- vka_spv_exact_float ----------
// Every float arithmetic result decorated NoContraction (OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv, OpFRem, OpFMod, OpVectorTimesScalar, OpMatrixTimesScalar,
// OpVectorTimesMatrix, OpMatrixTimesVector, OpMatrixTimesMatrix, OpDot), for the compute form of a task / mesh program (vka_shader.c spv_module). The game draws
// its foliage twice with two mesh programs, a depth-only prepass and a colour pass that tests depth EQUAL, and the sky between them over the whole target: the two
// programs compute the same positions with the same operations, and must get the same bits. A native mesh stage has an Invariant position (SpirvMeshEntry), which
// keeps a driver from reassociating or fusing them differently; the compute form writes its positions to a buffer, which no invariance covers, and Mesa folded the
// two programs' position chains differently (late fusing of the last add into the first multiply, nir_opt_reassociate_matrix_mul), so a pixel whose two depths
// differed in the last bit kept the sky: white blade tips over Ocarina of Time's grass. After AnkaNative e1159b7 and Banana Native 7daac0fb, which do the same.
// A result already decorated NoContraction keeps one decoration. A malloc'd copy (*out_nw words, *sites results decorated); NULL with err empty when the module has
// no float arithmetic left to decorate, NULL with the reason in err when it cannot be read
enum { XF_OpTypeFloat = 22, XF_OpTypeVector = 23, XF_OpTypeMatrix = 24, XF_OpFunction = 54, XF_OpDecorate = 71, XF_DecNoContraction = 42 };
static int xf_arith(uint32_t op) {
    return op == 127 || op == 129 || op == 131 || op == 133 || op == 136 || op == 140 || op == 141 || (op >= 142 && op <= 146) || op == 148;
}
static int xf_annot_end(uint32_t op) {   // the first instruction past the annotations: a type, constant, variable, undef or function
    return (op >= 19 && op <= 39) || (op >= 41 && op <= 52) || op == 59 || op == 1 || op == XF_OpFunction || op == 4472 || op == 4473;
}
uint32_t *vka_spv_exact_float(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
    *sites = 0; err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    uint8_t *fty = calloc(bound ? bound : 1, 1), *done = calloc(bound ? bound : 1, 1);
    uint32_t *ids = NULL; size_t nid = 0, cap = 0, at = 0;
    if (!fty || !done) { snprintf(err, errn, "out of memory"); goto fail; }
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *x = w + i;
        if (!len || i + len > nw) { snprintf(err, errn, "bad instruction at word %zu", i); goto fail; }
        if (!at && xf_annot_end(op)) at = i;
        if (op == XF_OpTypeFloat && len >= 3 && x[1] < bound) fty[x[1]] = 1;
        else if ((op == XF_OpTypeVector || op == XF_OpTypeMatrix) && len >= 4 && x[1] < bound && x[2] < bound && fty[x[2]]) fty[x[1]] = 1;
        else if (op == XF_OpDecorate && len >= 3 && x[2] == XF_DecNoContraction && x[1] < bound) done[x[1]] = 1;
        else if (xf_arith(op) && len >= 4 && x[1] < bound && x[2] < bound && fty[x[1]] && !done[x[2]]) {
            if (nid == cap) { cap = cap ? 2 * cap : 256; uint32_t *n2 = realloc(ids, cap * 4); if (!n2) { snprintf(err, errn, "out of memory"); goto fail; } ids = n2; }
            ids[nid++] = x[2]; done[x[2]] = 1;
        }
        i += len;
    }
    if (!nid) goto none;
    if (!at) { snprintf(err, errn, "no type or function section"); goto fail; }
    *out_nw = nw + 3 * nid;
    uint32_t *o = malloc(*out_nw * 4);
    if (!o) { snprintf(err, errn, "out of memory"); goto fail; }
    memcpy(o, w, at * 4);
    for (size_t k = 0; k < nid; k++) { o[at + 3 * k] = 3u << 16 | XF_OpDecorate; o[at + 3 * k + 1] = ids[k]; o[at + 3 * k + 2] = XF_DecNoContraction; }
    memcpy(o + at + 3 * nid, w + at, (nw - at) * 4);
    *sites = (int)nid;
    free(fty); free(done); free(ids);
    return o;
none:
fail:
    free(fty); free(done); free(ids);
    return NULL;
}

// The three passes below are from Banana Native v0.3.52-preview (MIT): vka_spv_precise_depth (#590), vka_spv_nonuniform (#618), vka_spv_no_int64 (#613)

// vka_spv_precise_depth: NoContraction on the float arithmetic feeding a pixel shader's FragDepth store, because
// a later EQUAL pass may compare this depth with a value calculated by a different shader.
// Preserve the guest's separate arithmetic instructions as well as its explicit fused multiply-add. Follow the
// scalar SSA expression feeding a direct FragDepth store. Sampling coordinates and unrelated colour math stay fast.
uint32_t *vka_spv_precise_depth(const uint32_t *w, size_t nw, size_t *out_count) {
    enum { ExtInstImport = 11, FNegate = 127, FAdd = 129, FSub = 131, FMul = 133, FDiv = 136,
           GLSLstd450Fma = 50, NoContraction = 42 };
    if (nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return NULL;
    uint32_t bound = w[3], glsl = 0, depth = 0;
    size_t insert = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) return NULL;
        if (op == OpFunction) break;
        if (op == ExtInstImport && len == 6 && !memcmp(w + i + 2, "GLSL.std.450", 13)) glsl = w[i+1];
        if (op == OpDecorate && len == 4 && w[i+2] == DecBuiltIn && w[i+3] == PF_BIFragDepth) {
            insert = i;
            depth = w[i+1];
        }
        i += len;
    }
    if (!depth || depth >= bound) return NULL;
    struct expr { size_t offset; unsigned char first, stride, arithmetic, precise, seen; };
    struct expr *expr = calloc(bound, sizeof *expr);
    uint32_t *queue = malloc((size_t)bound * sizeof *queue), *out = NULL;
    size_t size = 0, additions = 0;
    if (!expr || !queue) goto done;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) goto done;
        if (op == OpDecorate && len == 3 && w[i+2] == NoContraction && w[i+1] < bound)
            expr[w[i+1]].precise = 1;
        if (op == OpStore && len >= 3 && w[i+1] == depth && w[i+2] < bound && !expr[w[i+2]].seen) {
            expr[w[i+2]].seen = 1;
            queue[size++] = w[i+2];
        }
        unsigned first = 0, stride = 1, arithmetic = 0;
        if ((op == FAdd || op == FSub || op == FMul || op == FDiv) && len == 5) {
            first = 3; arithmetic = 1;
        } else if (op == OpExtInst && len == 8 && glsl && w[i+3] == glsl && w[i+4] == GLSLstd450Fma) {
            first = 5; arithmetic = 1;
        } else if ((op == FNegate || op == OpCopyObject) && len == 4) first = 3;
        else if (op == OpSelect && len == 6) first = 4;
        else if (op == OpPhi && len >= 5) { first = 3; stride = 2; }
        if (first && w[i+2] < bound) {
            struct expr *e = &expr[w[i+2]];
            e->offset = i; e->first = first; e->stride = stride; e->arithmetic = arithmetic;
        }
        i += len;
    }
    for (size_t q = 0; q < size; q++) {
        const struct expr *e = &expr[queue[q]];
        if (!e->first) continue;
        if (e->arithmetic && !e->precise) additions++;
        unsigned len = w[e->offset] >> 16;
        for (unsigned j = e->first; j < len; j += e->stride) {
            uint32_t id = w[e->offset+j];
            if (id >= bound || expr[id].seen) continue;
            expr[id].seen = 1;
            queue[size++] = id;
        }
    }
    if (!additions || nw > SIZE_MAX / sizeof *out - 3 * additions) goto done;
    out = malloc((nw + 3 * additions) * sizeof *out);
    if (!out) goto done;
    memcpy(out, w, insert * sizeof *out);
    size_t pos = insert;
    for (size_t q = 0; q < size; q++) {
        uint32_t id = queue[q];
        if (expr[id].arithmetic && !expr[id].precise) {
            out[pos++] = (3u << 16) | OpDecorate; out[pos++] = id; out[pos++] = NoContraction;
        }
    }
    memcpy(out + pos, w + insert, (nw - insert) * sizeof *out);
    *out_count = nw + 3 * additions;
done:
    free(expr); free(queue);
    return out;
}

// vka_spv_nonuniform: NonUniform on the dynamically indexed texture arrays a game profile asks for (nonuniform_texture_arrays; vka_shader.c lib_words). The translator
// never marks an index NonUniform (its host query for it answers no), so a pixel shader that picks an element of a sampled-image array by a per-pixel value reads it as
// if the index were the same across the subgroup: Adreno takes one element per 64-lane wave, so in an 8x8 pixel tile whose pixels pick different elements all read one
// of them (Fire Emblem Fortune's Weave's deferred lighting: its probe cube arrays, square blocks on the walls). Taken: each access chain into a UniformConstant array of
// sampled images (or of images with Sampled 1), not a buffer or subpass image, outside the texture pool (set pool_set bindings pool_tex and pool_smp: left alone), with
// an index that is not a constant. The index, the chain, each load of it and each OpSampledImage / OpImage / OpCopyObject of such a load are decorated NonUniform (the
// Vulkan rule: the value an image instruction uses must be, when its descriptor is not dynamically uniform). ShaderNonUniform and SampledImageArrayNonUniformIndexing are
// added when a site is decorated, OpExtension "SPV_EXT_descriptor_indexing" below SPIR-V 1.5. Nothing else moves and no id is added (the bound stays). Ids already
// decorated and capabilities already there are kept, so a second run changes nothing. Counted, not changed: dynamic chains into the pool and into other arrays (storage,
// buffer or input attachment images, samplers, buffer blocks). Refused (NULL with the reason in err; the module is then used as it is): a chain of more than one index
// or into an array of such arrays, or a site's chain used by anything but an OpLoad. NULL with err empty: nothing to do. c may be NULL
enum { NU_OpExtension = 10, NU_OpCapability = 17, NU_OpTypeImage = 25, NU_OpTypeSampler = 26, NU_OpTypeSampledImage = 27, NU_OpTypeArray = 28, NU_OpTypeRuntimeArray = 29,
       NU_OpTypePointer = 32, NU_OpFunction = 54, NU_OpVariable = 59, NU_OpLoad = 61, NU_OpAccessChain = 65, NU_OpInBoundsAccessChain = 66, NU_OpDecorate = 71,
       NU_OpCopyObject = 83, NU_OpSampledImage = 86, NU_OpImage = 100, NU_OpLine = 8,
       NU_DecNonUniform = 5300, NU_CapShaderNonUniform = 5301, NU_CapSampledImageArrayNonUniformIndexing = 5307, NU_DimBuffer = 5, NU_DimSubpassData = 6,
       NU_SCUniformConstant = 0, NU_SCUniform = 2, NU_SCStorageBuffer = 12, NU_ARRAY = 0x10 };
static const char NU_EXT[] = "SPV_EXT_descriptor_indexing";
uint32_t *vka_spv_nonuniform(const uint32_t *w, size_t nw, uint32_t pool_set, uint32_t pool_tex, uint32_t pool_smp, size_t *out_nw, vka_nu_count *c, char *err, size_t errn) {
    vka_nu_count z; if (!c) c = &z;
    memset(c, 0, sizeof *c);
    if (err && errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203u || !w[3]) { if (err && errn) snprintf(err, errn, "not a SPIR-V module"); c->refused = 1; return NULL; }
    uint32_t bound = w[3], ver = w[1];
    // per id: flag 1 a constant, 2 already NonUniform; tkind 1 an eligible element type, 2 another image or sampler type, NU_ARRAY an array (ptee its element);
    // mark 1 a site's chain, 2 a load of one, 4 to be decorated
    uint8_t *flag = calloc(bound, 1), *mark = calloc(bound, 1);
    uint32_t *tkind = calloc(bound, 4), *ptee = calloc(bound, 4), *psc = calloc(bound, 4), *vptr = calloc(bound, 4), *dset = malloc(bound * 4), *dbind = malloc(bound * 4);
    uint32_t *o = NULL;
#define NU_FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); c->refused = 1; goto done; } while (0)
    if (!flag || !mark || !tkind || !ptee || !psc || !vptr || !dset || !dbind) NU_FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    int cap_nu = 0, cap_si = 0, has_ext = 0, in_fn = 0;
    size_t cap_end = 0, annot_end = 0, pre_end = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) NU_FAIL("bad instruction at word %zu", i);
        if (op == NU_OpFunction) in_fn = 1;
        if (!in_fn) {
            if (op == NU_OpCapability && len >= 2) { cap_end = i + len; if (w[i + 1] == NU_CapShaderNonUniform) cap_nu = 1; if (w[i + 1] == NU_CapSampledImageArrayNonUniformIndexing) cap_si = 1; }
            else if (op == NU_OpExtension && (size_t)(len - 1) * 4 >= sizeof NU_EXT && !memcmp(w + i + 1, NU_EXT, sizeof NU_EXT)) has_ext = 1;
            else if (is_annot(op)) annot_end = i + len;
            if ((op >= 2 && op <= 17 && op != NU_OpLine) || op == 330 || op == 331) pre_end = i + len;   // the preamble and debug instructions (where decorations go in a module that has none)
            if (op == NU_OpDecorate && len >= 3 && w[i + 1] < bound) {
                if (w[i + 2] == NU_DecNonUniform) flag[w[i + 1]] |= 2;
                else if (len >= 4 && w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3];
                else if (len >= 4 && w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3];
            }
            else if (op == NU_OpTypeImage && len >= 9 && w[i + 1] < bound) tkind[w[i + 1]] = w[i + 3] != NU_DimBuffer && w[i + 3] != NU_DimSubpassData && w[i + 7] == 1 ? 1 : 2;
            else if (op == NU_OpTypeSampledImage && len >= 3 && w[i + 1] < bound) tkind[w[i + 1]] = w[i + 2] < bound && tkind[w[i + 2]] == 1 ? 1 : 2;
            else if (op == NU_OpTypeSampler && len >= 2 && w[i + 1] < bound) tkind[w[i + 1]] = 2;
            else if ((op == NU_OpTypeArray || op == NU_OpTypeRuntimeArray) && len >= 3 && w[i + 1] < bound) { tkind[w[i + 1]] = NU_ARRAY; ptee[w[i + 1]] = w[i + 2]; }
            else if (op == NU_OpTypePointer && len >= 4 && w[i + 1] < bound) { psc[w[i + 1]] = w[i + 2] + 1; ptee[w[i + 1]] = w[i + 3]; }
            else if (op >= 41 && op <= 52 && len >= 3 && w[i + 2] < bound) flag[w[i + 2]] |= 1;   // OpConstantTrue .. OpSpecConstantOp
            else if (op == NU_OpVariable && len >= 4 && w[i + 2] < bound) vptr[w[i + 2]] = w[i + 1];
            i += len; continue;
        }
        if ((op == NU_OpAccessChain || op == NU_OpInBoundsAccessChain) && len >= 5 && w[i + 3] < bound && vptr[w[i + 3]] && w[i + 4] < bound && !(flag[w[i + 4]] & 1)) {
            uint32_t v = w[i + 3], pt = vptr[v] < bound ? vptr[v] : 0, sc = pt && psc[pt] ? psc[pt] - 1 : UINT32_MAX, arr = pt ? ptee[pt] : 0;
            uint32_t el = arr && arr < bound && tkind[arr] == NU_ARRAY ? ptee[arr] : 0, ek = 0, depth = 1;
            while (el && el < bound && tkind[el] == NU_ARRAY && depth < 8) el = ptee[el], depth++;   // (an array of arrays: its element type)
            if (el && el < bound) ek = tkind[el];
            if (el && (sc == NU_SCUniformConstant || sc == NU_SCUniform || sc == NU_SCStorageBuffer)) {   // a dynamic index into a descriptor array
                if (dset[v] == pool_set && (dbind[v] == pool_tex || dbind[v] == pool_smp)) c->pool++;
                else if (sc != NU_SCUniformConstant || ek != 1) c->skipped++;
                else {
                    if (len != 5 || depth != 1) NU_FAIL("a texture array access chain with %u indices", len - 4);
                    c->sites++; mark[w[i + 2]] |= 1 | 4; mark[w[i + 4]] |= 4;
                    i += len; continue;
                }
            }
        }
        // a site's chain may be used only as an OpLoad's pointer; an OpSampledImage / OpImage / OpCopyObject of a load of one is decorated too
        for (uint32_t k = 1; k < len; k++) {
            uint32_t id = w[i + k];
            if (id >= bound || !(mark[id] & 3) || pf_lit(op, k) || (op == NU_OpLine && k >= 2)) continue;
            if (mark[id] & 1) { if (op != NU_OpLoad || k != 3) NU_FAIL("a texture array access chain used by opcode %u, not a load", op); mark[w[i + 2]] |= 2 | 4; }
            else if ((op == NU_OpSampledImage || op == NU_OpImage || op == NU_OpCopyObject) && k == 3) mark[w[i + 2]] |= 4;
        }
        i += len;
    }
    {
        int ndec = 0;
        for (uint32_t id = 1; id < bound; id++) if ((mark[id] & 4) && !(flag[id] & 2)) ndec++;
        int add_nu = c->sites && !cap_nu, add_si = c->sites && !cap_si, add_ext = c->sites && ver < 0x10500 && !has_ext;
        if (!ndec && !add_nu && !add_si && !add_ext) goto done;   // nothing to do: no site, or a module this has been through
        if (!cap_end) NU_FAIL("no OpCapability");
        size_t dec_at = annot_end ? annot_end : pre_end, extw = (sizeof NU_EXT + 3) / 4;
        if (dec_at < cap_end) dec_at = cap_end;
        if (!(o = malloc((nw + 2 * (size_t)(add_nu + add_si) + (add_ext ? 1 + extw : 0) + 3 * (size_t)ndec) * 4))) NU_FAIL("out of memory");
        size_t n = cap_end;
        memcpy(o, w, cap_end * 4);   // the header and capabilities, then the new capabilities and extension
        if (add_nu) { o[n++] = 2u << 16 | NU_OpCapability; o[n++] = NU_CapShaderNonUniform; }
        if (add_si) { o[n++] = 2u << 16 | NU_OpCapability; o[n++] = NU_CapSampledImageArrayNonUniformIndexing; }
        if (add_ext) { o[n++] = (uint32_t)(1 + extw) << 16 | NU_OpExtension; memset(o + n, 0, extw * 4); memcpy(o + n, NU_EXT, sizeof NU_EXT); n += extw; }
        memcpy(o + n, w + cap_end, (dec_at - cap_end) * 4); n += dec_at - cap_end;   // up to the end of the decorations, then the new ones by id
        for (uint32_t id = 1; id < bound; id++) if ((mark[id] & 4) && !(flag[id] & 2)) { o[n++] = 3u << 16 | NU_OpDecorate; o[n++] = id; o[n++] = NU_DecNonUniform; }
        memcpy(o + n, w + dec_at, (nw - dec_at) * 4); n += nw - dec_at;
        c->decorated = ndec; c->caps = add_nu + add_si; c->ext = add_ext;
        *out_nw = n;
    }
done:
#undef NU_FAIL
    free(flag); free(mark); free(tkind); free(ptee); free(psc); free(vptr); free(dset); free(dbind);
    return o;
}

// vka_spv_no_int64: a module that declares 64-bit integers only to make a physical-storage-buffer pointer from two 32-bit words, for a device without shaderInt64. The translator
// writes such a pointer as %u64 = OpBitcast %ulong %uvec2 (the two words), %p = OpConvertUToPtr %ptr %u64, and declares the Int64 capability for that one type. Qualcomm's
// driver on the Adreno 740 (512.676, Vulkan 1.3.128) has no shaderInt64 and refuses every pipeline of such a module (-13): Kirby and the Forgotten Land - Nintendo Switch 2
// Edition's Star-Crossed World draws, 7,739 modules of its library and 61% of its draws skipped. SPIR-V 1.5 lets OpBitcast make the pointer from the 2-component 32-bit vector
// directly, so the pair becomes %p = OpBitcast %ptr %uvec2, and the 64-bit types, their bitcasts and the capability go. The module moves to SPIR-V 1.5 (from 1.4 on an entry
// point lists every global variable it uses, not only its inputs and outputs: every global variable is added to each entry point's interface; and the BufferBlock decoration
// is gone: a Uniform-class storage buffer becomes a Block in the StorageBuffer class, with every pointer into it). Kirby's 7,739 such modules all come out valid (spirv-val,
// Vulkan 1.3). NULL with *changed 0: nothing to
// do (no Int64, or a 64-bit integer used some other way: the module stays as it is); NULL with err set: a module this does not read
uint32_t *vka_spv_no_int64(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
    enum { OpCapability = 17, CapInt64 = 11, OpConvertUToPtr = 120, OpConstant = 43, OpConstantComposite = 44, SCFunction = 7 };
    *changed = 0; if (err && errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    uint8_t *k = calloc(bound, 1);   // 1: a 64-bit integer type; 2: a bitcast to one from a 2 x 32-bit vector; 4: a 2 x 32-bit integer vector type; 8: a global variable
    uint32_t *vtype = calloc(bound, 4), *bc_from = calloc(bound, 4);   // the result type of a value (bitcast operands); a bitcast's operand
    if (!k || !vtype || !bc_from) { free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    int int64 = 0, ok = 1;
    uint8_t *istype = calloc(bound, 1);
    if (!istype) { free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    for (size_t i = 5; i < nw && ok;) {   // pass 1: the types, 64-bit integers, the bitcasts to them, the global variables
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { snprintf(err, errn, "truncated"); ok = 0; break; }
        const uint32_t *a = w + i + 1;
        if (op >= 19 && op <= 39 && len >= 2 && a[0] < bound) istype[a[0]] = 1;   // OpTypeVoid … OpTypeForwardPointer
        if (op == OpCapability && a[0] == CapInt64) int64 = 1;
        else if (op == OpTypeInt && len >= 4 && a[0] < bound) { if (a[1] == 64) k[a[0]] |= 1; }
        else if (op == OpTypeVector && len >= 4 && a[0] < bound && a[1] < bound) {
            if (k[a[1]] & 1) ok = 0;   // a vector of 64-bit integers: another use
            else if (a[2] == 2) { size_t j; for (j = 5; j < nw; j += w[j] >> 16) { if (!(w[j] >> 16)) { j = nw; break; } if ((w[j] & 0xffff) == OpTypeInt && w[j + 1] == a[1] && w[j + 2] == 32) break; } if (j < nw) k[a[0]] |= 4; }
        }
        else if (op >= 19 && op <= 39) { for (uint32_t x = 1; x < len - 1; x++) if (a[x] < bound && (k[a[x]] & 1)) ok = 0; }   // a struct, pointer, array or function type of one: another use
        else if (op == OpVariable && len >= 4 && a[1] < bound && a[2] != SCFunction) k[a[1]] |= 8;
        else if (op == OpBitcast && len == 4 && a[0] < bound && a[1] < bound && a[2] < bound && (k[a[0]] & 1)) { k[a[1]] |= 2; bc_from[a[1]] = a[2]; }
        if (len >= 3 && a[0] < bound && istype[a[0]] && a[1] < bound) vtype[a[1]] = a[0];   // an instruction with a result type
        i += len;
    }
    for (size_t i = 5; i < nw && ok;) {   // pass 2: any other use of a 64-bit type or of such a bitcast's result
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        int skip = op == OpName || op == OpDecorate || op == OpMemberDecorate || op == OpEntryPoint || (op >= 19 && op <= 39) || op == OpCapability
                   || (op == OpBitcast && len == 4 && a[1] < bound && (k[a[1]] & 2)) || (op == OpConvertUToPtr && len == 4 && a[2] < bound && (k[a[2]] & 2));
        // (the literal words of the common instructions are not ids: a constant's value, memory operands, indices and the like)
        uint32_t ids = len - 1;
        switch (op) {
        case 3: case 6: case 7: case 8: case 10: case 11: case 14: case 16: case 246: case 247: ids = 0; break;   // Source, MemberName, String, Line, Extension, ExtInstImport, MemoryModel, ExecutionMode, merges
        case OpConstant: case 50: ids = 2; break;   // (Spec)Constant: the type and the result
        case 61: ids = ids < 3 ? ids : 3; break;   // Load: type, result, pointer
        case 82: ids = ids < 4 ? ids : 4; break;   // CompositeInsert: type, result, object, composite
        case 62: ids = ids < 2 ? ids : 2; break;   // Store: pointer, object
        case 81: ids = ids < 3 ? ids : 3; break;   // CompositeExtract: type, result, composite
        case 79: ids = ids < 4 ? ids : 4; break;   // VectorShuffle: type, result, the two vectors
        case 251: ids = ids < 1 ? ids : 1; break;   // Switch: the selector (then literals and labels)
        }
        if (!skip) for (uint32_t x = 0; x < ids; x++) if (a[x] < bound && (k[a[x]] & 3) && !(op == 12 && x == 3)) { ok = 0; break; }   // (ExtInst: its 4th word is the instruction number)
        i += len;
    }
    free(istype);    for (uint32_t x = 0; x < bound && ok; x++) if ((k[x] & 2) && !(bc_from[x] < bound && (k[vtype[bc_from[x]]] & 4))) ok = 0;   // a bitcast from something other than 2 x 32-bit
    if (!int64 || !ok) { free(k); free(vtype); free(bc_from); return NULL; }
    // SPIR-V 1.4 drops the BufferBlock decoration that the translator's storage buffers carry (a Uniform-class block): each becomes Block, its variables and every pointer
    // into them StorageBuffer-class (a StorageBuffer pointer type to the same pointee: the module's own, or a new one declared after the Uniform one)
    enum { OpTypeArray = 28, OpTypeRuntimeArray = 29, OpTypePointer = 32, OpFunctionParameter = 55, OpFunctionCall = 57, OpAccessChain = 65, OpInBoundsAccessChain = 66,
           OpPtrAccessChain = 67, OpInBoundsPtrAccessChain = 70, OpCopyObject = 83, OpSelect = 169, OpPhi = 245, DecBufferBlock = 3, DecBlock = 2, SCUniform = 2, SCStorageBuffer = 12 };
    uint8_t *sb = calloc(bound, 1);   // 1: a BufferBlock struct or an array of one; 2: a pointer into a storage buffer; 4: a Uniform pointer type such a pointer has
    uint32_t *pt_sc = calloc(bound, 4), *pt_to = calloc(bound, 4), *sbty = calloc(bound, 4), nbound = bound;   // a pointer type's class and pointee; its StorageBuffer twin
    if (!sb || !pt_sc || !pt_to || !sbty) { free(sb); free(pt_sc); free(pt_to); free(sbty); free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    for (size_t i = 5; i < nw && ok; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        if (op == OpDecorate && len >= 3 && a[1] == DecBufferBlock && a[0] < bound) sb[a[0]] |= 1;
        else if ((op == OpTypeArray || op == OpTypeRuntimeArray) && len >= 3 && a[0] < bound && a[1] < bound && (sb[a[1]] & 1)) sb[a[0]] |= 1;
        else if (op == OpTypePointer && len == 4 && a[0] < bound) { pt_sc[a[0]] = a[1]; pt_to[a[0]] = a[2]; }
        else if (op == OpVariable && len >= 4 && a[0] < bound && a[1] < bound && a[2] == SCUniform && pt_to[a[0]] < bound && (sb[pt_to[a[0]]] & 1)) { sb[a[1]] |= 2; sb[a[0]] |= 4; }
        else if ((op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpCopyObject) && len >= 4 && a[0] < bound
                 && a[1] < bound && a[2] < bound && (sb[a[2]] & 2)) { if (pt_sc[a[0]] != SCUniform) ok = 0; sb[a[1]] |= 2; sb[a[0]] |= 4; }
        else if (op == OpFunctionParameter && len >= 3 && a[0] < bound && pt_sc[a[0]] == SCUniform) ok = 0;   // (a pointer passed to a function: not rewritten)
        else if ((op == OpPhi || op == OpSelect || op == OpFunctionCall) && len >= 3) { for (uint32_t x = 2; x < len - 1; x++) if (a[x] < bound && (sb[a[x]] & 2)) ok = 0; }
    }
    for (uint32_t t = 0; t < bound && ok; t++) {   // each Uniform pointer type a storage-buffer pointer has: its StorageBuffer twin
        if (!(sb[t] & 4)) continue;
        for (uint32_t u = 0; u < bound && !sbty[t]; u++) if (pt_sc[u] == SCStorageBuffer && pt_to[u] == pt_to[t]) sbty[t] = u;
        if (!sbty[t]) sbty[t] = nbound++;
    }
    if (!ok) { snprintf(err, errn, "a storage-buffer pointer passed to a function, selected or merged"); free(sb); free(pt_sc); free(pt_to); free(sbty); free(k); free(vtype); free(bc_from); return NULL; }
    vec_t o = {0};
    int good = put_n(&o, w, 5);
    if (good && o.w[1] < 0x10500) o.w[1] = 0x10500;
    if (good) o.w[3] = nbound;
    for (size_t i = 5; i < nw && good;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        if (op == OpDecorate && len >= 3 && a[1] == DecBufferBlock) { good = put_n(&o, w + i, len); if (good) o.w[o.n - len + 2] = DecBlock; i += len; continue; }
        if (op == OpTypePointer && len == 4 && a[0] < bound && (sb[a[0]] & 4) && sbty[a[0]] >= bound) {   // a new StorageBuffer twin after the Uniform type
            good = put_n(&o, w + i, len) && put(&o, 4u << 16 | OpTypePointer) && put(&o, sbty[a[0]]) && put(&o, SCStorageBuffer) && put(&o, a[2]); i += len; continue; }
        if (op == OpVariable && len >= 4 && a[1] < bound && (sb[a[1]] & 2)) { good = put_n(&o, w + i, len); if (good) { o.w[o.n - len + 1] = sbty[a[0]]; o.w[o.n - len + 3] = SCStorageBuffer; } i += len; continue; }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpCopyObject) && len >= 4 && a[1] < bound && (sb[a[1]] & 2)) {
            good = put_n(&o, w + i, len); if (good) o.w[o.n - len + 1] = sbty[a[0]]; i += len; continue; }
        if (op == OpCapability && a[0] == CapInt64) { i += len; continue; }
        if ((op == OpTypeInt && (k[a[0]] & 1)) || (op == OpBitcast && len == 4 && (k[a[1]] & 2))) { i += len; continue; }
        if ((op == OpName || op == OpDecorate) && len >= 2 && a[0] < bound && (k[a[0]] & 3)) { i += len; continue; }
        if (op == OpConvertUToPtr && len == 4 && (k[a[2]] & 2)) { good = put(&o, 4u << 16 | OpBitcast) && put(&o, a[0]) && put(&o, a[1]) && put(&o, bc_from[a[2]]); i += len; continue; }
        if (op == OpEntryPoint && len >= 4) {
            uint32_t s = 2; while (s < len - 1 && (a[s] >> 24)) s++; s++;   // past the name's last word (its last byte is 0)
            size_t at = o.n; good = put_n(&o, w + i, len);
            for (uint32_t g = 0; g < bound && good; g++) {
                if (!(k[g] & 8)) continue;
                int listed = 0; for (uint32_t x = s; x < len - 1; x++) if (a[x] == g) listed = 1;
                if (!listed) good = put(&o, g);
            }
            if (good) o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
            i += len; continue;
        }
        good = put_n(&o, w + i, len); i += len;
    }
    free(k); free(vtype); free(bc_from); free(sb); free(pt_sc); free(pt_to); free(sbty);
    if (!good) { free(o.w); snprintf(err, errn, "out of memory"); return NULL; }
    *changed = 1; *out_nw = o.n; return o.w;
}
int vka_spv_declares_int64(const uint32_t *w, size_t nw) {   // 1 = OpCapability Int64
    if (nw < 5 || w[0] != 0x07230203) return 0;
    for (size_t i = 5; i < nw;) { uint32_t op = w[i] & 0xffff, len = w[i] >> 16; if (!len) return 0; if (op == 17 && len >= 2 && w[i + 1] == 11) return 1; if (op == 54) return 0; i += len; }   // (capabilities come first; stops at the first function)
    return 0;
}
// DM_VK_NAN_PRESERVE (vka_dev.c host_csm): the module asks the driver to keep signed zeros, infinities and NaNs in its 32-bit float math (SPV_KHR_float_controls'
// SignedZeroInfNanPreserve, an execution mode on each entry point). Without it a Vulkan compiler may assume no NaN or infinity, as Metal's fast math does: the translator's
// clamps written as x * inf then min / max (Maxwell's semantics: Unreal's film grain in Yoshi and the Mysterious Book's tonemap, nxnative's fix there was Metal's relaxed
// math mode) can then turn into NaN, and a NaN written to an RGBA8 target is 0, black. The result: a new module (malloc), NULL = not changed (not SPIR-V, or out of memory)
uint32_t *vka_spv_nan_preserve(const uint32_t *w, size_t nw, size_t *out_nw) {
    enum { OpExtension = 10, OpEntryPoint = 15, OpExecutionMode = 16, OpCap = 17, CapSZINP = 4466, ModeSZINP = 4461 };
    if (nw < 5 || w[0] != 0x07230203) return NULL;
    size_t cap_end = 0, ep_end = 0; uint32_t eps[16]; int nep = 0, has_cap = 0, has_ext = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; if (!len || i + len > nw) return NULL;
        if (op == OpCap) { cap_end = i + len; if (w[i + 1] == CapSZINP) has_cap = 1; }
        else if (op == OpExtension && len >= 2 && !strncmp((const char *)&w[i + 1], "SPV_KHR_float_controls", 4 * (len - 1))) has_ext = 1;
        else if (op == OpEntryPoint && len >= 3) { if (nep < 16) eps[nep++] = w[i + 2]; ep_end = i + len; }
        else if (op == OpExecutionMode && len >= 3 && w[i + 2] == ModeSZINP) return NULL;   // (already asked)
        else if (op == 54) break;   // OpFunction: the declarations are over
        i += len;
    }
    if (!cap_end || !ep_end || !nep) return NULL;
    static const char ext[] = "SPV_KHR_float_controls"; uint32_t ew = (uint32_t)(sizeof ext + 3) / 4;   // (with its terminating zero)
    int need_ext = !has_ext && w[1] < 0x00010400;   // (core in SPIR-V 1.4)
    size_t add = (has_cap ? 0 : 2) + (need_ext ? 1 + ew : 0) + 4 * (size_t)nep;
    uint32_t *o = malloc((nw + add) * 4); if (!o) return NULL;
    size_t n = 0;
    memcpy(o, w, cap_end * 4); n = cap_end;
    if (!has_cap) { o[n++] = 2u << 16 | OpCap; o[n++] = CapSZINP; }
    if (need_ext) { o[n++] = (1 + ew) << 16 | OpExtension; memset(&o[n], 0, ew * 4); memcpy(&o[n], ext, sizeof ext); n += ew; }
    memcpy(o + n, w + cap_end, (ep_end - cap_end) * 4); n += ep_end - cap_end;
    for (int k = 0; k < nep; k++) { o[n++] = 4u << 16 | OpExecutionMode; o[n++] = eps[k]; o[n++] = ModeSZINP; o[n++] = 32; }
    memcpy(o + n, w + ep_end, (nw - ep_end) * 4); n += nw - ep_end;
    *out_nw = n; return o;
}

// vka_spv_quad_shuffle: a pixel shader's subgroup shuffles within its own quad, read through quad operations. Maxwell takes a pixel shader's derivatives by exchanging values
// within the 2x2 quad (SHFL.BFLY by 1 and 2), which the translator emits as OpGroupNonUniformShuffle at index lane ^ 1 / lane ^ 2. Vulkan has helper invocations (the
// quad's pixels outside the primitive) take part in quad operations, not in the other subgroup operations: Turnip leaves them out of a shuffle, so a pixel whose partner is
// a helper read an undefined value, one pixel in each quad along every triangle edge (Orbitals: white dots on its pipes' base colour, "the polygons showing"). Each scalar
// shuffle whose index lies in the reader's quad ((index ^ lane) < 4) takes the value of OpGroupNonUniformQuadBroadcast at quad index index & 3 (a quad's index is its
// lane & 3: Vulkan's quad layout); any other index keeps the shuffle. Needs the module's SubgroupLocalInvocationId input (the translator's shuffle helper loads it); without
// it, or without a scalar 32-bit shuffle, NULL with *changed 0 and err empty
enum { QS_Capability = 17, QS_BitwiseXor = 198, QS_BitwiseAnd = 199, QS_QuadBroadcast = 365, QS_CapQuad = 68 };
uint32_t *vka_spv_quad_shuffle(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint8_t *scalar = NULL; vec_t o = {0}; *changed = 0; err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], nb = bound;
    if (!(scalar = calloc(bound, 1))) { snprintf(err, errn, "out of memory"); return NULL; }
    uint32_t lane_bi = 0, lane_var = 0, lane_ptr = 0, lane_t = 0, t_u32 = 0, t_bool = 0; size_t first_fn = nw, after_caps = 5; int quad_cap = 0, any = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == QS_Capability) { after_caps = i + len; quad_cap |= len >= 2 && w[i + 1] == QS_CapQuad; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BISubgroupLocalInvocationId) lane_bi = w[i + 1];
        else if ((op == OpTypeInt || op == OpTypeFloat) && len >= 3 && w[i + 1] < bound && w[i + 2] == 32) { scalar[w[i + 1]] = 1; if (op == OpTypeInt && len >= 4 && !w[i + 3]) t_u32 = w[i + 1]; }
        else if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == OpVariable && len >= 4 && lane_bi && w[i + 2] == lane_bi) { lane_var = w[i + 2]; lane_ptr = w[i + 1]; }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        else if (op == OpGNUShuffle && len >= 6 && w[i + 1] < bound && scalar[w[i + 1]]) any = 1;
        i += len;
    }
    for (size_t i = 5; i < first_fn && lane_ptr; i += w[i] >> 16) if ((w[i] & 0xffff) == OpTypePointer && (w[i] >> 16) >= 4 && w[i + 1] == lane_ptr) lane_t = w[i + 3];
    if (!any || !lane_var || !lane_t || lane_t >= bound || !scalar[lane_t]) { free(scalar); return NULL; }   // nothing to do
    uint32_t mk_bool = t_bool ? 0 : nb++, mk_u32 = t_u32 ? 0 : nb++; if (!t_bool) t_bool = mk_bool; if (!t_u32) t_u32 = mk_u32;
    uint32_t c[4] = {nb, nb + 1, nb + 2, nb + 3}, cmask = nb + 4; nb += 5;   // uint 0..3, ~3
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (i == after_caps && !quad_cap) { uint32_t x[2] = {2u << 16 | QS_Capability, QS_CapQuad}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
            if (mk_u32) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_u32, 32, 0}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            for (int k = 0; k < 4; k++) { uint32_t x[4] = {4u << 16 | OpConstant, t_u32, c[k], (uint32_t)k}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            uint32_t x[4] = {4u << 16 | OpConstant, t_u32, cmask, ~3u}; if (!put_n(&o, x, 4)) FAIL("out of memory");
        }
        if (i > first_fn && op == OpGNUShuffle && len >= 6 && w[i + 1] < bound && scalar[w[i + 1]]) {
            uint32_t rt = w[i + 1], r = w[i + 2], sc = w[i + 3], v = w[i + 4], ix = w[i + 5];
            uint32_t l = nb++, x = nb++, hi = nb++, inq = nb++, q = nb++, b[4], e[4], s[4], sh = nb++;
            for (int k = 0; k < 4; k++) { b[k] = nb++; e[k] = nb++; s[k] = nb++; }
            uint32_t a[] = {4u << 16 | OpLoad, lane_t, l, lane_var, 5u << 16 | QS_BitwiseXor, t_u32, x, ix, l, 5u << 16 | QS_BitwiseAnd, t_u32, hi, x, cmask,
                            5u << 16 | OpIEqual, t_bool, inq, hi, c[0], 5u << 16 | QS_BitwiseAnd, t_u32, q, ix, c[3]};
            if (!put_n(&o, a, sizeof a / 4)) FAIL("out of memory");
            for (int k = 0; k < 4; k++) { uint32_t y[6] = {6u << 16 | QS_QuadBroadcast, rt, b[k], sc, v, c[k]}; if (!put_n(&o, y, 6)) FAIL("out of memory"); }
            s[0] = b[0];
            for (int k = 1; k < 4; k++) { uint32_t y[11] = {5u << 16 | OpIEqual, t_bool, e[k], q, c[k], 6u << 16 | OpSelect, rt, s[k], e[k], b[k], s[k - 1]}; if (!put_n(&o, y, 11)) FAIL("out of memory"); }
            uint32_t z[12] = {6u << 16 | OpGNUShuffle, rt, sh, sc, v, ix, 6u << 16 | OpSelect, rt, r, inq, s[3], sh};
            if (!put_n(&o, z, 12)) FAIL("out of memory");
            i += len; *changed = 1; continue;
        }
        if (!put_n(&o, w + i, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(scalar);
    *out_nw = o.n; return o.w;
fail:
    free(scalar); free(o.w);
    return NULL;
#undef FAIL
}

enum { LG_GLCompute = 5, LG_SCFunction = 7, LG_OpFunctionCall = 57, LG_OpIAdd = 128, LG_OpLogicalOr = 166, LG_OpLogicalAnd = 167, LG_OpLogicalNot = 168, LG_OpULessThan = 176 };
typedef struct {
    uint32_t id, merge_id;
    size_t start, end, term_w, merge_w, loop_merge_w, last_var_end;
    uint8_t has_phi, patch;
} lg_blk;
typedef struct {
    size_t start, end;
    lg_blk *blks;
    int nblks, cap, patched;
} lg_fn;
static int lg_lit(uint32_t op, uint32_t k, int sw_step) {
    if (op == OpSwitch) return k >= 3 && ((k - 3) % (uint32_t)sw_step) != (uint32_t)(sw_step - 1);
    if (op == OpVariable) return k == 3;
    if (op == OpCopyMemory) return k >= 3;
    if (op == OpCopyMemorySized) return k >= 4;
    if (op == 8) return k >= 2;   // OpLine
    return pf_lit(op, k);
}
uint32_t *vka_spv_loop_guard(const uint32_t *w, size_t nw, uint32_t cap, size_t *out_nw, int *guarded, char *err, size_t errn) {
#define FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    if (out_nw) *out_nw = 0;
    if (guarded) *guarded = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) { if (err && errn) snprintf(err, errn, "not SPIR-V"); return NULL; }
    if (!cap) return NULL;
    uint32_t bound = w[3];
    if (!bound) { if (err && errn) snprintf(err, errn, "bad bound"); return NULL; }

    vec_t o = {0};
    int32_t *id_to_blk = malloc((size_t)bound * sizeof *id_to_blk);
    uint8_t *is_i64_t = calloc(bound, 1), *is_i64_v = calloc(bound, 1), *def_in_loop = calloc(bound, 1);
    uint32_t *marked = calloc(bound, sizeof *marked);
    uint8_t *vis = NULL;
    int *q = NULL;
    size_t vis_cap = 0;
    lg_fn *fns = NULL;
    int nfns = 0, fn_cap = 0;
    if (!id_to_blk || !is_i64_t || !is_i64_v || !def_in_loop || !marked) FAIL("out of memory");

    // A GLCompute entry point's helper functions (OpFunctionCall, transitively) carry the same persistent-queue
    // loops as its body, so they are guarded too; reach[] is the set of function ids reachable from a GLCompute entry
    uint8_t *reach = calloc(bound, 1);
    if (!reach) FAIL("out of memory");
    {
        size_t ff = nw;
        for (size_t i = 5; i < nw;) {
            uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
            if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
            if (op == OpEntryPoint && len >= 4 && w[i + 1] == LG_GLCompute && w[i + 2] < bound) reach[w[i + 2]] = 1;
            if (op == OpFunction) { ff = i; break; }
            i += len;
        }
        int changed;
        do {
            changed = 0;
            uint32_t cur = 0;
            for (size_t i = ff; i < nw;) {
                uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
                if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
                if (op == OpFunction) cur = w[i + 2];
                else if (op == LG_OpFunctionCall && len >= 4 && cur < bound && reach[cur] && w[i + 3] < bound && !reach[w[i + 3]]) { reach[w[i + 3]] = 1; changed = 1; }
                i += len;
            }
        } while (changed);
    }
    uint32_t t_u32 = 0, t_bool = 0, p_fn_u32 = 0, c0 = 0, c1 = 0, c_cap = 0;
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (first_fn == nw) {
            if (op == OpTypeInt && len == 4 && w[i + 1] < bound) {
                if (w[i + 2] == 64) is_i64_t[w[i + 1]] = 1;
                if (w[i + 2] == 32 && !w[i + 3] && !t_u32) t_u32 = w[i + 1];
            } else if (op == OpTypeBool && len == 2 && w[i + 1] < bound && !t_bool) t_bool = w[i + 1];
            else if (op == OpTypePointer && len == 4 && w[i + 1] < bound && w[i + 2] == LG_SCFunction && t_u32 && w[i + 3] == t_u32 && !p_fn_u32) p_fn_u32 = w[i + 1];
            else if (op == OpConstant && len == 4 && w[i + 2] < bound && t_u32 && w[i + 1] == t_u32) {
                if (w[i + 3] == 0 && !c0) c0 = w[i + 2];
                if (w[i + 3] == 1 && !c1) c1 = w[i + 2];
                if (w[i + 3] == cap && !c_cap) c_cap = w[i + 2];
            } else if (!pf_no_result(op) && len >= 3 && w[i + 1] < bound && w[i + 2] < bound && is_i64_t[w[i + 1]]) {
                is_i64_v[w[i + 2]] = 1;
            }
        }
        if (op == OpFunction) {
            if (len < 5) FAIL("bad OpFunction at word %zu", i);
            if (first_fn == nw) first_fn = i;
            if (w[i + 2] >= bound || !reach[w[i + 2]]) { i += len; continue; }
            if (nfns == fn_cap) {
                int nc = fn_cap ? fn_cap * 2 : 4;
                lg_fn *p = realloc(fns, (size_t)nc * sizeof *fns);
                if (!p) FAIL("out of memory");
                fns = p; fn_cap = nc;
            }
            lg_fn *fn = &fns[nfns++];
            memset(fn, 0, sizeof *fn);
            fn->start = i;
            size_t j = i + len;
            lg_blk *cur = NULL;
            while (j < nw) {
                uint32_t jop = w[j] & 0xffff, jlen = w[j] >> 16;
                if (!jlen || j + jlen > nw) FAIL("bad instruction at word %zu", j);
                if (jop == OpFunctionEnd) {
                    if (cur) FAIL("unterminated block before OpFunctionEnd");
                    fn->end = j;
                    j += jlen;
                    break;
                }
                if (jop == OpFunctionParameter) {
                    if (jlen >= 3 && w[j + 1] < bound && w[j + 2] < bound && is_i64_t[w[j + 1]]) is_i64_v[w[j + 2]] = 1;
                    j += jlen; continue;
                }
                if (!cur) {
                    if (jop == OpLabel) {
                        if (jlen != 2 || w[j + 1] >= bound) FAIL("bad OpLabel at word %zu", j);
                        if (fn->nblks == fn->cap) {
                            int nc = fn->cap ? fn->cap * 2 : 32;
                            lg_blk *bp = realloc(fn->blks, (size_t)nc * sizeof *bp);
                            if (!bp) FAIL("out of memory");
                            fn->blks = bp; fn->cap = nc;
                        }
                        cur = &fn->blks[fn->nblks++];
                        memset(cur, 0, sizeof *cur);
                        cur->id = w[j + 1];
                        cur->start = j;
                        cur->last_var_end = j + jlen;
                    }
                    j += jlen; continue;
                }
                if (jop == OpLabel) FAIL("nested OpLabel without terminator at word %zu", j);
                if (jop == OpVariable) cur->last_var_end = j + jlen;
                else if (jop == OpPhi) cur->has_phi = 1;
                else if (jop == OpLoopMerge) { if (jlen < 4) FAIL("bad OpLoopMerge at word %zu", j); cur->loop_merge_w = cur->merge_w = j; }
                else if (jop == OpSelectionMerge) { if (jlen < 3) FAIL("bad OpSelectionMerge at word %zu", j); cur->merge_w = j; }
                if (!pf_no_result(jop) && jlen >= 3 && w[j + 1] < bound && w[j + 2] < bound && is_i64_t[w[j + 1]]) is_i64_v[w[j + 2]] = 1;
                if (is_term(jop)) {
                    cur->term_w = j;
                    cur->end = j + jlen;
                    cur = NULL;
                }
                j += jlen;
            }
            if (!fn->end) FAIL("missing OpFunctionEnd");
            i = j;
            continue;
        }
        i += len;
    }
    if (!nfns) goto cleanup;

    int total_guarded = 0;
    for (int fi = 0; fi < nfns; fi++) {
        lg_fn *fn = &fns[fi];
        if (!fn->nblks) continue;
        if ((size_t)fn->nblks > vis_cap) {
            size_t nc = (size_t)fn->nblks;
            uint8_t *vp = realloc(vis, nc);
            int *qp = realloc(q, nc * sizeof *qp);
            if (!vp || !qp) { free(vp ? vp : vis); free(qp ? qp : q); vis = NULL; q = NULL; FAIL("out of memory"); }
            vis = vp; q = qp; vis_cap = nc;
        }
        for (uint32_t k = 0; k < bound; k++) id_to_blk[k] = -1;
        for (int b = 0; b < fn->nblks; b++) {
            if (id_to_blk[fn->blks[b].id] >= 0) FAIL("duplicate block id %u", fn->blks[b].id);
            id_to_blk[fn->blks[b].id] = b;
        }
        for (int b_h = 0; b_h < fn->nblks; b_h++) {
            if (!fn->blks[b_h].loop_merge_w) continue;
            size_t lm = fn->blks[b_h].loop_merge_w;
            uint32_t merge_id = w[lm + 1];
            int b_m = merge_id < bound ? id_to_blk[merge_id] : -1;
            if (b_m < 0) FAIL("bad loop merge target %u", merge_id);

            memset(vis, 0, (size_t)fn->nblks);
            int qh = 0, qt = 0;
            vis[b_h] = 1; q[qt++] = b_h;
            while (qh < qt) {
                int c = q[qh++];
                size_t t = fn->blks[c].term_w;
                uint32_t top = w[t] & 0xffff, tlen = w[t] >> 16;
                if (top == OpBranch && tlen >= 2) {
                    uint32_t tid = w[t + 1];
                    int sb = tid < bound ? id_to_blk[tid] : -1;
                    if (sb > b_h && sb != b_m && !vis[sb]) { vis[sb] = 1; q[qt++] = sb; }
                } else if (top == OpBranchConditional && tlen >= 4) {
                    for (int s = 0; s < 2; s++) {
                        uint32_t tid = w[t + 2 + s];
                        int sb = tid < bound ? id_to_blk[tid] : -1;
                        if (sb > b_h && sb != b_m && !vis[sb]) { vis[sb] = 1; q[qt++] = sb; }
                    }
                } else if (top == OpSwitch && tlen >= 3) {
                    uint32_t def_id = w[t + 2];
                    int db = def_id < bound ? id_to_blk[def_id] : -1;
                    if (db > b_h && db != b_m && !vis[db]) { vis[db] = 1; q[qt++] = db; }
                    int step = (w[t + 1] < bound && is_i64_v[w[t + 1]]) ? 3 : 2;
                    for (uint32_t k = 3 + (uint32_t)(step - 1); k < tlen; k += (uint32_t)step) {
                        uint32_t tid = w[t + k];
                        int sb = tid < bound ? id_to_blk[tid] : -1;
                        if (sb > b_h && sb != b_m && !vis[sb]) { vis[sb] = 1; q[qt++] = sb; }
                    }
                }
            }

            size_t term = fn->blks[b_h].term_w;
            uint32_t top = w[term] & 0xffff, tlen = w[term] >> 16;
            if (top == OpBranchConditional && tlen >= 4 && (w[term + 2] == merge_id || w[term + 3] == merge_id)) {
                fn->blks[b_h].patch = (w[term + 3] == merge_id) ? 1 : 2;
                fn->patched = 1;
                total_guarded++;
                continue;
            }
            int try_inloop = 0;
            if (top == OpBranch && tlen >= 2 && w[term + 1] != merge_id) {
                if (!fn->blks[b_m].has_phi) {
                    uint32_t nmarked = 0;
                    for (int b = 0; b < fn->nblks; b++) {
                        if (!vis[b] || b == b_h) continue;
                        for (size_t p = fn->blks[b].start; p < fn->blks[b].end; p += w[p] >> 16) {
                            uint32_t pop = w[p] & 0xffff, plen = w[p] >> 16;
                            if (!pf_no_result(pop) && plen >= 3 && w[p + 2] < bound && !def_in_loop[w[p + 2]]) {
                                def_in_loop[w[p + 2]] = 1;
                                marked[nmarked++] = w[p + 2];
                            }
                        }
                    }
                    int used_outside = 0;
                    for (int u = 0; u < fn->nblks && nmarked && !used_outside; u++) {
                        if (vis[u]) continue;
                        for (size_t p = fn->blks[u].start; p < fn->blks[u].end && !used_outside; p += w[p] >> 16) {
                            uint32_t pop = w[p] & 0xffff, plen = w[p] >> 16;
                            int sw_step = (pop == OpSwitch && plen >= 2 && w[p + 1] < bound && is_i64_v[w[p + 1]]) ? 3 : 2;
                            uint32_t k0 = (!pf_no_result(pop) && plen >= 3) ? 3 : (pop == OpLabel ? 2 : 1);
                            for (uint32_t k = k0; k < plen; k++) {
                                if (lg_lit(pop, k, sw_step)) continue;
                                if (w[p + k] < bound && def_in_loop[w[p + k]]) { used_outside = 1; break; }
                            }
                        }
                    }
                    for (uint32_t m = 0; m < nmarked; m++) def_in_loop[marked[m]] = 0;
                    if (!used_outside) {
                        fn->blks[b_h].patch = 3;
                        fn->blks[b_h].merge_id = merge_id;
                        fn->patched = 1;
                        total_guarded++;
                        continue;
                    }
                }
                try_inloop = 1;
            } else if (top == OpBranchConditional && tlen >= 4) {
                try_inloop = 1;
            }
            if (try_inloop) {
                for (int b = b_h + 1; b < fn->nblks; b++) {
                    if (!vis[b]) continue;
                    size_t bt = fn->blks[b].term_w;
                    uint32_t btop = w[bt] & 0xffff, btlen = w[bt] >> 16;
                    if (btop == OpBranchConditional && btlen >= 4 && (w[bt + 2] == merge_id || w[bt + 3] == merge_id)) {
                        if (!fn->blks[b].patch) {
                            fn->blks[b].patch = (w[bt + 3] == merge_id) ? 1 : 2;
                            fn->patched = 1;
                            total_guarded++;
                        }
                        break;
                    }
                }
            }
        }
    }
    if (!total_guarded) goto cleanup;

    uint32_t nb = bound;
    uint32_t mk_u32 = t_u32 ? 0 : nb++; if (!t_u32) t_u32 = mk_u32;
    uint32_t mk_bool = t_bool ? 0 : nb++; if (!t_bool) t_bool = mk_bool;
    uint32_t mk_pfn = p_fn_u32 ? 0 : nb++; if (!p_fn_u32) p_fn_u32 = mk_pfn;
    uint32_t mk_c0 = c0 ? 0 : nb++; if (!c0) c0 = mk_c0;
    uint32_t mk_c1 = c1 ? 0 : nb++; if (!c1) c1 = mk_c1;
    uint32_t mk_ccap = 0;
    if (!c_cap) {
        if (cap == 0) c_cap = c0;
        else if (cap == 1) c_cap = c1;
        else { mk_ccap = nb++; c_cap = mk_ccap; }
    }

    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int cur_fn = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16;
        if (i == first_fn) {
            if (mk_u32) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_u32, 32, 0}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            if (mk_bool) { uint32_t x[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
            if (mk_pfn) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_pfn, LG_SCFunction, t_u32}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            if (mk_c0) { uint32_t x[4] = {4u << 16 | OpConstant, t_u32, mk_c0, 0}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            if (mk_c1) { uint32_t x[4] = {4u << 16 | OpConstant, t_u32, mk_c1, 1}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            if (mk_ccap) { uint32_t x[4] = {4u << 16 | OpConstant, t_u32, mk_ccap, cap}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        while (cur_fn < nfns && fns[cur_fn].start < i) cur_fn++;
        if (cur_fn < nfns && fns[cur_fn].start == i && fns[cur_fn].patched) {
            const lg_fn *fn = &fns[cur_fn];
            uint32_t cnt = nb++;
            if (!put_n(&o, w + fn->start, fn->blks[0].start - fn->start)) FAIL("out of memory");
            for (int b = 0; b < fn->nblks; b++) {
                const lg_blk *blk = &fn->blks[b];
                size_t insert_at = blk->term_w;
                if (blk->patch && blk->merge_w && blk->merge_w + (w[blk->merge_w] >> 16) == blk->term_w) insert_at = blk->merge_w;
                size_t var_ins = (b == 0) ? blk->last_var_end : 0;
                uint32_t cond_id = 0;
                for (size_t j = blk->start; j < blk->end;) {
                    uint32_t jlen = w[j] >> 16;
                    if (b == 0 && j == var_ins) {
                        uint32_t vx[7] = {4u << 16 | OpVariable, p_fn_u32, cnt, LG_SCFunction, 3u << 16 | OpStore, cnt, c0};
                        if (!put_n(&o, vx, 7)) FAIL("out of memory");
                    }
                    if (blk->patch && j == insert_at) {
                        uint32_t v = nb++, nv = nb++, ok = nb++;
                        uint32_t gx[17] = {
                            4u << 16 | OpLoad, t_u32, v, cnt,
                            5u << 16 | LG_OpIAdd, t_u32, nv, v, c1,
                            3u << 16 | OpStore, cnt, nv,
                            5u << 16 | LG_OpULessThan, t_bool, ok, v, c_cap
                        };
                        if (!put_n(&o, gx, 17)) FAIL("out of memory");
                        if (blk->patch == 1) {
                            uint32_t nc = nb++;
                            uint32_t cx[5] = {5u << 16 | LG_OpLogicalAnd, t_bool, nc, w[blk->term_w + 1], ok};
                            if (!put_n(&o, cx, 5)) FAIL("out of memory");
                            cond_id = nc;
                        } else if (blk->patch == 2) {
                            uint32_t nok = nb++, nc = nb++;
                            uint32_t cx[9] = {4u << 16 | LG_OpLogicalNot, t_bool, nok, ok, 5u << 16 | LG_OpLogicalOr, t_bool, nc, w[blk->term_w + 1], nok};
                            if (!put_n(&o, cx, 9)) FAIL("out of memory");
                            cond_id = nc;
                        } else {
                            cond_id = ok;
                        }
                    }
                    if (blk->patch && j == blk->term_w) {
                        if (blk->patch == 1 || blk->patch == 2) {
                            if (!put_n(&o, w + j, jlen)) FAIL("out of memory");
                            o.w[o.n - jlen + 1] = cond_id;
                        } else {
                            uint32_t bx[4] = {4u << 16 | OpBranchConditional, cond_id, w[j + 1], blk->merge_id};
                            if (!put_n(&o, bx, 4)) FAIL("out of memory");
                        }
                        j += jlen;
                        continue;
                    }
                    if (!put_n(&o, w + j, jlen)) FAIL("out of memory");
                    j += jlen;
                }
            }
            uint32_t elen = w[fn->end] >> 16;
            if (!put_n(&o, w + fn->end, elen)) FAIL("out of memory");
            i = fn->end + elen;
            continue;
        }
        if (!put_n(&o, w + i, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    *out_nw = o.n;
    *guarded = total_guarded;
    for (int fi = 0; fi < nfns; fi++) free(fns[fi].blks);
    free(fns); free(vis); free(q); free(id_to_blk); free(is_i64_t); free(is_i64_v); free(def_in_loop); free(marked); free(reach);
    return o.w;

fail:
    free(o.w);
cleanup:
    for (int fi = 0; fi < nfns; fi++) free(fns[fi].blks);
    free(fns); free(vis); free(q); free(id_to_blk); free(is_i64_t); free(is_i64_v); free(def_in_loop); free(marked); free(reach);
    return NULL;
#undef FAIL
}
