// Draws and dispatches of the Vulkan replay: nvn_mtl.m's draw path on Vulkan. vka_exec.c walks the records; state records land in the queue's vka_dstate (vka_state_op),
// and each draw resolves its program to shaders (vka_shader.c), opens the dynamic-rendering pass of the bound targets if none is open, takes a pipeline keyed on the state
// Vulkan cannot set dynamically here (vka_pso.c), writes set 0 from the binding records (vka_bind.c's walker: push descriptors when they fit, else a set from the submission
// slot's pool), sets the dynamic state and draws. The pass stays open across draws and closes at anything else (vka_rp_end), followed by a barrier (a full one when a
// draw of the pass wrote memory, else one scoped to the attachment writes: "Pass-end barriers").
// What is not here yet, each logged once: SINT attachments and integer vertex formats (no variants), transform feedback, DrawTexture, line loops and indexed or multi-draw quads through indirect draws,
// tessellation's patch size, texel buffers, viewport swizzles other than a y flip
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_selftest_spv.h"   // SPV_MESHCOUNT_COMP (mesh_ind_args)
#include "vka_ndsr.h"           // vka_ndsr_pipeline (vka_dispatch)
#include "vka_ubq.h"            // inline uniform updates' ranges (ub_hazard)
#include "vka_psogate.h"         // vkpg_draw_waits (which draws wait for a pipeline in the making)
#include "vka_wbfollow.h"       // a shader image only read is not a GPU write
#include "vka_quad_indirect_spv.h"   // quad_indirect_spv, vka_qdx_fill_indices (indirect quad draws)
#include "../nvn/nvn_mtl.h"
#include "../nvn/nvn_dbnd.h"      // dbnd_resolve (the depth bounds test)
#include "../../host/plat/plat.h"
#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static VkCommandBuffer g_cb; static unsigned g_slot; static int g_prof, g_dyn_filter = 1, g_pass_keep = 1, g_vb_filter = 1;   // g_prof: DM_VK_PROF
uint64_t vka_n_rp;   // render passes the draws opened (vka_exec.c replay statistics)
static uint64_t g_draws, g_skipped, g_dispatches;
static uint32_t g_claim_words;   // the draw's claim words (an upper bound of its primitives): 0 = its geometry shader takes no claim
uint64_t vka_frame(void);
#define SKIPQ() do { g_skipped++; if (VKA_ENV("DM_VK_SKIP_LOG", 0)) VLOG("skip log: draw or dispatch skipped at vka_draw.c:%d (frame %llu)", __LINE__, (unsigned long long)vka_frame()); return; } while (0)   // diagnostic: DM_VK_SKIP_LOG=1
#define SKIP(...) do { g_skipped++; static _Atomic int n_; if (atomic_fetch_add(&n_, 1) < 4) VRED(__VA_ARGS__); if (VKA_ENV("DM_VK_SKIP_LOG", 0)) VLOG("skip log: draw skipped at vka_draw.c:%d (frame %llu)", __LINE__, (unsigned long long)vka_frame()); return; } while (0)

// Whether draws and dispatches run. Without placed guest memory (an emulator's driver) the GPU sees no memory pool, so a game's draws would read nothing and only cost:
// pipeline compiles there take minutes each. Off there by default, on with placed memory; DM_VK_DRAW=0 / 1 overrides, the selftest turns them on for its own memory
static int g_force_draws;
void vka_draw_force(int on) { g_force_draws = on; }
static int draws_on(void) {
    int env = VKA_ENV("DM_VK_DRAW", -1); if (env > 0) env = 1;
    int on = g_force_draws || (env >= 0 ? env : (V.placed || V.fd_alias));
    if (!on) VRED_ONCE("draws and dispatches are off (%s): their records are skipped; events, counters and fences still signal", env == 0 ? "DM_VK_DRAW=0" : "no placed guest memory, so the GPU would see no pool; DM_VK_DRAW=1 turns them on");
    return on;
}

// ---------- State ----------
static int tex_known(int id) { return vka_tex_id_target(id) >= 0; }   // (vka_bind.c slot0_tid: a pool's slot 0 binds only a registered texture)
static uint64_t g_drv_seq = 1;
static void drv_bump_all(vka_dstate *d, int bank) { uint64_t s = ++g_drv_seq; for (int i = 0; i < VKA_NSTAGE; i++) d->drv_gen[i][bank] = s; }
void vka_dstate_reset(vka_dstate *d) {   // NVN's defaults (nvn_mtl.m state_reset)
    memset(d, 0, sizeof *d); d->inited = 1;
    for (int i = 0; i < 8; i++) d->blend[i] = (blend_st){i, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_EQUATION_ADD, NVN_BLEND_EQUATION_ADD};
    d->color = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS}; d->chmask.mask = 0xffffffffu;
    d->poly = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0};
    d->ds = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS, 1, 1, 1, 1, 1, 1};
    d->st_vmask[0] = d->st_vmask[1] = d->st_wmask[0] = d->st_wmask[1] = 0xff; d->dr[1] = 1; d->b.samples = 1;
    d->b.tex_known = tex_known;
    uint64_t s = ++g_drv_seq;
    for (int st = 0; st < VKA_NSTAGE; st++) d->drv_gen[st][0] = d->drv_gen[st][1] = d->drv_gen[st][2] = s;
}
int nvn_dpool_base(const void *pool, int tex);   // hle_nvn.c: where a descriptor pool's IDs start in the host table
int vka_state_op(vka_dstate *d, uint32_t op, const void *a) {
    if (!d->inited) vka_dstate_reset(d);
    switch (op) {
    case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: {
        int tex = op == OP_SET_TEX_POOL, b = nvn_dpool_base(((const p_set_pool *)a)->pool, tex);
        if (tex) { if (d->b.tex_base != b) { d->b.tex_base = b; drv_bump_all(d, 1); } }
        else { if (d->b.samp_base != b) { d->b.samp_base = b; drv_bump_all(d, 1); } vka_samp_pool_seed(b); }
        break;
    }
    case OP_BIND_PROGRAM: { const p_bind_program *b = a; int stages = b->stages;
        if (stages & 0x20) d->cprog = b->prog;
        // A graphics program with no vertex (or task / mesh) shader bound with the vertex bit leaves the vertex stage as it was, as the GPU does: a game that makes one program
        // per shader binds each with all graphics bits (BindProgram(vs, 0x1f), then BindProgram(ps, 0x1f); upstream nxnative e59c910a, Little Busters! Converted Edition,
        // black without it). Fragment, geometry and tessellation still unbind when absent (vertex-only programs bound with 0x1f after VS + FS), a mesh program still takes the
        // vertex slot, and a null, compute-only or partly unknown program binds as before
        if (b->prog && (stages & 1)) { unsigned m = vka_prog_stage_mask(b->prog); if ((m & 0x1e) && !(m & (1u | 1u << 6 | 1u << 7 | VKA_ST_UNKNOWN))) stages &= ~1; }
        for (int st = 0; st < VKA_NSTAGE; st++) if (st != 5 && (stages >> st & 1)) d->bst[st] = b->prog;   // NVN binds per stage (nvn_mtl.m bind_stages); 6 / 7: NVN2's task and mesh
        break; }
    case OP_BIND_STATE: {
        const p_bind_state *b = a; blend_st bs;
        switch (b->kind) {
        case 0: memcpy(&bs, b->bytes, sizeof bs); d->blend[bs.target] = bs; break;
        case 1: memcpy(&d->color, b->bytes, sizeof d->color); break;
        case 2: memcpy(&d->chmask, b->bytes, sizeof d->chmask); break;
        case 3: memcpy(&d->ms, b->bytes, sizeof d->ms); break;
        case 4: memcpy(&d->poly, b->bytes, sizeof d->poly); break;
        case 5: memcpy(&d->ds, b->bytes, sizeof d->ds); break;
        }
        break; }
    case OP_BIND_VATTR: { const p_bind_vattr *b = a; if (b->first >= 0 && b->first + b->n <= 32) {   // NVN2: 32 attributes (Banana Native e62de350)
        memcpy(&d->attr[b->first], b->st, 4 * (size_t)b->n); if (b->first + b->n > d->nattr) d->nattr = b->first + b->n; } break; }
    case OP_BIND_VSTREAM: { const p_bind_vstream *b = a; if (b->first >= 0 && b->first + b->n <= 16) { memcpy(&d->stream[b->first], b->st, 8 * (size_t)b->n); if (b->first + b->n > d->nstream) d->nstream = b->first + b->n; } break; }
    case OP_BIND_VBUF: case OP_BIND_VBUF1: { p_bind_vbuf tmp; const p_bind_vbuf *b = vbuf_rec(op, a, &tmp); if (b->first >= 0 && b->first + b->n <= 16) memcpy(&d->vbuf[b->first], b->r, sizeof *b->r * (size_t)b->n); break; }
    case OP_BIND_UBO: case OP_BIND_UBO_SMALL: { p_bind_buf tmp; const p_bind_buf *b = bind_buf_rec(op, a, &tmp); if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->index >= 0 && b->index < 16) d->b.ubo[b->stage][b->index] = (vka_range){b->addr, b->size}; break; }
    case OP_BIND_SSBO: { const p_bind_buf *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->index >= 0 && b->index < 16) {
        vka_range *r = &d->b.ssbo[b->stage][b->index];
        if (r->addr != b->addr || r->size != b->size) { r->addr = b->addr; r->size = b->size; d->drv_gen[b->stage][0] = ++g_drv_seq; }
    } break; }
    case OP_BIND_TEX: case OP_BIND_TEX1: { p_bind_handles t1; const p_bind_handles *b = bind_rec(op, a, &t1);
        if (b->n < 0 || b->n > 32) { VRED_ONCE("texture bind record with count %d: overwritten after recording", b->n); break; }
        const uint64_t *src = b->h;
        uint64_t h[32];
        if (b->defer && b->src && b->n) {   // BindTexturesDeferred: the handles as memory holds them now (nvn_mtl.m bh_fresh); placed guest memory read directly, else through the fault-safe read
            // src is the game's NVNtextureHandle array (8 bytes a handle, as bh_fresh and the capture read it), of which the GPU takes the low 32 bits (hle_nvn.c bind_handles_chunk).
            // This read took 4-byte words, so in a record of more than one handle, handle k was a half of handle k / 2 (Banana Native #593)
            memcpy(h, b->h, 8 * (size_t)b->n);
            uint64_t w[32];
            if (vka_addr(b->src, 8u * (uint64_t)b->n, NULL, NULL, NULL)) { memcpy(w, (const void *)(uintptr_t)b->src, 8 * (size_t)b->n); for (int k = 0; k < b->n; k++) h[k] = (uint32_t)w[k]; }
            else if (!plat_mem_read(b->src, w, 8 * (size_t)b->n)) for (int k = 0; k < b->n; k++) h[k] = (uint32_t)w[k];   // one read for the run (they are in the game's heap; profile p2: 3.4 % in process_vm_readv)
            else for (int k = 0; k < b->n; k++) { uint32_t lo; if (!plat_mem_read(b->src + 8u * k, &lo, 4)) h[k] = lo; }   // a run across an unreadable page: handle by handle (its low half)
            src = h;
        }
        if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->first + b->n <= VKA_NTEX) {
            size_t nb = 8 * (size_t)b->n;
            if (nb && memcmp(&d->b.tex[b->stage][b->first], src, nb)) {
                memcpy(&d->b.tex[b->stage][b->first], src, nb);
                d->drv_gen[b->stage][1] = ++g_drv_seq;
            }
        }
        break; }
    case OP_BIND_SAMP: { const p_bind_handles *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->n >= 0 && b->first + b->n <= 128) {
        size_t nb = 8 * (size_t)b->n;
        if (nb && memcmp(&d->b.samp[b->stage][b->first], b->h, nb)) { memcpy(&d->b.samp[b->stage][b->first], b->h, nb); d->drv_gen[b->stage][1] = ++g_drv_seq; }
    } break; }
    case OP_BIND_IMG: { const p_bind_handles *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->n >= 0 && b->first + b->n <= 32) {
        size_t nb = 8 * (size_t)b->n;
        if (nb && memcmp(&d->b.img[b->stage][b->first], b->h, nb)) { memcpy(&d->b.img[b->stage][b->first], b->h, nb); d->drv_gen[b->stage][1] = ++g_drv_seq; }
    } break; }
    case OP_STENCIL: { const p_stencil *b = a;
        for (int f = 0; f < 2; f++) if (b->face & (1 << f)) { if (b->which == 0) d->st_vmask[f] = (uint32_t)b->value_mask; else if (b->which == 1) d->st_wmask[f] = (uint32_t)b->mask; else d->st_ref[f] = (uint32_t)b->ref; }
        break; }
    case OP_POLY_OFFSET: d->po = *(const p_poly_offset *)a; break;
    case OP_VIEWPORTS: { const p_viewports *b = a; for (int i = 0; i < b->n && b->first + i < 16; i++) memcpy(d->vp[b->first + i], b->v[i], 16); d->has_vp = 1; break; }
    case OP_DEPTH_RANGE: { const p_depth_range *b = a; d->dr[0] = b->n; d->dr[1] = b->f; break; }
    case OP_DEPTH_CLAMP: d->depth_clamp = ((const p_depth_clamp *)a)->on; break;
    case OP_DEPTH_BOUNDS: d->dbnd = *(const p_depth_bounds *)a; break;
    case OP_SRATE_IMG: { const p_srate_img *b = a; static uint64_t gen; d->srate.has = b->tex != NULL; if (b->tex) { d->srate.t = *b->tex; d->srate.v = b->v; d->srate.has_v = b->has_v; } d->srate_gen = ++gen; break; }
    case OP_SRATE_PAL: { const p_srate_pal *b = a; if (b->viewport == 0) { d->srate_n = b->n; memcpy(d->srate_pal, b->rate, sizeof d->srate_pal); } break; }
    case OP_VP_SWIZZLE: { const p_vp_swizzle *b = a; if (b->first >= 0 && b->first + b->n <= 16) memcpy(d->vp_sw[b->first], b->sw, 4 * (size_t)b->n); break; }
    case OP_BLEND_COLOR: memcpy(d->blend_color, ((const p_blend_color *)a)->rgba, 16); break;
    case OP_ALPHA_REF: d->alpha_ref = ((const p_alpha_ref *)a)->ref; break;
    case OP_PUSH_CONST: { const p_push_const *b = a; if ((uint32_t)b->offset + b->size <= DMSH_PUSH_SIZE * DMSH_PUSH_BLOCKS) {
        uint8_t *dst = d->b.push[b->compute ? 1 : 0] + b->offset;
        if (b->size && memcmp(dst, b->data, b->size)) {
            memcpy(dst, b->data, b->size);
            uint64_t s = ++g_drv_seq;
            if (b->compute) d->drv_gen[5][2] = s;
            else for (int st = 0; st < VKA_NSTAGE; st++) if (st != 5) d->drv_gen[st][2] = s;
        }
    } break; }
    case OP_TF_BIND: break;
    case OP_TF_STATE: { const p_tf_state *b = a; d->tf_on = b->what == 0 || b->what == 3; break; }
    case OP_PRIM_RESTART: d->restart = *(const p_prim_restart *)a; break;
    case OP_RAST_DISCARD: d->rast_discard = ((const p_rast_discard *)a)->on; break;
    default: return 0;
    }
    return 1;
}

// ---------- Static buffers: zeros, a write sink, the support buffer ----------
// g_vdef: the constant vertex binding (vin_build) for inputs no attribute feeds: four zero words at 0 (an attribute whose format is not mapped), and at VDEF_ABSENT the
// words (0, 0, 0, 0x3f800000) Maxwell's fetch gives an absent attribute (format 0): the default float vector (0, 0, 0, 1.0) as raw register bits, whatever type the input has
// (upstream nxnative ef8b25d2, 3b882993: Splatoon Raiders' Slosher ink, whose alpha-tested depth pass reads attribute 12.W)
enum { VDEF_ABSENT = 16, VDEF_SIZE = 32 };
static vka_span g_zero, g_sink, g_support, g_vdef;
static int statics(void) {
    static int ok = -1; if (ok >= 0) return ok;
    ok = vka_static(65536, V.ub_align > V.sb_align ? V.ub_align : V.sb_align, &g_zero) && vka_static(65536, V.sb_align, &g_sink) && vka_static(VKA_SUPPORT_SIZE, V.ub_align, &g_support)
      && vka_static(VDEF_SIZE, 16, &g_vdef);
    if (ok) { memset(g_zero.ptr, 0, 65536); memset(g_sink.ptr, 0, 65536); vka_support_fill(g_support.ptr, VKA_SUPPORT_SIZE);
              memset(g_vdef.ptr, 0, VDEF_SIZE); ((uint32_t *)g_vdef.ptr)[VDEF_ABSENT / 4 + 3] = 0x3f800000u; }
    return ok;
}

// ---------- Descriptor sets that do not fit a push (per submission slot) ----------
enum { NSLOT = VKA_NSLOT, MAXPOOLS = 64 };
static VkDescriptorPool g_dp[NSLOT][MAXPOOLS]; static int g_ndp[NSLOT], g_cur_dp[NSLOT];
void vka_dyn_invalidate(void);
static void ds_forget(void);   // (below, with the dynamic state)
// Qualcomm's driver before 512.800 (driver versions encode major << 22 | minor << 12, as vka_pso.c qcom_old reads them): DM_VK_DYN_FILTER defaults to 0 there (Peanuts Native
// 39754685, MIT). 512.762.41 (Adreno 750, OnePlus 13R) drops cached dynamic state across vkCmdBindPipeline inside a render pass: OCTOPATH TRAVELER drew scrambled diagonal
// blocks and speckles, which DM_VK_DYN_FILTER=2 (the state set again at each pass) did not fix and 0 did. Turnip and 512.800 and later keep the filter
static int dyn_filter_default(void) {
    uint32_t dv = V.props.driverVersion;
    int old = V.driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY && (dv >> 22) == 512 && (dv >> 12 & 0x3ff) < 800;
    static _Atomic int told;
    if (old && !atomic_exchange(&told, 1)) VLOG("dynamic state: set at every draw by default (DM_VK_DYN_FILTER=0) on Qualcomm's driver %u.%u, before 512.800; DM_VK_DYN_FILTER=1 filters it", dv >> 22, dv >> 12 & 0x3ff);
    return !old;
}
static void drv_memo_reset(void);
void vka_mdx_inval(void);
void vka_qdx_inval(void);
void vka_draw_sub_begin(VkCommandBuffer cb, unsigned slot) {
    g_cb = cb; g_slot = slot % NSLOT; vka_dyn_invalidate(); vka_mdx_inval(); vka_qdx_inval();
    { void vka_mem_rec_thread(void); vka_mem_rec_thread(); }   // the address lookups' cache outside TLS for the recording thread (vka_mem.c)
    drv_memo_reset();   // the last submission's scratch spans go with its fence
    g_prof = VKA_ENV("DM_VK_PROF", 0) != 0; g_dyn_filter = VKA_ENV("DM_VK_DYN_FILTER", dyn_filter_default()); g_pass_keep = VKA_ENV("DM_VK_PASS_KEEP", 1); g_vb_filter = VKA_ENV("DM_VK_VB_FILTER", 1);   // live: from this submission
    for (int i = 0; i < g_ndp[g_slot]; i++) vk.vkResetDescriptorPool(V.dev, g_dp[g_slot][i], 0);   // the slot's last submission is done (mtl_sub_begin waited for it)
    if (vka_cb_reset_flags() && g_ndp[g_slot] > 1 && vk.vkDestroyDescriptorPool) {   // DM_VK_CB_RELEASE (vka.h): the pools a large submission added go back to the driver
        for (int i = 1; i < g_ndp[g_slot]; i++) vk.vkDestroyDescriptorPool(V.dev, g_dp[g_slot][i], NULL);
        g_ndp[g_slot] = 1;
    }
    g_cur_dp[g_slot] = 0;
    vka_pso_save(0);
    static int ph; VkImageView placeholder(uint8_t dim, int storage);
    if (!V.null_desc && !ph && statics()) {   // no null descriptors: the placeholders are made here, outside any pass (their first use records a clear)
        ph = 1; static const uint8_t dims[] = {1, 2, 3, 1 | DMSH_VK_DIM_ARRAY, 3 | DMSH_VK_DIM_ARRAY};
        for (size_t i = 0; i < sizeof dims; i++) for (int c = 0; c < 3; c++) placeholder(dims[i] | (c == 1 ? DMSH_VK_DIM_SINT : c == 2 ? DMSH_VK_DIM_UINT : 0), 0);
    }
}
static VkDescriptorSet set_alloc(VkDescriptorSetLayout l) {
    for (;;) {
        int i = g_cur_dp[g_slot];
        if (i == g_ndp[g_slot]) {
            if (i == MAXPOOLS) { VRED_ONCE("descriptor pools exhausted in one submission"); return VK_NULL_HANDLE; }
            VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8192},
                                         {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1024}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024},
                                         {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 256}, {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 256}};
            VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1024, .poolSizeCount = sizeof ps / sizeof *ps, .pPoolSizes = ps};
            if (vk.vkCreateDescriptorPool(V.dev, &pi, NULL, &g_dp[g_slot][i])) { VRED_ONCE("descriptor pool not made"); return VK_NULL_HANDLE; }
            g_ndp[g_slot]++;
        }
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g_dp[g_slot][i], .descriptorSetCount = 1, .pSetLayouts = &l};
        VkDescriptorSet s; VkResult r = vk.vkAllocateDescriptorSets(V.dev, &ai, &s);
        if (!r) return s;
        if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) { VRED_ONCE("vkAllocateDescriptorSets %d", r); return VK_NULL_HANDLE; }
        g_cur_dp[g_slot]++;
    }
}

// ---------- The render pass ----------
static struct {
    int on; VkRect2D area; uint32_t layers, samples;
    uint32_t ncolor; VkFormat cf[8]; uint8_t ckind[8]; VkFormat df, sf;
    vka_img *cim[8]; uint32_t clv[8], cl0[8]; int nci;   // the colour attachments (DM_VK_NANSCAN)
    p_set_rt rt; int has_rt;                             // the targets it was opened for: a later SET_RT of the same targets keeps it open
    uint32_t cnl[8], dnl; VkExtent2D cext[8], dext;      // each attachment's layers and level size (clears in the pass must cover what they would outside it)
    int swrite;                                          // a draw of the pass wrote memory (storage buffers or images, raw global stores, a geometry shader's claim)
    int bar_pending;                                     // a game barrier came inside the pass and was taken there (vka_rp_game_barrier): the draws after it are checked (bar_hazard)
    int dnone;                                           // its depth attachment ends with storeOp NONE ("Depth the pass only reads"): a draw that writes depth, or a depth clear, ends it first
    struct { vka_img *im, *sh; uint32_t lv, l0, nl, bw, bh; } bc[8]; int nbc;   // block-compressed targets drawn through their shadows (bcrt_attach), copied back at the pass end
    uint64_t srate;   // the pass's shading rate state (vka_vrs_key)
    int jit, scan; float jxy[2];   // its draws' viewport offset in pixels: the scene's jitter (vka_ndsr.c DM_VK_NDSR_JITTER), for a pass whose depth is the scene depth
    uint32_t jd, jn;         // its draws moved and not moved (DM_VK_NDSR_JITTER_LOG)
    uint64_t dserial; uint32_t ndraw, ndw, neq, ndt; void *dmem;   // its depth image's serial and memory, its draws (DM_VK_NDSR_JITTER_LOG)
} R;
// ---------- Depth the pass only reads ----------
// A pass that loads its depth and draws with depth writes off (a colour pass over a finished depth pre-pass, decals, transparents, many post-processing passes) stored the
// unchanged depth back at its end anyway: storeOp STORE, on a tiler a write of the whole depth attachment from tile memory to RAM. Such a pass now ends its depth
// attachment with storeOp NONE (Vulkan 1.3, which the replay requires): the contents stay as they were in memory, with nothing written. The choice is made when the pass
// begins, from its first draw: a depth-only format (no stencil aspect, whose writes are another matter), loaded (no clear at its begin or waiting for it), depth writes
// off. NONE leaves the contents undefined if the pass writes depth after all, so a later draw of the pass with depth writes on ends it first (the next pass begins with
// STORE), and so does a depth clear inside it (vka_rp_clear: done outside). After Erick's Ocarina fork (b9cd4d6, which keeps it to Ocarina's 1280x720 passes), for every
// game. DM_VK_DEPTH_NONE=0 (live, default 1): every pass stores its depth, as before; the replay statistics line counts the passes and the splits
static uint64_t g_dnone_passes, g_dnone_splits;
// Clears waiting for the pass of their targets (vka_rp_clear), in order: the next draw over the same targets opens its pass with them (loadOp CLEAR, or vkCmdClearAttachments),
// anything else does them outside a pass first (pc_flush), as before
enum { NPC = 16 };
static struct { int n; p_set_rt rt; vka_pclear c[NPC]; } PC;
static void pc_flush(void) { int n = PC.n; PC.n = 0; for (int i = 0; i < n; i++) vka_clear_outside(&PC.c[i]); }
// The same targets: the same textures and the same views of them (field by field: the records' padding is not compared)
static int view_same(const view_t *a, const view_t *b) {
    return a->set_levels == b->set_levels && a->set_layers == b->set_layers && a->set_format == b->set_format && (!a->set_levels || (a->base_level == b->base_level && a->nlevels == b->nlevels)) &&
           (!a->set_layers || (a->min_layer == b->min_layer && a->nlayers == b->nlayers)) && (!a->set_format || a->format == b->format);
}
static int rt_same(const p_set_rt *a, int ha, const p_set_rt *b, int hb) {
    if (!ha || !hb) return !ha && !hb;
    if (a->n != b->n || a->depth != b->depth || !!a->has_dview != !!b->has_dview || (a->has_dview && !view_same(&a->dview, &b->dview))) return 0;
    for (int i = 0; i < a->n && i < 8; i++) {
        if (a->color[i] != b->color[i] || !!a->has_cview[i] != !!b->has_cview[i]) return 0;
        if (a->color[i] && a->has_cview[i] && !view_same(&a->cview[i], &b->cview[i])) return 0;
    }
    return 1;
}
// Game barriers (OP_BARRIER) that came with a pass open: taken inside it (DM_VK_BAR_KEEP), ended it at once, ended it later at a draw that needed it (bar_hazard)
static uint64_t g_bar_in, g_bar_kept, g_bar_late;
// Why a kept barrier's pass ended later (bar_hazard's reasons): the draw wrote memory, read the pool directly, had bindings the walk could not read, sampled a target
// or something that may share its memory. The phone log's split says which one ends kept passes most (whether narrowing the pool case, Erick's da81e0d, is worth it)
enum { BH_NONE, BH_WRITES, BH_POOL, BH_WALK, BH_TEX, BH_N };
static uint64_t g_bar_late_why[BH_N];
void vka_oq_pass_end(void), vka_oq_draw(uint64_t k1, uint64_t k2); int vka_oq_key_wanted(void);   // vka_exec.c "Occlusion queries"
// ---------- Pass-end barriers ----------
// A pass ended with a full barrier (ALL_COMMANDS to ALL_COMMANDS, every write to every read), which on a tiler waits for the whole GPU and flushes the shader write path at
// every pass end, also for the many passes whose draws only read memory and write their attachments. Such a pass now ends with a barrier scoped to what it can have
// written (vka_tex.c vka_attachment_write_barrier_at: the attachment stages, which take in every earlier stage, to everything after), after Erick's Ocarina fork
// (ac09632 / 986c7fa / 5aae4d6 / d7bdee0) for every game. The full barrier stays when a draw of the pass wrote memory (R.swrite: storage buffers or images, raw global
// stores, a geometry shader's claim, draw_writes), with DM_VK_NANSCAN, and at a pass a game barrier ends (vka_rp_end_covers_barrier: that barrier is the game's).
// A barrier the game's OP_BARRIER left inside the pass (R.bar_pending, DM_VK_BAR_KEEP) does not need it: it is taken only while no draw wrote memory, a later writing draw
// sets R.swrite, and the draw bar_hazard ends the pass for needs the pass's reads done (the execution dependency) and its attachment writes visible (the memory scope).
// Invariant (what a scoped end relies on): every transfer, clear or compute command recorded into g_cb is followed, before the next pass ends, by a barrier whose source
// scope includes its stage and its writes (vka_barrier, a dispatch's pending one that the pass's first draw settles, vka_transfer_write_barrier after the inline uniform
// copies, or mesh_barrier for the task/mesh fallback's own buffers); a new path that records one without that makes a later scoped pass end unsafe
// (dm/tools/tests/test_vk_rp_scope.py checks the recording sites). Not ported: Erick's execution-only barrier for a pass that wrote nothing (25c9a68): every pass here
// stores its attachments (storeOp STORE, an attachment write even where no pixel changed, which a tiler's resolve may land late), and that is fixed at vkCmdBeginRendering,
// before the pass's draws are known. DM_VK_RP_SCOPE=0 (live, default 1): the full barrier at every pass end, as before, for an A/B
static uint64_t g_rp_scoped, g_rp_full, g_rp_scoped_kept, g_bar_dedup, g_mesh_guest_bar;
static int g_rp_force_full, g_rp_last_full = 1;
// Pass ends by recording site (vka.h vka_rp_end): an open-addressed table of (file, line) keys, filled lock-free (a site is claimed by compare-and-swap of its key)
#define RPS_N 64
static struct { _Atomic uint64_t key; const char *file; _Atomic uint64_t n; uint64_t n0; } g_rps[RPS_N];
static void rps_count(const char *file, int line) {
    uint64_t k = (uint64_t)(uintptr_t)file * 31 + (uint64_t)line + 1;
    for (unsigned i = 0, h = (unsigned)(k * 0x9E3779B97F4A7C15ull >> 58); i < RPS_N; i++, h = (h + 1) % RPS_N) {
        uint64_t cur = atomic_load(&g_rps[h].key);
        if (!cur) { uint64_t z = 0; if (atomic_compare_exchange_strong(&g_rps[h].key, &z, k)) { g_rps[h].file = file; cur = k; } else cur = z; }
        if (cur == k) { atomic_fetch_add(&g_rps[h].n, 1); return; }
    }
}
static size_t rps_stats(char *b, size_t n, double frames) {   // the busiest sites since the last line, per frame
    int idx[RPS_N], m = 0; uint64_t d[RPS_N];
    for (int i = 0; i < RPS_N; i++) { uint64_t now = atomic_load(&g_rps[i].n); d[i] = now - g_rps[i].n0; g_rps[i].n0 = now; if (d[i] && g_rps[i].file) idx[m++] = i; }
    for (int i = 1; i < m; i++) for (int j = i; j > 0 && d[idx[j]] > d[idx[j - 1]]; j--) { int t = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = t; }
    size_t o = 0;
    for (int i = 0; i < m && i < 10 && o < n; i++) {
        const char *f = g_rps[idx[i]].file, *s = strrchr(f, '/'); if (s) f = s + 1;
        uint64_t line = (atomic_load(&g_rps[idx[i]].key) - 1) - (uint64_t)(uintptr_t)g_rps[idx[i]].file * 31;
        o += (size_t)snprintf(b + o, n - o, "%s%s:%llu %.1f", i ? ", " : "", f, (unsigned long long)line, d[idx[i]] / frames);
    }
    return o > n ? n : o;
}
static void bcrt_flush(int full);   // block-compressed render targets (below)
static uint32_t g_cr_draws, g_cr_ind; static uint64_t g_cr_vs, g_cr_fs;   // the open pass's draws for its breadcrumb (DM_VK_CRUMBS=2, vka_draw)
void vka_rp_end_at(const char *file, int line) {
    if (PC.n) pc_flush();
    if (!R.on) return;
    rps_count(file, line);
    vka_oq_pass_end();   // an occlusion query active in the pass ends inside it
    vk.vkCmdEndRendering(g_cb);
    if (R.df) {   // DM_VK_NDSR_JITTER_LOG=<passes> (diagnostic): the passes with a depth target, what they draw into and how many of their draws moved
        static uint32_t nl, gen; uint32_t g = atomic_load(&vka_env_gen); if (g != gen) { gen = g; nl = 0; }
        if (nl < (uint32_t)VKA_ENV("DM_VK_NDSR_JITTER_LOG", 0)) { nl++;
            char b[160]; size_t o = 0;
            for (uint32_t i = 0; i < R.ncolor && i < 8 && o < sizeof b - 16; i++) o += (size_t)snprintf(b + o, sizeof b - o, " %d", (int)R.cf[i]);
            VLOG("NDSR jitter: frame %llu pass %ux%u, colour formats%s, depth %d serial %llu at %p: %u draws (%u test depth, %u write it, %u EQUAL), %u moved, %u not%s",
                 (unsigned long long)vka_frame(), R.area.extent.width, R.area.extent.height, o ? b : " none", (int)R.df, (unsigned long long)R.dserial, R.dmem, R.ndraw, R.ndt, R.ndw, R.neq,
                 R.jd, R.jn, R.jit ? "" : " (not a scene pass)"); }
    }
    // The pass's writes before whatever reads them next (copies, the present, the next pass's samples), and its reads before whatever writes over them ("Pass-end barriers")
    int full = g_rp_force_full || R.swrite || vka_nan_on() || vka_pscan_on() || !VKA_ENV("DM_VK_RP_SCOPE", 1);
    if (full) { g_rp_full++; vka_barrier(g_cb); }
    else { g_rp_scoped++; if (R.bar_pending) g_rp_scoped_kept++; vka_attachment_write_barrier(g_cb); vka_gbar_pass_end(g_cb); }
    g_rp_last_full = full;
    // The inline updates kept in the pass (vka_exec.c "Inline uniform updates"): copied after that barrier, which orders the pass's in-place reads of their ranges first
    // (Erick's 9f04ea6 copied before it: a write-after-read race; the scoped barrier's source stages take in every stage that reads them); the copies' own transfer barrier
    // publishes them
    if (vka_ub_active()) vka_ub_flush_pass(g_cb);
    bcrt_flush(full);   // block-compressed targets drawn through shadows: their blocks back (bcrt_attach)
    R.on = 0; vka_tex_feedback(NULL, NULL, 0);
    vka_crumb_pass(g_cb, R.area.extent.width, R.area.extent.height, g_cr_draws, g_cr_ind, g_cr_vs, g_cr_fs);   // DM_VK_CRUMBS=2 (with its draws: how many, indirect, the first's shaders)
    g_cr_draws = g_cr_ind = 0; g_cr_vs = g_cr_fs = 0;
    if (vka_nan_on()) vka_nan_pass(g_cb, R.cim, R.clv, R.cl0, R.nci);
    vka_pscan_pass(g_cb, R.cim, R.clv, R.cl0, R.nci);   // (diagnostic: DM_VK_PASSSCAN)
}
static int rp_end_was_full(void) { return g_rp_last_full; }   // the last pass ended with a full barrier (vka_mesh.inc mesh_control)
// A game barrier (OP_BARRIER, not taken inside the pass) that ends the open pass: the pass ends with a full barrier, which is the barrier the game asked for, so the caller
// records no second one (after Erick's 18ae7be / 83a225e / e30c00a, for every game). 1 = covered. Not with DM_VK_NANSCAN (its pass scan records commands after the
// pass's barrier). With a pass open no clear waits (PC is empty), and vka_tex_feedback is the host's; the inline updates kept in the pass (DM_VK_UB_DEFER) are copied
// after the full barrier, so the game's barrier now comes before those copies: they stay ordered for everything after by their own transfer barrier (to ALL_COMMANDS,
// MEMORY_READ / MEMORY_WRITE), and their sources are fresh scratch no earlier work touched. (vka_gbar.c then sees other work after the full barrier, not nothing.)
// DM_VK_BAR_DEDUP=0 (live, default 1): the pass's barrier and the game's full one after it, as before
int vka_rp_end_covers_barrier(void) {
    int covered = R.on && !vka_nan_on() && VKA_ENV("DM_VK_BAR_DEDUP", 1);
    g_rp_force_full = 1; vka_rp_end(); g_rp_force_full = 0;
    if (covered) g_bar_dedup++;
    return covered;
}
// Whether an inline update at [addr, addr + size) can wait for the open pass's end (vka_exec.c "Inline uniform updates", DM_VK_UB_DEFER): 0 = it can, else why not. Not when
// the pass has written memory (a draw's store could come before the update and must not be overwritten by it at the end; also why a later draw that stores into an
// overlapping range ends the pass: ub_hazard), after a game barrier taken in it (DM_VK_BAR_KEEP: the draws after it are checked against what came before, and the
// update would come after), with clears waiting (pc_flush records outside the pass), or over a target's storage, or a target whose storage is not known
static int ub_over_tex(uint64_t addr, uint64_t size, const tex_t *t) {
    if (!t) return 0;
    if (!t->mem || !t->L.size) return 1;
    uint64_t m = (uint64_t)(uintptr_t)t->mem;
    return addr <= m ? m - addr < size : addr - m < t->L.size;
}
int vka_rp_ub_refuse(uint64_t addr, uint64_t size) {
    if (!R.on || !size) return VKA_UBR_CLOSED;
    if (R.swrite) return VKA_UBR_SWRITE;
    if (R.bar_pending) return VKA_UBR_BAR;
    if (PC.n) return VKA_UBR_CLEARS;
    if (R.has_rt) {
        for (int i = 0; i < R.rt.n && i < 8; i++) if (ub_over_tex(addr, size, R.rt.color[i])) return VKA_UBR_TARGET;
        if (ub_over_tex(addr, size, R.rt.depth)) return VKA_UBR_TARGET;
    }
    return VKA_UBR_OK;
}
static void rt_range(const vka_img *im, const view_t *v, int has_v, uint32_t *lv, uint32_t *l0, uint32_t *nl);
// Block-compressed textures as render targets. A GPU block encoder (agl's BC4 encoder; Ocarina of Time fills a 64x64x64 BC4 volume one depth plane a pass) draws into
// a BC texture through a view in an uncompressed format of the block's size (RGBA16UI for BC4's 8-byte blocks), one texel per 4x4 block: on the Switch the view's texels are
// the texture's blocks. Vulkan attaches no compressed image, so such a pass draws into an uncompressed shadow of blocks x blocks in the view's format (a texture of the
// replay's own, one per format, size and layer count), filled from the texture's level (or its layers, or a 3D texture's depth planes) by a copy before the pass and copied
// back after it (vkCmdCopyImage between size-compatible formats: a texel of one is a block of the other). Only levels whose size is a whole number of blocks; others are
// not drawn into, as before, logged. DM_VK_BC_RT=0: none (the earlier behaviour). Ported from upstream Banana Native (eden/v0.3.42): Splatoon Raiders' run-time BC4 / BC5
// textures (the player's arms and legs, the Yes / No bubbles' labels: docs/reference/rendering.md) were left empty
static int bc_fmt(const vka_fmt *f) { return f->bw > 1 || f->bh > 1; }   // (vka_tex.c compressed)
static struct { int fmt; uint32_t w, h, nl; tex_t t; } g_bcsh[16]; static int g_nbcsh;   // (the recording thread only)
static vka_img *bcrt_shadow(int fmt, uint32_t w, uint32_t h, uint32_t nl) {
    int k = 0; while (k < g_nbcsh && !(g_bcsh[k].fmt == fmt && g_bcsh[k].w == w && g_bcsh[k].h == h && g_bcsh[k].nl == nl)) k++;
    if (k == g_nbcsh) {
        if (k == 16) { VRED_ONCE("block-compressed render targets: more than 16 shadow shapes: the rest are not drawn into"); return NULL; }
        tex_t *t = &g_bcsh[k].t; memset(t, 0, sizeof *t);
        t->d.target = nl > 1 ? NVN_TEXTURE_TARGET_2D_ARRAY : NVN_TEXTURE_TARGET_2D; t->d.format = (uint32_t)fmt; t->d.width = w; t->d.height = h; t->d.depth = nl; t->d.levels = 1;
        nvn_tex_layout(&t->d, &t->L); t->serial = nvn_new_serial();
        g_bcsh[k].fmt = fmt; g_bcsh[k].w = w; g_bcsh[k].h = h; g_bcsh[k].nl = nl; g_nbcsh++;
        VLOG("block-compressed render target: a shadow of %ux%u x%u in NVN format %#x (serial %llu)", w, h, nl, (unsigned)fmt, (unsigned long long)t->serial);
    }
    return vka_tex_get(&g_bcsh[k].t, g_cb);   // (looked up each time: the image may have been let go and made again)
}
static VkImageCopy bcrt_region(const vka_img *im, uint32_t lv, uint32_t l0, uint32_t nl, uint32_t bw, uint32_t bh, int back) {
    int is3d = im->d.target == NVN_TEXTURE_TARGET_3D;
    VkImageSubresourceLayers bc = {VK_IMAGE_ASPECT_COLOR_BIT, lv, is3d ? 0 : l0, is3d ? 1 : nl}, sh = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, nl};
    VkOffset3D bo = {0, 0, is3d ? (int32_t)l0 : 0}, so = {0, 0, 0};
    // The extent is in the source's texels: the compressed level's size copying in, the shadow's blocks copying back; a 3D texture's depth planes are the shadow's layers
    VkExtent3D ex = back ? (VkExtent3D){bw, bh, is3d ? nl : 1} : (VkExtent3D){bw * 4, bh * 4, is3d ? nl : 1};
    return back ? (VkImageCopy){sh, so, bc, bo, ex} : (VkImageCopy){bc, bo, sh, so, ex};
}
// The shadow's view for colour target i of a pass, or VK_NULL_HANDLE (not this case, or it cannot: logged); *f the view's format, *shp the shadow
static VkImageView bcrt_attach(const p_set_rt *rt, int i, vka_img *im, const vka_fmt *f, uint32_t *w, uint32_t *h, uint32_t *nlo, vka_img **shp) {
    if (!VKA_ENV("DM_VK_BC_RT", 1) || !(rt->has_cview[i] && rt->cview[i].set_format) || !bc_fmt(&im->f) || f->kind >= 3 || bc_fmt(f) || f->bpb != im->f.bpb) return VK_NULL_HANDLE;
    uint32_t lv, l0, nl; rt_range(im, &rt->cview[i], rt->has_cview[i], &lv, &l0, &nl);
    if (lv >= im->levels || !nl || R.nbc == 8) return VK_NULL_HANDLE;
    uint32_t mw = im->w >> lv ? im->w >> lv : 1, mh = im->h >> lv ? im->h >> lv : 1;
    if (mw % im->f.bw || mh % im->f.bh) { VRED_ONCE("block-compressed render target %ux%u (level %u) is not a whole number of blocks: not drawn into", mw, mh, lv); return VK_NULL_HANDLE; }
    uint32_t bw = mw / im->f.bw, bh = mh / im->f.bh;
    vka_img *sh = bcrt_shadow(rt->cview[i].format, bw, bh, nl);
    if (!sh || !(sh->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) { VRED_ONCE("block-compressed render target: no shadow image of NVN format %#x: not drawn into", rt->cview[i].format); return VK_NULL_HANDLE; }
    vka_tex_own(im, g_cb); vka_tex_own(sh, g_cb);
    VkImageView v = vka_view(sh, f->view, nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, nl, NULL);
    if (!v) return VK_NULL_HANDLE;
    VkImageCopy rc = bcrt_region(im, lv, l0, nl, bw, bh, 0);   // what the texture holds, for a pass that loads it or covers only part of it
    vka_barrier(g_cb); vk.vkCmdCopyImage(g_cb, im->img, VK_IMAGE_LAYOUT_GENERAL, sh->img, VK_IMAGE_LAYOUT_GENERAL, 1, &rc); vka_barrier(g_cb);
    R.bc[R.nbc].im = im; R.bc[R.nbc].sh = sh; R.bc[R.nbc].lv = lv; R.bc[R.nbc].l0 = l0; R.bc[R.nbc].nl = nl; R.bc[R.nbc].bw = bw; R.bc[R.nbc++].bh = bh;
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("block-compressed render target: texture serial %llu (NVN format %#x, %ux%u level %u, layers or planes %u+%u) drawn through a %ux%u shadow in NVN format %#x",
        (unsigned long long)im->serial, im->d.format, mw, mh, lv, l0, nl, bw, bh, rt->cview[i].format);
    *w = bw; *h = bh; *nlo = nl; *shp = sh;
    return v;
}
static void bcrt_flush(int full) {   // the shadows' blocks into their textures (after the pass's barrier; a scoped one is made full first, so the copies see the draws)
    if (!R.nbc) return;
    if (!full) vka_barrier(g_cb);
    for (int k = 0; k < R.nbc; k++) {
        VkImageCopy rc = bcrt_region(R.bc[k].im, R.bc[k].lv, R.bc[k].l0, R.bc[k].nl, R.bc[k].bw, R.bc[k].bh, 1);
        vk.vkCmdCopyImage(g_cb, R.bc[k].sh->img, VK_IMAGE_LAYOUT_GENERAL, R.bc[k].im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &rc);
        vka_img_written(R.bc[k].im);
    }
    R.nbc = 0; vka_barrier(g_cb);
}
static void rt_range(const vka_img *im, const view_t *v, int has_v, uint32_t *lv, uint32_t *l0, uint32_t *nl) {
    *lv = has_v && v->set_levels ? v->base_level : 0;
    *l0 = has_v && v->set_layers ? v->min_layer : 0;
    if (!vka_img_lv(im, lv)) { *lv = im->levels; *nl = 0; return; }   // a level the image leaves out (a sparse texture's unmapped levels)
    uint32_t all = vka_img_slices(im, *lv);
    *nl = has_v && v->set_layers && v->nlayers ? v->nlayers : all - (*l0 < all ? *l0 : 0);
    if (*l0 + *nl > all) *nl = *l0 < all ? all - *l0 : 0;
}
// Opens the pass over the bound targets: 0 = it cannot (no target can be an attachment), logged
static int rp_begin(const p_set_rt *rt, int has_rt, const vka_dstate *d) {
    if (R.on && R.dnone && d->ds.dt && d->ds.dw) { g_dnone_splits++; vka_rp_end(); }   // a depth write in a pass whose depth is not stored ("Depth the pass only reads")
    uint64_t srk = V.fsr_att ? vka_vrs_key(d) : 0;
    if (R.on && R.srate != srk) vka_rp_end();   // a pass is of one shading rate state (vka_vrs.c)
    if (R.on) { if (!g_pass_keep || rt_same(rt, has_rt, &R.rt, R.has_rt)) return 1; vka_rp_end(); }   // a new SET_RT of other targets ends the pass at its first draw (exec does not)
    if (PC.n && !rt_same(rt, has_rt, &PC.rt, 1)) pc_flush();                             // clears of other targets: done before
    VkRenderingAttachmentInfo ca[8], da = {0}, sa; uint32_t w = UINT32_MAX, h = UINT32_MAX, layers = UINT32_MAX, samples = 0;
    vka_img *fb_im[9]; uint32_t fb_lv[9]; int nfb = 0;   // the attachments' images and levels (vka_tex_feedback)
    memset(&R, 0, sizeof R);
    if (has_rt) R.rt = *rt; R.has_rt = has_rt; R.srate = srk;
    int n = has_rt ? (rt->n < 8 ? rt->n : 8) : 0;
    for (int i = 0; i < n; i++) {
        ca[i] = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        R.cf[i] = VK_FORMAT_UNDEFINED;
        const tex_t *t = rt->color[i]; if (!t) continue;
        vka_img *im = vka_tex_get(t, g_cb); vka_fmt f;
        if (!im || !vka_fmt_of(rt->has_cview[i] && rt->cview[i].set_format ? rt->cview[i].format : t->d.format, &f)) continue;
        if (!(im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || f.kind >= 3) {
            uint32_t bw, bh, bnl; vka_img *sh = NULL; VkImageView bv = f.kind < 3 ? bcrt_attach(rt, i, im, &f, &bw, &bh, &bnl, &sh) : VK_NULL_HANDLE;
            if (bv) {   // a block-compressed texture drawn into through an uncompressed view: its shadow (bcrt_attach)
                ca[i].imageView = bv; R.cf[i] = f.view; R.ckind[i] = f.kind; samples = 1; fb_im[nfb] = sh; fb_lv[nfb++] = 0;
                R.cnl[i] = bnl; R.cext[i] = (VkExtent2D){bw, bh};
                if (bw < w) w = bw; if (bh < h) h = bh; if (bnl < layers) layers = bnl;
                continue;
            }
            VRED_ONCE("colour target %d (format %#x) cannot be a Vulkan colour attachment: not drawn into", i, t->d.format); continue; }
        if (im->depth > 1 && !(im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) continue;   // its slices are drawn into through 2D-array views (img_create)
        uint32_t lv, l0, nl; rt_range(im, &rt->cview[i], rt->has_cview[i], &lv, &l0, &nl);
        if (lv >= im->levels || !nl) continue;
        if (samples && im->samples != samples) { VRED_ONCE("colour targets of different sample counts"); continue; }
        vka_tex_own(im, g_cb);   // (a zero-shared image gets memory of its own before it is drawn into: no pass is open here)
        vka_tex_sync_overlap(im, g_cb);
        VkImageView v = vka_view(im, f.view, nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, lv, 1, l0, nl, NULL);
        if (!v) continue;
        ca[i].imageView = v; R.cf[i] = f.view; R.ckind[i] = f.kind; samples = im->samples; fb_im[nfb] = im; fb_lv[nfb++] = lv;
        R.cim[R.nci] = im; R.clv[R.nci] = lv; R.cl0[R.nci++] = l0;
        uint32_t lw = im->w >> lv ? im->w >> lv : 1, lh = im->h >> lv ? im->h >> lv : 1;
        R.cnl[i] = nl; R.cext[i] = (VkExtent2D){lw, lh};
        if (lw < w) w = lw; if (lh < h) h = lh; if (nl < layers) layers = nl;
        vka_img_written(im);
    }
    R.ncolor = (uint32_t)n;
    VkRenderingAttachmentInfo *dp = NULL, *sp = NULL;
    if (has_rt && rt->depth) {
        vka_img *im = vka_tex_get(rt->depth, g_cb);
        if (im && im->f.kind >= 3 && (im->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) && (!samples || im->samples == samples)) {
            uint32_t lv, l0, nl; rt_range(im, &rt->dview, rt->has_dview, &lv, &l0, &nl);
            if (lv < im->levels && nl) { vka_tex_own(im, g_cb); vka_tex_sync_overlap(im, g_cb); }
            VkImageView v = lv < im->levels && nl ? vka_view(im, im->f.vk, nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, im->aspect, lv, 1, l0, nl, NULL) : VK_NULL_HANDLE;
            if (v) {
                da = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = v, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
                if (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) { dp = &da; R.df = im->f.vk; R.dserial = im->serial; R.dmem = rt->depth->mem;
                    if (im->f.vk == VK_FORMAT_D32_SFLOAT || im->f.vk == VK_FORMAT_D32_SFLOAT_S8_UINT) { R.jit = vka_ndsr_jitter(im->w >> lv ? im->w >> lv : 1, im->h >> lv ? im->h >> lv : 1, R.jxy); R.scan = vka_ndsr_scan_pass(im->w >> lv ? im->w >> lv : 1, im->h >> lv ? im->h >> lv : 1); } }
                if (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) { sp = &da; R.sf = im->f.vk; }
                samples = im->samples; fb_im[nfb] = im; fb_lv[nfb++] = lv;
                uint32_t lw = im->w >> lv ? im->w >> lv : 1, lh = im->h >> lv ? im->h >> lv : 1;
                R.dnl = nl; R.dext = (VkExtent2D){lw, lh};
                if (lw < w) w = lw; if (lh < h) h = lh; if (nl < layers) layers = nl;
                vka_img_written(im);
            }
        } else if (im) VRED_ONCE("depth target (format %#x) cannot be a Vulkan depth attachment: drawn without depth", rt->depth->d.format);
    }
    if (w == UINT32_MAX) {   // no attachment at all (rasterizer discard, or targets Vulkan cannot take): the viewport's size, for side effects
        if (!d->has_vp) { VRED_ONCE("a draw with no render target and no viewport: skipped"); return 0; }
        w = (uint32_t)fabsf(d->vp[0][2]); h = (uint32_t)fabsf(d->vp[0][3]); if (!w) w = 1; if (!h) h = 1; layers = 1;
    }
    R.area = (VkRect2D){{0, 0}, {w, h}}; R.layers = layers; R.samples = samples ? samples : 1;
    // The pending clears of these targets (PC): loadOp CLEAR when one covers its attachment and the attachment is the render area, else vkCmdClearAttachments once the pass
    // begins when the rectangle is inside the render area and the attachment has the pass's layers, else outside before it begins
    int nlate = 0; vka_pclear *late[NPC];
    sa = da;
    for (int k = 0; k < PC.n; k++) {
        vka_pclear *c = &PC.c[k]; int ci = c->ci;
        int att = ci >= 0 ? ci < n && ca[ci].imageView && R.cnl[ci] == layers && R.cnl[ci] == c->nl
                          : R.dnl == layers && R.dnl == c->nl && (!(c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) || dp) && (!(c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) || sp);
        VkExtent2D e = ci >= 0 ? (ci < 8 ? R.cext[ci] : (VkExtent2D){0, 0}) : R.dext;
        int whole = att && !c->rc.offset.x && !c->rc.offset.y && c->rc.extent.width == w && c->rc.extent.height == h && e.width == w && e.height == h;
        int inarea = att && (uint32_t)c->rc.offset.x + c->rc.extent.width <= w && (uint32_t)c->rc.offset.y + c->rc.extent.height <= h;
        if (whole && !nlate) {   // (after a late one it would come first: late too)
            if (ci >= 0) { ca[ci].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ca[ci].clearValue = c->in; }
            else { if (c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) { da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; da.clearValue.depthStencil.depth = c->in.depthStencil.depth; }
                   if (c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) { sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; sa.clearValue.depthStencil.stencil = c->in.depthStencil.stencil; } }
        } else if (inarea) late[nlate++] = c;
        else vka_clear_outside(c);
    }
    if (sp) sp = &sa;
    #undef INAREA
    #undef WHOLE
    if (dp && !sp && da.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD && !(d->ds.dt && d->ds.dw) && !vka_nan_on() && VKA_ENV("DM_VK_DEPTH_NONE", 1)) {   // "Depth the pass only reads"
        int clear = 0; for (int k = 0; k < nlate; k++) if (late[k]->ci < 0) clear = 1;
        if (!clear) { da.storeOp = VK_ATTACHMENT_STORE_OP_NONE; R.dnone = 1; g_dnone_passes++; }
    }
    vka_tex_feedback(fb_im, fb_lv, nfb);
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = R.area, .layerCount = layers, .colorAttachmentCount = (uint32_t)n, .pColorAttachments = ca,
                          .pDepthAttachment = dp, .pStencilAttachment = sp};
    if (layers > 8 && V.driver_id == VK_DRIVER_ID_ARM_PROPRIETARY) {   // (diagnostic) Arm's driver drops a primitive whose layer from a vertex shader is 8 or more (DroidPlay Core a72a85c5)
        static int n; if (n < 4) { n++; VRED("a pass of %u layers (%ux%u) on Arm's driver: a vertex shader's layer of 8 or more is dropped there, a geometry shader's is not; such draws are not split by 8 layers here (open)", layers, w, h); }
    }
    if (vka_gp_active) {   // DM_VK_GPUPROF: what the pass is, for the step it ends
        char b[96]; size_t bn = (size_t)snprintf(b, sizeof b, "%ux%ux%u", w, h, layers);
        for (int i = 0; i < n && bn < sizeof b; i++) if (ca[i].imageView) bn += (size_t)snprintf(b + bn, sizeof b - bn, " c%d:%d%s", i, R.cf[i], ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? "C" : "");
        if (dp || sp) snprintf(b + bn, bn < sizeof b ? sizeof b - bn : 0, " d:%d%s", R.df ? R.df : R.sf, (dp ? dp : sp)->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? "C" : "");
        vka_gp_pass(b);
    }
    VkRenderingFragmentShadingRateAttachmentInfoKHR sri = {VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .shadingRateAttachmentTexelSize = {V.fsr_texel, V.fsr_texel}};
    if (srk && layers == 1 && R.samples == 1 && (sri.imageView = vka_vrs_view(d, g_cb, w, h))) ri.pNext = &sri;
    vk.vkCmdBeginRendering(g_cb, &ri);
    if (vka_gp_active) vka_gp_pass_begun(g_cb);   // (DM_VK_GPUPROF_DRAWS: the pass's draws timed one by one)
    R.on = 1; vka_n_rp++;
    if (g_dyn_filter == 2) vka_dyn_invalidate();   // DM_VK_DYN_FILTER=2: the dynamic state set again at each pass (bisect)
    else if (VKA_ENV("DM_VK_DS_PASS", 1)) ds_forget();   // the depth / stencil state set again in each pass (ds_forget)
    for (int k = 0; k < nlate; k++) { VkClearAttachment c = {late[k]->asp, late[k]->ci >= 0 ? (uint32_t)late[k]->ci : 0, late[k]->in}; VkClearRect cr = {late[k]->rc, 0, layers}; vk.vkCmdClearAttachments(g_cb, 1, &c, 1, &cr); }
    PC.n = 0;
    return 1;
}
int vka_pass_keep(void) { return g_pass_keep; }
// A game barrier (nvnCommandBufferBarrier) with a draw pass open. NVN orders the work before it against the work after it (ORDER_PRIMITIVES / ORDER_FRAGMENTS, the cache
// invalidations); the replay used to end the pass there and record a full barrier, so every barrier between draws into the same targets cost a pass end, a store and a
// load of every attachment on a tiler (the next draw reopens it with LOAD). Inside a pass Vulkan already keeps the attachment writes of draws in rasterization order, so
// what a barrier between two draws of one pass can order is: memory the earlier draws wrote with shader stores (the pass then ends at once, as nvn_mtl.m's OP_BARRIER
// does for a pass with shader writes), and an attachment of the pass that a later draw samples (a feedback read: the pass ends before that draw, bar_hazard). Everything
// else the draws read was written before the pass began, behind the barrier that ended what wrote it. DM_VK_BAR_KEEP=1 takes such barriers inside the pass. Why that is
// correct for every game: Vulkan keeps a pass's attachment writes in rasterization order; bar_hazard ends the pass at the first later draw that writes memory, reads the
// pool directly, has bindings the walk could not read, or samples a target or what may share its memory (vka_tex_id_in_pass, alias-aware since b6a3bfb); a barrier is
// kept only while no draw of the pass wrote memory (R.swrite); every op that records GPU work outside the pass ends it first (vka_exec.c: dispatches, copies, clears of
// other targets, inline updates not kept in it), and the sync records the pass stays open across (events, counters, fences, waits) record no memory access of their own
// that the barrier would order, so whatever comes after the pass is ordered after all of its draws by vka_rp_end's barrier: the kept barrier is put off to the pass end,
// never dropped. Banana Native has
// shipped it on since v0.2.0 (eden/v0.3.11 vka_draw.c). Live, default 1 since 2026-11-13 (was 0; the phone A/B is open: docs/reference/rendering.md); the counts and
// why kept passes ended later are in the replay statistics line either way
int vka_rp_game_barrier(uint32_t bits) {
    (void)bits;
    if (!R.on) return 0;
    g_bar_in++;
    if (R.swrite || !VKA_ENV("DM_VK_BAR_KEEP", 1)) return 0;
    R.bar_pending = 1; g_bar_kept++;
    return 1;
}
void vka_rp_bar_stats(char *b, size_t n, double frames) {
    static uint64_t i0, k0, l0, s0, f0, sk0, dd0, mg0, w0[BH_N];
    size_t o = 0; if (n) b[0] = 0;
    if (frames > 0 && g_bar_in != i0)
        o += (size_t)snprintf(b, n, "game barriers inside a draw pass per frame: %.1f, %.1f taken inside it (DM_VK_BAR_KEEP), %.1f of those ended it later at a draw (%.1f writing memory, "
                              "%.1f reading the pool directly, %.1f with bindings not walked, %.1f sampling a target or what may share its memory)",
                              (g_bar_in - i0) / frames, (g_bar_kept - k0) / frames, (g_bar_late - l0) / frames, (g_bar_late_why[BH_WRITES] - w0[BH_WRITES]) / frames,
                              (g_bar_late_why[BH_POOL] - w0[BH_POOL]) / frames, (g_bar_late_why[BH_WALK] - w0[BH_WALK]) / frames, (g_bar_late_why[BH_TEX] - w0[BH_TEX]) / frames);
    if (o > n) o = n;   // (snprintf returns what it would have written)
    memcpy(w0, g_bar_late_why, sizeof w0);
    if (frames > 0 && (g_rp_scoped != s0 || g_rp_full != f0 || g_bar_dedup != dd0 || g_mesh_guest_bar != mg0) && o < n)   // "Pass-end barriers"
        snprintf(b + o, n - o, "%spass ends per frame: %.1f attachment-scoped (%.1f with a kept game barrier), %.1f full (DM_VK_RP_SCOPE); full barriers saved after a pass-ending game barrier %.1f (DM_VK_BAR_DEDUP); task/mesh fallback batch barriers widened to full for guest writes %.1f",
                 o ? "; " : "", (g_rp_scoped - s0) / frames, (g_rp_scoped_kept - sk0) / frames, (g_rp_full - f0) / frames, (g_bar_dedup - dd0) / frames, (g_mesh_guest_bar - mg0) / frames);
    i0 = g_bar_in; k0 = g_bar_kept; l0 = g_bar_late; s0 = g_rp_scoped; f0 = g_rp_full; sk0 = g_rp_scoped_kept; dd0 = g_bar_dedup; mg0 = g_mesh_guest_bar;
    static uint64_t dn0, ds0;   // "Depth the pass only reads"
    if (frames > 0 && (g_dnone_passes != dn0 || g_dnone_splits != ds0) && (o = strlen(b)) + 40 < n)
        snprintf(b + o, n - o, "%spasses with their depth not stored per frame: %.1f, %.1f ended early by a depth write or clear (DM_VK_DEPTH_NONE)", o ? "; " : "",
                 (g_dnone_passes - dn0) / frames, (g_dnone_splits - ds0) / frames);
    dn0 = g_dnone_passes; ds0 = g_dnone_splits;
    if (frames > 0) {   // which recording sites ended the passes (vka.h vka_rp_end)
        o = strlen(b);
        if (o + 40 < n) { size_t h = (size_t)snprintf(b + o, n - o, "%spass ends by site per frame: ", o ? "; " : ""); size_t r = rps_stats(b + o + h, n - o - h, frames); if (!r) b[o] = 0; }
    }
}
int vka_rp_is_open(void) { return R.on; }
int vka_rp_open_for(const p_set_rt *rt, int has_rt) { return R.on && rt_same(rt, has_rt, &R.rt, R.has_rt); }
// The draw about to come may start a new part of the submission: no pass is open over its targets and no clear waits for them (an open pass over other targets ends at it anyway)
int vka_rp_split_ok(const p_set_rt *rt, int has_rt) { return R.on ? !rt_same(rt, has_rt, &R.rt, R.has_rt) : PC.n ? has_rt && !rt_same(rt, has_rt, &PC.rt, 1) : 1; }
void vka_draw_cb_switch(VkCommandBuffer cb) { g_cb = cb; vka_dyn_invalidate(); }   // the submission goes on in another command buffer (vka_exec.c chunk): its bound state is gone
// Before a clear of these targets records anything (vka_tex_get may record a first upload): a pass over other targets ends, pending clears of other targets are done
void vka_rp_prep_clear(const p_set_rt *rt, int has_rt) {
    if (R.on) { if (!rt_same(rt, has_rt, &R.rt, R.has_rt)) vka_rp_end(); }
    else if (PC.n && !rt_same(rt, has_rt, &PC.rt, 1)) pc_flush();
}
// A clear of one of the bound targets (colour index ci, or depth / stencil when ci < 0) inside the render pass: an open pass over the same targets takes it as
// vkCmdClearAttachments (rasterization-ordered with its draws), a closed one opens over them with it (loadOp CLEAR). 0 = not here: the caller ends the pass and clears outside.
// rc is in the attachment's level (the scissored part), nl the layers the clear names: they must be the attachment's own, within the render area
int vka_rp_clear(const p_set_rt *rt, int has_rt, const vka_dstate *d, const vka_pclear *c) {
    (void)d;
    if (!g_cb || !has_rt || !draws_on()) return 0;
    if (R.on && !rt_same(rt, has_rt, &R.rt, R.has_rt)) return 0;
    if (!R.on) {
        if (PC.n && (!rt_same(rt, has_rt, &PC.rt, 1) || PC.n == NPC)) pc_flush();
        if (!PC.n) PC.rt = *rt;
        PC.c[PC.n++] = *c;
        return 1;
    }
    int ci = c->ci; uint32_t nl = c->nl; VkRect2D rc = c->rc;
    if (ci < 0 && R.dnone) { g_dnone_splits++; return 0; }   // its depth is not stored ("Depth the pass only reads"): the clear is done outside, after the pass ends
    if (ci >= 0 ? ci >= 8 || !R.cf[ci] || R.cnl[ci] != nl || nl != R.layers : ((c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) && !R.df) || ((c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) && !R.sf) || R.dnl != nl || nl != R.layers) return 0;
    if ((uint32_t)rc.offset.x + rc.extent.width > R.area.extent.width || (uint32_t)rc.offset.y + rc.extent.height > R.area.extent.height) return 0;
    VkClearAttachment ca = {c->asp, ci >= 0 ? (uint32_t)ci : 0, c->in}; VkClearRect cr = {rc, 0, nl};
    vk.vkCmdClearAttachments(g_cb, 1, &ca, 1, &cr);
    return 1;
}

// ---------- Formats and fixed-function mappings ----------
// NVN vertex formats 0x01-0x30: four rows (1-4 components) of {UNORM8, SNORM8, UINT8, SINT8, FLOAT16, UNORM16, SNORM16, UINT16, SINT16, FLOAT32, UINT32, SINT32}
#define VF(n, s) VK_FORMAT_##n##_##s
static const VkFormat VROW[4][12] = {
    {VF(R8, UNORM), VF(R8, SNORM), VF(R8, UINT), VF(R8, SINT), VF(R16, SFLOAT), VF(R16, UNORM), VF(R16, SNORM), VF(R16, UINT), VF(R16, SINT), VF(R32, SFLOAT), VF(R32, UINT), VF(R32, SINT)},
    {VF(R8G8, UNORM), VF(R8G8, SNORM), VF(R8G8, UINT), VF(R8G8, SINT), VF(R16G16, SFLOAT), VF(R16G16, UNORM), VF(R16G16, SNORM), VF(R16G16, UINT), VF(R16G16, SINT), VF(R32G32, SFLOAT), VF(R32G32, UINT), VF(R32G32, SINT)},
    {VF(R8G8B8, UNORM), VF(R8G8B8, SNORM), VF(R8G8B8, UINT), VF(R8G8B8, SINT), VF(R16G16B16, SFLOAT), VF(R16G16B16, UNORM), VF(R16G16B16, SNORM), VF(R16G16B16, UINT), VF(R16G16B16, SINT), VF(R32G32B32, SFLOAT), VF(R32G32B32, UINT), VF(R32G32B32, SINT)},
    {VF(R8G8B8A8, UNORM), VF(R8G8B8A8, SNORM), VF(R8G8B8A8, UINT), VF(R8G8B8A8, SINT), VF(R16G16B16A16, SFLOAT), VF(R16G16B16A16, UNORM), VF(R16G16B16A16, SNORM), VF(R16G16B16A16, UINT), VF(R16G16B16A16, SINT), VF(R32G32B32A32, SFLOAT), VF(R32G32B32A32, UINT), VF(R32G32B32A32, SINT)},
};
static const VkFormat VSCALED[4][2][2] = {   // [components][8 / 16 bits][unsigned / signed]
    {{VF(R8, USCALED), VF(R8, SSCALED)}, {VF(R16, USCALED), VF(R16, SSCALED)}}, {{VF(R8G8, USCALED), VF(R8G8, SSCALED)}, {VF(R16G16, USCALED), VF(R16G16, SSCALED)}},
    {{VF(R8G8B8, USCALED), VF(R8G8B8, SSCALED)}, {VF(R16G16B16, USCALED), VF(R16G16B16, SSCALED)}}, {{VF(R8G8B8A8, USCALED), VF(R8G8B8A8, SSCALED)}, {VF(R16G16B16A16, USCALED), VF(R16G16B16A16, SSCALED)}}};
#undef VF
// The Vulkan format for NVN vertex format f whose shader input has class want (DMSH_VK_TYPE_*): the format's own when its class matches, else the same layout in that class
// (Vulkan wants the classes equal). An integer format into a float input keeps its own format and *retype says the input's class must change (DMSH_VK_TYPE_SINT / UINT):
// Maxwell's fetch puts the integer's bits in the register the shader bit-casts, so the vertex module is rewritten to declare that input as an integer vector (vka_spvpatch.c).
// VK_FORMAT_UNDEFINED = not mapped
static VkFormat vin_format(int f, int want, int *changed, int *retype) {
    *changed = 0; *retype = 0;
    int n = 0, col = -1;   // row (components) and column of VROW, or a scaled / packed format
    if (f >= 0x01 && f <= 0x30) { n = (f - 1) / 12 + 1; col = (f - 1) % 12; }
    else if (f >= 0x51 && f <= 0x68) {   // integers read as floats (nvn_mtl.m vconv_i2f): USCALED / SSCALED, none for 32 bits
        int i = (f - 0x51) >> 1, sg = (f - 0x51) & 1, bits = 8 << (i % 3); n = i / 3 + 1;
        if (bits < 32 && want == DMSH_VK_TYPE_FLOAT) return VSCALED[n - 1][bits == 16][sg];
        col = bits == 8 ? 2 + sg : bits == 16 ? 7 + sg : 10 + sg; *changed = want == DMSH_VK_TYPE_FLOAT;
        if (want == DMSH_VK_TYPE_FLOAT) return VROW[n - 1][col];
    } else {
        VkFormat p = f == 0x3D ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : f == 0x69 ? VK_FORMAT_A2B10G10R10_SNORM_PACK32 : f == 0x3F ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : f == 0x9A ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_UNDEFINED;
        if (p && want != DMSH_VK_TYPE_FLOAT) { *changed = 1; return want == DMSH_VK_TYPE_UINT ? VK_FORMAT_R32_UINT : VK_FORMAT_R32_SINT; }
        return p;
    }
    static const int8_t cls[12] = {0, 0, 2, 1, 0, 0, 0, 2, 1, 0, 2, 1};   // DMSH_VK_TYPE_* of each column
    if (cls[col] == want) return VROW[n - 1][col];
    if (want == DMSH_VK_TYPE_FLOAT && retype) { *retype = cls[col]; return VROW[n - 1][col]; }
    *changed = 1;
    int bits = col < 4 ? 8 : col < 9 ? 16 : 32, sg = col == 1 || col == 3 || col == 6 || col == 8 || col == 11;
    if (want == DMSH_VK_TYPE_FLOAT) return bits < 32 ? VSCALED[n - 1][bits == 16][sg] : VROW[n - 1][9];
    int base = bits == 8 ? 2 : bits == 16 ? 7 : 10;   // the integer of the same width, in the class asked
    return VROW[n - 1][base + (want == DMSH_VK_TYPE_SINT)];
}
static VkBlendFactor bfac(int f) {
    switch (f) {
    case NVN_BLEND_FUNC_ZERO: return VK_BLEND_FACTOR_ZERO; case NVN_BLEND_FUNC_ONE: return VK_BLEND_FACTOR_ONE;
    case NVN_BLEND_FUNC_SRC_COLOR: return VK_BLEND_FACTOR_SRC_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case NVN_BLEND_FUNC_SRC_ALPHA: return VK_BLEND_FACTOR_SRC_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case NVN_BLEND_FUNC_DST_ALPHA: return VK_BLEND_FACTOR_DST_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case NVN_BLEND_FUNC_DST_COLOR: return VK_BLEND_FACTOR_DST_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_DST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case NVN_BLEND_FUNC_SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case NVN_BLEND_FUNC_SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case NVN_BLEND_FUNC_SRC1_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case NVN_BLEND_FUNC_CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case NVN_BLEND_FUNC_CONSTANT_ALPHA: return VK_BLEND_FACTOR_CONSTANT_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_CONSTANT_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    }
    return VK_BLEND_FACTOR_ONE;
}
static VkBlendOp bop(int e) { return e >= 1 && e <= 5 ? (VkBlendOp)(e - 1) : VK_BLEND_OP_ADD; }
static int is_src1(int f) { return f >= NVN_BLEND_FUNC_SRC1_COLOR && f <= NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA; }
static int zero_src1(int f) { return f == NVN_BLEND_FUNC_SRC1_COLOR || f == NVN_BLEND_FUNC_SRC1_ALPHA ? NVN_BLEND_FUNC_ZERO : f == NVN_BLEND_FUNC_ONE_MINUS_SRC1_COLOR || f == NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA ? NVN_BLEND_FUNC_ONE : f; }
// An advanced blend mode as fixed-function factors where one exists (nvn_mtl.m adv_blend: the Porter-Duff modes with uncorrelated overlap)
static blend_st adv_blend(blend_st b) {
    if (!b.adv) return b;
    enum { Z = NVN_BLEND_FUNC_ZERO, O = NVN_BLEND_FUNC_ONE, SA = NVN_BLEND_FUNC_SRC_ALPHA, ISA = NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA, DA = NVN_BLEND_FUNC_DST_ALPHA, IDA = NVN_BLEND_FUNC_ONE_MINUS_DST_ALPHA };
    static const uint8_t pd[][4] = {
        [NVN_BLEND_ADVANCED_MODE_ZERO] = {Z, Z, Z, Z},        [NVN_BLEND_ADVANCED_MODE_SRC] = {O, Z, O, Z},           [NVN_BLEND_ADVANCED_MODE_DST] = {Z, O, Z, O},
        [NVN_BLEND_ADVANCED_MODE_SRC_OVER] = {O, ISA, O, ISA}, [NVN_BLEND_ADVANCED_MODE_DST_OVER] = {IDA, O, IDA, O},
        [NVN_BLEND_ADVANCED_MODE_SRC_IN] = {DA, Z, DA, Z},     [NVN_BLEND_ADVANCED_MODE_DST_IN] = {Z, SA, Z, SA},
        [NVN_BLEND_ADVANCED_MODE_SRC_OUT] = {IDA, Z, IDA, Z},  [NVN_BLEND_ADVANCED_MODE_DST_OUT] = {Z, ISA, Z, ISA},
        [NVN_BLEND_ADVANCED_MODE_SRC_ATOP] = {DA, ISA, Z, O},  [NVN_BLEND_ADVANCED_MODE_DST_ATOP] = {IDA, SA, O, Z},
        [NVN_BLEND_ADVANCED_MODE_XOR] = {IDA, ISA, IDA, ISA},  [NVN_BLEND_ADVANCED_MODE_PLUS] = {O, O, O, O},
        [NVN_BLEND_ADVANCED_MODE_PLUS_CLAMPED] = {O, O, O, O}, [NVN_BLEND_ADVANCED_MODE_PLUS_CLAMPED_ALPHA] = {O, O, O, O},
    };
    const uint8_t *f = b.adv < sizeof pd / sizeof *pd && pd[b.adv][0] ? pd[b.adv] : NULL;
    if (!f || b.adv_ovl || (b.adv_npm && f[0] != O && f[0] != Z)) { VRED_ONCE("advanced blend mode %#x has no fixed-function equivalent: the state's blend functions are used", (unsigned)b.adv); return b; }
    b.src_rgb = b.adv_npm && f[0] == O ? SA : f[0]; b.dst_rgb = f[1]; b.src_a = f[2]; b.dst_a = f[3];
    b.eq_rgb = b.eq_a = NVN_BLEND_EQUATION_ADD;
    return b;
}
// NVN primitive → Vulkan topology; *expand: 1 quads, 2 line loop (indices made on the CPU), 0 none; -1 = not drawable
static VkPrimitiveTopology topology(int prim, int *expand) {
    *expand = 0;
    switch (prim) {
    case NVN_DRAW_PRIMITIVE_POINTS: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case NVN_DRAW_PRIMITIVE_LINES: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case NVN_DRAW_PRIMITIVE_LINE_LOOP: *expand = 2; return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case NVN_DRAW_PRIMITIVE_TRIANGLES: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP: case NVN_DRAW_PRIMITIVE_QUAD_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;   // a quad strip rasterizes as the triangle strip of its vertices
    case NVN_DRAW_PRIMITIVE_TRIANGLE_FAN: case NVN_DRAW_PRIMITIVE_POLYGON: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case NVN_DRAW_PRIMITIVE_QUADS: *expand = 1; return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case NVN_DRAW_PRIMITIVE_LINES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_PATCHES: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    }
    *expand = -1; return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
}
static VkPrimitiveTopology topo_class(VkPrimitiveTopology t) {   // the pipeline's topology: one of each class, the draw sets its own dynamically
    switch (t) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return t;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: return t;
    default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

// ---------- Guest memory as descriptors ----------
static int cpu_read(uint64_t addr, void *out, size_t n) {   // guest bytes as the CPU sees them now, with the inline updates kept in the open pass over them (vka_ub_cpu_overlay)
    if (vka_addr(addr, n, NULL, NULL, NULL)) memcpy(out, (const void *)(uintptr_t)addr, n);
    else if (plat_mem_read(addr, out, n)) return 0;
    vka_ub_cpu_overlay(addr, out, n);
    return 1;
}
static int rd_cb(void *ctx, uint64_t addr, void *out, size_t n) { (void)ctx; return cpu_read(addr, out, n); }
// A uniform buffer: bound in place when Vulkan's offset alignment allows, else a copy of what the CPU sees now (a GPU write earlier in this submission is missed: logged)
static inline uint64_t ubo_size(uint64_t size) { return !size || size > V.ub_range ? (size ? V.ub_range : 65536 < V.ub_range ? 65536 : V.ub_range) : size; }   // what ubo_desc binds
// An inline update kept in the open pass over a uniform range (vka_exec.c "Inline uniform updates"): a shadow, the bytes as the GPU will have them after the writes before it
// (vka_tex_gw_shadow_read) with the kept updates over them, in scratch until the submission's fence. A memo of the last UB_MEMO: the same range with no deferral or flush
// since (vka_ub_seq; it changes at each, so a span of an earlier submission never matches) binds the same span. ub_hazard makes the draw's shadows before the pass is
// used (and ends the pass, landing the updates, when one cannot be made: a copy or an unknown write over the range, no scratch), so ubo_desc finds each in the memo.
// *made: 1 when a new memo slot was taken (ub_hazard counts them against the memo's size)
enum { UB_MEMO = 32 };
static struct { uint64_t addr, size, seq; vka_span s; } g_ub_memo[UB_MEMO]; static unsigned g_ub_memo_slot;
static int ub_shadow(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *bi, int *made) {
    uint64_t seq = vka_ub_seq();
    if (made) *made = 0;
    for (int i = 0; i < UB_MEMO; i++) if (g_ub_memo[i].seq == seq && g_ub_memo[i].addr == addr && g_ub_memo[i].size == size) { *bi = (VkDescriptorBufferInfo){g_ub_memo[i].s.buf, g_ub_memo[i].s.off, size}; return 1; }
    vka_span s;
    if (!vka_scratch(size, V.ub_align, &s) || !vka_tex_gw_shadow_read(addr, s.ptr, size)) return 0;
    vka_ub_overlay(addr, s.ptr, size);
    g_ub_memo[g_ub_memo_slot++ % UB_MEMO] = (typeof(g_ub_memo[0])){addr, size, seq, s};
    if (made) *made = 1;
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, size}; return 1;
}
// DM_VK_BUF_WHOLE=1 (diagnostic): uniform and storage buffers bound to the end of their placed segment (capped by the device's ranges) instead of the guest's declared
// size, an A/B for shaders that read past that size (NVIDIA's global loads do not check it; a driver that enforces descriptor ranges reads zeros there)
static int buf_whole(void) { return VKA_ENV("DM_VK_BUF_WHOLE", 0); }
// An address in a pool no command has placed yet (lazy placement): placed now, then looked up again, as ubo_desc and ssbo_desc do (Banana Native b02a6c3d, MIT): index
// buffers, indirect draw and dispatch arguments. (vka_addr then vka_gpu_addr: a sparse pool's buffer binds its physical pages)
static int addr_need(uint64_t a, uint64_t n, VkBuffer *b, VkDeviceSize *o, const char *why) {
    if (vka_gpu_addr(a, n, b, o)) return 1;
    if (!a) return 0;
    mtl_pool_need((const void *)(uintptr_t)a, n ? n : 1, why);
    return vka_gpu_addr(a, n, b, o);
}
static int ubo_desc(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *bi) {
    size = ubo_size(size);
    if (buf_whole()) { VkBuffer wb; VkDeviceSize wo; uint64_t cap = V.ub_range < 65536 ? V.ub_range : 65536, w = vka_addr_run(addr, cap, &wb, &wo); if (w > size) size = w; }
    // (a shadow ub_hazard did not make: bound as below rather than the draw dropped, in place with the bytes before the kept update, or as the CPU's copy, which has the
    // kept updates over it: cpu_read)
    if (vka_ub_pending_overlap(addr, size)) {
        if (ub_shadow(addr, size, bi, NULL)) return 1;
        VRED_ONCE("deferred uniform shadow at %#llx (+%llu) not made before the pass: bound without the kept update", (unsigned long long)addr, (unsigned long long)size);
    }
    VkBuffer b; VkDeviceSize o;
    uint64_t run = vka_gpu_addr_run(addr, size, &b, &o);   // (a sparse pool's address too: its reserved range is not the CPU's to read below)
    // A pool no command has placed yet (lazy placement): placed now, so the shader reads the memory the GPU writes, not a copy of the CPU's bytes (Banana Native 1cafdc4e, MIT)
    if (!run && addr) { mtl_pool_need((const void *)(uintptr_t)addr, size, "a uniform buffer"); run = vka_gpu_addr_run(addr, size, &b, &o); }
    if (run && !(o % V.ub_align) && !(addr % V.ub_align)) { *bi = (VkDescriptorBufferInfo){b, o, run}; return 1; }
    vka_span s; if (!vka_scratch(size, V.ub_align, &s)) return 0;
    if (!cpu_read(addr, s.ptr, size)) { memset(s.ptr, 0, size); VRED_ONCE("uniform buffer at %#llx is not readable: it reads zeros", (unsigned long long)addr); }
    else if (run) VRED_ONCE("uniform buffer at %#llx is not %llu-byte aligned: bound as a copy of the CPU's bytes", (unsigned long long)addr, (unsigned long long)V.ub_align);
    else VRED_ONCE("uniform buffer at %#llx is not in placed guest RAM: bound as a copy of the CPU's bytes", (unsigned long long)addr);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, size}; return 1;
}
static int ssbo_desc(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *bi) {
    VkBuffer b; VkDeviceSize o;
    uint64_t run = vka_gpu_addr_run(addr, size && !buf_whole() ? size : V.sb_range, &b, &o);   // (an address in a sparse pool binds its physical pages: Banana Native #588)
    // No NVN command named this address (a storage buffer address read from a uniform buffer word, DMSH_VK_KIND_SBUF_UBO), so nothing placed its pool: placed now, as a
    // command naming it would have (Banana Native e10ecf22, MIT: Orbitals keeps per-primitive data in a shader-code pool only such words reach; Yoshi and the Mysterious Book
    // too, a 4 MiB shader-code pool at 0x4055950000: its scene drew nothing)
    if (!run && addr) { mtl_pool_need((const void *)(uintptr_t)addr, size ? size : 1, "a storage buffer address read from a uniform buffer"); run = vka_gpu_addr_run(addr, size && !buf_whole() ? size : V.sb_range, &b, &o); }
    if (!run) { VRED_ONCE("storage buffer at %#llx is not in placed guest RAM: it is not bound", (unsigned long long)addr); return 0; }
    if (run > V.sb_range) run = V.sb_range;
    *bi = (VkDescriptorBufferInfo){b, o, run}; return 1;
}
// Driver segments (c0, c2, the push bank) and raw global memory's table, kept from the last draw of this submission that filled them: a draw whose segment holds the same
// bytes binds the same scratch span (DM_VK_DRV_MEMO, live, default 1). Each draw used to fill a fresh 2.5 KB span per segment it reads (memset and fill into scratch, under
// the scratch lock: ~10 KB of writes a draw, ~80 MB a frame in DKB's level), so no two draws' pushes were ever the same and the push dedupe (push_same) never matched them.
// Graphics stages only: an indirect dispatch's counts are copied into its c0 by the GPU (vka_dispatch). A span lives until the submission's fence (vka_scratch_retire at
// its commit), so the memo is forgotten at each submission's start (vka_draw_sub_begin)
typedef struct { VkBuffer buf; VkDeviceSize off; } c0_at;
static struct { int valid, pool; uint32_t base_inst, samples; uint64_t gen; vka_span s; uint8_t b[DMSH_DRV_SIZE]; } g_dm[VKA_NSTAGE][3];
static struct { int valid; uint64_t gen; vka_span s; } g_gm;
static struct { int valid; uint32_t ref; vka_span s; } g_sm_ref;   // the support buffer with the alpha test's reference (stage_writes)
static int g_drv_memo = 1; static uint64_t g_dm_hit, g_dm_miss;
static void drv_memo_reset(void) { for (int st = 0; st < VKA_NSTAGE; st++) for (int b = 0; b < 3; b++) g_dm[st][b].valid = 0; g_gm.valid = 0; g_sm_ref.valid = 0; g_drv_memo = VKA_ENV("DM_VK_DRV_MEMO", 1); }
static int drv_seg(const vka_dstate *d, int st, int bank, int pool, VkDescriptorBufferInfo *bi, c0_at *c0) {
    size_t sz = vka_drv_size(bank); vka_span s;
    // One memo slot per segment kind: c0, c2 and the push bank. Any other driver bank (an all-zero c17-style read of DMSH_DRV_SIZE bytes) takes the fill below: sharing
    // the push bank's slot, an all-zero push block matched it and the 0x100-byte span was bound with a 0xA00-byte range (other draws' scratch, or past the buffer)
    int bi_ = bank == 0 ? 0 : bank == 2 ? 1 : bank == DMSH_PUSH_BANK ? 2 : -1;
    if (g_drv_memo && bi_ >= 0 && st != 5 && sz <= DMSH_DRV_SIZE) {
        uint64_t dgen = d->drv_gen[st][bi_];
        typeof(g_dm[0][0]) *m = &g_dm[st][bi_];
        int pool_b = pool != 0;
        if (m->valid && dgen && m->gen == dgen
            && (bi_ != 0 || (m->base_inst == d->b.base_instance && (st != 1 || m->samples == d->b.samples)))
            && (bi_ != 1 || m->pool == pool_b)) {
            g_dm_hit++; *bi = (VkDescriptorBufferInfo){m->s.buf, m->s.off, sz}; return 1;
        }
        static uint8_t tmp[DMSH_DRV_SIZE];
        vka_drv_fill(&d->b, st, bank, pool, tmp);
        if (m->valid && !memcmp(m->b, tmp, sz)) {
            m->gen = dgen; m->pool = pool_b; m->base_inst = d->b.base_instance; m->samples = d->b.samples;
            g_dm_hit++; *bi = (VkDescriptorBufferInfo){m->s.buf, m->s.off, sz}; return 1;
        }
        if (!vka_scratch(sz, V.ub_align, &s)) return 0;
        memcpy(s.ptr, tmp, sz); memcpy(m->b, tmp, sz); m->s = s; m->valid = 1;
        m->gen = dgen; m->pool = pool_b; m->base_inst = d->b.base_instance; m->samples = d->b.samples;
        g_dm_miss++;
        *bi = (VkDescriptorBufferInfo){s.buf, s.off, sz};
        return 1;
    }
    if (!vka_scratch(sz, V.ub_align, &s)) return 0;
    vka_drv_fill(&d->b, st, bank, pool, s.ptr);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, sz};
    if (bank == 0 && c0) { c0->buf = s.buf; c0->off = s.off; }
    return 1;
}
// Raw global memory's table (dmsh_abi.h DMSH_GMEM_MAP_*): entry 0 empty, then the placed chunks by address with delta = device address - guest address, unused entries at ~0
// (kept while no segment comes or goes: vka_mem_gen, and DM_VK_DRV_MEMO). VKA_GMEM_MAP_ENTRIES entries, twice dmsh_abi.h's: the library's search runs 13 steps
// (vk_android_spv.py GMEM_MAP_LOG2, loop_pool_search and cache_raw_loads; the translator's own search is 12, over the Mac host's 4,096). Ocarina of Time's Hyrule
// Field places more than 4,095 segments; with 4,096 entries the reads of the segments past them went to no pool and read 0, and two runs of fifteen lost the GPU
// (dm/games/0400486024DEC000/README.md). A library older than the 13-step search finds only the first 4,095 entries of this table, as it did before
#define VKA_GMEM_MAP_ENTRIES 8192
#include "vka_gmem_hint.h"
_Static_assert(VKA_GMEM_MAP_ENTRIES == 2 * DMSH_GMEM_MAP_ENTRIES, "one search step more than the translator's");
uint64_t vka_mem_gen(void);
#include "vka_gmpage.h"
// The page map after the table (vka_gmpage.h): DM_VK_GMEM_PAGE_KB (restart; 16 by default, a power of two from 4 to 1024; 0 = none, the library's searches as built).
// Read once: the modules are rewritten for it as they are made (vka_shader.c spv_module), and every table then carries the map
int vka_gmem_page_shift(void) {
    static int sh = -1;
    if (sh < 0) { const char *e = getenv("DM_VK_GMEM_PAGE_KB"); unsigned kb = e && *e ? (unsigned)strtoul(e, NULL, 0) : 16; int v = 0;
        if (kb >= 4 && kb <= 1024 && !(kb & (kb - 1))) v = 10 + __builtin_ctz(kb);
        sh = v;
        if (v) VLOG("raw global memory: the table carries a page map, pages of %u KiB; the library's table searches start from it (DM_VK_GMEM_PAGE_KB)", kb);
        else VLOG("raw global memory: no page map, the library's table searches as built (DM_VK_GMEM_PAGE_KB=%s)", e ? e : ""); }
    return sh;
}
// The table, with its page map, is made only when the placed segments change (vka_mem_gen), into one of GM_RING buffers of the process's life (vka_static), and bound
// by every submission until the next change. A buffer is made again only once the submissions that read it are done (vka_gmem_retire, at each commit). Before, the
// table was made in each submission's scratch (256 KiB filled at its first raw-memory draw); with a 1 MiB page map that would be 1.25 MiB a submission. When no
// buffer is free yet (segments changing faster than the GPU finishes), the table goes into the submission's scratch as before
uint32_t vka_gmem_page_base(void) { return (uint32_t)(VKA_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY / 4); }   // the map's first word in the table buffer
enum { GM_RING = 3 };
static struct { vka_span s; uint64_t gen, fence; int made, used; } g_gr[GM_RING];
static uint64_t g_gr_builds, g_gr_scratch;
void vka_gmem_retire(uint64_t fence) { for (int i = 0; i < GM_RING; i++) if (g_gr[i].used) { g_gr[i].used = 0; g_gr[i].fence = fence; } }
static void gmem_fill(uint8_t *t, size_t n, int sh) {
    memset(t, 0xff, (size_t)VKA_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY); memset(t, 0, DMSH_GMEM_MAP_ENTRY);
    static uint64_t lo[VKA_GMEM_MAP_ENTRIES], hi[VKA_GMEM_MAP_ENTRIES], bda[VKA_GMEM_MAP_ENTRIES];
    int k = vka_mem_chunks(lo, hi, bda, VKA_GMEM_MAP_ENTRIES - 1);
    for (int i = 0; i < k && i + 1 < VKA_GMEM_MAP_ENTRIES; i++) { uint64_t e[4] = {lo[i], hi[i], bda[i] - lo[i], 0}; memcpy(t + (size_t)(i + 1) * DMSH_GMEM_MAP_ENTRY, e, sizeof e); }
    uint32_t *tw = (uint32_t *)t;   // the chunks' lookup hints in words 6 and 7, zero where there is none (vka_gmem_hint.h); a library without them does not read them
    for (int i = k + 1; i < VKA_GMEM_MAP_ENTRIES; i++) tw[i * 8 + 6] = tw[i * 8 + 7] = 0;
    if (VKA_ENV("DM_VK_GMEM_HINT", 1)) vka_gmem_hints(tw, VKA_GMEM_MAP_ENTRIES, lo, hi, k < VKA_GMEM_MAP_ENTRIES - 1 ? k : VKA_GMEM_MAP_ENTRIES - 1);
    if (!sh || n <= (size_t)VKA_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY) return;
    int lost = 0, pages = vka_gmpage_fill((uint32_t *)(t + (size_t)VKA_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY), lo, hi, k, sh, &lost);
    static int said; int lvl = k >= 4000 ? 4 : k >= 2000 ? 3 : k >= 1000 ? 2 : k >= 100 ? 1 : 0;
    if (lvl > said) { said = lvl; VLOG("raw global memory: the page map holds %d pages of %u KiB of %d segments (%.0f MiB); %d pages left to the search for a word another took; tables made %llu (%llu in scratch)",
                                    pages, 1u << (sh - 10), k, pages * (double)(1u << sh) / 1048576.0, lost, (unsigned long long)g_gr_builds, (unsigned long long)g_gr_scratch); }
}
static int gmem_map(VkDescriptorBufferInfo *bi) {
    int sh = vka_gmem_page_shift();
    size_t n = (size_t)VKA_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY + (sh ? VKA_GMPAGE_BYTES : 0);
    uint64_t gen = vka_mem_gen();
    if (g_drv_memo && g_gm.valid && g_gm.gen == gen) { *bi = (VkDescriptorBufferInfo){g_gm.s.buf, g_gm.s.off, n}; return 1; }
    vka_span s; int r = -1;
    if (sh) {   // a ring buffer of this gen, else one whose readers are done
        for (int i = 0; i < GM_RING && r < 0; i++) if (g_gr[i].made && g_gr[i].gen == gen) r = i;
        if (r < 0) { uint64_t done = vka_done();
            for (int i = 0; i < GM_RING && r < 0; i++) if (!g_gr[i].used && g_gr[i].fence <= done) {
                if (!g_gr[i].made && !vka_static(n, V.sb_align, &g_gr[i].s)) break;
                g_gr[i].made = 1; g_gr[i].gen = gen; gmem_fill(g_gr[i].s.ptr, n, sh); g_gr_builds++; r = i; } }
    }
    if (r >= 0) { g_gr[r].used = 1; s = g_gr[r].s; }
    else { if (!vka_scratch(n, V.sb_align, &s)) return 0; gmem_fill(s.ptr, n, sh); g_gr_scratch += sh != 0; }
    g_gm.valid = 1; g_gm.gen = gen; g_gm.s = s;   // (a segment that came between the read of gen and the table: the next draw sees a new gen and builds it again)
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, n}; return 1;
}
// A compute program's shared memory past the device's limit (DMSH_VK_KIND_SHARED_SPILL; Ryujinx StructuredIr/SharedSpillInfo.cs): one buffer for the process
// (DM_VK_SHARED_SPILL_MB, default 16 MiB, at least one slice), reused by every such dispatch: each dispatch ends with a barrier (vka_dispatch), so the next one finds it free.
// A dispatch binds slices for as many workgroups as it has, or as the buffer holds; workgroup w takes slice w mod the slices bound. A dispatch with more workgroups than
// that runs in parts (vkCmdDispatchBase, a barrier between them), each part's linear indices a contiguous run no longer than the slices, so no two workgroups that may run
// at once share a slice. An indirect dispatch's group count is known only on the GPU: it gets the whole buffer (open: correct while no two workgroups the buffer's slice
// count apart run at once, which in-order workgroup launch makes very likely but Vulkan does not promise)
static vka_span g_spill; static VkDeviceSize g_spill_cap, g_spill_range;
static uint32_t spill_bytes(const vka_shader *cs) {
    for (unsigned i = 0; i < cs->e->bind_count; i++) if (cs->b[i].kind == DMSH_VK_KIND_SHARED_SPILL) return cs->b[i].bytes;
    return 0;
}
static int spill_buf(uint32_t slice) {
    static int failed;
    if (!g_spill.buf && !failed) {   // made once, at the first such dispatch (one try: a failure is logged once and their dispatches are skipped)
        VkDeviceSize cap = (VkDeviceSize)VKA_ENV("DM_VK_SHARED_SPILL_MB", 16) << 20, lim = V.props.limits.maxStorageBufferRange;
        if (lim && cap > lim) cap = lim;
        if (cap < (VkDeviceSize)DMSH_VK_SHARED_MAX * 2) cap = (VkDeviceSize)DMSH_VK_SHARED_MAX * 2;   // at least one slice of any program the build moves (they declare under twice the limit)
        if ((lim && cap > lim) || !vka_static(cap, V.sb_align, &g_spill)) { failed = 1; g_spill.buf = VK_NULL_HANDLE; VRED("no shared memory spill buffer of %llu bytes", (unsigned long long)cap); return 0; }
        g_spill_cap = cap;
        VLOG("shared memory spill buffer: %llu KiB (%llu slices of the first program's %u bytes)", (unsigned long long)(cap >> 10), (unsigned long long)(cap / slice), slice);
    }
    return g_spill.buf && g_spill_cap >= slice;
}
static void spill_dispatch(uint32_t x, uint32_t y, uint32_t z, uint64_t ns) {
    int first = 1;
    #define PART(bx, by, bz, cx, cy, cz) do { if (!first) vka_barrier(g_cb); first = 0; vk.vkCmdDispatchBase(g_cb, bx, by, bz, cx, cy, cz); } while (0)
    #define MIN(a, b) ((a) < (b) ? (a) : (b))
    if ((uint64_t)x * y <= ns) { uint32_t c = (uint32_t)(ns / ((uint64_t)x * y)); for (uint32_t z0 = 0; z0 < z; z0 += c) PART(0, 0, z0, x, y, MIN(c, z - z0)); }
    else if (x <= ns) { uint32_t c = (uint32_t)(ns / x); for (uint32_t zz = 0; zz < z; zz++) for (uint32_t y0 = 0; y0 < y; y0 += c) PART(0, y0, zz, x, MIN(c, y - y0), 1); }
    else for (uint32_t zz = 0; zz < z; zz++) for (uint32_t yy = 0; yy < y; yy++) for (uint32_t x0 = 0; x0 < x; x0 += (uint32_t)ns) PART(x0, yy, zz, MIN((uint32_t)ns, x - x0), 1, 1);
    #undef PART
    #undef MIN
}
static int gmem_log(VkDescriptorBufferInfo *bi) {
    if (vka_tex_gml_take(bi)) return 1;   // read when the submission is done: the textures over the pages its stores wrote are uploaded again
    size_t n = ((size_t)1 + (1u << DMSH_GMEM_LOG_LOG2)) * 4;
    vka_span s; if (!vka_scratch(n, V.sb_align, &s)) return 0;
    memset(s.ptr, 0, n);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, n}; return 1;
}

// Placeholders for unbound images when the device has no null descriptors: 1x1 images of the shapes a shader may declare, zero (float, sint and uint views)
VkImageView placeholder(uint8_t dim, int storage) {
    static vka_img *im2, *im3, *im1; static VkImageView cache[3][7][3];
    int cls = dim & DMSH_VK_DIM_SINT ? 1 : dim & DMSH_VK_DIM_UINT ? 2 : 0, d = dim & DMSH_VK_DIM_MASK, a = (dim & DMSH_VK_DIM_ARRAY) != 0;
    if ((dim & DMSH_VK_DIM_MS) || d == 0) return VK_NULL_HANDLE;   // 1D shapes: the replay makes no 1D images (vka_tex.c img_create) and the translator declares none
    VkImageViewType vt = d == 0 ? (a ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : d == 2 ? VK_IMAGE_VIEW_TYPE_3D : d == 3 ? (a ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : a ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    if (cache[storage][vt][cls]) return cache[storage][vt][cls];
    vka_img **pim = d == 2 ? &im3 : d == 0 ? &im1 : &im2;
    if (!*pim) {   // a texture of our own, made through the same path as the game's (zeroed at first use)
        static tex_t t[3]; tex_t *tt = &t[d == 2 ? 1 : d == 0 ? 2 : 0]; memset(tt, 0, sizeof *tt);
        tt->d.target = d == 2 ? NVN_TEXTURE_TARGET_3D : d == 0 ? NVN_TEXTURE_TARGET_1D_ARRAY : NVN_TEXTURE_TARGET_CUBEMAP_ARRAY; tt->d.format = NVN_FORMAT_RGBA8;
        tt->d.width = 1; tt->d.height = 1; tt->d.depth = d == 2 ? 1 : 6; tt->d.levels = 1; tt->d.flags = NVN_TEXTURE_FLAGS_IMAGE;
        nvn_tex_layout(&tt->d, &tt->L); tt->serial = nvn_new_serial();
        *pim = vka_tex_get(tt, g_cb);
        if (!*pim) return VK_NULL_HANDLE;
    }
    static const VkFormat f[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_UINT};
    uint32_t na = vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ? 6 : vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY || vt == VK_IMAGE_VIEW_TYPE_1D_ARRAY ? (*pim)->layers : 1;
    return cache[storage][vt][cls] = vka_view(*pim, f[cls], vt, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, na, NULL);
}

// Where a draw's CPU time goes (DM_VK_PROF=1, logged with the replay statistics): the virtual counter at each phase boundary of vka_draw
static uint64_t g_pt_last, g_pt[9], g_ps[6]; static int g_pt_ph;
static inline uint64_t cntvct(void) { uint64_t v; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v)); return v; }
// ---------- Set 0 from the walk ----------
typedef struct { VkWriteDescriptorSet w[512]; VkDescriptorBufferInfo bi[512]; VkDescriptorImageInfo ii[512]; VkBufferView bv[512]; uint32_t n; } writes_t;
static writes_t g_w;
static vka_res g_res[512];   // the NaN scan's own walk (DM_VK_NANSCAN_FS)
// Formatted storage images (SULD.P / SUST.P) and sampled textures (TEX / TLD / TLD4) bound to integer textures. The translator declares their image a float one (of
// format Unknown); the hardware converts each texel by the bound descriptor's format, so an R32_UINT or R8_UINT texture hands the shader its integer values, while Vulkan
// takes no float image over a view of an integer format (id_view leaves the binding unbound: VUID-vkCmdDispatch-format-07752 / 07753). A dispatch whose walk binds an
// integer texture where the binding's dim names no sampled type (and no depth comparison) gets the module with that image retyped to the texture's class (a storage image
// also to its view's format; a sampled one keeps Unknown) (vka_shader_img_module, vka_spvpatch.c vka_spv_img_retype), the pipeline keyed by that choice (vka_pso.c
// ckey: a set 0 binding names one variable, storage or sampled), and stage_writes looks the view up with the retyped class. A binding whose array elements disagree, or
// that the module cannot have rewritten (a depth comparison on it), stays as it was (unbound, with its red line). A combined sampler over an integer view is the guest's
// nearest twin (stage_writes, vka_tex.c sampler_of: Vulkan filters no integer format). Compute only: graphics pipelines keep the float images (open). docs/reference/shaders.md "Formatted storage images bound to
// integer textures on the Vulkan replay". DM_VK_IMG_RETYPE=0 (live): never retyped, the earlier behaviour
// Buffer textures bound as texel buffers too (Banana Native v0.3.51, 775d00ae, on this tree's texel buffers: stage_writes' VkBufferView over the pool): the view is of the
// texture's own format, so a float image of unknown format over an R32_UINT buffer texture is the same mismatch, and Turnip converts it (Orbitals: Unreal's Niagara
// draw-argument compute 742f0130cd7af9e4 read a particle count of 75 from its RWBuffer<uint> as 0x37160000, 75 x 2^-23, and wrote that as the instance count of an indexed
// indirect draw: 924 million quads, a GPU timeout seconds into the first area). A uniform texel buffer (a TBUF slot) is taken as a sampled image, a storage one (an image
// handle naming a buffer texture) as a storage image; both keep format Unknown (the view's format is vka_tex_id_buffer's, which may be the texture view's, not the
// texture's that vka_tex_id_int_class names), and the view itself is unchanged: it already has the integer format
static const vka_imgrt *g_rt5;   // the dispatch's retyped images while its set 0 is written (stage_writes, the compute stage)
static uint64_t g_rt_u[VKA_NSTAGE], g_rt_s[VKA_NSTAGE];
static inline int gfx_tex_slot(int st) { return (st == 0 || st == 7) ? 0 : (st == 3 || st == 6) ? 1 : st == 4 ? 2 : st == 2 ? 3 : 4; }
static void img_retype_of(vka_shader *cs, const vka_res *r, int n, vka_imgrt *rt) {
    memset(rt, 0, sizeof *rt);
    if (!cs || n <= 0 || !VKA_ENV("DM_VK_IMG_RETYPE", 1)) return;
    // Each binding's choice (class 0: a float texture there); dead: its elements disagree; istb: a texel buffer. The float ones are candidates too (an array's elements may
    // disagree), so the list is longer than VKA_IMGRT_MAX, the bindings a module is rewritten for: with 8 places for all, the integer textures after a shader's eighth image
    // stayed unbound (Yoshi and the Mysterious Book, 2026-12-01: Unreal's compute fb6ab8fe753be1bc binding 12, R16UI; 27824f8438b44d02 binding 10, R32UI)
    enum { NCAND = 64 };
    uint32_t cand[NCAND]; uint8_t dead[NCAND] = {0}, istb[NCAND] = {0}; int k = 0;
    for (int i = 0; i < n; i++) {
        int smp = r[i].desc == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || r[i].desc == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        int tbuf = (r[i].desc == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && r[i].what == VKA_R_TBUF) || (r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && r[i].what == VKA_R_IMG);
        if (!(tbuf || (smp ? r[i].what == VKA_R_TEX : r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && r[i].what == VKA_R_IMG)) || !r[i].tid
            || (r[i].dim & (DMSH_VK_DIM_SINT | DMSH_VK_DIM_UINT | DMSH_VK_DIM_DEPTH))) continue;
        { uint64_t ba, bn; VkFormat bf; uint32_t bt; if (tbuf && !vka_tex_id_buffer(r[i].tid, &ba, &bn, &bf, &bt)) continue; }   // (no buffer texture there: stage_writes binds it as null)
        uint8_t f = 0; int c = vka_tex_id_int_class(r[i].tid, &f);
        if (smp || tbuf) f = 0;   // (a sampled image keeps format Unknown; a texel buffer too, its view's format being vka_tex_id_buffer's)
        // No null descriptors: a binding whose view is then refused gets placeholder()'s RGBA8 view of the retyped class, which a concrete declared format (R32ui) would not
        // match. Format Unknown takes either view (a read needs STORAGE_READ_WITHOUT_FORMAT for the format, as the float module's binding did)
        if (!V.null_desc) f = 0;
        // A format outside the basic storage set (R8ui, R8i, R16ui...) needs shaderStorageImageExtendedFormats: without it, Unknown (SPIR-V formats 21-24 and 30-33 are the basic ones)
        if (f && !V.ext_storage && !((f >= 21 && f <= 24) || (f >= 30 && f <= 33))) f = 0;
        uint32_t x = (uint32_t)r[i].binding << 16 | (uint32_t)f << 8 | (uint32_t)c;
        int j = 0; while (j < k && (cand[j] >> 16) != r[i].binding) j++;
        if (j == k) { if (k < NCAND) { istb[k] = (uint8_t)tbuf; cand[k++] = x; } }
        else if (cand[j] != x) dead[j] = 1;
    }
    int m = 0, m2 = 0; vka_imgrt rt2; memset(&rt2, 0, sizeof rt2);   // rt2: the same without the texel buffers
    for (int j = 0; j < k; j++) if (!dead[j] && (cand[j] & 0xff)) {   // in binding order
        if (m == VKA_IMGRT_MAX) { VRED_ONCE("shader %016llx binds integer textures to more than %d float images: binding %u stays unbound", (unsigned long long)cs->key, VKA_IMGRT_MAX, cand[j] >> 16); continue; }
        int at = m; while (at > 0 && (rt->b[at - 1] >> 16) > (cand[j] >> 16)) { rt->b[at] = rt->b[at - 1]; at--; }
        rt->b[at] = cand[j]; m++;
        if (!istb[j]) { at = m2; while (at > 0 && (rt2.b[at - 1] >> 16) > (cand[j] >> 16)) { rt2.b[at] = rt2.b[at - 1]; at--; } rt2.b[at] = cand[j]; m2++; }
    }
    // Not rewritten (logged once): the base module, those bindings unbound as before. A module that takes its images but not its texel buffers keeps the images retyped
    // (the texel buffers then read as before 775d00ae's port: converted)
    if (m && !vka_shader_img_retyped(cs, rt)) { if (m2 && m2 < m && vka_shader_img_retyped(cs, &rt2)) *rt = rt2; else memset(rt, 0, sizeof *rt); }
}
// A texel buffer's view in the shader's numeric class (Banana Native #608, its vka_tbuf.c class_twin, on this tree's views from vka_tex_id_buffer): a typed buffer the engine
// made with one format and a shader declares with another class (Unreal Engine's RWBuffer<uint> over a float buffer) is read and written as raw bits on NVN, and a view of the
// texture's own format converts them. 775d00ae's port retypes a compute module to the texture's integer class instead (img_retype_of); this covers what that leaves: graphics
// stages, a module that could not be retyped, and a float buffer under an integer declaration. The view takes the format of the shader's class at the texel's size.
// want: 0 float, 1 uint, 2 sint. The core VkFormat numbers put each 8/16/32/64-bit UINT format right before its SINT one
static int tbuf_want(uint8_t dim) { return dim & DMSH_VK_DIM_UINT ? 1 : dim & DMSH_VK_DIM_SINT ? 2 : 0; }
static int vkfmt_class(VkFormat f) {
    static const int16_t u[] = {13, 20, 27, 34, 41, 48, 55, 62, 68, 74, 81, 88, 95, 98, 101, 104, 107, 110, 113, 116, 119};
    for (unsigned i = 0; i < sizeof u / sizeof *u; i++) { if ((int)f == u[i]) return 1; if ((int)f == u[i] + 1) return 2; }
    return 0;
}
static VkFormat tbuf_class_twin(VkFormat f, uint32_t texel, int want) {
    if (vkfmt_class(f) == want || !VKA_ENV("DM_VK_TBUF_TWIN", 1)) return f;
    static const VkFormat tw[3][5] = {   // [class][size: 1, 2, 4, 8, 16 bytes]
        {VK_FORMAT_R8_UNORM, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT},
        {VK_FORMAT_R8_UINT, VK_FORMAT_R16_UINT, VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32A32_UINT},
        {VK_FORMAT_R8_SINT, VK_FORMAT_R16_SINT, VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32A32_SINT}};
    int s = texel == 1 ? 0 : texel == 2 ? 1 : texel == 4 ? 2 : texel == 8 ? 3 : texel == 16 ? 4 : -1;
    return s < 0 || want < 0 || want > 2 ? VK_FORMAT_UNDEFINED : tw[want][s];
}
// A buffer texture in a sampled-image binding that the translator reads by 1D integer fetches as 2D rows (DMSH_VK_BF_FETCH1D, x & 0x3FFF, x >> 14): bound as vka_tbuf.c's
// copy of the buffer in 16384-texel rows, in the texel buffer format of the binding's class (dim, after img_retype_of's retype of a compute module). The format; VK_FORMAT_UNDEFINED:
// not such a binding, or no buffer texture there. Only flagged bindings, so a draw's other textures take no lookup (Pokemon Pokopia's compute 9b2f28c9920548aa: two RGBA32F
// tables read as unbound, zeros, before). any: also the unflagged ones: the builder flags only texture slots (vk_android_build.py), and Unreal Engine 5's compute
// shaders take theirs by a handle in a uniform buffer (TEX_UBO), which the translator reads by the same rows; without the copy such a binding is unbound (Yoshi and the Mysterious
// Book: d01424c4d947d512, cfbe5846dcc91303, 8e3c96072f4eb41f, its exposure and post passes). DM_VK_TBUF_IMG_ANY (live, default 2): 0 flagged ones only; 2 also a dispatch's unflagged ones; 1 a draw's
// too (its materials' buffer tables and vertex streams: 739849c5ccbc92d3, 89d604529d86001f), each copied once a frame between full barriers: Yoshi's scene after the story
// movie went from 42 to 26 fps and stayed black (2026-12-01). vka_tex_id_is_buffer keeps a draw's other textures from the lookup
static VkFormat tbuf_img_fmt(const vka_res *r, uint8_t dim, int cs) {
    if (r->what != VKA_R_TEX || !r->tid || (r->desc != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && r->desc != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)) return VK_FORMAT_UNDEFINED;
    if (!(r->flags & DMSH_VK_BF_FETCH1D)) { int any = VKA_ENV("DM_VK_TBUF_IMG_ANY", 2); if (!any || (any == 2 && !cs) || !vka_tex_id_is_buffer(r->tid)) return VK_FORMAT_UNDEFINED; }
    if (!vka_tbuf_img_on()) return VK_FORMAT_UNDEFINED;
    uint64_t a, n; VkFormat f; uint32_t tx;
    return vka_tex_id_buffer(r->tid, &a, &n, &f, &tx) ? tbuf_class_twin(f, tx, tbuf_want(dim)) : VK_FORMAT_UNDEFINED;
}
static void gfx_img_retype_of(vka_shader *sh, int st, int slot, const vka_res *r, int n, int variant, uint32_t fu, uint32_t fsm, uint32_t vu, uint32_t vs, int gs_fx, uint64_t *out_u, uint64_t *out_s) {
    *out_u = *out_s = 0;
    if (!sh || n <= 0 || !VKA_ENV("DM_VK_IMG_RETYPE", 1)) return;
    uint32_t base = (uint32_t)slot * DMSH_VK_STAGE_BINDINGS;
    uint8_t cls[DMSH_VK_STAGE_BINDINGS] = {0}, seen[DMSH_VK_STAGE_BINDINGS] = {0}, dead[DMSH_VK_STAGE_BINDINGS] = {0};
    for (int i = 0; i < n; i++) {
        int smp = r[i].desc == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || r[i].desc == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        int tbuf = (r[i].desc == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && r[i].what == VKA_R_TBUF) || (r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && r[i].what == VKA_R_IMG);
        if (!(tbuf || (smp ? r[i].what == VKA_R_TEX : r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && r[i].what == VKA_R_IMG)) || !r[i].tid
            || (r[i].dim & (DMSH_VK_DIM_SINT | DMSH_VK_DIM_UINT | DMSH_VK_DIM_DEPTH))) continue;
        if (r[i].binding < base || r[i].binding >= base + DMSH_VK_STAGE_BINDINGS) continue;
        if (tbuf) { uint64_t ba, bn; VkFormat bf; uint32_t bt; if (!vka_tex_id_buffer(r[i].tid, &ba, &bn, &bf, &bt)) continue; }
        uint8_t f = 0; int c = vka_tex_id_int_class(r[i].tid, &f);
        uint32_t bit = r[i].binding - base;
        if (!seen[bit]) { seen[bit] = 1; cls[bit] = (uint8_t)c; }
        else if (cls[bit] != (uint8_t)c) dead[bit] = 1;
    }
    uint64_t tu = 0, ts = 0; int cnt = 0;
    for (uint32_t bit = 0; bit < DMSH_VK_STAGE_BINDINGS; bit++) if (seen[bit] && !dead[bit] && cls[bit]) {
        if (cnt == 16) { VRED_ONCE("shader %016llx (stage %d) binds integer textures to more than 16 float images: binding %u stays unbound", (unsigned long long)sh->key, st, base + bit); continue; }
        if (cls[bit] == 1) tu |= 1ull << bit; else ts |= 1ull << bit;
        cnt++;
    }
    if (cnt && vka_shader_tex_retyped(sh, variant, fu, fsm, vu, vs, gs_fx, tu, ts, slot)) { *out_u = tu; *out_s = ts; }
}
static uint8_t rt_dim(int st, uint16_t binding, uint8_t dim) {
    if (st == 5) {
        if (g_rt5) for (int j = 0; j < VKA_IMGRT_MAX && g_rt5->b[j]; j++) if ((g_rt5->b[j] >> 16) == binding) return (uint8_t)(dim | ((g_rt5->b[j] & 0xff) == 1 ? DMSH_VK_DIM_UINT : DMSH_VK_DIM_SINT));
        return dim;
    }
    if (st >= 0 && st < VKA_NSTAGE && (g_rt_u[st] | g_rt_s[st])) {
        uint32_t base = (uint32_t)gfx_tex_slot(st) * DMSH_VK_STAGE_BINDINGS;
        if (binding >= base && binding < base + DMSH_VK_STAGE_BINDINGS) {
            uint64_t bm = 1ull << (binding - base);
            if (g_rt_u[st] & bm) return (uint8_t)(dim | DMSH_VK_DIM_UINT);
            if (g_rt_s[st] & bm) return (uint8_t)(dim | DMSH_VK_DIM_SINT);
        }
    }
    return dim;
}
// One stage's results as descriptor writes. 0 = the draw cannot run (logged)
// Diagnostic (live through ctl, or nxreplay's environment): DM_VK_TEXSTAT_FS=<shader key, hex>, once per value: the textures the first draw or dispatch with that shader binds,
// each as the image its texture ID names when the draw is recorded, read back (level 0, layer 0) at the next frame boundary after the GPU is idle and summed up, with its
// sampler's registration and whether the view written into the descriptor is one of that image's views (vka_texstat_flush)
// DM_VK_TEXSTAT_AT=1 reads them right after that draw instead (the pass is ended and level 0, layer 0 copied out: what the draw sampled, and its targets with that draw's
// output, not what later work leaves in them), and also copies the uniform and storage buffers the draw binds, logged with a hash and written to DM_VK_TEXSTAT_DIR if set
#include "vka_capture.h"
typedef struct { int st, binding, tid, sid, own; uint8_t dim; VkImageView v; vka_img *im; uint64_t key; vcap_hbuf hb; size_t hbn; } texstat_t;
static texstat_t g_tst[32]; static int g_ntst; static uint64_t g_tst_done;
typedef struct { int st, binding, storage; uint64_t addr, size; vcap_hbuf hb; } texstat_buf;
static texstat_buf g_tsb[32]; static int g_ntsb, g_tst_at;   // g_tst_at: 1 = the noted draw's copies are still to be made (DM_VK_TEXSTAT_AT), 2 = made
vka_img *vka_tex_id_acquire(int id, VkImageView v, int *own_view);
void vka_samp_id_desc(int id, char *b, size_t n);
// DM_VK_TEXSTAT_ZB=<n> (diagnostic, once per value): every block-compressed texture sampled in the next frame (at most 1024 images), its level 0 layer 0 read back at the
// frame boundary and its all-zero blocks counted (an all-zero ASTC block is an error block, which the Adreno decodes as NaN); those with any are logged with the shader and
// binding that sampled them, then a summary
uint8_t *vcap_img_level0(vka_img *im, size_t *n);
typedef struct { vka_img *im; uint64_t key; int st, binding, tid; } zb_t;
static zb_t g_zb[1024]; static int g_nzb, g_zb_state; static double g_zb_was;
static void zb_note(const vka_shader *sh, int st, const vka_res *r) {
    static uint64_t fr = ~0ull; static int on;
    if (vka_frame() != fr) { fr = vka_frame(); double z = VKA_ENV("DM_VK_TEXSTAT_ZB", 0); on = 0;
        if (z != g_zb_was) { g_zb_was = z; g_zb_state = z ? 1 : 0; }
        if (g_zb_state == 1 && !g_nzb) { g_zb_state = 2; on = 1; } else if (g_zb_state == 2) g_zb_state = 3; }
    if (!on || g_nzb == 1024 || !sh || !(r->what == VKA_R_TEX) || !r->tid) return;
    int own; vka_img *im = vka_tex_id_acquire(r->tid, VK_NULL_HANDLE, &own);
    if (!im) return;
    if (im->f.bw <= 1) { vka_tex_drop(im); return; }
    for (int k = 0; k < g_nzb; k++) if (g_zb[k].im == im) { vka_tex_drop(im); return; }
    g_zb[g_nzb++] = (zb_t){im, sh->key, st, (int)r->binding, r->tid};
}
static void zb_flush(void) {
    if (!g_nzb || g_zb_state == 2) return;   // (the frame that takes them is not over)
    int with = 0; uint64_t zt = 0, bt = 0;
    for (int k = 0; k < g_nzb; k++) { zb_t *z = &g_zb[k]; size_t nb = 0; uint8_t *p = vcap_img_level0(z->im, &nb); uint32_t bpb = z->im->f.bpb ? z->im->f.bpb : 16; uint64_t nz = 0, n = 0;
        static const uint8_t zero[16];
        if (p) for (size_t o = 0; o + bpb <= nb; o += bpb) { n++; nz += !memcmp(p + o, zero, bpb < 16 ? bpb : 16); }
        free(p); zt += nz; bt += n;
        if (nz) { with++; VLOG("zero blocks: image of serial %llu %ux%u levels %u (base %u) VkFormat %d mode %d: %llu of %llu blocks of level 0 all zero; sampled by %016llx stage %d binding %d texture ID %d",
                               (unsigned long long)z->im->serial, z->im->w, z->im->h, z->im->levels, z->im->base, (int)z->im->f.vk, z->im->mode, (unsigned long long)nz, (unsigned long long)n, (unsigned long long)z->key, z->st, z->binding, z->tid); }
        vka_tex_drop(z->im); }
    VLOG("zero blocks: %d block-compressed images sampled in one frame, %d with all-zero blocks (%llu of %llu blocks)", g_nzb, with, (unsigned long long)zt, (unsigned long long)bt);
    g_nzb = 0;
}
void vka_texstat_flush(void);
void vka_texstat_flush_all(void) { if (g_zb_state == 2) g_zb_state = 3; vka_texstat_flush(); }   // (nxreplay: its one frame is over)
static void texstat_note(const vka_shader *sh, int st, const vka_res *r, VkImageView v) {
    static uint64_t fr = ~0ull, want, cur; static int taking;
    zb_note(sh, st, r);
    if (vka_frame() != fr) { fr = vka_frame(); const char *e = getenv("DM_VK_TEXSTAT_FS"); want = e && *e ? strtoull(e, NULL, 16) : 0; if (taking && cur != want) taking = 0; }
    if (!want || want == g_tst_done || !sh || sh->key != want) return;
    if (!taking) { if (g_ntst) return; taking = 1; cur = want; g_ntsb = 0; g_tst_at = VKA_ENV("DM_VK_TEXSTAT_AT", 0) != 0; }
    if (r->what == VKA_R_BUF && g_tst_at == 1 && g_ntsb < 32 && r->size) {   // (DM_VK_TEXSTAT_AT: the draw's buffers too)
        for (int k = 0; k < g_ntsb; k++) if (g_tsb[k].st == st && g_tsb[k].binding == (int)r->binding) return;
        g_tsb[g_ntsb++] = (texstat_buf){st, (int)r->binding, r->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, r->addr, r->size}; return; }
    if (g_ntst == 32 || !(r->what == VKA_R_TEX || r->what == VKA_R_IMG) || !r->tid) return;
    for (int k = 0; k < g_ntst; k++) if (g_tst[k].st == st && g_tst[k].binding == (int)r->binding) { g_tst_done = want; taking = 0; return; }   // (the shader's next draw)
    texstat_t *t = &g_tst[g_ntst++]; *t = (texstat_t){st, (int)r->binding, r->tid, r->sid, 0, r->dim, v, NULL, want};
    t->im = vka_tex_id_acquire(r->tid, v, &t->own);
}
static void texstat_rt(const vka_shader *fs, const p_set_rt *rt, int has_rt) {   // the draw's colour targets (stage 9 in the lines)
    const char *e; uint64_t want;
    if (!fs || !has_rt || !rt || !g_ntst || !(e = getenv("DM_VK_TEXSTAT_FS")) || !(want = strtoull(e, NULL, 16)) || fs->key != want || g_tst[0].key != want) return;
    for (int k = 0; k < g_ntst; k++) if (g_tst[k].st == 9) return;
    for (int c = 0; c < rt->n && c < 8 && g_ntst < 32; c++) if (rt->color[c]) {
        texstat_t *t = &g_tst[g_ntst++]; *t = (texstat_t){9, c, 0, 0, 1, 0, VK_NULL_HANDLE, vka_tex_acquire(rt->color[c]->serial), want}; }
}
static void texstat_at(void) {   // DM_VK_TEXSTAT_AT, right after the noted draw or dispatch (vka_draw, vka_dispatch): its textures, targets and buffers copied out
    if (g_tst_at != 1 || !g_ntst || !g_cb) return;
    g_tst_at = 2; vka_rp_end();
    vka_disp_settle(g_cb);   // (its image copies read what the dispatch wrote: after the barrier it left pending, "Dispatch order")
    for (int k = 0; k < g_ntst; k++) { texstat_t *t = &g_tst[k]; cap_tsub *all; uint64_t total;
        if (!t->im || !t->im->inited || !vcap_subs(t->im, &all, &total)) continue;
        if (vcap_hbuf_make(&t->hb, all[0].bytes)) { vcap_img_copy(g_cb, t->im, &all[0], 1, t->hb.b, 0); t->hbn = (size_t)all[0].bytes; }
        free(all); }
    for (int k = 0; k < g_ntsb; k++) { texstat_buf *b = &g_tsb[k]; VkBuffer src; VkDeviceSize off;
        if (vka_addr_run(b->addr, b->size, &src, &off) < b->size || !vcap_hbuf_make(&b->hb, b->size)) { b->size = 0; continue; }
        VkBufferCopy c = {off, 0, b->size}; vka_barrier(g_cb); vk.vkCmdCopyBuffer(g_cb, src, b->hb.b, 1, &c); vka_barrier(g_cb); }
}
void vka_texstat_flush(void) {
    if (g_nzb && g_zb_state != 2) { mtl_finish(); zb_flush(); }
    if (!g_ntst) return;
    mtl_finish();
    for (int k = 0; k < g_ntst; k++) { texstat_t *t = &g_tst[k]; char sd[200] = ""; if (t->sid) vka_samp_id_desc(t->sid, sd, sizeof sd);
        char st_[520] = "no image"; vka_img *im = t->im; size_t nb = 0; uint8_t *p = NULL;
        if (t->hbn && (p = malloc(t->hbn))) { memcpy(p, t->hb.p, t->hbn); nb = t->hbn; } else if (im && !g_tst_at) p = vcap_img_level0(im, &nb);
        if (t->hb.b) vcap_hbuf_free(&t->hb);
        t->hbn = 0;
        if (p && nb) { uint32_t bpb = im->f.bpb ? im->f.bpb : 4; uint64_t lo = 0, hi = 0, cnt = 0, nlg = 0, nnan = 0, ninf = 0, hist[64] = {0}; double mn = 1e30, mx = -1e30, sum = 0, lg = 0;
            VkFormat vf = im->f.vk;
            for (size_t o = 0; o + bpb <= nb; o += bpb) { double x; uint32_t u;
                if (vf == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || vf == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {   // (the red channel)
                    memcpy(&u, p + o, 4);
                    if (vf == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) x = (u & 511) * exp2((int)(u >> 27) - 15 - 9);
                    else { uint32_t m = u & 63, e = (u >> 6) & 31; x = e == 0 ? m / 64.0 * exp2(-14) : e == 31 ? 65536.0 : (1 + m / 64.0) * exp2((int)e - 15); if (e == 31) { if (m) nnan++; else ninf++; } }
                    lo += x == 0; hi += x == 1; }
                else if (vf == VK_FORMAT_R16_SFLOAT || vf == VK_FORMAT_R16G16_SFLOAT || vf == VK_FORMAT_R16G16B16A16_SFLOAT) {
                    uint16_t h; memcpy(&h, p + o, 2); uint32_t e = (h >> 10) & 31, m = h & 1023; x = (e == 0 ? m / 1024.0 * exp2(-14) : e == 31 ? 65504.0 : (1 + m / 1024.0) * exp2((int)e - 15)) * (h >> 15 ? -1 : 1);
                    lo += x == 0; hi += x == 1; }
                else if (bpb == 2) { uint16_t h; memcpy(&h, p + o, 2); x = h / 65535.0; lo += h == 0; hi += h == 0xffff; }
                else if (bpb == 4 && (im->f.vk == VK_FORMAT_D32_SFLOAT || im->f.vk == VK_FORMAT_R32_SFLOAT || im->f.vk == VK_FORMAT_D32_SFLOAT_S8_UINT)) { float f; memcpy(&f, p + o, 4); x = f; lo += f == 0.f; hi += f == 1.f; }
                else if (bpb == 4 && im->f.kind >= 3) { memcpy(&u, p + o, 4); u &= 0xffffff; x = u / 16777215.0; lo += u == 0; hi += u == 0xffffff; }
                else { x = p[o] / 255.0; lo += p[o] == 0; hi += p[o] == 255; }
                cnt++; sum += x; if (x < mn) mn = x; if (x > mx) mx = x; if (x > 0 && x < 65000) { lg += log2(x); nlg++; int hb = (int)floor(log2(x)) + 32; hist[hb < 0 ? 0 : hb > 63 ? 63 : hb]++; } }
            int med = -99; { uint64_t acc = 0; for (int hb = 0; hb < 64; hb++) { acc += hist[hb]; if (acc * 2 >= nlg && nlg) { med = hb - 32; break; } } }
            snprintf(st_, sizeof st_, "%llu texels (component 0): %llu at 0, %llu at 1, %llu NaN, %llu infinite, range [%g, %g], mean %g, mean log2 of the finite positive ones %.2f, median in [2^%d, 2^%d)", (unsigned long long)cnt, (unsigned long long)lo, (unsigned long long)hi, (unsigned long long)nnan, (unsigned long long)ninf, mn, mx, cnt ? sum / cnt : 0, nlg ? lg / nlg : 0, med, med + 1); }
        free(p);
        { int vcap_img_nan_all(vka_img *im, uint64_t *nan, uint64_t *inf, uint64_t *texels); uint64_t a, b, c;
          if (im && !vcap_img_nan_all(im, &a, &b, &c)) { size_t l = strlen(st_); snprintf(st_ + l, sizeof st_ - l, "; all levels and layers (%u, %u): %llu NaN, %llu infinite of %llu texels", im->levels, im->layers,
                                                                (unsigned long long)a, (unsigned long long)b, (unsigned long long)c); } }
        VLOG("texstat %016llx stage %d binding %d texture ID %d (dim %#x): image of serial %llu %ux%u layers %u VkFormat %d, VkImage %p, view %p %s; %s; %s", (unsigned long long)t->key, t->st, t->binding, t->tid, t->dim,
             im ? (unsigned long long)im->serial : 0ull, im ? im->w : 0, im ? im->h : 0, im ? im->layers : 0, im ? (int)im->f.vk : 0, im ? (void *)im->img : NULL, (void *)t->v,
             t->own ? (g_tst_at ? "(one of its views; read at the draw)" : "(one of its views)") : "(NOT one of its views when recorded)", st_, sd);
        if (im) vka_tex_drop(im); }
    for (int k = 0; k < g_ntsb; k++) { texstat_buf *b = &g_tsb[k]; if (!b->hb.b) continue;
        uint64_t h = 0xcbf29ce484222325ull; for (uint64_t i = 0; i < b->size; i++) h = (h ^ b->hb.p[i]) * 0x100000001b3ull;
        const float *f = (const float *)b->hb.p; char fl[400]; size_t o = 0; for (uint64_t i = 0; i < 16 && 4 * i + 4 <= b->size; i++) o += (size_t)snprintf(fl + o, sizeof fl - o, " %g", f[i]);
        const char *dir = getenv("DM_VK_TEXSTAT_DIR"); char path[512] = "";
        if (dir && *dir) { snprintf(path, sizeof path, "%s/%016llx_s%d_b%d_%llx.bin", dir, (unsigned long long)g_tst[0].key, b->st, b->binding, (unsigned long long)b->addr);
                           FILE *fp = fopen(path, "wb"); if (fp) { fwrite(b->hb.p, 1, (size_t)b->size, fp); fclose(fp); } else path[0] = 0; }
        VLOG("texstat %016llx stage %d binding %d %s buffer %#llx+%#llx at the draw: hash %016llx, first floats%s%s%s", (unsigned long long)g_tst[0].key, b->st, b->binding, b->storage ? "storage" : "uniform",
             (unsigned long long)b->addr, (unsigned long long)b->size, (unsigned long long)h, fl, path[0] ? ", written to " : "", path);
        vcap_hbuf_free(&b->hb); }
    g_ntsb = 0; g_tst_at = 0;
    g_tst_done = g_tst[0].key; g_ntst = 0;
}
static int stage_writes(const vka_dstate *d, int st, const vka_shader *sh, const vka_res *r, int n, int pool, c0_at *c0) {
    for (int i = 0; i < n; i++) {
        if (g_w.n == 512) { VRED_ONCE("more than 512 descriptors in one draw"); return 0; }
        uint32_t k = g_w.n;
        VkWriteDescriptorSet *w = &g_w.w[k]; VkDescriptorBufferInfo *bi = &g_w.bi[k]; VkDescriptorImageInfo *ii = &g_w.ii[k];
        *w = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = r[i].binding, .dstArrayElement = r[i].elem, .descriptorCount = 1, .descriptorType = (VkDescriptorType)r[i].desc};
        int ok = 1;
        switch (r[i].desc) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
            int storage = r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            switch (r[i].what) {
            case VKA_R_BUF: ok = storage ? ssbo_desc(r[i].addr, r[i].size, bi) : ubo_desc(r[i].addr, r[i].size, bi);
                // A storage buffer bound shorter than the game bound it (a range of a virtual pool is cut at its first run of physical memory, or the device's range
                // limit): what the shader reads past the bound part is undefined, and a loop over it can hang the GPU (peanuts-native 61b8286d, whose sparse-buffer
                // windows are not ported). Each distinct shader, binding and buffer is named once
                if (ok && storage && r[i].size && bi->range < r[i].size) {
                    static struct { uint64_t key, addr; unsigned binding; } seen[32]; static int ns; int dup = 0;   // (render thread only)
                    for (int q = 0; q < ns; q++) dup |= seen[q].key == sh->key && seen[q].addr == r[i].addr && seen[q].binding == r[i].binding;
                    if (!dup && ns < 32) { seen[ns].key = sh->key; seen[ns].addr = r[i].addr; seen[ns].binding = r[i].binding; ns++;
                        VRED("shader %016llx binding %u: storage buffer %#llx of %#llx bytes is bound with %#llx only: reads past them are undefined", (unsigned long long)sh->key, r[i].binding,
                             (unsigned long long)r[i].addr, (unsigned long long)r[i].size, (unsigned long long)bi->range); }
                }
                if (ok && storage && (r[i].flags & DMSH_VK_BF_RW)) vka_tex_gw_opaque(r[i].addr, bi->range);   // the shader may store into it
                break;
            case VKA_R_C1: if (sh->c1_len) *bi = (VkDescriptorBufferInfo){sh->c1.buf, sh->c1.off, (sh->c1_len + 15) & ~(VkDeviceSize)15}; else ok = 0; break;
            case VKA_R_SUPPORT:
                if (st == 1 && (sh->e->flags & DMSH_VK_F_ALPHA_TEST) && d->color.alpha_func && d->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS) {   // word 0: the alpha test's reference
                    vka_span s;
                    if (g_drv_memo && g_sm_ref.valid && !memcmp(&g_sm_ref.ref, &d->alpha_ref, 4)) s = g_sm_ref.s;   // the same reference as the last alpha-tested draw: its copy (DM_VK_DRV_MEMO)
                    else { if (!vka_scratch(VKA_SUPPORT_SIZE, V.ub_align, &s)) return 0;
                           memcpy(s.ptr, g_support.ptr, VKA_SUPPORT_SIZE); memcpy(s.ptr, &d->alpha_ref, 4);
                           g_sm_ref.valid = 1; memcpy(&g_sm_ref.ref, &d->alpha_ref, 4); g_sm_ref.s = s; }
                    *bi = (VkDescriptorBufferInfo){s.buf, s.off, VKA_SUPPORT_SIZE};
                } else *bi = (VkDescriptorBufferInfo){g_support.buf, g_support.off, VKA_SUPPORT_SIZE};
                break;
            case VKA_R_DRV: { uint64_t td_ = g_prof ? cntvct() : 0;
                if (!drv_seg(d, st, r[i].bank, pool, bi, c0)) return 0;
                if (g_prof) g_ps[3] += cntvct() - td_;
                break; }
            case VKA_R_GMEM_MAP: ok = gmem_map(bi); break;
            case VKA_R_GMEM_LOG: ok = gmem_log(bi); break;
            case VKA_R_SHARED_SPILL: ok = st == 5 && g_spill_range && g_spill.buf; if (ok) *bi = (VkDescriptorBufferInfo){g_spill.buf, g_spill.off, g_spill_range}; break;
            default: ok = 0; break;
            }
            if (!ok) { if (V.null_desc) *bi = (VkDescriptorBufferInfo){VK_NULL_HANDLE, 0, VK_WHOLE_SIZE}; else *bi = (VkDescriptorBufferInfo){storage ? g_sink.buf : g_zero.buf, storage ? g_sink.off : g_zero.off, 65536}; }
            w->pBufferInfo = bi;
            if (r[i].what == VKA_R_BUF) texstat_note(sh, st, &r[i], VK_NULL_HANDLE);   // (DM_VK_TEXSTAT_AT: the draw's buffers)
            break; }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_SAMPLER: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            int storage = r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; uint64_t ti_ = g_prof ? cntvct() : 0;
            VkImageView v = VK_NULL_HANDLE; VkSampler s = VK_NULL_HANDLE; VkImageLayout lay = VK_IMAGE_LAYOUT_GENERAL;
            uint8_t dim = rt_dim(st, r[i].binding, r[i].dim);
            if (r[i].desc != VK_DESCRIPTOR_TYPE_SAMPLER) {
                int tid = r[i].what == VKA_R_TEX || r[i].what == VKA_R_IMG ? r[i].tid : 0;
                VkFormat tbf = tid ? tbuf_img_fmt(&r[i], dim, st == 5) : VK_FORMAT_UNDEFINED;   // a buffer texture there: vka_tbuf.c's copy, made before the pass (tbuf_imgs)
                if (tbf) v = vka_tbuf_img_view(tid, dim, tbf);
                else if (tid) v = vka_tex_id_view_samp_rec(tid, storage ? 0 : r[i].sid, g_cb, dim, wbf_view_of_binding(storage, r[i].flags, DMSH_VK_BF_RW), &lay);   // (a shader image only read: not a GPU write)
                // A 2D texture in a 3D or cube slot: what the game leaves bound where a shader's branch does not sample (DKB's materials keep a 1x1 2D texture in their volume slot 12).
                // It reads as unbound, zeros, as nvn_mtl.m's zero 3D / zero cube fallback does; noted once. Other mismatches are reported
                int dd = r[i].dim & DMSH_VK_DIM_MASK, tt = tid && !v ? vka_tex_id_target(tid) : -1;
                if (tid && !v && (((dd == 2 || dd == 3) && (tt == NVN_TEXTURE_TARGET_2D || tt == NVN_TEXTURE_TARGET_2D_ARRAY)) || (dd == 3 && !vka_tex_id_can_cube(tid)))) {
                    static _Atomic int noted; if (!atomic_exchange(&noted, 1)) { char why[320]; vka_tex_id_desc(tid, why, sizeof why);
                        VLOG("%s binding fallback: shader %016llx binding %u, texture ID %d (%s): it reads as zeros (the shader may leave it unused)", dd == 2 ? "3D" : "cube", (unsigned long long)sh->key, r[i].binding, tid, why); }
                } else if (tid && !v) { static _Atomic int nm; if (atomic_fetch_add(&nm, 1) < 8) { char why[320]; vka_tex_id_desc(tid, why, sizeof why);
                    VRED("shader %016llx binding %u: texture ID %d has no view of shape %#x%s: it reads as unbound (%s)", (unsigned long long)sh->key, r[i].binding, tid, dim, storage ? " (storage)" : "", why); } }
                if (!v && !V.null_desc) v = placeholder(dim, storage);
                if (!v && !V.null_desc) { VRED_ONCE("an unbound image of shape %#x and no null descriptors: the draw is skipped", dim); return 0; }
            }
            if (r[i].desc == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || r[i].desc == VK_DESCRIPTOR_TYPE_SAMPLER) {
                // An integer view (a uint or sint binding: id_view gives one only to those) takes the sampler's nearest twin: Vulkan filters no integer format
                // (VUID-vkCmdDispatch-magFilter-04553 / mipmapMode-04770) and Ampere filters none either (vka_tex.c sampler_of). A separate sampler binding does not know its image
                s = r[i].sid ? vka_samp_id_rec(r[i].sid, r[i].desc == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && (dim & (DMSH_VK_DIM_SINT | DMSH_VK_DIM_UINT))) : VK_NULL_HANDLE;
                if (!s) s = vka_samp_default();
            }
            *ii = (VkDescriptorImageInfo){s, v, lay};
            if (r[i].desc != VK_DESCRIPTOR_TYPE_SAMPLER) texstat_note(sh, st, &r[i], v);
            w->pImageInfo = ii; if (g_prof) { g_ps[4] += cntvct() - ti_; g_ps[5]++; }
            break; }
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
            // A buffer texture (a TBUF slot, or an image whose handle names one: IMG / IMG_UBO): a view of its storage in place (vka_buf_view), so stores and atomics land
            // in the pool's bytes. Unreal Engine 5's work-queue counters on the Switch 2 are such atomics (Yoshi and the Mysterious Book): bound as null, they read 0 and
            // its compute passes looped until the GPU hung
            int storage = r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, tid = r[i].what == VKA_R_TBUF || r[i].what == VKA_R_IMG ? r[i].tid : 0;
            VkBufferView bv = VK_NULL_HANDLE; char why[256] = "";
            if (tid) {
                uint64_t a, n, rg = 0; VkFormat tf; uint32_t tx;
                int want = tbuf_want(rt_dim(st, r[i].binding, r[i].dim));
                if (!vka_tex_id_buffer(tid, &a, &n, &tf, &tx)) { char d_[320]; vka_tex_id_desc(tid, d_, sizeof d_); snprintf(why, sizeof why, "texture ID %d is not a buffer texture with a texel format (%s)", tid, d_); }
                else if (!(tf = tbuf_class_twin(tf, tx, want))) snprintf(why, sizeof why, "no format of the shader's class %d at %u bytes a texel", want, tx);
                else if ((bv = vka_buf_view(a, n, tf, tx, storage, (r[i].flags & DMSH_VK_BF_ATOMIC) != 0, &rg, why, sizeof why)) && storage && (r[i].flags & DMSH_VK_BF_RW)) vka_tex_gw_opaque(a, rg);   // the shader may store into it
            }
            if (!bv && tid) { static _Atomic int nb; if (atomic_fetch_add(&nb, 1) < 8) VRED("shader %016llx binding %u: %s texel buffer bound as null: %s", (unsigned long long)sh->key, r[i].binding, storage ? "storage" : "uniform", why); }
            if (!bv && !V.null_desc) { VRED_ONCE("a texel buffer binding without a view and no null descriptors: the draw is skipped"); return 0; }
            g_w.bv[k] = bv; w->pTexelBufferView = &g_w.bv[k];
            break; }
        default: VRED_ONCE("descriptor type %u in a binding record", r[i].desc); return 0;
        }
        g_w.n++;
    }
    return 1;
}
// Each stage's bindings, walked once a draw or dispatch (walk_all): the images first used are made from them (make_images), then set 0 is written from them (bind_sets)
static struct { int n[VKA_NSTAGE], pool[VKA_NSTAGE]; char why[VKA_NSTAGE][200]; vka_res r[VKA_NSTAGE][512]; } g_wk;
static void walk_all(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE]) {
    uint64_t t0_ = g_prof ? cntvct() : 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        vka_shader *s = sh[st]; g_wk.n[st] = 0; g_wk.pool[st] = 0; if (!s) continue;
        g_wk.n[st] = vka_walk(&d->b, st, s->e, s->b, s->lib->h->ssbo_align, V.sb_align, rd_cb, NULL, g_wk.r[st], 512, &g_wk.pool[st], g_wk.why[st], sizeof g_wk.why[st]);
    }
    if (g_prof) g_ps[0] += cntvct() - t0_;
}
// Writes set 0 from the walk (walk_all, just before) and binds it (and set 1 for shaders that read the pools). c0: where the compute stage's c0 went (an indirect dispatch copies its counts there)
// The last push descriptor set per bind point, as the words that decide it (layout, each write's binding, type and count, each descriptor's info): a draw whose writes
// are the same word for word skips its push (DM_VK_PUSH_DEDUP=0: every draw pushes). Pushed descriptors stay bound across draws and pipeline binds while the layout stays
// the same (Vulkan's pipeline layout compatibility); a new command buffer or a set bound in their place forgets them (vka_dyn_invalidate, bind_sets)
static struct { uint64_t *w; size_t n, cap; } g_pd[2];
static VkPipeline g_cpipe;
static uint64_t g_pd_skip, g_pd_push, g_pd_skip_all, g_pd_push_all, g_pd_delta_w, g_pd_delta_all;
// The replay statistics' line: driver segments bound again (DM_VK_DRV_MEMO) and pushes skipped (DM_VK_PUSH_DEDUP) since the last line
void vka_drv_memo_stats(char *b, size_t n) {
    static uint64_t h0, m0, s0, p0;
    uint64_t h = g_dm_hit - h0, m = g_dm_miss - m0, sk = g_pd_skip_all - s0, pu = g_pd_push_all - p0;
    h0 = g_dm_hit; m0 = g_dm_miss; s0 = g_pd_skip_all; p0 = g_pd_push_all;
    if (!h && !m && !sk && !pu) { if (n) b[0] = 0; return; }
    snprintf(b, n, "descriptors: driver segments %.0f %% the same bytes as the draw before (bound again: DM_VK_DRV_MEMO); push descriptor sets %.0f %% skipped as the same (DM_VK_PUSH_DEDUP); "
             "partial pushes (DM_VK_PUSH_DELTA) wrote %.0f %% of their descriptors", h + m ? 100.0 * h / (double)(h + m) : 0.0, sk + pu ? 100.0 * sk / (double)(sk + pu) : 0.0,
             g_pd_delta_all ? 100.0 * g_pd_delta_w / (double)g_pd_delta_all : 0.0);
    g_pd_delta_w = g_pd_delta_all = 0;
}
static VkWriteDescriptorSet g_dw[512]; static uint32_t g_dwn;   // the writes that changed (push_same returns 2)
static inline int push_pack4(const VkWriteDescriptorSet *w, uint64_t *o) {
    o[0] = (uint64_t)w->dstBinding | (uint64_t)w->dstArrayElement << 16 | (uint64_t)w->descriptorType << 32 | (uint64_t)w->descriptorCount << 48;
    if (w->descriptorCount != 1) return 0;
    if (w->pBufferInfo) { o[1] = (uint64_t)w->pBufferInfo->buffer; o[2] = w->pBufferInfo->offset; o[3] = w->pBufferInfo->range; }
    else if (w->pImageInfo) { o[1] = (uint64_t)w->pImageInfo->sampler; o[2] = (uint64_t)w->pImageInfo->imageView; o[3] = w->pImageInfo->imageLayout; }
    else if (w->pTexelBufferView) { o[1] = (uint64_t)*w->pTexelBufferView; o[2] = 0; o[3] = 0; }
    else { o[1] = 1; o[2] = 1; o[3] = 1; }
    return 1;
}
static int push_same(VkPipelineBindPoint bp, VkPipelineLayout layout) {
    int c = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
    size_t need = 2 + (size_t)g_w.n * 4;
    int dedup = VKA_ENV("DM_VK_PUSH_DEDUP", 1), delta = VKA_ENV("DM_VK_PUSH_DELTA", 0);
    // Fast single-pass compare-and-update directly in g_pd[c].w when DM_VK_PUSH_DELTA is off (default).
    if (!delta) {
        if (need > g_pd[c].cap) {
            size_t nc = need * 2;
            uint64_t *nw = realloc(g_pd[c].w, nc * sizeof *nw);
            if (!nw) { g_pd[c].cap = g_pd[c].n = 0; return 0; }
            g_pd[c].w = nw; g_pd[c].cap = nc;
        }
        uint64_t *pd = g_pd[c].w;
        int same = dedup && g_pd[c].n == need && pd[0] == (uint64_t)layout && pd[1] == g_w.n;
        if (!same) { pd[0] = (uint64_t)layout; pd[1] = g_w.n; }
        for (uint32_t i = 0; i < g_w.n; i++) {
            uint64_t tmp[4];
            if (!push_pack4(&g_w.w[i], tmp)) { g_pd[c].n = 0; return 0; }
            uint64_t *dst = pd + 2 + 4 * (size_t)i;
            if (same) {
                if (dst[0] == tmp[0] && dst[1] == tmp[1] && dst[2] == tmp[2] && dst[3] == tmp[3]) continue;
                same = 0;
            }
            dst[0] = tmp[0]; dst[1] = tmp[1]; dst[2] = tmp[2]; dst[3] = tmp[3];
        }
        g_pd[c].n = need;
        if (same) { g_pd_skip++; g_pd_skip_all++; return 1; }
        g_pd_push++; g_pd_push_all++;
        return 0;
    }
    static uint64_t *buf; static size_t cap;
    if (need > cap) { cap = need * 2; buf = realloc(buf, cap * sizeof *buf); if (!buf) { cap = 0; return 0; } }
    buf[0] = (uint64_t)layout; buf[1] = g_w.n;
    for (uint32_t i = 0; i < g_w.n; i++) {
        if (!push_pack4(&g_w.w[i], buf + 2 + 4 * (size_t)i)) return (g_pd[c].n = 0), 0;
    }
    if (dedup && g_pd[c].n == need && !memcmp(g_pd[c].w, buf, need * sizeof *buf)) { g_pd_skip++; g_pd_skip_all++; return 1; }
    // DM_VK_PUSH_DELTA=1 (live, default 0 until phone-checked): the same layout and the same writes in the same order as the last push, some of them with other descriptors:
    // only those are pushed. The Vulkan rule it relies on (the spec's "Push Descriptor Updates", paraphrased): a push updates only the descriptors it names; the others
    // keep the values the last push gave them until the set is disturbed (a set bound in its place, or a layout bind incompatible for set 0), and a new command buffer
    // starts with none. What keeps g_pd true, so a skipped or partial push never leaves stale descriptors: every set-0 disturber on g_cb forgets it -- vka_dyn_invalidate
    // (a command buffer or part switch, vka_nanscan.c's own binds), bind_sets' non-push path, the mesh count computes (vka_mdx_batch, mesh_ind_args) and vka_mesh.inc's control pass; a
    // new internal compute or bind on g_cb must reset g_pd too. Handles are never recycled inside a recording (destruction goes through vka_after), so the same words
    // name the same objects. Banana Native eden/v0.3.11 keeps it at 0 as well
    g_dwn = 0;
    if (g_pd[c].n == need && g_pd[c].w[0] == buf[0] && g_pd[c].w[1] == buf[1]) {
        int ok = 1;
        for (uint32_t i = 0; i < g_w.n && ok; i++) {
            const uint64_t *a = g_pd[c].w + 2 + 4 * (size_t)i, *b = buf + 2 + 4 * (size_t)i;
            if (a[0] != b[0]) ok = 0; else if (memcmp(a + 1, b + 1, 3 * sizeof *a)) g_dw[g_dwn++] = g_w.w[i];
        }
        if (!ok) g_dwn = 0;
    }
    if (need > g_pd[c].cap) { g_pd[c].cap = need * 2; g_pd[c].w = realloc(g_pd[c].w, g_pd[c].cap * sizeof *buf); if (!g_pd[c].w) { g_pd[c].cap = g_pd[c].n = 0; return 0; } }
    memcpy(g_pd[c].w, buf, need * sizeof *buf); g_pd[c].n = need; g_pd_push++; g_pd_push_all++;
    if (g_dwn) { g_pd_delta_w += g_dwn; g_pd_delta_all += g_w.n; return 2; }
    return 0;
}
static vka_span g_mesh_info;
static vka_shader *g_mesh_pull, *g_mesh_fragment;
static int g_mesh_aux;
static int mesh_aux_writes(void);
static int bind_sets(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, VkPipelineBindPoint bp, c0_at *c0) {
    g_w.n = 0;
    int any_pool = 0;
    uint64_t t1_ = g_prof ? cntvct() : 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        vka_shader *s = sh[st]; if (!s) continue;
        if (st == 1 && d->rast_discard) continue;   // no fragments: its stage's records are not read (the layout keeps them unwritten: partially bound is not needed for push descriptors)
        int n = g_wk.n[st];
        if (n < 0) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 16) VRED("shader %016llx: %s; skipped", (unsigned long long)s->key, g_wk.why[st]); return 0; }
        any_pool |= g_wk.pool[st];
        if (!stage_writes(d, st, s, g_wk.r[st], n, g_wk.pool[st], st == 5 ? c0 : NULL)) return 0;
    }
    if (g_prof) g_ps[1] += cntvct() - t1_;
    if (sh[2] && sh[2]->gs_fx > 0 && bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {   // the claim words, zeroed (vka_spv_gs_claim); bound also when the draw takes no claim (the layout has them)
        if (g_w.n == 512) { VRED_ONCE("more than 512 descriptors in one draw"); return 0; }
        VkDeviceSize n = 4 * (VkDeviceSize)(g_claim_words ? g_claim_words : 1); vka_span cs;
        if (!vka_scratch(n, V.sb_align, &cs)) return 0;
        memset(cs.ptr, 0, (size_t)n);
        uint32_t k = g_w.n++;
        g_w.bi[k] = (VkDescriptorBufferInfo){cs.buf, cs.off, n};
        g_w.w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = VKA_GS_CLAIM_BINDING, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &g_w.bi[k]};
    }
    if (g_mesh_aux && !mesh_aux_writes()) return 0;
    uint64_t t2_ = g_prof ? cntvct() : 0;
    if (lay->push) { int ps = g_w.n ? push_same(bp, lay->layout) : 1;
                     if (ps == 0) vk.vkCmdPushDescriptorSetKHR(g_cb, bp, lay->layout, 0, g_w.n, g_w.w);
                     else if (ps == 2) vk.vkCmdPushDescriptorSetKHR(g_cb, bp, lay->layout, 0, g_dwn, g_dw); }
    else {
        g_pd[bp == VK_PIPELINE_BIND_POINT_COMPUTE].n = 0;   // set 0 bound as a set: the last push is no longer what the draws see
        VkDescriptorSet set = set_alloc(lay->set0); if (!set) return 0;
        for (uint32_t i = 0; i < g_w.n; i++) g_w.w[i].dstSet = set;
        if (g_w.n) vk.vkUpdateDescriptorSets(V.dev, g_w.n, g_w.w, 0, NULL);
        vk.vkCmdBindDescriptorSets(g_cb, bp, lay->layout, 0, 1, &set, 0, NULL);
    }
    if (g_prof) g_ps[2] += cntvct() - t2_;
    if (any_pool) {   // set 1 the pool, and in the same call set 2 the pool reads' bitmap when they are reported (vka_tex.c "Texture pool reads": this submission copies it out)
        vka_tex_pfb_draw();
        VkDescriptorSet ps[2] = {vka_bindless_set(), vka_pfb_set()};
        if (ps[0]) vk.vkCmdBindDescriptorSets(g_cb, bp, lay->layout, 1, ps[1] ? 2 : 1, ps, 0, NULL); else VRED_ONCE("a shader reads the texture pool and there is no pool set");
    }
    return 1;
}
// The stage's buffer textures read through image bindings (tbuf_img_fmt), copied for this draw or dispatch (vka_tbuf.c; outside a render pass). dry: only whether one needs it
static int tbuf_imgs(int st, int dry) {
    const vka_res *r = g_wk.r[st]; int any = 0;
    for (int i = 0; i < g_wk.n[st]; i++) {
        uint8_t dim = rt_dim(st, r[i].binding, r[i].dim); VkFormat f = tbuf_img_fmt(&r[i], dim, st == 5);
        if (!f || !vka_tbuf_img_pending(r[i].tid, dim, f)) continue;
        any = 1; if (dry) return 1;
        vka_tbuf_img_refresh(r[i].tid, dim, f, g_cb);
    }
    return any;
}
// Images first used by a draw (from the walk, walk_all), or remade with storage use (vka_tex.c img_storage_upgrade), and buffer textures' image copies (tbuf_imgs): dry = only whether there is one
static int make_images(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], int dry) {
    (void)d; int any = 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st]) continue;
        const vka_res *r = g_wk.r[st]; int nr = g_wk.n[st];
        for (int i = 0; i < nr; i++) {
            if (!r[i].tid || (r[i].what != VKA_R_TEX && r[i].what != VKA_R_IMG)) continue;
            if (r[i].what == VKA_R_TEX) {
                uint8_t dim = rt_dim(st, r[i].binding, r[i].dim);
                VkFormat f = tbuf_img_fmt(&r[i], dim, st == 5);
                if (f && vka_tbuf_img_pending(r[i].tid, dim, f)) {
                    any = 1; if (dry) return 1;
                    vka_tbuf_img_refresh(r[i].tid, dim, f, g_cb);
                }
            }
            if (vka_tex_id_pending_rec(r[i].tid, r[i].dim) || vka_tex_id_ovl_pending(r[i].tid) || (r[i].what == VKA_R_IMG && vka_tex_id_storage_pending(r[i].tid))) {
                any = 1; if (dry) return 1;
                vka_tex_id_view(r[i].tid, g_cb, r[i].dim, wbf_view_of_binding(r[i].what == VKA_R_IMG, r[i].flags, DMSH_VK_BF_RW), NULL);
            }
        }
    }
    return any;
}

// The draw writes memory: a storage buffer or image it writes, raw global stores (their write log), a geometry shader's claimed writes (from the walk, walk_all)
static int draw_writes(vka_shader *const sh[VKA_NSTAGE], const vka_dstate *d) {
    if (sh[2] && sh[2]->gs_fx > 0) return 1;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st] || (st == 1 && d->rast_discard)) continue;
        const vka_res *r = g_wk.r[st];
        for (int i = 0; i < g_wk.n[st]; i++) if ((r[i].flags & DMSH_VK_BF_RW) || r[i].what == VKA_R_IMG || r[i].what == VKA_R_GMEM_LOG) return 1;
    }
    return 0;
}
// A draw whose vertex, tessellation or geometry shader writes memory on a device without vertexPipelineStoresAndAtomics (Arm's Mali drivers: Vulkan leaves those stores
// undefined, and the driver may drop them). Logged once per vertex-stage shader (the first 16), so a Mali report names the shaders: DroidPlay Core runs such a shader's
// writes as a fragment shader over points (4e6105e5, 81b6eb20; Xenoblade's skinned characters), not ported here (open: no Switch 2 game here is known to need it)
static void vtx_store_note(vka_shader *const sh[VKA_NSTAGE]) {
    static uint64_t seen[16]; static int nseen;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st] || st == 1 || st == 5 || ((st == 6 || st == 7) && !V.mesh)) continue;   // (fragment, compute, and the mesh fallback's compute: fragment / compute stores)
        const vka_res *r = g_wk.r[st]; int w = st == 2 && sh[2]->gs_fx > 0;
        for (int i = 0; i < g_wk.n[st] && !w; i++) w = (r[i].flags & DMSH_VK_BF_RW) || r[i].what == VKA_R_IMG || r[i].what == VKA_R_GMEM_LOG;
        if (!w) continue;
        int k = 0; while (k < nseen && seen[k] != sh[st]->key) k++;
        if (k < nseen || nseen == 16) continue;
        seen[nseen++] = sh[st]->key;
        VRED("draw with a stage-%d shader %016llx that writes memory, on a device without vertexPipelineStoresAndAtomics: its writes may be lost (DroidPlay Core's fragment form not ported)", st, (unsigned long long)sh[st]->key);
    }
}
// After a game barrier taken inside the pass (vka_rp_game_barrier): this draw needs the pass ended first when it writes memory (earlier draws of the pass may read what it
// overwrites), reads the texture pool directly (any texture, the pass's targets among them), has bindings the walk could not read, or samples a texture whose image the
// pass draws into or may share memory with (vka_tex_id_in_pass). 0 = none, else the reason (BH_*), counted apart in the replay statistics (g_bar_late_why)
static int bar_hazard(vka_shader *const sh[VKA_NSTAGE], const vka_dstate *d) {
    if (draw_writes(sh, d)) return BH_WRITES;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st] || (st == 1 && d->rast_discard)) continue;
        if (g_wk.n[st] < 0) return BH_WALK;
        if (g_wk.pool[st]) return BH_POOL;
        const vka_res *r = g_wk.r[st];
        int exact = VKA_ENV("DM_VK_RP_EXACT_ALIAS", 1);
        for (int i = 0; i < g_wk.n[st]; i++) if ((r[i].what == VKA_R_TEX || r[i].what == VKA_R_TBUF) && r[i].tid && (exact ? vka_tex_id_in_pass_exact(r[i].tid) : vka_tex_id_in_pass(r[i].tid))) return BH_TEX;
    }
    return BH_NONE;
}

// ---------- Draws ----------
// A program's shaders by its serial (a program that gets new shaders gets a new serial, hle_nvn.c), remembered for the draws after: the shader table's lock and lookup
// were taken once per stage of every draw
static struct { uint64_t serial; vka_progsh ps; } g_pm[64];
static int resolve(const prog_t *p, int st, vka_shader **out, unsigned *bad) {
    *out = NULL; if (!p) return 1;
    uint64_t sr = p->serial; typeof(g_pm[0]) *m = &g_pm[(sr ^ sr >> 6) & 63];
    const vka_progsh *ps = NULL; vka_progsh tmp;
    if (sr && m->serial == sr) ps = &m->ps;
    else { if (!vka_prog_shaders(p, &tmp)) return 0; if (sr) { m->serial = sr; m->ps = tmp; } ps = &tmp; }
    if (ps->bad & (1u << st | VKA_BAD_MISSING)) { *bad |= 1u << st; return 1; }
    *out = ps->sh[st]; return 1;
}
// Vertex input: an attribute per input location the vertex shader reads (Location = NVN attribute index), each from its stream; an input no attribute feeds reads the constant binding g_vdef
// ((0, 0, 0, 1.0) for an absent attribute, zeros for an unmapped format).
// With VK_EXT_vertex_input_dynamic_state the descriptions are set per draw, else they go into the pipeline key
static struct { VkVertexInputBindingDescription2EXT b[33]; VkVertexInputAttributeDescription2EXT a[32]; uint32_t nb, na, used, zb; int zero; } VI;
static void vin_build(const vka_dstate *d, const vka_shader *vs, vka_gkey *k) {
    VI.nb = VI.na = VI.used = 0; VI.zero = 0;
    VI.zb = V.max_vin_bindings > 32 ? 31 : V.max_vin_bindings > 16 ? V.max_vin_bindings - 1 : 15;   // the zero buffer's binding: past the 16 streams when the device has room
    for (uint32_t loc = 0; loc < 32; loc++) {
        if (!(vs->e->vin_mask >> loc & 1)) continue;
        int want = (int)(vs->e->vin_types >> (2 * loc) & 3), changed = 0, retype = 0;
        const va_st *a = (int)loc < d->nattr ? &d->attr[loc] : NULL;
        VkFormat f = a && a->fmt ? vin_format(a->fmt, want, &changed, &retype) : VK_FORMAT_UNDEFINED;
        if (retype == DMSH_VK_TYPE_UINT) k->vin_u |= 1u << loc; else if (retype == DMSH_VK_TYPE_SINT) k->vin_s |= 1u << loc;
        if (a && a->fmt && !f) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("vertex attribute format %#x is not mapped: the input reads zeros", a->fmt); }
        if (changed) { static uint64_t seen[4]; unsigned b = a->fmt & 255; if (!(seen[b >> 6] >> (b & 63) & 1)) { seen[b >> 6] |= 1ull << (b & 63);
            VRED("vertex attribute format %#x feeds a %s input: bound as VkFormat %d of that class (values may differ from Maxwell's fetch)", a->fmt, want == 0 ? "float" : want == 1 ? "sint" : "uint", f); } }
        if (!f) {   // (an absent attribute reads g_vdef's default vector, an unmapped format its zeros; the 32-bit formats pass the words through for every input type)
            f = want == DMSH_VK_TYPE_UINT ? VK_FORMAT_R32G32B32A32_UINT : want == DMSH_VK_TYPE_SINT ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_SFLOAT;
            VI.a[VI.na++] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, loc, VI.zb, f, a && a->fmt ? 0 : VKA_ENV("DM_VK_VDEF_W", 1) ? VDEF_ABSENT : 0};
            VI.zero = 1; continue;
        }
        uint32_t st = a->stream & 15;
        VI.a[VI.na++] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, loc, st, f, a->offset};
        VI.used |= 1u << st;
    }
    for (uint32_t st = 0; st < 16; st++) if (VI.used >> st & 1) {
        uint32_t div = d->stream[st].divisor;
        if (div > 1 && !V.divisor) { VRED_ONCE("instance divisor %u and no vertexAttributeInstanceRateDivisor: drawn with divisor 1", div); div = 1; }
        VI.b[VI.nb++] = (VkVertexInputBindingDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, st, d->stream[st].stride,
                                                               div ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX, div ? div : 1};
    }
    if (VI.zero) VI.b[VI.nb++] = (VkVertexInputBindingDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, VI.zb, 0, VK_VERTEX_INPUT_RATE_VERTEX, 1};
    if (!V.vin_dyn) {
        k->vin_static = 1;
        for (uint32_t i = 0; i < VI.na; i++) { uint32_t l = VI.a[i].location; k->va[l].fmt = VI.a[i].format; k->va[l].offset = VI.a[i].offset; k->va[l].binding = (uint8_t)VI.a[i].binding; k->va[l].used = 1; }
        for (uint32_t i = 0; i < VI.nb; i++) { uint32_t b = VI.b[i].binding; k->vb[b].stride = VI.b[i].stride; k->vb[b].divisor = VI.b[i].inputRate ? VI.b[i].divisor : 0; k->vb[b].used = 1; }
    }
}
// The vertex buffers the command buffer holds (slot: buffer, offset, size): a draw binds only the slots that changed, consecutive ones in one call. Vulkan keeps vertex
// buffer bindings across pipeline binds and passes for the life of the command buffer; forgotten with the dynamic state (vka_dyn_invalidate: a new command buffer or
// part). Profile p2: vin_bind was 13 % of the replay thread, one vkCmdBindVertexBuffers2 a stream a draw. DM_VK_VB_FILTER=0 (live): every slot every draw
static struct { int valid, vin_stale; VkBuffer b[33]; VkDeviceSize o[33], sz[33]; uint32_t vnb, vna; VkVertexInputBindingDescription2EXT vb[33]; VkVertexInputAttributeDescription2EXT va[32]; } VB;
static void vb_set(uint32_t slot, VkBuffer b, VkDeviceSize o, VkDeviceSize sz, uint32_t *n0, uint32_t *nn, VkBuffer *rb, VkDeviceSize *ro, VkDeviceSize *rs) {
    if (slot >= 33) return;
    if (VB.valid && g_vb_filter && VB.b[slot] == b && VB.o[slot] == o && VB.sz[slot] == sz) return;
    VB.b[slot] = b; VB.o[slot] = o; VB.sz[slot] = sz;
    if (*nn && *n0 + *nn != slot) { vk.vkCmdBindVertexBuffers2(g_cb, *n0, *nn, rb, ro, rs, NULL); *nn = 0; }   // a run ends: bound in one call
    if (!*nn) *n0 = slot;
    rb[*nn] = b; ro[*nn] = o; rs[*nn] = sz; (*nn)++;
}
static void vin_bind(const vka_dstate *d) {
    if (!VB.valid) memset(&VB, 0, sizeof VB);
    // The vertex input state too only when it changed (it was set every draw: up to 65 descriptions copied into the encoder's ring and the driver), and again after
    // every pipeline bind: Vulkan keeps dynamic vertex input across vkCmdBindPipeline, but drivers have lost it there before (hardening; the buffers stay filtered)
    if (V.vin_dyn) {
        int same = VB.valid && !VB.vin_stale && g_vb_filter && VB.vnb == VI.nb && VB.vna == VI.na && !memcmp(VB.vb, VI.b, VI.nb * sizeof *VI.b) && !memcmp(VB.va, VI.a, VI.na * sizeof *VI.a);
        if (!same) { vk.vkCmdSetVertexInputEXT(g_cb, VI.nb, VI.b, VI.na, VI.a); VB.vnb = VI.nb; VB.vna = VI.na; memcpy(VB.vb, VI.b, VI.nb * sizeof *VI.b); memcpy(VB.va, VI.a, VI.na * sizeof *VI.a); }
        VB.vin_stale = 0;
    }
    VkBuffer rb[33]; VkDeviceSize ro[33], rs[33]; uint32_t n0 = 0, nn = 0;
    for (uint32_t st = 0; st < 16; st++) if (VI.used >> st & 1) {   // each stream at its address, as far as it is bound and placed
        VkBuffer b = g_zero.buf; VkDeviceSize o = g_zero.off, sz = 65536;
        uint64_t addr = d->vbuf[st].address, size = d->vbuf[st].size;
        if (addr) { VkBuffer cb; VkDeviceSize co; uint64_t run = vka_gpu_addr_run(addr, size ? size : 1ull << 30, &cb, &co);
                    if (!run) { mtl_pool_need((const void *)(uintptr_t)addr, size ? size : 1, "a vertex stream"); run = vka_gpu_addr_run(addr, size ? size : 1ull << 30, &cb, &co); }   // (addr_need)
                    if (run) { b = cb; o = co; sz = run; } else VRED_ONCE("vertex stream at %#llx is not in placed guest RAM: it reads zeros", (unsigned long long)addr); }
        vb_set(st, b, o, sz, &n0, &nn, rb, ro, rs);
    }
    if (VI.zero) vb_set(VI.zb, g_vdef.buf, g_vdef.off, VDEF_SIZE, &n0, &nn, rb, ro, rs);
    if (nn) vk.vkCmdBindVertexBuffers2(g_cb, n0, nn, rb, ro, rs, NULL);
    VB.valid = 1;
}

// The guest indices of an indexed draw as 32-bit values (the CPU's view): for primitives Vulkan has no topology for and 8-bit indices on a device without them
static uint32_t *read_indices(uint64_t addr, int itype, uint32_t count) {
    size_t isz = itype == 0 ? 1 : itype == 1 ? 2 : 4; uint8_t *raw = malloc(isz * count + 4); uint32_t *o = malloc(4 * (size_t)count + 4);
    if (!raw || !o || !cpu_read(addr, raw, isz * count)) { free(raw); free(o); return NULL; }
    for (uint32_t i = 0; i < count; i++) o[i] = isz == 1 ? raw[i] : isz == 2 ? ((uint16_t *)raw)[i] : ((uint32_t *)raw)[i];
    free(raw); return o;
}

// The dynamic state the command buffer holds: each draw sets only what changed (the draw path set some 25 states a draw). Valid from the first draw of a submission until
// something else binds a graphics pipeline with static state (the masked stencil clear: vka_dyn_invalidate) or the submission ends; every graphics pipeline of the draws has
// the same dynamic states (vka_pso.c), so binding one keeps them, except a mesh pipeline, which has no topology or primitive restart (vka_draw resets DY.topo / DY.pr after one)
// cbs: EDS3's colour blend state of each attachment (blend_dyn), with its count, so a pass with more attachments sets them all
typedef struct { uint32_t n; VkBool32 en[8]; VkColorComponentFlags wm[8]; VkColorBlendEquationEXT eq[8]; } dy_blend;
static struct { int valid; uint8_t sop_valid, db_valid; VkPipeline pipe; VkViewport vp; VkRect2D sc; uint32_t cull, ff, topo, dt, dw, dc, dbt, stt, dbe, rd, pr, sop[8], smask[6]; float db[3], bc[4], dbb[2]; dy_blend cbs; } DY;
static int g_nc_bound;   // a pipeline with no colour attachment was bound since the colour blend state was last sent (blend_dyn)
#define DY_SET(f, val, call) do { if (!DY.valid || !g_dyn_filter || memcmp(&DY.f, &(val), sizeof DY.f)) { memcpy(&DY.f, &(val), sizeof DY.f); call; } } while (0)
#define DY_SET1(f, val, call) do { uint32_t v_ = (val); if (!DY.valid || !g_dyn_filter || DY.f != v_) { DY.f = v_; call; } } while (0)
// The index buffer the command buffer holds: bound again only when it changes (DM_VK_VB_FILTER), forgotten with the dynamic state
static struct { int valid; VkBuffer b; VkDeviceSize o; VkIndexType t; } IB;
static void ib_bind(VkBuffer b, VkDeviceSize o, VkIndexType t) {
    if (IB.valid && g_vb_filter && IB.b == b && IB.o == o && IB.t == t) return;
    vk.vkCmdBindIndexBuffer(g_cb, b, o, t); IB.valid = 1; IB.b = b; IB.o = o; IB.t = t;
}
void vka_dyn_invalidate(void) { DY.valid = 0; DY.sop_valid = 0; DY.db_valid = 0; VB.valid = 0; IB.valid = 0; g_pd[0].n = g_pd[1].n = 0; g_cpipe = VK_NULL_HANDLE; }
// Qualcomm's driver (512.676.53, Adreno 740) does not carry the depth / stencil dynamic state into a new render pass (Peanuts Native f72ab3fb, MIT): a pass whose draws set
// none of it, because it equals what the pass before left, draws as if with other depth state (Pokémon: Let's Go's lab pass after its shadow pass, both depth test, write,
// LESS: every lit pixel 0), while Vulkan keeps dynamic state for the life of the command buffer and Turnip draws it right. Setting any one of them in the pass restores the
// frame. So at each pass begin these are forgotten and the pass's first draw sets them again (some 7 calls a pass, every driver). DM_VK_DS_PASS=0 (live): as before
static void ds_forget(void) {
    DY.dt = DY.dw = DY.dc = DY.dbt = DY.stt = 0xffffffffu;
    DY.sop_valid = 0;
    memset(DY.sop, 0xff, sizeof DY.sop); memset(DY.smask, 0xff, sizeof DY.smask);
}
#define PT(i) do { if (g_prof) { uint64_t t_ = cntvct(); if ((i) > 0 && g_pt_ph == (i) - 1) g_pt[(i) > 0 ? (i) - 1 : 0] += t_ - g_pt_last; g_pt_last = t_; g_pt_ph = (i); } } while (0)
void vka_draw_prof(char *b, size_t n, double draws) {
    if (!g_prof || draws <= 0) { if (n) b[0] = 0; return; }
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); double us = 1e6 / (double)f / draws;
    static const char *nm[8] = {"resolve", "layout", "images+pass+key", "vertex input", "pipeline", "sets", "vertex buffers+dynamic", "draw"};
    size_t o = 0; for (int i = 0; i < 8 && o < n; i++) o += snprintf(b + o, n - o, "%s%s %.2f", i ? ", " : "", nm[i], g_pt[i] * us);
    if (o < n) o += snprintf(b + o, n - o, "; pushes %.0f%% skipped as the last one", g_pd_skip + g_pd_push ? 100.0 * g_pd_skip / (double)(g_pd_skip + g_pd_push) : 0.0);
    g_pd_skip = g_pd_push = 0;
    if (o < n) o += snprintf(b + o, n - o, "; sets: walk %.2f, writes %.2f (driver segments %.2f, %.1f images %.2f), push %.2f", g_ps[0] * us, g_ps[1] * us, g_ps[3] * us, g_ps[5] / draws, g_ps[4] * us, g_ps[2] * us);
    memset(g_ps, 0, sizeof g_ps);
    memset(g_pt, 0, sizeof g_pt);
}
// An indirect NVN2 mesh draw (nvnCommandBufferDrawMeshTasksIndirect, hle_nvn.c). NVN's record is {count, first} (VK_NV_mesh_shader's layout), Vulkan's {x, y, z}: read in
// place, y = first (0 in practice) draws nothing. The GPU writes the record earlier in the frame (a culling compute), so the CPU cannot take count from it here: a one-thread
// compute (selftest/meshcount.comp) writes a {count, 1, 1} record into the submission's scratch (the span lives until the submission's fence), outside any pass (Vulkan allows
// no dispatch or copy inside one), and a barrier makes it readable as indirect arguments. A count past the device's limit per dimension (maxTaskWorkGroupCount /
// maxMeshWorkGroupCount, 65535 on the Adreno 840; undefined in VK_EXT_mesh_shader) becomes 0, as the direct draw skips one. Without push descriptors (or the pipeline) the CPU
// writes {0, 1, 1} and the GPU copies count over x, unchecked (a red line once). Whatever wrote the record ended with a barrier (dispatches, copies, passes). A pass open at this
// draw is ended for the dispatch and opened again with LOAD by rp_begin: on a tiler a store and a load of its attachments per indirect mesh draw inside a pass (counted in the
// log line below; open: making all of a pass's records before it begins would avoid it). first, the base workgroup, is not applied: the translated task and mesh shaders read
// their workgroup index with no base, as for the direct draw (open). The CPU's view of the record (an earlier GPU write) is checked for a nonzero first and a count past the limit
static VkPipeline g_mc_pipe; static VkPipelineLayout g_mc_lay; static VkDescriptorSetLayout g_mc_dsl;
static int mesh_count_ready(void) {   // the record's pipeline, made at the first indirect mesh draw (the replay thread); 0: the unchecked copy
    static int st; if (st) return st > 0;
    st = -1;
    if (!V.push_desc || !vk.vkCmdPushDescriptorSetKHR) { VRED("indirect mesh draws: no push descriptors: each count is copied as the GPU wrote it, not checked against the device's workgroup limit"); return 0; }
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_mc_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof SPV_MESHCOUNT_COMP, .pCode = SPV_MESHCOUNT_COMP};
    VkShaderModule m = VK_NULL_HANDLE; VkResult r;
    if ((r = vk.vkCreateDescriptorSetLayout(V.dev, &dl, NULL, &g_mc_dsl)) || (r = vk.vkCreatePipelineLayout(V.dev, &li, NULL, &g_mc_lay)) || (r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m))) {
        VRED("indirect mesh draws: the count's pipeline not made (%d): each count is copied as the GPU wrote it, not checked against the device's workgroup limit", r); return 0; }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = g_mc_lay};
    r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &g_mc_pipe);
    vk.vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { VRED("indirect mesh draws: the count's pipeline not made (%d): each count is copied as the GPU wrote it, not checked against the device's workgroup limit", r); return 0; }
    st = 1; return 1;
}
enum { MDX_MAX = 1024 };
static struct { uint64_t ind; vka_span s; } g_mdx[MDX_MAX];
static int g_mdx_n;
static uint64_t g_mdx_batches, g_mdx_copies;
void vka_mdx_inval(void) { g_mdx_n = 0; }
int vka_mdx_has(uint64_t ind) {
    for (int i = 0; i < g_mdx_n; i++) if (g_mdx[i].ind == ind) return 1;
    return 0;
}
static int mesh_ind_one(uint64_t ind, uint32_t maxg, vka_span *out, int gpu) {
    VkBuffer b; VkDeviceSize o, al = V.sb_align > 16 ? V.sb_align : 16;   // (the span is bound as a storage buffer: its offset at the storage alignment)
    if (!vka_addr(ind, 8, &b, &o, NULL) || (o & 3) || !vka_scratch(12, al, out)) return 0;
    static const uint32_t init[3] = {0, 1, 1}; memcpy(out->ptr, init, sizeof init);
    uint32_t cf[2];
    if (cpu_read(ind, cf, sizeof cf)) {
        static _Atomic int nl, nf, nm;
        if (atomic_fetch_add(&nl, 1) < 4) VLOG("indirect mesh draw: record at %#llx as the CPU sees it now (an earlier GPU write): count %u first %u", (unsigned long long)ind, cf[0], cf[1]);
        if (cf[1] && atomic_fetch_add(&nf, 1) < 4) VRED("indirect mesh draw with first workgroup %u (count %u; the CPU's view of the record at %#llx): drawn from 0 (the translated task / mesh shaders read their workgroup index with no base; open)", cf[1], cf[0], (unsigned long long)ind);
        if (cf[0] > maxg && atomic_fetch_add(&nm, 1) < 4) VRED("indirect mesh draw of %u workgroups (the CPU's view of the record at %#llx): more than the device's %u in one dimension, %s", cf[0], (unsigned long long)ind, maxg,
                                                               gpu ? "not drawn (as a direct draw past the limit)" : "drawn as the GPU's record says (no count pipeline)");
    }
    if (gpu) {   // the record bound from the storage alignment below it, at is its word there
        VkDeviceSize base = o / V.sb_align * V.sb_align;
        VkDescriptorBufferInfo bi[2] = {{b, base, o - base + 4}, {out->buf, out->off, 12}};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[0]},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[1]}};
        uint32_t pc[2] = {(uint32_t)((o - base) / 4), maxg};
        vk.vkCmdPushDescriptorSetKHR(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mc_lay, 0, 2, w);
        vk.vkCmdPushConstants(g_cb, g_mc_lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
        vk.vkCmdDispatch(g_cb, 1, 1, 1);
    } else { VkBufferCopy c = {o, out->off, 4}; vk.vkCmdCopyBuffer(g_cb, b, out->buf, 1, &c); }
    return 1;
}
void vka_mdx_batch(const uint64_t *inds, int n) {
    if (!g_cb || !draws_on() || !statics() || !n) return;
    if (g_mdx_n + n > MDX_MAX) { VRED_ONCE("indirect mesh draws: more than %d records between two writes: the rest converted one by one", MDX_MAX); return; }
    if (R.on) vka_rp_end();
    int gpu = mesh_count_ready(), any = 0;
    uint32_t maxg = V.task && V.task_groups && V.task_groups < V.mesh_groups ? V.task_groups : V.mesh_groups;
    if (gpu) vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mc_pipe);
    for (int k = 0; k < n; k++) {
        vka_span s;
        if (!mesh_ind_one(inds[k], maxg, &s, gpu)) continue;
        g_mdx[g_mdx_n].ind = inds[k]; g_mdx[g_mdx_n++].s = s; g_mdx_copies++; any = 1;
    }
    if (gpu) { g_pd[1].n = 0; g_cpipe = VK_NULL_HANDLE; }   // (the count compute pushed its own set 0: the draws' last compute push is gone, push_same "PUSH_DELTA")
    if (any) {
        vka_barrier(g_cb);
        g_mdx_batches++;
        if (g_mdx_batches == 1 || g_mdx_batches % 20000 == 0)
            VLOG("indirect mesh draws: {count, first} records converted in batches before the render pass: %llu records in %llu batches",
                 (unsigned long long)g_mdx_copies, (unsigned long long)g_mdx_batches);
    }
}
static int mesh_ind_args(uint64_t ind, uint32_t maxg, vka_span *out) {
    for (int i = 0; i < g_mdx_n; i++) if (g_mdx[i].ind == ind) { *out = g_mdx[i].s; return 1; }
    static uint64_t n, nsplit; n++;
    if (R.on) { nsplit++; vka_rp_end(); }
    int gpu = mesh_count_ready();
    if (gpu) vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_mc_pipe);
    int ok = mesh_ind_one(ind, maxg, out, gpu);
    if (gpu) { g_pd[1].n = 0; g_cpipe = VK_NULL_HANDLE; }   // (the count compute pushed its own set 0: the draws' last compute push is gone, push_same "PUSH_DELTA")
    if (!ok) return 0;
    if (g_mdx_n < MDX_MAX) { g_mdx[g_mdx_n].ind = ind; g_mdx[g_mdx_n++].s = *out; }
    if (!(n & (n - 1)) && __builtin_ctzll(n) % 4 == 0) VLOG("indirect mesh draws: %llu single conversions so far, %llu of them ended an open pass for their count", (unsigned long long)n, (unsigned long long)nsplit);
    vka_barrier(g_cb);
    return 1;
}
// Indirect quad draws (nvnCommandBufferDrawArraysIndirect with NVN_DRAW_PRIMITIVE_QUADS; Banana Native v0.3.51, 3ce1aadf, adapted to the mesh records' batches above). Vulkan
// has no quad topology: a direct draw of quads takes indices made on the CPU (0, 1, 2, 0, 2, 3 a quad), but an indirect one's vertex count and first vertex are in GPU memory,
// so such draws were skipped. Outside any pass the record's 16 bytes {count, instances, first, base instance} are copied into the submission's scratch, a one-thread compute
// (vka_quad_indirect_spv.h) writes {min(count / 4, QDX_MAX_QUADS) * 6, instances, 0, first, base instance} beside them, a VkDrawIndexedIndirectCommand, and the draw is an
// indexed indirect one over a shared index buffer of QDX_MAX_QUADS quads (g_qc_ib: 4q + {0, 1, 2, 0, 2, 3}, 6 MiB of static memory, made at the first such draw). vertexOffset = first gives
// the same vertex indices as the non-indexed draw. vka_exec.c's look-ahead (mdx_scan) converts the records before the pass opens (vka_qdx_batch); a record it did not reach is
// converted at its draw (qdx_args), ending an open pass as an indirect mesh draw does. Indexed quads and multi-draw quads through indirect records stay skipped (open).
// DM_VK_QUAD_IND=0 (live): skipped as before
enum { QDX_MAX = 1024, QDX_MAX_QUADS = 262144 };
static VkPipeline g_qc_pipe; static VkPipelineLayout g_qc_lay; static VkDescriptorSetLayout g_qc_dsl; static vka_span g_qc_ib;
int vka_qdx_on(void) { return VKA_ENV("DM_VK_QUAD_IND", 1) != 0; }
static int quad_conv_ready(void) {   // the conversion's pipeline and the shared index buffer, made at the first indirect quad draw (the replay thread)
    static int st; if (st) return st > 0;
    st = -1;
    if (!V.push_desc || !vk.vkCmdPushDescriptorSetKHR) { VRED("indirect quad draws: no push descriptors: their records are not converted and the draws are skipped"); return 0; }
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 1, .pBindings = &b};
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_qc_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof quad_indirect_spv, .pCode = quad_indirect_spv};
    VkShaderModule m = VK_NULL_HANDLE; VkResult r;
    if ((r = vk.vkCreateDescriptorSetLayout(V.dev, &dl, NULL, &g_qc_dsl)) || (r = vk.vkCreatePipelineLayout(V.dev, &li, NULL, &g_qc_lay)) || (r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m))) {
        VRED("indirect quad draws: the conversion's pipeline not made (%d): the draws are skipped", r); return 0; }
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = g_qc_lay};
    r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &g_qc_pipe);
    vk.vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { VRED("indirect quad draws: the conversion's pipeline not made (%d): the draws are skipped", r); return 0; }
    if (!vka_static((VkDeviceSize)QDX_MAX_QUADS * 6 * 4, 4, &g_qc_ib)) { VRED("indirect quad draws: no %u-quad index buffer: the draws are skipped", (unsigned)QDX_MAX_QUADS); return 0; }
    vka_qdx_fill_indices((uint32_t *)g_qc_ib.ptr, QDX_MAX_QUADS);   // (host-coherent static memory: written once, before any draw reads it)
    st = 1; return 1;
}
static struct { uint64_t ind; vka_span s; } g_qdx[QDX_MAX];   // the converted records of this submission since the last write (vka_qdx_inval), each one's 64-byte scratch span
static int g_qdx_n;
static uint64_t g_qdx_batches, g_qdx_copies, g_qdx_single, g_qdx_split;
void vka_qdx_inval(void) { g_qdx_n = 0; }
int vka_qdx_has(uint64_t ind) {
    for (int i = 0; i < g_qdx_n; i++) if (g_qdx[i].ind == ind) return 1;
    return 0;
}
static void qdx_log(void) {
    uint64_t n = g_qdx_batches + g_qdx_single;
    if (n == 1 || (!(n & (n - 1)) && __builtin_ctzll(n) % 4 == 0))
        VLOG("indirect quad draws: %llu records converted (%llu batches before a pass, %llu at their draw, %llu of those ended an open pass)", (unsigned long long)g_qdx_copies,
             (unsigned long long)g_qdx_batches, (unsigned long long)g_qdx_single, (unsigned long long)g_qdx_split);
}
// The records' copies, then their conversions: a full barrier first (whatever wrote a record, a dispatch included, before the copy reads it), transfer to compute, compute to
// indirect reads. No pass may be open. Returns how many were converted (those not in placed guest RAM, or unaligned, are left out)
static int qdx_convert(const uint64_t *inds, int n) {
    if (!n || g_qdx_n + n > QDX_MAX) { if (n) VRED_ONCE("indirect quad draws: more than %d records between two writes: the rest skipped", QDX_MAX); return 0; }
    if (!quad_conv_ready()) return 0;
    VkDeviceSize al = V.sb_align < 64 ? 64 : V.sb_align;   // (each record's span is bound as a storage buffer of 64 bytes: its offset at the storage alignment)
    vka_span sp[256]; uint64_t ix[256]; int nv = 0;
    vka_barrier(g_cb);
    for (int k = 0; k < n && nv < 256; k++) {
        VkBuffer b; VkDeviceSize o; vka_span s;
        if (!vka_addr(inds[k], 16, &b, &o, NULL) || (o & 3) || !vka_scratch(64, al, &s)) continue;
        memset(s.ptr, 0, 64);
        VkBufferCopy c = {o, s.off, 16}; vk.vkCmdCopyBuffer(g_cb, b, s.buf, 1, &c);
        sp[nv] = s; ix[nv++] = inds[k];
    }
    if (!nv) return 0;
    VkMemoryBarrier m1 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vk.vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m1, 0, NULL, 0, NULL);
    vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_qc_pipe);
    uint32_t maxq = QDX_MAX_QUADS; vk.vkCmdPushConstants(g_cb, g_qc_lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof maxq, &maxq);
    for (int k = 0; k < nv; k++) {
        VkDescriptorBufferInfo bi = {sp[k].buf, sp[k].off, 64};
        VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi};
        vk.vkCmdPushDescriptorSetKHR(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_qc_lay, 0, 1, &w);
        vk.vkCmdDispatch(g_cb, 1, 1, 1);
        g_qdx[g_qdx_n].ind = ix[k]; g_qdx[g_qdx_n++].s = sp[k]; g_qdx_copies++;
    }
    g_pd[1].n = 0; g_cpipe = VK_NULL_HANDLE;   // (the conversion pushed its own set 0: the draws' last compute push is gone, push_same "PUSH_DELTA")
    VkMemoryBarrier m2 = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    vk.vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &m2, 0, NULL, 0, NULL);
    return nv;
}
void vka_qdx_batch(const uint64_t *inds, int n) {
    if (!g_cb || !draws_on() || !statics() || !n || !vka_qdx_on()) return;
    if (R.on) vka_rp_end();
    if (qdx_convert(inds, n)) { g_qdx_batches++; qdx_log(); }
}
// The converted record of the indirect quad draw at ind (its VkDrawIndexedIndirectCommand at out->off + 32): the look-ahead's, else converted now (an open pass ended for it)
static int qdx_args(uint64_t ind, vka_span *out) {
    for (int i = 0; i < g_qdx_n; i++) if (g_qdx[i].ind == ind) { *out = g_qdx[i].s; return 1; }
    if (R.on) { g_qdx_split++; vka_rp_end(); }
    if (!qdx_convert(&ind, 1)) return 0;
    g_qdx_single++; qdx_log();
    *out = g_qdx[g_qdx_n - 1].s; return 1;
}
// DM_VK_DRAW_LOG=<n> (live): the first n draws of each frame, one line each with its index in the frame, its vertex and fragment shaders, its colour targets (serial, size,
// level), the channel mask and target 0's blend, then one line per texture it samples (binding, texture ID, sampler ID and the texture as vka_tex_id_desc tells it). With
// nxreplay and --dump-gpu it shows which draw writes a picture and from what
static void draw_log(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], const p_draw *dw, const p_draw_idx *di) {
    uint64_t vka_frame(void); static unsigned long long nd; static uint64_t fr = ~0ull; static int lg;
    if (vka_frame() != fr) { fr = vka_frame(); lg = (int)VKA_ENV("DM_VK_DRAW_LOG", 0); nd = 0; }
    unsigned long long k = nd++; if (lg <= 0 || k >= (unsigned long long)lg) return;
    // (sh NULL: a zero-count draw vka_draw returns early for, DM_VK_ZERO_DRAW. It still takes its index, as it did when it was recorded, so an index means the same draw
    // with the switch on or off)
    if (!sh) { VLOG("draw %llu: %s 0: nothing recorded (DM_VK_ZERO_DRAW)", k, dw ? "count" : "indexed"); return; }
    char t[400]; size_t o = 0; t[0] = 0;
    for (int i = 0; i < R.nci && o < sizeof t; i++) o += (size_t)snprintf(t + o, sizeof t - o, "%s%llu %ux%u lv %u", i ? ", " : "", (unsigned long long)R.cim[i]->serial, R.cim[i]->w, R.cim[i]->h, R.clv[i]);
    const blend_st *b = &d->blend[0];
    VLOG("draw %llu: vs %016llx fs %016llx %s %d (prim %d) into [%s]; viewport %.1f,%.1f %.1fx%.1f depth %.2f-%.2f, scissor %d,%d %ux%u, cull %u, depth test %u write %u, stencil test %u, rasterizer discard %d; "
         "channel mask %#x, blend enable %#x src %d/%d dst %d/%d eq %d/%d",
         k, sh[0] ? (unsigned long long)sh[0]->key : 0ull, sh[1] ? (unsigned long long)sh[1]->key : 0ull, dw ? "count" : "indexed", dw ? dw->count : di->count, dw ? dw->prim : di->prim,
         t, DY.vp.x, DY.vp.y, DY.vp.width, DY.vp.height, DY.vp.minDepth, DY.vp.maxDepth, DY.sc.offset.x, DY.sc.offset.y, DY.sc.extent.width, DY.sc.extent.height, DY.cull, DY.dt, DY.dw, DY.stt, d->rast_discard,
         d->chmask.mask, (unsigned)d->color.blend_en, (int)b->src_rgb, (int)b->src_a, (int)b->dst_rgb, (int)b->dst_a, (int)b->eq_rgb, (int)b->eq_a);
    if (R.has_rt && R.rt.depth) { const tex_t *z = R.rt.depth; vka_img *zi = vka_tex_get(z, VK_NULL_HANDLE);   // (made already: the pass is open)
        VLOG("draw %llu:   depth target: texture serial %llu target %d %ux%ux%u layers %u format %#x storage %p (view: %s layers %u+%u) -> image of serial %llu %p %ux%u layers %u", k, (unsigned long long)z->serial, z->d.target,
             z->d.width, z->d.height, z->d.depth, z->L.layers, z->d.format, (const void *)z->mem, R.rt.has_dview ? "set" : "none", R.rt.has_dview && R.rt.dview.set_layers ? R.rt.dview.min_layer : 0,
             R.rt.has_dview && R.rt.dview.set_layers ? R.rt.dview.nlayers : 0, zi ? (unsigned long long)zi->serial : 0ull, (void *)zi, zi ? zi->w : 0, zi ? zi->h : 0, zi ? zi->layers : 0); }
    for (uint32_t i = 0; i < VI.na; i++) { const VkVertexInputAttributeDescription2EXT *va = &VI.a[i]; const VkVertexInputBindingDescription2EXT *vb = NULL;
        for (uint32_t j = 0; j < VI.nb; j++) if (VI.b[j].binding == va->binding) vb = &VI.b[j];
        if (i == 0) VLOG("draw %llu:   instances %d base instance %d, first %d, base vertex %d, index buffer %#llx type %d, indirect %#llx", k, dw ? dw->instances : di->instances, dw ? dw->base_instance : di->base_instance,
                         dw ? dw->first : 0, dw ? 0 : di->base_vertex, dw ? 0ull : (unsigned long long)di->ibuf, dw ? -1 : di->itype, (unsigned long long)(dw ? dw->ind : di->ind));
        VLOG("draw %llu:   vertex location %u: VkFormat %d, binding %u%s offset %u stride %u rate %d, stream %#llx+%#llx", k, va->location, va->format, va->binding, va->binding == VI.zb && VI.zero ? (va->offset == VDEF_ABSENT ? " (absent: 0, 0, 0, 1.0)" : " (zeros)") : "", va->offset,
             vb ? vb->stride : 0, vb ? (int)vb->inputRate : -1, va->binding < 16 ? (unsigned long long)d->vbuf[va->binding].address : 0ull, va->binding < 16 ? (unsigned long long)d->vbuf[va->binding].size : 0ull); }
    for (int st = 0; st < VKA_NSTAGE; st++) for (int i = 0; i < g_wk.n[st]; i++) {
        const vka_res *r = &g_wk.r[st][i];
        if (r->what == VKA_R_BUF || r->what == VKA_R_DRV) { VLOG("draw %llu:   stage %d binding %u %s %#llx+%#llx%s", k, st, r->binding, r->what == VKA_R_DRV ? "driver bank" : r->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? "storage buffer" : "uniform buffer",
                                                               r->what == VKA_R_DRV ? (unsigned long long)r->bank : (unsigned long long)r->addr, (unsigned long long)r->size, r->what == VKA_R_BUF && !vka_addr(r->addr, r->size ? r->size : 1, NULL, NULL, NULL) ? " (not in placed memory)" : "");
            int nf = VKA_ENV("DM_VK_DRAW_LOG_UBO", 0);   // diagnostic: the buffer's first nf floats as the CPU sees them now
            if (nf > 0 && r->what == VKA_R_BUF && r->addr) { if (nf > 256) nf = 256; if ((uint64_t)nf * 4 > r->size) nf = (int)(r->size / 4);
                float fv[256]; if (nf > 0 && cpu_read(r->addr, fv, (size_t)nf * 4)) { char fb[4096]; size_t fo = 0;
                    for (int q = 0; q < nf && fo < sizeof fb - 32; q++) fo += (size_t)snprintf(fb + fo, sizeof fb - fo, "%s%g", q ? " " : "", fv[q]);
                    VLOG("draw %llu:     binding %u floats: %s", k, r->binding, fb); } }
            continue; }
        if (r->what != VKA_R_TEX && r->what != VKA_R_IMG) continue;
        char why[400]; vka_tex_id_desc(r->tid, why, sizeof why);
        VLOG("draw %llu:   stage %d binding %u%s texture ID %d sampler ID %d dim %#x: %s", k, st, r->binding, r->what == VKA_R_IMG ? " (image)" : "", r->tid, r->sid, r->dim, why);
    }
}
// Whether this draw could read an inline update kept in the open pass other than through a uniform shadow (vka_exec.c "Inline uniform updates"): then the pass ends before
// it, so the kept copies land first. Decided after walk_all and before make_images and rp_begin: the descriptors are written once the pass is open (bind_sets), where
// nothing can end it any more. A hazard: bindless pool reads (the GPU reads the handles and what they name), raw global memory (any address), a buffer texture (bound in
// place), a sampled or storage texture over a kept range (or not known: vka_tex_id_overlaps_pending_ub), a storage buffer over one, a uniform buffer over one that the
// shadow cannot read (a copy or an unknown write over it) or that a storage buffer this draw may store into overlaps (its write, noted while the descriptors are written,
// would make the read refuse), and vertex, index and indirect ranges over one. DM_VK_UB_DEFER_IDX=0 (live): any index buffer or indirect record is one (Erick's rule)
// The shadows this draw binds are made here, before the pass is used: one that cannot be made (or more new ones than the memo holds) is a hazard, so no draw binds a
// uniform range without its kept update (ubo_desc's fallback)
static int ub_hazard(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], const p_draw *dw, const p_draw_idx *di, int mesh) {
    int made_n = 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st]) continue;
        int n = g_wk.n[st];
        if (n < 0 || g_wk.pool[st]) return 1;
        for (int i = 0; i < n; i++) {
            const vka_res *r = &g_wk.r[st][i];
            switch (r->what) {
            case VKA_R_GMEM_MAP: case VKA_R_GMEM_LOG: case VKA_R_TBUF: return 1;
            case VKA_R_TEX: case VKA_R_IMG: if (r->tid && vka_tex_id_overlaps_pending_ub(r->tid)) return 1; break;
            case VKA_R_BUF: {
                if (r->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) { if (vka_ub_pending_overlap(r->addr, r->size)) return 1; break; }
                uint64_t us = ubo_size(r->size);
                if (!vka_ub_pending_overlap(r->addr, us)) break;
                if (!vka_tex_gw_shadow_safe(r->addr, us)) return 1;
                for (int s2 = 0; s2 < VKA_NSTAGE; s2++) if (sh[s2]) for (int j = 0; j < g_wk.n[s2]; j++) {
                    const vka_res *q = &g_wk.r[s2][j];
                    if (q->what == VKA_R_BUF && q->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && (q->flags & DMSH_VK_BF_RW) && ubq_rng(q->addr, q->size, r->addr, us)) return 1;
                }
                { VkDescriptorBufferInfo bi; int made; if (!ub_shadow(r->addr, us, &bi, &made)) return 1; if ((made_n += made) > UB_MEMO) return 1; }
                break; }
            default: break;
            }
        }
    }
    if (!mesh) for (int i = 0; i < 16; i++) if (d->vbuf[i].address && vka_ub_pending_overlap(d->vbuf[i].address, d->vbuf[i].size)) return 1;
    uint64_t ind = dw ? dw->ind : di->ind, mdi = dw ? dw->mdi_cnt : di->mdi_cnt, rec = dw ? 16 : 20;
    if (!VKA_ENV("DM_VK_UB_DEFER_IDX", 1)) return ind || mdi || (di && di->ibuf);
    if (di && di->ibuf) {   // a direct draw reads count indices from ibuf (no first index in NVN's record); an indirect one's count is the GPU's: to the end
        if (vka_ub_pending_overlap(di->ibuf, ubq_index_len(di->itype, di->count, ind || mdi))) return 1;
    }
    if (mdi) {   // the whole group is drawn at its first record (vkCmdDraw*IndirectCount): max records of stride, and the count word
        uint32_t mx = dw ? dw->mdi_max : di->mdi_max, stride = dw ? dw->mdi_stride : di->mdi_stride;
        if (vka_ub_pending_overlap(ind, ubq_mdi_len(mx, stride, rec)) || vka_ub_pending_overlap(mdi, 4)) return 1;
    } else if (ind && vka_ub_pending_overlap(ind, rec)) return 1;
    return 0;
}
enum { OFF_MAX = 128 };   // DM_VK_DRAW_OFF / DM_VK_DISPATCH_OFF: the most keys each takes
static int draw_off(vka_shader *const *sh, int n);   // (below: vka_mesh.inc asks it too)
#include "vka_mesh.inc"
// DM_VK_DRAW_OFF=<key>[,<key>...] (switch, live: read once a frame; off): draws with any of these shaders (vertex, pixel, task or mesh; an emulated mesh draw by its
// task, mesh or pixel shader) are left out before they record anything, the way DM_VK_MESH_DRAWS=0 leaves out every mesh draw. For geometry a profile names as optional
// (dm/games/README.md `graphics_off`; the Android launcher's Advanced graphics): a draw left out writes nothing, so what was drawn there before shows (the sky, the
// ground), as when the game does not draw it. List every variant a profile's effect is drawn with, a depth pre-pass's included, or its colour pass leaves holes
static uint64_t g_doff_k[OFF_MAX]; static int g_doff_n; static uint64_t g_doff_frame = ~0ull;
static int draw_off(vka_shader *const *sh, int n) {
    if (vka_frame() != g_doff_frame) {
        g_doff_frame = vka_frame(); g_doff_n = 0;
        static char b[OFF_MAX * 17 + 1];
        if (vka_env_str("DM_VK_DRAW_OFF", b, sizeof b))
            for (const char *q = b; *q && g_doff_n < OFF_MAX;) { char *e; unsigned long long kv = strtoull(q, &e, 16); if (e == q) break; g_doff_k[g_doff_n++] = kv; q = *e == ',' ? e + 1 : e; }
        static int said; if (g_doff_n && !said++) VLOG("draws left out by their shaders (DM_VK_DRAW_OFF): %d keys", g_doff_n);
    }
    if (!g_doff_n) return 0;
    for (int i = 0; i < n; i++) if (sh[i]) for (int j = 0; j < g_doff_n; j++) if (sh[i]->key == g_doff_k[j]) { g_skipped++; return 1; }
    return 0;
}
void vka_draw(vka_dstate *d, const p_set_rt *rt, int has_rt, const p_scissor *sc, int has_sc, const p_draw *dw, const p_draw_idx *di) {
    if (vka_hung()) SKIPQ();
    if (!g_cb || !draws_on() || !statics()) SKIPQ();
    if (!d->inited) vka_dstate_reset(d);
    uint64_t mdi = dw ? dw->mdi_cnt : di->mdi_cnt; int mdi_i = dw ? dw->mdi_i : di->mdi_i;
    uint32_t mdi_max = dw ? dw->mdi_max : di->mdi_max, mdi_stride = dw ? dw->mdi_stride : di->mdi_stride;
    VkBuffer mdi_buffer = VK_NULL_HANDLE; VkDeviceSize mdi_offset = 0;
    if (mdi) {
        if (!V.indirect_count || !vk.vkCmdDrawIndirectCount || !vk.vkCmdDrawIndexedIndirectCount)
            SKIP("indirect-count draw requires drawIndirectCount and multiDrawIndirect");
        if (mdi_i != 0) return; // The first record emits the whole group; subsequent legacy records are for other backends.
        if (!mdi_max || mdi_max > V.props.limits.maxDrawIndirectCount || (mdi_stride & 3) || mdi_stride < (dw ? 16u : 20u))
            SKIP("invalid indirect-count maximum %u or stride %u", mdi_max, mdi_stride);
        if (!vka_addr(mdi, 4, &mdi_buffer, &mdi_offset, NULL) || (mdi_offset & 3))
            SKIP("indirect-count buffer is not aligned placed guest memory");
        static _Atomic int reported; if (!atomic_exchange(&reported, 1)) VLOG("indirect-count: native GPU count, max %u stride %u", mdi_max, mdi_stride);
    }
    d->b.base_instance = (uint32_t)(dw ? dw->base_instance : di->base_instance);
    // A direct draw of zero vertices, indices or mesh workgroups records nothing: it runs no invocations, writes no attachment and adds no occlusion sample (no query
    // begins for it, and an empty query segment reports 0 plus the lost count, the same; with the ring full it no longer counts as one lost sample). The stream is then
    // the guest's without the draw: a clear still pending on its targets goes out through pc_flush at the next pass boundary or non-state op. It sits before the mesh
    // split, so it covers plain, native mesh and emulated mesh draws, but not the emulated mesh path's own recursive draw (g_mesh_pull: its count is synthetic and it draws
    // indirectly), indirect-count and indirect draws (the GPU's counts), nor the GPU profiler's frames (which see what the game issued). Negative counts keep their own
    // paths (== 0 only). A plain return: g_skipped does not move. A plain or indexed draw still takes its DM_VK_DRAW_LOG index (mesh draws never logged at count 0).
    // Observable differences from the old path: occlusion results (a zero-count draw that hit the full query ring or a SKIP used to add one lost sample, pushing a
    // report towards visible; it now adds none), command-buffer chunk boundaries (no pass is opened for it), and, for an emulated mesh draw, DM_VK_MESH_DIAG_LIMIT's
    // ordinals and DM_VK_MESH_BATCH_FIT=0's old count-0 behaviour, which only DM_VK_ZERO_DRAW=0 brings back. DM_VK_ZERO_DRAW=0 (live) records the old path, for an A/B
    // (docs/reference/rendering.md, "Zero-grid dispatches and zero-count draws")
    if (!mdi && !g_mesh_pull && !vka_gp_active && !(dw ? dw->ind : di->ind) && (dw ? dw->count : di->count) == 0 && VKA_ENV("DM_VK_ZERO_DRAW", 1)) {
        if (!(dw && dw->prim == NVN_PRIM_MESH)) draw_log(d, NULL, dw, di);
        return;
    }
    vka_shader *sh[VKA_NSTAGE] = {0}; unsigned bad = 0;
    PT(0);
    // An NVN2 mesh draw (nvnCommandBufferDrawMeshTasks, hle_nvn.c): the task (optional) and mesh shaders of one program, the fragment stage's shader, in a mesh pipeline
    // (vka_pso.c pstate_fill) drawn with vkCmdDrawMeshTasksEXT: no vertex input, primitive type or index buffer
    const int mesh = dw && dw->prim == NVN_PRIM_MESH;
    // DM_VK_MESH_DRAWS=0 (a player's graphics option, live, default 1): every task/mesh draw is left out before it records anything, native or through the compute
    // fallback. What the game draws with mesh programs goes from the picture (Ocarina of Time: much of the foliage, the falling leaves, some models and effects), and the
    // fallback's compute, controller steps and pass breaks with it: by Kokiri Forest's scarecrow on the POCO F7 Ultra the GPU frame went from 48.2 to 29.5 ms (2026-11-15,
    // the same cut as DM_VK_MESH_DIAG_STAGE=3). Not a fix: a trade of picture for frame rate, which the player chooses
    if (mesh && !VKA_ENV("DM_VK_MESH_DRAWS", 1)) { g_skipped++; static _Atomic int n_; if (!atomic_fetch_add(&n_, 1)) VLOG("task/mesh draws left out (DM_VK_MESH_DRAWS=0, the graphics option): foliage and other mesh geometry are not drawn"); return; }
    if (mesh && !V.mesh) {
        if (R.on && vka_ub_active()) { vka_ub_hazard_end(); vka_rp_end(); }   // (its compute steps read guest memory: inline updates kept in the pass land first, "Inline uniform updates")
        if (!mesh_emulate(d, rt, has_rt, sc, has_sc, dw)) SKIP("task/mesh compute fallback failed; see shader/descriptor diagnostics");
        return;
    }
    if (mesh) {
        // (no fallback without the extension: the translated mesh programs exist only as mesh-stage modules, so a device without them draws neither the direct nor the indirect form)
        if (!V.mesh && VKA_ENV("DM_VK_SKIP_LOG", 0)) {   // diagnostic: what the skipped mesh draw would draw
            vka_shader *f_ = NULL, *m_ = NULL, *t_ = NULL; unsigned b_ = 0; const prog_t *mp_ = d->bst[7] ? d->bst[7] : d->bst[1];
            resolve(d->bst[1], 1, &f_, &b_); resolve(mp_, 7, &m_, &b_); resolve(mp_, 6, &t_, &b_);
            const tex_t *c0_ = has_rt && rt && rt->n > 0 ? rt->color[0] : NULL, *dz_ = has_rt && rt ? rt->depth : NULL;
            VLOG("skip log: mesh draw ts %016llx ms %016llx fs %016llx count %d%s, colour targets %d (0: serial %llu %ux%u format %#x), depth %llu %ux%u format %#x; channel mask %#x",
                 t_ ? (unsigned long long)t_->key : 0ull, m_ ? (unsigned long long)m_->key : 0ull, f_ ? (unsigned long long)f_->key : 0ull, dw->count, dw->ind ? " (indirect)" : "", has_rt && rt ? rt->n : -1,
                 c0_ ? (unsigned long long)c0_->serial : 0ull, c0_ ? c0_->d.width : 0, c0_ ? c0_->d.height : 0, c0_ ? c0_->d.format : 0,
                 dz_ ? (unsigned long long)dz_->serial : 0ull, dz_ ? dz_->d.width : 0, dz_ ? dz_->d.height : 0, dz_ ? dz_->d.format : 0, d->chmask.mask); }
        if (!V.mesh) SKIP("mesh draw (nvnCommandBufferDrawMeshTasks%s) on a device without VK_EXT_mesh_shader (or DM_VK_MESH=0): skipped", dw->ind ? "Indirect" : "");
        if (dw->ind && !vk.vkCmdDrawMeshTasksIndirectEXT) SKIP("indirect mesh draw: the driver has no vkCmdDrawMeshTasksIndirectEXT: skipped");
        // The program whose task and mesh shaders run: the fragment stage's when it has a mesh shader (a program's stages are bound together), else the one bound at the
        // mesh stage bit. Task and mesh come from the same program (a program's task shader feeds its own mesh shader)
        const prog_t *mp = d->bst[7];
        { vka_shader *m = NULL; unsigned b2 = 0; if (d->bst[1] && d->bst[1] != mp && resolve(d->bst[1], 7, &m, &b2) && (m || (b2 & 1u << 7))) mp = d->bst[1]; }
        if (!resolve(mp, 6, &sh[6], &bad) || !resolve(mp, 7, &sh[7], &bad) || !resolve(d->bst[1], 1, &sh[1], &bad)) SKIP("mesh draw skipped: no shader library");
        if (bad) SKIPQ();   // a refused or missing shader (logged when it was made)
        if (!sh[7]) SKIP("mesh draw with no mesh shader bound: skipped");
        if (draw_off(sh, VKA_NSTAGE)) return;
        if (d->bst[6] && d->bst[6] != mp) VRED_ONCE("mesh draw: a program bound at the task stage bit apart from the mesh program; drawn with the mesh program's own task shader, if any");
        // A pixel shader with per-primitive inputs reads what its mesh shader writes per primitive (Vulkan matches only equally decorated interfaces). The other way round
        // (a mesh shader with per-primitive outputs, a pixel shader without the decoration: vk_android_build.py leaves a pixel shader also drawn with vertex shaders per
        // vertex) the flags cannot tell whether it reads those locations: a red line
        if (sh[1] && (sh[1]->e->flags & DMSH_VK_F_MESH_PRIM) && !(sh[7]->e->flags & DMSH_VK_F_MESH_PRIM))
            SKIP("mesh draw: pixel shader %016llx reads per-primitive inputs that mesh shader %016llx does not write: skipped", (unsigned long long)sh[1]->key, (unsigned long long)sh[7]->key);
        if (sh[1] && !(sh[1]->e->flags & DMSH_VK_F_MESH_PRIM) && (sh[7]->e->flags & DMSH_VK_F_MESH_PRIM))
            VRED_ONCE("mesh draw: mesh shader %016llx writes per-primitive outputs and pixel shader %016llx has no per-primitive inputs: any it reads there are undefined", (unsigned long long)sh[7]->key, (unsigned long long)sh[1]->key);
        if (dw->first) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("mesh draw with first workgroup %d (count %d): drawn from 0 (the translated task / mesh shaders read their workgroup index with no base; open)", dw->first, dw->count); }
        if (!dw->ind && dw->count <= 0) return;   // (an indirect draw's count is the GPU's)
        if (d->tf_on) VRED_ONCE("transform feedback with a mesh draw: drawn without capture");
    } else {
        if (g_mesh_pull) { sh[0] = g_mesh_pull; sh[1] = g_mesh_fragment; }
        else for (int st = 0; st < 5; st++) if (!resolve(d->bst[st], st, &sh[st], &bad)) SKIP("draw skipped: no shader library");
        if (bad) SKIPQ();   // a refused or missing shader (logged when it was made)
        if (!sh[0]) SKIP("draw with no vertex shader bound: skipped");
        if (!g_mesh_pull && draw_off(sh, 5)) return;
        if (!g_mesh_pull && sh[1] && (sh[1]->e->flags & DMSH_VK_F_MESH_PRIM)) SKIP("pixel shader %016llx reads per-primitive mesh outputs and is drawn with a vertex shader: skipped", (unsigned long long)sh[1]->key);
        if (d->rast_discard && d->tf_on) SKIP("transform feedback is not on Vulkan yet (F_TF): the draw is skipped");
        if (d->tf_on) VRED_ONCE("transform feedback is not on Vulkan yet: the draw is drawn without capture");
    }
    if (d->poly.cull == NVN_FACE_FRONT_AND_BACK && !d->rast_discard) return;
    int prim = dw ? dw->prim : di->prim, expand = 0;
    VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;   // (a mesh pipeline's: every translated mesh shader outputs triangles)
    if (!mesh) {
        topo = topology(prim, &expand);
        if (expand < 0) SKIP("primitive type %d not on Vulkan: the draw is skipped", prim);
        if (topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) SKIP("tessellation patches are not on Vulkan yet (no patch size is recorded): the draw is skipped");
    }
    uint64_t ind = dw ? dw->ind : di->ind;
    // A geometry shader that writes memory makes those writes in the run that claims its primitive (vka_spv_gs_claim): a zeroed word per primitive at VKA_GS_CLAIM_BINDING.
    // Primitive IDs restart with each instance and an indirect draw's count is the GPU's, so those draws take the shader as it is (each run writing)
    g_claim_words = 0;
    if (sh[2] && sh[2]->gs_fx > 0) {
        int inst_n = dw ? dw->instances : di->instances;
        if (!ind && inst_n <= 1) { int32_t c = dw ? dw->count : di->count; g_claim_words = c > 0 ? (uint32_t)c : 1; }
        else VRED_ONCE("geometry shader %016llx writes memory in an %s draw: drawn without the claim, its writes repeated by the device's runs of each primitive", (unsigned long long)sh[2]->key, ind ? "indirect" : "instanced");
    }
    int quad_ind = expand == 1 && ind && dw && !mdi && vka_qdx_on();   // a non-indexed indirect quad draw: its record converted on compute (qdx_args, "Indirect quad draws")
    if (expand && ind && !quad_ind)
        SKIP("an indirect draw of %s is not on Vulkan yet: skipped", expand != 1 ? "a line loop" : di ? "indexed quads" : mdi ? "multi-draw quads" : "quads (DM_VK_QUAD_IND=0)");

    PT(1);
    // The last draw's shaders' layout (layouts live as long as the device): the layout table's lock and hash a draw
    static vka_shader *lsh[VKA_NSTAGE]; static vka_layout llay; static int lok;
    vka_layout lay;
    if (lok && !memcmp(lsh, sh, sizeof lsh)) lay = llay;
    else { lok = 0; if (!vka_layout_of(sh, 0, &lay)) SKIP("draw skipped: no pipeline layout"); memcpy(lsh, sh, sizeof lsh); llay = lay; lok = 1; }
    // Images first used by this draw are made (cleared or uploaded) outside the render pass, then the pass opens over the bound targets
    PT(2);
    walk_all(d, sh);
    if (R.on && vka_ub_active() && ub_hazard(d, sh, dw, di, mesh)) { vka_ub_hazard_end(); vka_rp_end(); }   // (vka_exec.c "Inline uniform updates")
    if (make_images(d, sh, 1)) { vka_rp_end(); make_images(d, sh, 0); }
    int bh = R.on && R.bar_pending ? bar_hazard(sh, d) : BH_NONE;
    if (bh) { g_bar_late++; g_bar_late_why[bh]++; vka_rp_end(); }   // the game barrier taken inside the pass is needed here: the pass ends (its barrier: the draws before it read, its attachment writes visible) first
    if (vka_nan_on() >= 2 && sh[1] && !d->rast_discard && vka_nan_probe(sh[1]->key)) {   // DM_VK_NANSCAN_FS: this draw's sampled textures, scanned before it
        char why[8]; int n = vka_walk(&d->b, 1, sh[1]->e, sh[1]->b, sh[1]->lib->h->ssbo_align, 0, rd_cb, NULL, g_res, 512, NULL, why, sizeof why), m = 0;
        static vka_img *ims[64]; static int bs[64], ts[64];
        for (int i = 0; i < n && m < 64; i++) if (g_res[i].what == VKA_R_TEX && g_res[i].tid) { ims[m] = vka_tex_id_img(g_res[i].tid, g_cb); bs[m] = g_res[i].binding; ts[m++] = g_res[i].tid;
            static _Atomic int nd; if (atomic_fetch_add(&nd, 1) < 32) { char why[320]; vka_tex_id_desc(g_res[i].tid, why, sizeof why); vka_img *im = ims[m - 1];
                if (getenv("DM_VK_NANSCAN_DUMP") && im && im->d.format >= 0x79 && im->d.format <= 0x94) vka_tex_id_dump(g_res[i].tid);
                vka_tex_id_check(g_res[i].tid);
                VLOG("NaN scan: input binding %u dim %#x texture ID %d sampler %d: %s; image inited %d gpu_owned %d track %d", g_res[i].binding, g_res[i].dim, g_res[i].tid, g_res[i].sid, why, im ? im->inited : -1, im ? im->gpu_owned : -1, im ? im->track : -1); } }
        int on = R.on; vka_rp_end(); (void)on;
        vka_nan_inputs(g_cb, ims, bs, ts, m);
    }
    vka_span mi = {0};   // an indirect mesh draw's Vulkan record, made outside the pass (mesh_ind_args)
    if (mesh && dw->ind && !mesh_ind_args(dw->ind, sh[6] ? V.task_groups : V.mesh_groups, &mi))
        SKIP("indirect mesh draw: its record at %#llx is not aligned placed guest RAM (or no scratch memory): skipped", (unsigned long long)dw->ind);
    vka_span qi = {0};   // an indirect quad draw's VkDrawIndexedIndirectCommand, made outside the pass (qdx_args)
    if (quad_ind && !qdx_args(ind, &qi)) SKIP("indirect quad draw: its record at %#llx is not aligned placed guest RAM (or no conversion pipeline or scratch memory): skipped", (unsigned long long)ind);
    if (!rp_begin(rt, has_rt, d)) SKIPQ();
    vka_pscan_draw(sh[1] ? sh[1]->key : 0);   // (diagnostic: DM_VK_PASSSCAN)
    if (!R.swrite && draw_writes(sh, d)) R.swrite = 1;   // (a game barrier in this pass from now on ends it: vka_rp_game_barrier)
    if (!V.vstores) vtx_store_note(sh);   // (Mali: vertex-pipeline stores the device has no feature for)
    d->b.samples = R.samples;
    vka_gkey k; memset(&k, 0, V.vin_dyn ? offsetof(vka_gkey, va) : sizeof k);   // (va, vb: only without vertex input dynamic state, vin_build; the pipeline lookup reads no further then)
    k.ncolor = (uint8_t)R.ncolor; k.samples = (uint8_t)R.samples; k.dfmt = R.df; k.sfmt = R.sf;
    k.topo = mesh ? 0 : (uint8_t)topo_class(topo);
    k.poly_mode = (uint8_t)(d->poly.mode == NVN_POLYGON_MODE_LINE && V.fill_lines ? VK_POLYGON_MODE_LINE : d->poly.mode == NVN_POLYGON_MODE_POINT && V.fill_lines ? VK_POLYGON_MODE_POINT : VK_POLYGON_MODE_FILL);
    k.depth_clamp = d->depth_clamp && V.depth_clamp; k.a2c = d->ms.a2c != 0;
    if (d->color.logic_op != NVN_LOGIC_OP_COPY && V.logic_op) { k.logic_en = 1; k.logic_op = (uint8_t)d->color.logic_op; }
    k.gl_depth = !vka_depth_zero();
    const vka_shader *fs = d->rast_discard ? NULL : sh[1];
    // The pixel shader's module (android/SHADERS.md "Variants"): MOD_UINT when every target it writes is a UINT attachment, MOD_UINT_MIXED when the UINT ones are exactly its
    // uint_mask, MOD_DUAL when target 0 blends with a SRC1 factor; else the base. The alpha test is the base's specialization constant in every variant
    uint32_t umask = 0, amask = 0;
    for (uint32_t i = 0; i < R.ncolor; i++) if (R.cf[i]) { amask |= 1u << i; if (R.ckind[i] == 1) umask |= 1u << i; }
    int variant = DMSH_VK_MOD_BASE;
    if (fs) {
        uint32_t fm = fs->e->fout_mask;
        if ((umask & fm) && (umask & fm) == (amask & fm) && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_UINT)) variant = DMSH_VK_MOD_UINT;
        else if ((umask & fm) && fs->e->uint_mask == (umask & fm) && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_UINT_MIXED)) variant = DMSH_VK_MOD_UINT_MIXED;
        else if ((d->color.blend_en & 1) && V.dual_src && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_DUAL)) {
            blend_st b0 = adv_blend(d->blend[0]);
            if (is_src1(b0.src_rgb) || is_src1(b0.dst_rgb) || is_src1(b0.src_a) || is_src1(b0.dst_a)) variant = DMSH_VK_MOD_DUAL;
        }
        if ((fs->e->flags & DMSH_VK_F_ALPHA_TEST) && d->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS) k.alpha_func = (uint8_t)d->color.alpha_func;
    }
    // No library variant for a float output into an integer attachment (the library has MOD_UINT only for outputs made of integer bits or constants): the base module
    // with those outputs retyped as the integer vectors of their bits (VKA_FS_RETYPE, vka_spv_fout_retype), which is what the hardware writes. DM_VK_FOUT_RETYPE=0: not written, as before
    // Only a module that was rewritten is used (one the rewrite refuses falls back to the base module, whose float outputs those targets then do not take: written = 0 below).
    // MOD_UINT_MIXED / MOD_DUAL pipelines keep their variant; a float output there into another integer target stays unwritten (open)
    if (fs && variant == DMSH_VK_MOD_BASE && VKA_ENV("DM_VK_FOUT_RETYPE", 1)) {
        uint32_t fu = 0, fsm = 0;
        for (uint32_t i = 0; i < R.ncolor; i++) if (R.cf[i] && (R.ckind[i] == 1 || R.ckind[i] == 2) && (fs->e->fout_mask >> i & 1) && (fs->e->fout_types >> (2 * i) & 3) == DMSH_VK_TYPE_FLOAT) { if (R.ckind[i] == 1) fu |= 1u << i; else fsm |= 1u << i; }
        if ((fu | fsm) && vka_shader_fout_retyped((vka_shader *)fs, fu, fsm)) variant = VKA_FS_RETYPE;
    }
    k.fs_variant = (uint8_t)variant; k.gs_fx = g_claim_words != 0;
    int src1_used = 0;
    for (uint32_t i = 0; i < R.ncolor; i++) {
        k.cfmt[i] = R.cf[i];
        if (!R.cf[i]) continue;
        uint32_t m = d->chmask.mask >> (4 * i) & 0xf;
        int written = fs && (fs->e->fout_mask >> i & 1);
        int out_cls = !fs ? 0 : variant == DMSH_VK_MOD_UINT || (variant == DMSH_VK_MOD_UINT_MIXED && (fs->e->uint_mask >> i & 1)) ? DMSH_VK_TYPE_UINT : (int)(fs->e->fout_types >> (2 * i) & 3);
        int att_cls = R.ckind[i] == 1 ? DMSH_VK_TYPE_UINT : R.ckind[i] == 2 ? DMSH_VK_TYPE_SINT : DMSH_VK_TYPE_FLOAT;
        if (variant == VKA_FS_RETYPE && out_cls == DMSH_VK_TYPE_FLOAT && att_cls != DMSH_VK_TYPE_FLOAT) out_cls = att_cls;   // (retyped in the module: vka_pso.c fout_masks)
        if (written && out_cls != att_cls) {   // Vulkan leaves a class mismatch undefined: the target is not written (SINT attachments have no variant yet)
            static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("fragment shader %016llx writes a %s output to a %s target %u: that target is not written", (unsigned long long)fs->key,
                                                                       out_cls == 0 ? "float" : out_cls == 1 ? "sint" : "uint", att_cls == 0 ? "float" : att_cls == 1 ? "sint" : "uint", i);
            written = 0;
        }
        k.att[i].mask = written ? (uint8_t)m : 0;   // outputs the shader does not write leave the target as it was (Maxwell writes only the shader's outputs)
        if (written && (d->color.blend_en >> i & 1) && att_cls == DMSH_VK_TYPE_FLOAT) {
            blend_st b = adv_blend(d->blend[i]);
            if (variant != DMSH_VK_MOD_DUAL && (is_src1(b.src_rgb) || is_src1(b.dst_rgb) || is_src1(b.src_a) || is_src1(b.dst_a))) {   // no second source: it reads as zero
                src1_used = 1; b.src_rgb = zero_src1(b.src_rgb); b.dst_rgb = zero_src1(b.dst_rgb); b.src_a = zero_src1(b.src_a); b.dst_a = zero_src1(b.dst_a); }
            k.att[i] = (typeof(k.att[i])){1, (uint8_t)bfac(b.src_rgb), (uint8_t)bfac(b.dst_rgb), (uint8_t)bop(b.eq_rgb), (uint8_t)bfac(b.src_a), (uint8_t)bfac(b.dst_a), (uint8_t)bop(b.eq_a), (uint8_t)m};
            // ONE, ZERO with ADD means "the source", but Adreno's blender takes ZERO times a NaN in the target as NaN, so a NaN once in a target outlives every such copy over
            // it. Drawn without blending, the target takes the source, and the pipeline is an unblended draw's. DM_VK_BLEND_COPY=0 (live): blended as the game asks
            // (docs/reference/rendering.md, "A NaN kept in a target by ONE, ZERO blending")
            if (VKA_ENV("DM_VK_BLEND_COPY", 1) && k.att[i].src == VK_BLEND_FACTOR_ONE && k.att[i].dst == VK_BLEND_FACTOR_ZERO && k.att[i].op == VK_BLEND_OP_ADD &&
                k.att[i].srca == VK_BLEND_FACTOR_ONE && k.att[i].dsta == VK_BLEND_FACTOR_ZERO && k.att[i].opa == VK_BLEND_OP_ADD) k.att[i] = (typeof(k.att[i])){.mask = (uint8_t)m};
        }
    }
    if (src1_used) VRED_ONCE("a SRC1 blend factor with no dual-source module (MOD_DUAL; the profile's dual_want.tsv) or no dualSrcBlend: the second source reads as zero");

    PT(3);
    if (!mesh) vin_build(d, sh[0], &k);
    PT(4);
    int waits = 1;
    if (VKA_ENV("DM_VK_PSO_WAIT_MS", 0) > 0) {   // which draws a pipeline in the making skips (vka_psogate.h)
        uint32_t nc = 0; int opq = 0;
        for (uint32_t i = 0; i < R.ncolor; i++) if (k.cfmt[i] && k.att[i].mask) { nc++; if (!k.att[i].en) opq = 1; }
        int ds = !d->rast_discard && ((R.df != VK_FORMAT_UNDEFINED && d->ds.dt && d->ds.dw) || (R.sf != VK_FORMAT_UNDEFINED && d->ds.st && (d->st_wmask[0] || d->st_wmask[1])));
        waits = vkpg_draw_waits(draw_writes(sh, d), d->rast_discard != 0, ds, opq, nc, R.area.extent.width, R.area.extent.height);
    }
    memset(g_rt_u, 0, sizeof g_rt_u); memset(g_rt_s, 0, sizeof g_rt_s);
    for (int st = 0; st < VKA_NSTAGE; st++) if (st != 5 && sh[st] && g_wk.n[st] > 0) {
        int slot = gfx_tex_slot(st), var = st == 1 ? k.fs_variant : DMSH_VK_MOD_BASE;
        uint32_t fu_ = 0, fs_ = 0;
        if (st == 1 && k.fs_variant == VKA_FS_RETYPE) for (uint32_t ci_ = 0; ci_ < k.ncolor && ci_ < 8; ci_++) {
            int c_ = vkf_int_class(k.cfmt[ci_]);
            if (c_ && (sh[1]->e->fout_mask >> ci_ & 1) && (sh[1]->e->fout_types >> (2 * ci_) & 3) == DMSH_VK_TYPE_FLOAT) { if (c_ == 1) fu_ |= 1u << ci_; else fs_ |= 1u << ci_; }
        }
        uint32_t vu_ = st == 0 ? k.vin_u : 0, vs_ = st == 0 ? k.vin_s : 0;
        int gf_ = st == 2 ? (int)k.gs_fx : 0;
        uint64_t tu_ = 0, ts_ = 0;
        gfx_img_retype_of(sh[st], st, slot, g_wk.r[st], g_wk.n[st], var, fu_, fs_, vu_, vs_, gf_, &tu_, &ts_);
        g_rt_u[st] = tu_; g_rt_s[st] = ts_; k.tex_u[slot] = tu_; k.tex_s[slot] = ts_;
    }
    VkPipeline p = vka_gfx_pipeline(sh, &lay, &k, waits);
    if (!p) { memset(g_rt_u, 0, sizeof g_rt_u); memset(g_rt_s, 0, sizeof g_rt_s); SKIPQ(); }
    if (!DY.valid || !g_dyn_filter || DY.pipe != p) {
        vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); DY.pipe = p; VB.vin_stale = 1;
        g_pd[0].n = 0;   // strict Adreno safety: invalidate push descriptor memo on pipeline bind
        if (!k.ncolor) g_nc_bound = 1;   // (blend_dyn: Turnip takes such a pipeline's colour blend state as its own)
    }
    if (vka_nan_on()) vka_nan_draw(mesh ? sh[7]->key : sh[0]->key, fs ? fs->key : 0);
    PT(5);
    int bound_ = bind_sets(d, sh, &lay, VK_PIPELINE_BIND_POINT_GRAPHICS, NULL);
    memset(g_rt_u, 0, sizeof g_rt_u); memset(g_rt_s, 0, sizeof g_rt_s);
    if (!bound_) SKIPQ();
    texstat_rt(sh[1], rt, has_rt);   // (diagnostic: DM_VK_TEXSTAT_FS)
    PT(6);
    if (!mesh) vin_bind(d);

    // Viewport and scissor. The translator writes clip space for Metal (y up, origin upper left): Metal's viewport, flipped for a lower-left window origin as on Metal, then given
    // a negative height, maps it as Metal does (android/SHADERS.md "Depth and Y")
    float vx = d->has_vp ? d->vp[0][0] : 0, vy = d->has_vp ? d->vp[0][1] : 0, vw = d->has_vp ? d->vp[0][2] : (float)R.area.extent.width, vh = d->has_vp ? d->vp[0][3] : (float)R.area.extent.height;
    if (vka_origin_ll()) { vy += vh; vh = -vh; }
    { uint32_t sw; memcpy(&sw, d->vp_sw[0], 4);
      if (sw == 0x100) { vy += vh; vh = -vh; }
      else if (sw) VRED_ONCE("viewport swizzle %d,%d,%d,%d not implemented (drawn unswizzled)", d->vp_sw[0][0], d->vp_sw[0][1] ^ 2, d->vp_sw[0][2] ^ 4, d->vp_sw[0][3] ^ 6); }
    float n0 = d->dr[0] < 0 ? 0 : d->dr[0] > 1 ? 1 : d->dr[0], n1 = d->dr[1] < 0 ? 0 : d->dr[1] > 1 ? 1 : d->dr[1];
    if (!vw) vw = 1; if (!vh) vh = 1;
    VkViewport vp = {vx, vy + vh, vw, -vh, n0, n1};
    // The scene's jitter (vka_ndsr.c DM_VK_NDSR_JITTER): what the draw puts at p lands at p + jitter. Draws that test depth only: a full-screen pass over the scene depth
    // with its test off (lighting, fog) reads its inputs where they were drawn, and moving its triangle would move the coordinates it interpolates off the texels
    // DM_VK_NDSR_JITTER_DRAWS (diagnostic, live): 0 the draws that test depth (default), 1 those that write it, 2 every draw of the pass
    if (R.jit) {
        int jm = VKA_ENV("DM_VK_NDSR_JITTER_DRAWS", 0);
        if (jm == 2 || (jm == 1 ? d->ds.dt && d->ds.dw : d->ds.dt)) { vp.x += R.jxy[0]; vp.y += R.jxy[1]; R.jd++; } else R.jn++;
    }
    DY_SET(vp, vp, vk.vkCmdSetViewport(g_cb, 0, 1, &vp));
    VkRect2D scr = R.area;
    if (has_sc && !d->rast_discard) {
        int64_t x0 = sc->x < 0 ? 0 : sc->x, y0 = sc->y < 0 ? 0 : sc->y, x1 = (int64_t)sc->x + sc->w, y1 = (int64_t)sc->y + sc->h;
        if (x1 > R.area.extent.width) x1 = R.area.extent.width; if (y1 > R.area.extent.height) y1 = R.area.extent.height;
        if (x1 <= x0 || y1 <= y0) return;   // an empty scissor: nothing drawn
        scr = (VkRect2D){{(int32_t)x0, (int32_t)y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
    }
    { int xs = VKA_ENV("DM_VK_XP_SCISSOR", 0);   // experiment (wrong picture): every draw's scissor cut to xs x xs pixels, to split a pass's GPU time into per-pixel and per-draw work
      if (xs > 0) { if (scr.extent.width > (uint32_t)xs) scr.extent.width = (uint32_t)xs; if (scr.extent.height > (uint32_t)xs) scr.extent.height = (uint32_t)xs; } }
    DY_SET(sc, scr, vk.vkCmdSetScissor(g_cb, 0, 1, &scr));
    // Rasterizer and depth / stencil
    DY_SET1(cull, (uint32_t)(d->poly.cull == NVN_FACE_FRONT ? VK_CULL_MODE_FRONT_BIT : d->poly.cull == NVN_FACE_BACK ? VK_CULL_MODE_BACK_BIT : d->poly.cull == NVN_FACE_FRONT_AND_BACK ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE), vk.vkCmdSetCullMode(g_cb, DY.cull));
    DY_SET1(ff, (uint32_t)((d->poly.front == NVN_FRONT_FACE_CCW) != vka_queue_origin_ll() ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE), vk.vkCmdSetFrontFace(g_cb, DY.ff));   // as nvn_mtl.m's winding
    // A mesh pipeline has no input assembly: the topology and primitive restart are not set for it, and set again at the next draw that has them (its pipeline bind may
    // have left them undefined)
    if (mesh) DY.topo = DY.pr = ~0u;
    else DY_SET1(topo, (uint32_t)(topo), vk.vkCmdSetPrimitiveTopology(g_cb, DY.topo));
    int hd = R.df != VK_FORMAT_UNDEFINED, hs = R.sf != VK_FORMAT_UNDEFINED;
    DY_SET1(dt, (uint32_t)(hd && d->ds.dt), vk.vkCmdSetDepthTestEnable(g_cb, DY.dt));
    DY_SET1(dw, (uint32_t)(hd && d->ds.dt && d->ds.dw), vk.vkCmdSetDepthWriteEnable(g_cb, DY.dw));
    DY_SET1(dc, (uint32_t)(d->ds.df >= 1 && d->ds.df <= 8 ? (VkCompareOp)(d->ds.df - 1) : VK_COMPARE_OP_ALWAYS), vk.vkCmdSetDepthCompareOp(g_cb, DY.dc));
    // The depth bounds test (SetDepthBounds): a fragment passes when the depth already stored at its sample lies in [lo, hi]. Bounds no stored depth can meet (min above max,
    // out of range, NaN) go to the GPU as (1, 0), which rejects every fragment as the Switch's GPU does, the pixel shader's side effects included; Vulkan takes bounds in
    // [0, 1] only (no VK_EXT_depth_range_unrestricted). Without a depth attachment there is no stored depth and no test. A device without depthBounds ignores the bounds, as
    // before (Banana Native v0.3.51, 94009e1d)
    { float bb[2]; int kind = hd && V.depth_bounds ? dbnd_resolve(d->dbnd.on, d->dbnd.lo, d->dbnd.hi, bb) : DBND_OFF;
      if (kind == DBND_EMPTY) { bb[0] = 1; bb[1] = 0; }
      static _Atomic int told_;   // what the game asked for, once, when the device cannot test it
      if (hd && !V.depth_bounds && d->dbnd.on && dbnd_resolve(1, d->dbnd.lo, d->dbnd.hi, (float[2]){0}) != DBND_OFF && !atomic_exchange(&told_, 1))
          VLOG("depth bounds (%g, %g) asked for, but the device has no depthBounds feature (or DM_VK_DEPTH_BOUNDS=0): the bounds are ignored", d->dbnd.lo, d->dbnd.hi);
      DY_SET1(dbt, (uint32_t)(kind != DBND_OFF), vk.vkCmdSetDepthBoundsTestEnable(g_cb, DY.dbt));
      if (kind != DBND_OFF) DY_SET(dbb, bb, vk.vkCmdSetDepthBounds(g_cb, bb[0], bb[1])); }
    DY_SET1(stt, (uint32_t)(hs && d->ds.st), vk.vkCmdSetStencilTestEnable(g_cb, DY.stt));
    if (DY.stt) {
        #define SOP(x) ((x) >= 1 && (x) <= 8 ? (VkStencilOp)((x) - 1) : VK_STENCIL_OP_KEEP)
        #define SCMP(x) ((x) >= 1 && (x) <= 8 ? (VkCompareOp)((x) - 1) : VK_COMPARE_OP_ALWAYS)
        uint32_t so[8] = {SOP(d->ds.fail_f), SOP(d->ds.zpass_f), SOP(d->ds.zfail_f), SCMP(d->ds.sf_f), SOP(d->ds.fail_b), SOP(d->ds.zpass_b), SOP(d->ds.zfail_b), SCMP(d->ds.sf_b)};
        if (!DY.sop_valid || !g_dyn_filter || memcmp(DY.sop, so, sizeof DY.sop)) {
            memcpy(DY.sop, so, sizeof DY.sop);
            vk.vkCmdSetStencilOp(g_cb, VK_STENCIL_FACE_FRONT_BIT, so[0], so[1], so[2], so[3]);
            vk.vkCmdSetStencilOp(g_cb, VK_STENCIL_FACE_BACK_BIT, so[4], so[5], so[6], so[7]);
        }
        #undef SOP
        #undef SCMP
        uint32_t sm[6] = {d->st_vmask[0], d->st_vmask[1], d->st_wmask[0], d->st_wmask[1], d->st_ref[0], d->st_ref[1]};
        if (!DY.sop_valid || !g_dyn_filter || memcmp(DY.smask, sm, sizeof DY.smask)) {
            memcpy(DY.smask, sm, sizeof DY.smask);
            vk.vkCmdSetStencilCompareMask(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[0]); vk.vkCmdSetStencilCompareMask(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[1]);
            vk.vkCmdSetStencilWriteMask(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[2]); vk.vkCmdSetStencilWriteMask(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[3]);
            vk.vkCmdSetStencilReference(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[4]); vk.vkCmdSetStencilReference(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[5]);
        }
        DY.sop_valid = 1;
    }
    int bias_bit = d->poly.mode == NVN_POLYGON_MODE_POINT ? NVN_POLYGON_OFFSET_ENABLE_POINT : d->poly.mode == NVN_POLYGON_MODE_LINE ? NVN_POLYGON_OFFSET_ENABLE_LINE : NVN_POLYGON_OFFSET_ENABLE_FILL;
    int bias = (d->poly.offset_en & bias_bit) != 0;
    DY_SET1(dbe, (uint32_t)(bias), vk.vkCmdSetDepthBiasEnable(g_cb, DY.dbe));
    if (bias) {
        float db[3] = {d->po.units, V.depth_bias_clamp ? d->po.clamp : 0, d->po.factor};
        if (!DY.db_valid || !g_dyn_filter || memcmp(DY.db, db, sizeof DY.db)) {
            memcpy(DY.db, db, sizeof DY.db);
            vk.vkCmdSetDepthBias(g_cb, db[0], db[1], db[2]);
        }
        DY.db_valid = 1;
    }
    DY_SET1(rd, (uint32_t)(d->rast_discard != 0), vk.vkCmdSetRasterizerDiscardEnable(g_cb, DY.rd));
    DY_SET(bc, d->blend_color, vk.vkCmdSetBlendConstants(g_cb, d->blend_color));
    // blend_dyn: with EDS3 the pipeline has no colour blend state of its own (vka_pso.c gkey_blendless): the key's, for every attachment of the pass, gaps included
    if (V.eds3 && k.ncolor) {
        uint32_t cn = k.ncolor > 8 ? 8 : k.ncolor;
        dy_blend cbs; cbs.n = cn;
        for (uint32_t i = 0; i < cn; i++) {
            cbs.en[i] = k.att[i].en; cbs.wm[i] = k.att[i].mask;
            cbs.eq[i] = (VkColorBlendEquationEXT){(VkBlendFactor)k.att[i].src, (VkBlendFactor)k.att[i].dst, (VkBlendOp)k.att[i].op,
                                                  (VkBlendFactor)k.att[i].srca, (VkBlendFactor)k.att[i].dsta, (VkBlendOp)k.att[i].opa};
        }
        // Sent again after a pipeline with no colour attachment, filtered or not: Turnip takes such a pipeline's colour blend state as its own, the three EDS3 states
        // included though the pipeline names them dynamic (tu_pipeline.cc: an empty blend state rather than a dynamic one), so binding it replaces the state set before.
        // The filter, which compares with what it last sent, skipped it at the next pass: Ocarina of Time's Hyrule Field pond drew without its blend, yellow-green
        // (2026-11-29, rendering.md "A pipeline per blend state on the Vulkan replay")
        int nc = g_nc_bound; g_nc_bound = 0;
        if (nc || !DY.valid || !g_dyn_filter || DY.cbs.n != cn
            || memcmp(DY.cbs.en, cbs.en, cn * sizeof cbs.en[0])
            || memcmp(DY.cbs.wm, cbs.wm, cn * sizeof cbs.wm[0])
            || memcmp(DY.cbs.eq, cbs.eq, cn * sizeof cbs.eq[0])) {
            DY.cbs.n = cn;
            memcpy(DY.cbs.en, cbs.en, cn * sizeof cbs.en[0]);
            memcpy(DY.cbs.wm, cbs.wm, cn * sizeof cbs.wm[0]);
            memcpy(DY.cbs.eq, cbs.eq, cn * sizeof cbs.eq[0]);
            vk.vkCmdSetColorBlendEnableEXT(g_cb, 0, cn, cbs.en); vk.vkCmdSetColorBlendEquationEXT(g_cb, 0, cn, cbs.eq); vk.vkCmdSetColorWriteMaskEXT(g_cb, 0, cn, cbs.wm);
        }
    }
    if (!DY.valid) vk.vkCmdSetLineWidth(g_cb, 1.0f);
    // Vulkan restarts list and patch topologies only with features the replay device does not enable (Banana Native 1a21b22f, from peanuts-native 9c7526fa3, MIT)
    int strip_or_fan = topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN
                    || topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY || topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    int restart = di && d->restart.on && strip_or_fan;
    if (restart) { uint32_t all = di->itype == 0 ? 0xff : di->itype == 1 ? 0xffff : 0xffffffffu; if (d->restart.index != all) VRED_ONCE("primitive restart index %#x is not the all-ones index Vulkan restarts at", d->restart.index); }
    if (!mesh) DY_SET1(pr, (uint32_t)(restart), vk.vkCmdSetPrimitiveRestartEnable(g_cb, DY.pr));
    DY.valid = 1;
    // Counting samples passed: the pass's first draw (or the first after a report or reset) begins an occlusion query. With DM_VK_OQ_REUSE (or its trace) the first draw
    // of each report's segment names the report by content: k1 its shaders, counts, index and first vertex buffer; k2 the bytes of its vertex stage's uniform buffers
    // (the object's transform), since the game's report addresses move every frame (docs/RESULTADOS-ETAPA1-2026-11-15.md, seventh step)
    { uint64_t k1 = 0, k2 = 0;
      if (vka_oq_key_wanted()) {
          #define OQMIX(h, v) ((h) = ((h) ^ (uint64_t)(v)) * 0x100000001b3ull, (h) ^= (h) >> 29)
          k1 = 0xcbf29ce484222325ull; OQMIX(k1, sh[0] ? sh[0]->key : 0); OQMIX(k1, sh[1] ? sh[1]->key : 0); OQMIX(k1, mesh ? sh[7]->key : 0);
          OQMIX(k1, dw ? (uint64_t)(uint32_t)dw->count : (uint64_t)(uint32_t)di->count); OQMIX(k1, dw ? (uint64_t)(uint32_t)dw->first : di->ibuf); OQMIX(k1, di ? (uint64_t)(uint32_t)di->base_vertex : 0);
          OQMIX(k1, (uint64_t)(uint32_t)(dw ? dw->instances : di->instances)); OQMIX(k1, d->vbuf[0].address);
          // A uniform buffer at the address the previous report's first draw had in that binding is the scene's (camera, time), not the object's: left out, so a
          // camera move does not rename every object (its visibility then changes, which the reuse repeats up to n - 1 frames late, as for a still object)
          static uint64_t prev[32]; k2 = 0xcbf29ce484222325ull;
          for (int i = 0; i < g_wk.n[0]; i++) { const vka_res *r = &g_wk.r[0][i];
              if (r->what != VKA_R_BUF || !r->addr || r->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) continue;
              uint32_t bi = r->binding & 31; int shared = prev[bi] == r->addr; prev[bi] = r->addr;
              if (shared) { OQMIX(k2, bi); continue; }
              uint64_t w[32]; size_t nb = r->size && r->size < sizeof w ? (size_t)r->size & ~(size_t)7 : sizeof w;
              if (nb && cpu_read(r->addr, w, nb)) for (size_t q = 0; q < nb / 8; q++) OQMIX(k2, w[q]); else OQMIX(k2, r->addr); }
          #undef OQMIX
      }
      vka_oq_draw(k1, k2); }

    PT(7);
    // The draw. binst (c0 + 0x644 for the stages, vka_bind.c) is the CPU record's base instance, 0 for an indirect draw; vertex shaders read the word from BaseInstance instead
    // (vk_android_spv.py base_instance), which is each indirect draw's own firstInstance and binst for the direct ones; the build reports any other stage that reads it
    uint32_t inst = (uint32_t)((dw ? dw->instances : di->instances) > 0 ? (dw ? dw->instances : di->instances) : 1), binst = d->b.base_instance;
    // A direct draw of a huge size (diagnostic): Mario Kart World's device loss with the clock floor stops the GPU for 2 s inside a 64x64 pass of one direct draw whose
    // shaders have no loop; a vertex or instance count read wrong would do that. Logged, not changed
    if (!mesh && !g_mesh_pull && !ind && !mdi) {
        uint64_t n = (uint64_t)(uint32_t)(dw ? dw->count : di->count) * inst;
        if (n > 16u << 20 || (dw ? dw->count : di->count) < 0) {
            static _Atomic int big; if (atomic_fetch_add(&big, 1) < 16)
                VRED("a direct draw of %d %s x %u instances (%llu in all) in a %ux%u pass: vs %016llx fs %016llx, frame %llu", dw ? dw->count : di->count, dw ? "vertices" : "indices", inst,
                     (unsigned long long)n, R.area.extent.width, R.area.extent.height, sh[0] ? (unsigned long long)sh[0]->key : 0ull, sh[1] ? (unsigned long long)sh[1]->key : 0ull, (unsigned long long)vka_frame());
        }
    }
    if (mesh && dw->ind) vk.vkCmdDrawMeshTasksIndirectEXT(g_cb, mi.buf, mi.off, 1, 12);   // the {count, 1, 1} record mesh_ind_args made
    else if (mesh) {   // count workgroups of the task shader, or of the mesh shader without one (the device's limit per dimension: maxTaskWorkGroupCount / maxMeshWorkGroupCount, 65535 on the Adreno 840)
        static uint32_t largest; if ((uint32_t)dw->count > largest) { largest = (uint32_t)dw->count; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("mesh draw: largest so far %u workgroups (task %016llx mesh %016llx)", largest, sh[6] ? (unsigned long long)sh[6]->key : 0ull, (unsigned long long)sh[7]->key); }
        uint32_t maxg = sh[6] ? V.task_groups : V.mesh_groups;
        if ((uint32_t)dw->count > maxg) SKIP("mesh draw of %d workgroups: more than the device's %u in one dimension; skipped", dw->count, maxg);
        vk.vkCmdDrawMeshTasksEXT(g_cb, (uint32_t)dw->count, 1, 1);
    } else if (g_mesh_pull) {
        if (g_mesh_compact_on) vk.vkCmdDrawIndirectCount(g_cb, g_mesh_cmds, 16, g_mesh_cmds, 0, g_mesh_compact_max, 16);   // the batch's live groups (vka_mesh.inc mesh_compact)
        else vk.vkCmdDrawIndirect(g_cb, g_mesh_info.buf, g_mesh_info.off + 24, 1, 16);
    } else if (quad_ind) {   // an indirect quad draw: the converted record over the shared quad indices
        ib_bind(g_qc_ib.buf, g_qc_ib.off, VK_INDEX_TYPE_UINT32);
        vk.vkCmdDrawIndexedIndirect(g_cb, qi.buf, qi.off + 32, 1, 20);
    } else if (expand) {   // quads or a line loop: the indices made here, 32-bit, in scratch memory
        uint32_t count = (uint32_t)(dw ? dw->count : di->count), *src = NULL;
        if (di && !(src = read_indices(di->ibuf, di->itype, count))) SKIP("indices at %#llx are not readable: the draw is skipped", (unsigned long long)di->ibuf);
        uint32_t nout = expand == 1 ? count / 4 * 6 : count + 1; vka_span s;
        if (!nout || !vka_scratch(4 * (VkDeviceSize)nout, 4, &s)) { free(src); return; }
        uint32_t *o = (uint32_t *)s.ptr, base = dw ? (uint32_t)dw->first : 0;
        #define IX(i) (src ? src[i] : base + (i))
        if (expand == 1) for (uint32_t q = 0; q < count / 4; q++) { static const uint8_t t[6] = {0, 1, 2, 0, 2, 3}; for (int j = 0; j < 6; j++) o[6 * q + j] = IX(4 * q + t[j]); }
        else { for (uint32_t i = 0; i < count; i++) o[i] = IX(i); o[count] = IX(0); }
        #undef IX
        free(src);
        ib_bind(s.buf, s.off, VK_INDEX_TYPE_UINT32);
        vk.vkCmdDrawIndexed(g_cb, nout, inst, 0, di ? di->base_vertex : 0, binst);
    } else if (dw) {
        if (ind) { VkBuffer b; VkDeviceSize o; if (!addr_need(ind, mdi ? (uint64_t)(mdi_max - 1) * mdi_stride + 16 : 16, &b, &o, "indirect draw arguments") || (o & 3)) SKIP("indirect draw arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)ind);
                   if (mdi) vk.vkCmdDrawIndirectCount(g_cb, b, o, mdi_buffer, mdi_offset, mdi_max, mdi_stride); else vk.vkCmdDrawIndirect(g_cb, b, o, 1, 16); }
        else vk.vkCmdDraw(g_cb, (uint32_t)dw->count, inst, (uint32_t)dw->first, binst);
    } else {
        VkBuffer ib; VkDeviceSize io; VkIndexType it = di->itype == 0 ? VK_INDEX_TYPE_UINT8 : di->itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        size_t isz = di->itype == 0 ? 1 : di->itype == 1 ? 2 : 4;
        if (it == VK_INDEX_TYPE_UINT8 && !V.idx8) {   // 8-bit indices on a device without them: widened on the CPU
            if (ind) SKIP("an indirect draw of 8-bit indices on a device without them: skipped");
            uint32_t *src = read_indices(di->ibuf, 0, (uint32_t)di->count); vka_span s;
            if (!src || !vka_scratch(2 * (VkDeviceSize)di->count + 4, 4, &s)) { free(src); SKIP("8-bit indices at %#llx not readable: skipped", (unsigned long long)di->ibuf); }
            for (int i = 0; i < di->count; i++) ((uint16_t *)s.ptr)[i] = (uint16_t)src[i];
            free(src); ib = s.buf; io = s.off; it = VK_INDEX_TYPE_UINT16;
            if (restart) VRED_ONCE("primitive restart with widened 8-bit indices");
        } else if (!addr_need(di->ibuf, ind ? isz : isz * (uint64_t)(di->count > 0 ? di->count : 1), &ib, &io, "an index buffer") || io % isz) SKIP("index buffer at %#llx is not in placed guest RAM: skipped", (unsigned long long)di->ibuf);
        ib_bind(ib, io, it);
        if (ind) { VkBuffer b; VkDeviceSize o; if (!addr_need(ind, mdi ? (uint64_t)(mdi_max - 1) * mdi_stride + 20 : 20, &b, &o, "indirect draw arguments") || (o & 3)) SKIP("indirect draw arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)ind);
                   if (mdi) vk.vkCmdDrawIndexedIndirectCount(g_cb, b, o, mdi_buffer, mdi_offset, mdi_max, mdi_stride); else vk.vkCmdDrawIndexedIndirect(g_cb, b, o, 1, 20); }
        else vk.vkCmdDrawIndexed(g_cb, (uint32_t)di->count, inst, 0, di->base_vertex, binst);
    }
    draw_log(d, sh, dw, di);
    if (R.scan && d->ds.dt) { R.scan = 0; vka_ndsr_scan_draw(d); }   // (DM_VK_NDSR_CAM_SCAN)
    R.ndraw++; if (d->ds.dt) { R.ndt++; if (d->ds.dw) R.ndw++; if (d->ds.df == 3) R.neq++; }
    if (!g_cr_draws++) { g_cr_vs = sh[0] ? sh[0]->key : sh[7] ? sh[7]->key : 0; g_cr_fs = sh[1] ? sh[1]->key : 0; }   // DM_VK_CRUMBS=2: the pass's first draw (vka_rp_end_at)
    if (ind || mdi || mesh || g_mesh_pull) g_cr_ind++;
    if (vka_gp_active) vka_gp_draw(sh[0] ? sh[0]->key : 0, sh[1] ? sh[1]->key : 0, sh[7] ? sh[7]->key : 0, sh[6] ? sh[6]->key : 0, (uint32_t)(dw ? dw->count : di->count), inst, ind != 0);
    g_draws++;
    texstat_at();   // (diagnostic: DM_VK_TEXSTAT_AT)
    PT(8);
    if (vka_nan_on() >= 2 && vka_nan_split(R.cim, R.nci)) vka_rp_end();   // DM_VK_NANSCAN=2: a scan inside the game's pass
}

int dm_sdk_ounce(void);
static int g_nvn2 = -1;
void vka_set_nvn2(int on) { g_nvn2 = on != 0; }
int vka_nvn2(void) { if (g_nvn2 < 0) g_nvn2 = dm_sdk_ounce(); return g_nvn2; }   // first called at a dispatch or a capture, after the modules are loaded
// ---------- Dispatch order ----------
// NVN orders a dispatch against the work after it only through the game's barriers (nvnCommandBufferBarrier: ORDER_PRIMITIVES, the invalidations), which the replay
// records as full barriers (vka_exec.c OP_BARRIER), or narrower between dispatches (vka_gbar.c). The replay used to record a full barrier after every dispatch as well:
// consecutive dispatches never overlapped, and each paid an ALL_COMMANDS barrier of its own on top of the game's, which on a tiler drains the GPU and flushes its caches
// (upstream Banana Native measured about 8 us of Adreno 750 GPU time apiece; Pokemon Pokopia's GPU time a frame went from 5 ms to 22 ms as its dispatches grew to
// about 1,000 a frame; docs/reference/rendering.md "A full barrier after every dispatch"). So the barrier after a dispatch is left pending and recorded only before other
// GPU work in the same command buffer, which the host's own steps may have needed it for: draws, clears, copies, inline updates and counters (vka_exec.c exec), the
// indirect group-count copy and DM_VK_TEXSTAT_AT's copies (below), a part's end (chunk) and the submission's end (sub_commit). A full barrier recorded meanwhile, the
// game's included, settles it (vka_tex.c vka_barrier_at). Host steps inside a dispatch's setup that write into the command buffer (an image's first use or memory of its
// own, a storage upgrade, uploads) begin with vka_img_barrier on their image or with a full barrier, so they stay ordered after the earlier dispatches.
// Kept at once: a dispatch whose shared memory is in the spill buffer (the next one reuses its slices), DM_VK_NANSCAN, and DM_VK_DISPATCH_ORDER=1 (live: the barrier
// after every dispatch, as before, for an A/B)
_Atomic(VkCommandBuffer) vka_disp_pend;
static uint64_t g_disp_settled, g_disp_saved, g_disp_n, g_disp_s0, g_disp_v0, g_disp_c0, g_disp_n0;   // settled later / never needed (the next dispatch came first); the stats line's marks
uint64_t vka_disp_cleared;   // pending barriers a full barrier settled (vka_barrier_at), vka_disp_settle's own included
void vka_disp_settle(VkCommandBuffer cb) {
    if (!cb || atomic_load_explicit(&vka_disp_pend, memory_order_relaxed) != cb) return;
    g_disp_settled++; vka_barrier(cb);   // (clears vka_disp_pend)
}
void vka_disp_stats(char *b, size_t n, double frames) {   // vka_exec.c's statistics, every 300 frames
    uint64_t nd = g_disp_n - g_disp_n0, st = g_disp_settled - g_disp_s0, sv = g_disp_saved - g_disp_v0, cl = vka_disp_cleared - g_disp_c0;
    g_disp_n0 = g_disp_n; g_disp_s0 = g_disp_settled; g_disp_v0 = g_disp_saved; g_disp_c0 = vka_disp_cleared;
    if (frames <= 0 || !nd) { if (n) b[0] = 0; return; }
    snprintf(b, n, "dispatches per frame: %.1f; barriers after them recorded %.1f, not needed %.1f (DM_VK_DISPATCH_ORDER)", nd / frames, st / frames,
             (sv + (cl > st ? cl - st : 0)) / frames);
}
// DM_VK_DISPATCH_OFF=<key>[,<key>...] (switch, live: read once a frame; off): the dispatches of these compute programs are left out, and the storage images each one binds
// are cleared to zero in its place, so what reads them later sees zero instead of what an earlier frame left there. It turns off a pass whose zero result is its neutral
// one, from the keys a game profile lists for it (dm/games/README.md `graphics_off`; the Android launcher's Advanced graphics). Ocarina of Time's volume fog: the last
// of its four steps writes the froxels' accumulated optical depth, in-scattered light and shadow, and the passes that apply the fog read zero as no fog (transmittance
// exp2(-0) = 1, nothing added). Only images are cleared: a program that writes a buffer the frame reads later is not one to list here
static uint64_t g_off_k[OFF_MAX]; static int g_off_n;
static void off_keys_read(void) {
    static char b[OFF_MAX * 17 + 1];
    g_off_n = 0;
    if (!vka_env_str("DM_VK_DISPATCH_OFF", b, sizeof b)) return;
    for (const char *q = b; *q && g_off_n < OFF_MAX;) { char *e; unsigned long long kv = strtoull(q, &e, 16); if (e == q) break; g_off_k[g_off_n++] = kv; q = *e == ',' ? e + 1 : e; }
    static int said; if (g_off_n && !said++) VLOG("dispatches left out, their storage images cleared to zero (DM_VK_DISPATCH_OFF): %d programs", g_off_n);
}
static int off_key(uint64_t k) { for (int i = 0; i < g_off_n; i++) if (g_off_k[i] == k) return 1; return 0; }
static void dispatch_off(uint64_t key) {
    vka_disp_settle(g_cb);   // (the dispatches before it: their writes land before the clear)
    int n = 0;
    for (int i = 0; i < g_wk.n[5]; i++) {
        const vka_res *r = &g_wk.r[5][i];
        if (r->what != VKA_R_IMG || !r->tid || r->desc != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) continue;
        vka_img *im = vka_tex_id_img(r->tid, g_cb);
        if (!im || !im->img || !(im->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) continue;
        vka_tex_own(im, g_cb);
        VkClearColorValue z = {{0, 0, 0, 0}}; VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, im->levels ? im->levels : 1, 0, im->layers ? im->layers : 1};
        vk.vkCmdClearColorImage(g_cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg);
        vka_img_written(im); n++;
    }
    vka_barrier(g_cb);
    static _Atomic int said; if (atomic_fetch_add(&said, 1) < 8) VLOG("dispatch of %016llx left out (DM_VK_DISPATCH_OFF): %d storage images cleared to zero", (unsigned long long)key, n);
}
// Compute dispatch ring (diagnostic, zero locks and no log on the hot path): the last 1024 dispatches the replay recorded, dumped oldest first at a GPU hang (vka_exec.c
// vka_exec_hang_report). DM_VK_SKIP_CS=<hash>[,<hash>...] (up to 32 64-bit hex shader hashes, read once): a dispatch of a listed compute program is not recorded, so a
// shader that hangs the GPU can be isolated without a profile change (the skip is logged once per hash, never per dispatch)
enum { CS_RING_N = 1024, CS_SKIP_MAX = 32 };
typedef struct { uint64_t sub_seq; uint32_t queue_serial; uint64_t shader_hash; uint32_t gx, gy, gz; uint8_t indirect; } vka_cs_rec;
static vka_cs_rec g_cs_ring[CS_RING_N]; static uint32_t g_cs_head;
static uint64_t g_skip_cs[CS_SKIP_MAX]; static int g_skip_cs_n = -1; static uint32_t g_skip_cs_said;
static void skip_cs_read(void) {
    if (g_skip_cs_n >= 0) return;
    static char b[CS_SKIP_MAX * 17 + 1];
    g_skip_cs_n = 0;
    if (!vka_env_str("DM_VK_SKIP_CS", b, sizeof b)) return;
    for (const char *q = b; *q && g_skip_cs_n < CS_SKIP_MAX;) { char *e; unsigned long long kv = strtoull(q, &e, 16); if (e == q) break; g_skip_cs[g_skip_cs_n++] = kv; q = *e == ',' ? e + 1 : e; }
    if (g_skip_cs_n) VLOG("compute dispatches skipped (DM_VK_SKIP_CS): %d shaders", g_skip_cs_n);
}
static int skip_cs(uint64_t key) {
    skip_cs_read();
    for (int i = 0; i < g_skip_cs_n; i++) if (g_skip_cs[i] == key) {
        if (!(g_skip_cs_said & (1u << i))) { g_skip_cs_said |= 1u << i; VLOG("dispatch of %016llx skipped (DM_VK_SKIP_CS)", (unsigned long long)key); }
        return 1;
    }
    return 0;
}
static void cs_ring_put(uint64_t key, uint32_t x, uint32_t y, uint32_t z, int ind) {
    vka_cs_rec *r = &g_cs_ring[g_cs_head++ % CS_RING_N];
    r->sub_seq = vka_exec_sub_seq(); r->queue_serial = vka_exec_queue_serial(); r->shader_hash = key;
    r->gx = x; r->gy = y; r->gz = z; r->indirect = ind != 0;
}
void vka_cs_ring_dump(void) {
    uint32_t n = g_cs_head < CS_RING_N ? g_cs_head : CS_RING_N;
    // Only queue 2's dispatches are logged: the freezing submission at GPU done + 1 is on queue 2, and queue 1's
    // dispatches would otherwise push it out of the ring. Keep the last 128 queue-2 entries, oldest first.
    uint32_t seen = 0;
    for (uint32_t i = 0; i < n; i++)
        if (g_cs_ring[(g_cs_head - n + i) % CS_RING_N].queue_serial == 2) seen++;
    uint32_t skip = seen > 128 ? seen - 128 : 0, shown = 0;
    for (uint32_t i = 0; i < n; i++) {
        const vka_cs_rec *r = &g_cs_ring[(g_cs_head - n + i) % CS_RING_N];
        if (r->queue_serial != 2) continue;
        if (skip) { skip--; continue; }
        LOG("[vk] hang-cs #%d: sub=%llu q=%u cs=%016llx dispatch=%ux%ux%u%s", (int)shown++, (unsigned long long)r->sub_seq, r->queue_serial,
            (unsigned long long)r->shader_hash, r->gx, r->gy, r->gz, r->indirect ? " indirect" : "");
    }
}
void vka_dispatch(vka_dstate *d, const p_dispatch *dp) {
    if (vka_hung()) SKIPQ();
    if (!g_cb || !draws_on() || !statics()) SKIPQ();
    if (!d->inited) vka_dstate_reset(d);
    vka_rp_end();
    // DM_VK_DISPATCH_LOG=1: one line per dispatch (its index in the submission's run of dispatches since the last log reset, key, groups, workgroup, shared memory, flags);
    // DM_VK_DISPATCH_SKIP=<from>[,<to>]: dispatches from..to (default: to the end) are recorded without their vkCmdDispatch, to find the one that writes a wrong picture
    // DM_VK_DISPATCH_SKIP_KEY=<hex key>[,<key>...] (diagnostic): the dispatches of these shaders are recorded without their vkCmdDispatch. Both are read once a frame.
    // (The index is taken here, before the zero-grid return below, so it still counts every dispatch the game issued)
    uint64_t vka_frame(void); static unsigned long long nd; static uint64_t fr = ~0ull; static int lg; static char sk[64], kk[256];
    if (vka_frame() != fr) { fr = vka_frame(); lg = (int)VKA_ENV("DM_VK_DISPATCH_LOG", 0); nd = 0;
                             if (!vka_env_str("DM_VK_DISPATCH_SKIP", sk, sizeof sk)) sk[0] = 0; if (!vka_env_str("DM_VK_DISPATCH_SKIP_KEY", kk, sizeof kk)) kk[0] = 0;
                             off_keys_read(); }
    unsigned long long di = nd++;
    vka_pscan_tick(g_cb);   // (diagnostic: DM_VK_PASSSCAN; no pass is open)
    // A direct dispatch with no workgroups (a zero or negative group count, which the vkCmdDispatch guard below already never dispatches) records nothing: Vulkan and NVN
    // run no invocations for it, so it reads and writes nothing, and NVN orders nothing by a dispatch, so the stream is the guest's without it, which the replay already
    // handles. The full barrier the old path recorded after it only ordered work that ends with its own barrier (a dispatch, a pass at vka_rp_end, clears, copies and UB
    // updates in vka_exec.c, the guest's OP_BARRIER); the pass still ends above, so pass boundaries do not move. What it saves is that barrier (a GPU drain), the
    // descriptor walk and push and a pipeline bind (Ocarina issues about three a frame at 0x0x0: cee08c63..., 510c344f..., e855420a...; docs/reference/rendering.md,
    // "Zero-grid dispatches and zero-count draws"). Indirect dispatches keep the full path (their counts are the GPU's), and so do the GPU profiler and the NaN watcher,
    // which see every dispatch. It counts in g_dispatches even where the old path would have hit a SKIP (no library, layout or pipeline) and counted in g_skipped, and
    // DM_VK_TEXSTAT_AT and DM_VK_DISPATCH_SKIP_KEY (diagnostics) never see it. DM_VK_ZERO_DISPATCH=0 (live) records the old path, for an A/B
    if (!dp->ind && (dp->x <= 0 || dp->y <= 0 || dp->z <= 0) && !vka_gp_active && !vka_nan_on() && VKA_ENV("DM_VK_ZERO_DISPATCH", 1)) {
        d->b.dispatch[0] = (uint32_t)dp->x; d->b.dispatch[1] = (uint32_t)dp->y; d->b.dispatch[2] = (uint32_t)dp->z; d->b.nvn2 = (uint32_t)vka_nvn2();
        if (lg) VLOG("dispatch %llu: groups %d,%d,%d: no workgroups, nothing recorded (DM_VK_ZERO_DISPATCH)", di, dp->x, dp->y, dp->z);
        g_dispatches++;
        return;
    }
    vka_shader *sh[VKA_NSTAGE] = {0}; unsigned bad = 0;
    if (!resolve(d->cprog, 5, &sh[5], &bad)) SKIP("dispatch skipped: no shader library");
    if (bad) SKIPQ();
    if (!sh[5]) SKIP("dispatch with no compute shader bound: skipped");
    if (skip_cs(sh[5]->key)) { vka_barrier(g_cb); g_dispatches++; texstat_at(); return; }
    vka_layout lay; if (!vka_layout_of(sh, 1, &lay)) SKIP("dispatch skipped: no pipeline layout");
    walk_all(d, sh);   // (before the pipeline: the storage and sampled images it binds integer textures to are retyped in its module, img_retype_of)
    vka_imgrt rt; img_retype_of(sh[5], g_wk.r[5], g_wk.n[5], &rt);
    VkPipeline p = vka_ndsr_pipeline(d, sh[5], &lay, g_wk.r[5], g_wk.n[5], &rt, g_cb);   // DM_VK_NDSR=fsr: agl's NDSR network replaced by FSR 1 EASU (vka_ndsr.c), else NULL
    if (!p) p = rt.b[0] ? vka_cs_pipeline_img(sh[5], &lay, &rt) : vka_cs_pipeline(sh[5], &lay);
    if (vka_nan_on()) vka_tex_watch_dispatch(sh[5]->key);
    if (!p) SKIPQ();
    d->b.dispatch[0] = (uint32_t)dp->x; d->b.dispatch[1] = (uint32_t)dp->y; d->b.dispatch[2] = (uint32_t)dp->z; d->b.nvn2 = (uint32_t)vka_nvn2();
    VkBuffer ib = VK_NULL_HANDLE; VkDeviceSize io = 0;
    if (dp->ind && (!addr_need(dp->ind, 12, &ib, &io, "indirect dispatch arguments") || (io & 3))) SKIP("indirect dispatch arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)dp->ind);
    uint32_t sb = spill_bytes(sh[5]); uint64_t ns = 0;   // shared memory in the spill buffer: the slices this dispatch binds (spill_buf)
    if (sb) {
        if (!spill_buf(sb)) SKIP("dispatch of %016llx skipped: no shared memory spill buffer of %u bytes", (unsigned long long)sh[5]->key, sb);
        uint64_t cap = g_spill_cap / sb, total = dp->ind ? cap : (uint64_t)(dp->x > 0 ? dp->x : 0) * (uint64_t)(dp->y > 0 ? dp->y : 0) * (uint64_t)(dp->z > 0 ? dp->z : 0);
        ns = total < cap ? total : cap; if (!ns) ns = 1;
        g_spill_range = ns * sb;
        if (dp->ind) VRED_ONCE("indirect dispatch of a program with its shared memory in the spill buffer (%016llx): its %llu slices are shared by workgroups that many apart", (unsigned long long)sh[5]->key, (unsigned long long)ns);
    }
    c0_at c0 = {0};
    g_rt5 = rt.b[0] ? &rt : NULL;
    tbuf_imgs(5, 0);   // buffer textures read through image bindings: their copies, before set 0 names them (vka_tbuf.c; no pass is open)
    if (p != g_cpipe) g_pd[1].n = 0;   // strict Adreno safety: invalidate compute push memo on pipeline bind
    int bound_ = bind_sets(d, sh, &lay, VK_PIPELINE_BIND_POINT_COMPUTE, &c0);
    g_rt5 = NULL;
    if (!bound_) SKIPQ();
    if (dp->ind && c0.buf) {   // the group counts the GPU wrote, into c0's dispatch words before the dispatch reads them (nvn_mtl.m g_c0_dim_buf); NVN2 reads them at c0 + 4 too
        vka_disp_settle(g_cb);   // (a copy: after the dispatches before it, as before; "Dispatch order")
        VkBufferCopy c[2] = {{io, c0.off + DMSH_C0_DISPATCH, 12}, {io, c0.off + DMSH_C0_DISPATCH_NVN2, 12}};
        vk.vkCmdCopyBuffer(g_cb, ib, c0.buf, d->b.nvn2 ? 2 : 1, c);
        vka_barrier(g_cb);
    }
    int skip = 0;
    if (sk[0]) { char *e; unsigned long long a = strtoull(sk, &e, 10), b = *e == ',' ? strtoull(e + 1, NULL, 10) : ~0ull; skip = di >= a && di <= b; }
    for (const char *q = kk; *q;) { char *e; unsigned long long kv = strtoull(q, &e, 16); if (e == q) break; if (kv == (unsigned long long)sh[5]->key) skip = 1; q = *e == ',' ? e + 1 : e; }
    if (lg) VLOG("dispatch %llu: %016llx groups %d,%d,%d%s local %u,%u,%u shared %u flags %#x%s", di, (unsigned long long)sh[5]->key, dp->x, dp->y, dp->z, dp->ind ? " (indirect)" : "",
                 sh[5]->e->local[0], sh[5]->e->local[1], sh[5]->e->local[2], sh[5]->e->shared, sh[5]->e->flags, skip ? " SKIPPED" : "");
    if (lg >= 2) for (int i = 0; i < g_wk.n[5]; i++) {   // DM_VK_DISPATCH_LOG=2 (diagnostic): its buffers, with DM_VK_DRAW_LOG_UBO their first floats; its textures
        const vka_res *r = &g_wk.r[5][i];
        if (r->what == VKA_R_BUF) {
            VLOG("dispatch %llu:   binding %u %s %#llx+%#llx%s", di, r->binding, r->desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? "storage buffer" : "uniform buffer", (unsigned long long)r->addr, (unsigned long long)r->size, (r->flags & DMSH_VK_BF_RW) ? " (written)" : "");
            int nf = VKA_ENV("DM_VK_DRAW_LOG_UBO", 0);
            if (nf > 0 && r->addr) { if (nf > 256) nf = 256; if ((uint64_t)nf * 4 > r->size) nf = (int)(r->size / 4);
                float fv[256]; if (nf > 0 && cpu_read(r->addr, fv, (size_t)nf * 4)) { char fb[4096]; size_t fo = 0;
                    for (int q = 0; q < nf && fo < sizeof fb - 32; q++) fo += (size_t)snprintf(fb + fo, sizeof fb - fo, "%s%g", q ? " " : "", fv[q]);
                    VLOG("dispatch %llu:     binding %u floats: %s", di, r->binding, fb); } }
        } else if (r->what == VKA_R_TEX || r->what == VKA_R_IMG) { char why[400]; vka_tex_id_desc(r->tid, why, sizeof why);
            VLOG("dispatch %llu:   binding %u%s texture ID %d: %s", di, r->binding, r->what == VKA_R_IMG ? " (image)" : "", r->tid, why); }
        else if (r->what == VKA_R_GMEM_MAP || r->what == VKA_R_GMEM_LOG) VLOG("dispatch %llu:   binding %u raw global memory %s", di, r->binding, r->what == VKA_R_GMEM_MAP ? "table" : "write log");
    }
    if (skip) { vka_barrier(g_cb); g_dispatches++; texstat_at(); return; }
    if (off_key(sh[5]->key)) { dispatch_off(sh[5]->key); g_dispatches++; return; }
    if (vka_gp_active) vka_gp_compute(sh[5]->key, (uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z, dp->ind != 0);
    vka_crumb_dispatch(g_cb, sh[5]->key, (uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z, dp->ind != 0);
    if (!dp->ind && (uint64_t)(uint32_t)dp->x * (uint32_t)dp->y * (uint32_t)dp->z > 1u << 20) {   // a huge direct grid (diagnostic, as vka_draw's huge direct draws)
        static _Atomic int big; if (atomic_fetch_add(&big, 1) < 16) VRED("a direct dispatch of %dx%dx%d workgroups: %016llx, frame %llu", dp->x, dp->y, dp->z, (unsigned long long)sh[5]->key, (unsigned long long)vka_frame());
    }   // DM_VK_CRUMBS=2 (vka_exec.c "GPU breadcrumbs"): the GPU got to this dispatch
    vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    g_cpipe = p;
    cs_ring_put(sh[5]->key, dp->x > 0 ? (uint32_t)dp->x : 0, dp->y > 0 ? (uint32_t)dp->y : 0, dp->z > 0 ? (uint32_t)dp->z : 0, dp->ind != 0);
    if (dp->ind) vk.vkCmdDispatchIndirect(g_cb, ib, io);
    else if (dp->x > 0 && dp->y > 0 && dp->z > 0) {
        if (sb && (uint64_t)dp->x * dp->y * dp->z > ns) spill_dispatch((uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z, ns);
        else vk.vkCmdDispatch(g_cb, (uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z);
    }
    g_disp_n++;
    if (sb || vka_nan_on() || VKA_ENV("DM_VK_DISPATCH_ORDER", 0)) vka_barrier(g_cb);   // (a spill: frees the shared memory spill buffer for the next dispatch)
    else {   // "Dispatch order": recorded before the next GPU work that is not a dispatch, unless a full barrier comes first
        VkCommandBuffer was = atomic_exchange(&vka_disp_pend, g_cb);
        if (was == g_cb) g_disp_saved++;   // the one the dispatch before this one left: never recorded
    }
    g_dispatches++;
    vka_ndsr_after(g_cb);   // (diagnostic: DM_VK_NDSR_DUMP, the network's output after its dispatch)
    texstat_at();   // (diagnostic: DM_VK_TEXSTAT_AT, a compute key's textures and buffers)
    vka_pscan_dispatch(g_cb, sh[5]->key, g_wk.r[5], g_wk.n[5]);   // (diagnostic: DM_VK_PASSSCAN)
}
void vka_draw_stats(uint64_t *draws, uint64_t *skipped, uint64_t *dispatches, uint64_t *pipelines) {
    if (draws) *draws = g_draws; if (skipped) *skipped = g_skipped; if (dispatches) *dispatches = g_dispatches; if (pipelines) *pipelines = 0;
}
#endif
