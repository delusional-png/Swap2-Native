// Host unit test for vka_spv_loop_guard (dm/gfx/vk_android/vka_spvpatch.c).
// Build: clang -O1 -g -Wall -Werror -Wno-unused-function -I.. -o t_android_loop_guard t_android_loop_guard.c ../../gfx/vk_android/vka_spvpatch.c
#include "../../gfx/vk_android/vka_spvpatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int have_val(void) { return system("spirv-val --version >/dev/null 2>&1") == 0; }
static int validate(const uint32_t *w, size_t n, const char *tag) {
    const char *td = getenv("TMPDIR");
    if (!td || !*td) td = "/tmp";
    char path[512];
    snprintf(path, sizeof path, "%s/t_loop_guard_%d.spv", td, (int)getpid());
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fwrite(w, 4, n, f);
    fclose(f);
    char cmd[640];
    snprintf(cmd, sizeof cmd, "spirv-val --target-env vulkan1.3 %s", path);
    int r = system(cmd);
    remove(path);
    if (r) printf("  spirv-val failed on %s\n", tag);
    return r == 0;
}

static int count_op(const uint32_t *w, size_t nw, uint32_t op) {
    int n = 0;
    for (size_t i = 5; i < nw; i += w[i] >> 16) if ((w[i] & 0xffff) == op) n++;
    return n;
}

static const uint32_t spv_case1a[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x0000000bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00020014u, 0x00000004u, 0x00030029u, 0x00000004u, 0x00000005u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000006u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000007u, 0x000400f6u, 0x00000008u, 0x00000009u, 0x00000000u, 0x000400fau, 0x00000005u, 0x0000000au, 0x00000008u, 0x000200f8u, 0x0000000au, 0x000200f9u, 0x00000009u, 0x000200f8u, 0x00000009u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000008u, 0x000100fdu, 0x00010038u};
static const uint32_t spv_case1b[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x0000000bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00020014u, 0x00000004u, 0x0003002au, 0x00000004u, 0x00000005u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000006u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000007u, 0x000400f6u, 0x00000008u, 0x00000009u, 0x00000000u, 0x000400fau, 0x00000005u, 0x00000008u, 0x0000000au, 0x000200f8u, 0x0000000au, 0x000200f9u, 0x00000009u, 0x000200f8u, 0x00000009u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000008u, 0x000100fdu, 0x00010038u};
static const uint32_t spv_case2[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x00000010u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000004u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000005u, 0x00000007u, 0x00000004u, 0x0004002bu, 0x00000004u, 0x00000006u, 0x00000000u, 0x0004002bu, 0x00000004u, 0x00000007u, 0x00000001u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000008u, 0x0004003bu, 0x00000005u, 0x00000009u, 0x00000007u, 0x0003003eu, 0x00000009u, 0x00000006u, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000au, 0x000400f6u, 0x0000000bu, 0x0000000cu, 0x00000000u, 0x000200f9u, 0x0000000du, 0x000200f8u, 0x0000000du, 0x0004003du, 0x00000004u, 0x0000000eu, 0x00000009u, 0x00050080u, 0x00000004u, 0x0000000fu, 0x0000000eu, 0x00000007u, 0x0003003eu, 0x00000009u, 0x0000000fu, 0x000200f9u, 0x0000000cu, 0x000200f8u, 0x0000000cu, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000bu, 0x000100fdu, 0x00010038u};
static const uint32_t spv_case3_phi[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x00000013u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000004u, 0x00000020u, 0x00000000u, 0x00020014u, 0x00000005u, 0x0004002bu, 0x00000004u, 0x00000006u, 0x00000000u, 0x0004002bu, 0x00000004u, 0x00000007u, 0x00000001u, 0x0004002bu, 0x00000004u, 0x00000008u, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000009u, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000au, 0x000700f5u, 0x00000004u, 0x0000000bu, 0x00000006u, 0x00000009u, 0x0000000cu, 0x0000000du, 0x000400f6u, 0x0000000eu, 0x0000000du, 0x00000000u, 0x000200f9u, 0x0000000fu, 0x000200f8u, 0x0000000fu, 0x000500b0u, 0x00000005u, 0x00000010u, 0x0000000bu, 0x00000008u, 0x000300f7u, 0x00000011u, 0x00000000u, 0x000400fau, 0x00000010u, 0x00000011u, 0x0000000eu, 0x000200f8u, 0x00000011u, 0x000200f9u, 0x0000000du, 0x000200f8u, 0x0000000du, 0x00050080u, 0x00000004u, 0x0000000cu, 0x0000000bu, 0x00000007u, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000eu, 0x000500f5u, 0x00000004u, 0x00000012u, 0x0000000bu, 0x0000000fu, 0x000100fdu, 0x00010038u};
static const uint32_t spv_barrier[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x0000000fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000004u, 0x00000020u, 0x00000000u, 0x00020014u, 0x00000005u, 0x0004002bu, 0x00000004u, 0x00000006u, 0x00000001u, 0x0004002bu, 0x00000004u, 0x00000007u, 0x00000002u, 0x0004002bu, 0x00000004u, 0x00000008u, 0x00000108u, 0x00030029u, 0x00000005u, 0x00000009u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x0000000au, 0x000200f9u, 0x0000000bu, 0x000200f8u, 0x0000000bu, 0x000400f6u, 0x0000000cu, 0x0000000du, 0x00000000u, 0x000400fau, 0x00000009u, 0x0000000eu, 0x0000000cu, 0x000200f8u, 0x0000000eu, 0x000400e0u, 0x00000007u, 0x00000007u, 0x00000008u, 0x000200f9u, 0x0000000du, 0x000200f8u, 0x0000000du, 0x000200f9u, 0x0000000bu, 0x000200f8u, 0x0000000cu, 0x000100fdu, 0x00010038u};
static const uint32_t spv_frag[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x0000000bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000004u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00020014u, 0x00000004u, 0x00030029u, 0x00000004u, 0x00000005u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000006u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000007u, 0x000400f6u, 0x00000008u, 0x00000009u, 0x00000000u, 0x000400fau, 0x00000005u, 0x0000000au, 0x00000008u, 0x000200f8u, 0x0000000au, 0x000200f9u, 0x00000009u, 0x000200f8u, 0x00000009u, 0x000200f9u, 0x00000007u, 0x000200f8u, 0x00000008u, 0x000100fdu, 0x00010038u};
static const uint32_t spv_case2_dom[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x00000012u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000004u, 0x00000020u, 0x00000000u, 0x00020014u, 0x00000005u, 0x0004002bu, 0x00000004u, 0x00000006u, 0x00000000u, 0x0004002bu, 0x00000004u, 0x00000007u, 0x00000001u, 0x0004002bu, 0x00000004u, 0x00000008u, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000009u, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000au, 0x000400f6u, 0x0000000bu, 0x0000000cu, 0x00000000u, 0x000200f9u, 0x0000000du, 0x000200f8u, 0x0000000du, 0x00050080u, 0x00000004u, 0x0000000eu, 0x00000006u, 0x00000007u, 0x000500b0u, 0x00000005u, 0x0000000fu, 0x0000000eu, 0x00000008u, 0x000300f7u, 0x00000010u, 0x00000000u, 0x000400fau, 0x0000000fu, 0x00000010u, 0x0000000bu, 0x000200f8u, 0x00000010u, 0x000200f9u, 0x0000000cu, 0x000200f8u, 0x0000000cu, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000bu, 0x00050080u, 0x00000004u, 0x00000011u, 0x0000000eu, 0x00000007u, 0x000100fdu, 0x00010038u};
static const uint32_t spv_helper_and_seq[] = {0x07230203u, 0x00010600u, 0x00070000u, 0x00000016u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00020014u, 0x00000004u, 0x00030029u, 0x00000004u, 0x00000005u, 0x00050036u, 0x00000002u, 0x00000006u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000007u, 0x000200f9u, 0x00000008u, 0x000200f8u, 0x00000008u, 0x000400f6u, 0x00000009u, 0x0000000au, 0x00000000u, 0x000400fau, 0x00000005u, 0x0000000bu, 0x00000009u, 0x000200f8u, 0x0000000bu, 0x000200f9u, 0x0000000au, 0x000200f8u, 0x0000000au, 0x000200f9u, 0x00000008u, 0x000200f8u, 0x00000009u, 0x000100fdu, 0x00010038u, 0x00050036u, 0x00000002u, 0x00000001u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x0000000cu, 0x00040039u, 0x00000002u, 0x0000000du, 0x00000006u, 0x000200f9u, 0x0000000eu, 0x000200f8u, 0x0000000eu, 0x000400f6u, 0x0000000fu, 0x00000010u, 0x00000000u, 0x000400fau, 0x00000005u, 0x00000011u, 0x0000000fu, 0x000200f8u, 0x00000011u, 0x000200f9u, 0x00000010u, 0x000200f8u, 0x00000010u, 0x000200f9u, 0x0000000eu, 0x000200f8u, 0x0000000fu, 0x000200f9u, 0x00000012u, 0x000200f8u, 0x00000012u, 0x000400f6u, 0x00000013u, 0x00000014u, 0x00000000u, 0x000200f9u, 0x00000015u, 0x000200f8u, 0x00000015u, 0x000200f9u, 0x00000014u, 0x000200f8u, 0x00000014u, 0x000200f9u, 0x00000012u, 0x000200f8u, 0x00000013u, 0x000100fdu, 0x00010038u};

static void check_case(const char *name, const uint32_t *w, size_t nw, uint32_t cap, int exp_guarded, int val) {
    size_t on = 0;
    int guarded = -1;
    char err[256] = "";
    uint32_t *o = vka_spv_loop_guard(w, nw, cap, &on, &guarded, err, sizeof err);
    CHECK(guarded == exp_guarded, "%s: guarded=%d expected %d (err=%s)", name, guarded, exp_guarded, err);
    if (exp_guarded > 0) {
        CHECK(o != NULL && on > nw && err[0] == 0, "%s: expected rewritten output (o=%p on=%zu err=%s)", name, (void *)o, on, err);
        if (o && val) CHECK(validate(o, on, name), "%s: valid SPIR-V", name);
    } else {
        CHECK(o == NULL && err[0] == 0, "%s: expected NULL with empty err (o=%p err=%s)", name, (void *)o, err);
    }
    free(o);
}

int main(void) {
    int val = have_val();
    check_case("case1a_f_merge", spv_case1a, sizeof spv_case1a / 4, 1024, 1, val);
    check_case("case1b_t_merge", spv_case1b, sizeof spv_case1b / 4, 1024, 1, val);
    check_case("case2_branch_no_phi", spv_case2, sizeof spv_case2 / 4, 1024, 1, val);
    check_case("case3_branch_with_phi", spv_case3_phi, sizeof spv_case3_phi / 4, 1024, 1, val);
    check_case("case2_dom_fallback", spv_case2_dom, sizeof spv_case2_dom / 4, 1024, 1, val);
    check_case("barrier_guarded", spv_barrier, sizeof spv_barrier / 4, 1024, 1, val);
    check_case("fragment_guarded", spv_frag, sizeof spv_frag / 4, 1024, 1, val);

    // A GLCompute loop with OpControlBarrier is guarded: a persistent-queue compute loop is safe through a uniform
    // header break, so an OpControlBarrier no longer makes the loop be left alone
    {
        size_t bon = 0; int bguarded = 0; char berr[256] = "";
        uint32_t *bo = vka_spv_loop_guard(spv_barrier, sizeof spv_barrier / 4, 64, &bon, &bguarded, berr, sizeof berr);
        CHECK(bo != NULL && bguarded == 1, "barrier_loop_patched: guarded=%d expected 1 (err=%s)", bguarded, berr);
        CHECK(bo && count_op(bo, bon, 176 /* OpULessThan */) == 1, "barrier_loop_patched: expected 1 OpULessThan guard");
        if (bo && val) CHECK(validate(bo, bon, "barrier_loop_patched"), "barrier_loop_patched valid SPIR-V");
        free(bo);
    }

    // A loop in a helper function called by a GLCompute entry point is guarded too, like the entry's own loops
    // (spv_helper_and_seq: one loop in helper %6, two in entry %1)
    size_t on = 0; int guarded = 0; char err[256] = "";
    uint32_t *o = vka_spv_loop_guard(spv_helper_and_seq, sizeof spv_helper_and_seq / 4, 64, &on, &guarded, err, sizeof err);
    CHECK(o != NULL && guarded == 3, "helper_and_seq: guarded=%d expected 3", guarded);
    if (o) {
        CHECK(count_op(o, on, 59 /* OpVariable */) == 2, "expected 2 Function OpVariables (one per guarded function)");
        CHECK(count_op(o, on, 176 /* OpULessThan */) == 3, "expected 3 OpULessThan checks");
        if (val) CHECK(validate(o, on, "helper_and_seq"), "helper_and_seq valid SPIR-V");
        free(o);
    }

    // Invalid SPIR-V
    uint32_t bad[5] = {0};
    guarded = -1;
    CHECK(vka_spv_loop_guard(bad, 5, 10, &on, &guarded, err, sizeof err) == NULL && err[0] != 0 && guarded == 0, "bad magic rejected");

    printf("t_android_loop_guard: %s%s\n", g_fail ? "FAILED" : "ok", val ? "" : " (no spirv-val: structure only)");
    return g_fail ? 1 : 0;
}
