// Overlapping GPU-written storage tracking & level-child layout tests (vka_overlap.h, nvn_tex.c nvn_tex_level_of / nvn_tex_parent_off).
#include <stdio.h>
#include <string.h>
#include "../../gfx/vk_android/vka_overlap.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    // 1. Level-child layout: Mario Tennis Fever 7168x7168 D32F shadow map level 1 = 3584x3584
    nvn_texdesc parent = {.target = 1, .format = 0x34, .flags = 0x200, .samples = 1, .width = 7168, .height = 7168, .depth = 1, .levels = 2};
    nvn_texlayout pL; nvn_tex_layout(&parent, &pL);
    uint64_t lv1_off = nvn_tex_level_offset(&parent, 1);
    nvn_texdesc child = {.target = 1, .format = 0x34, .flags = 0x200, .samples = 1, .width = 3584, .height = 3584, .depth = 1, .levels = 1};
    unsigned kk = 0;
    CHECK(lv1_off > 0 && nvn_tex_level_of(&parent, &child, lv1_off, &kk) && kk == 1, "7168x7168 D32F level 1 matches 3584x3584 child");
    CHECK(nvn_tex_parent_off(&child, 1) == lv1_off, "parent offset prediction matches level 1 offset");

    // 2. Range overlap helper
    CHECK(vka_ovl_ranges_meet(0x1000, 0x1000, 0x1800, 0x1000), "overlapping ranges meet");
    CHECK(!vka_ovl_ranges_meet(0x1000, 0x1000, 0x2000, 0x1000), "adjacent half-open ranges do not meet");
    CHECK(!vka_ovl_ranges_meet(0, 0x1000, 0x100, 0x1000), "null base never overlaps");

    // 3. Same-address depth/stencil (0x35 = D24_UNORM_S8_UINT) with different mip levels
    vka_ovl_desc d35_a = {.addr = 0x100000, .size = 0x400000, .layer_size = 0x400000, .w = 1024, .h = 1024, .depth = 1, .levels = 4, .layers = 1, .samples = 1, .vk_fmt = 129, .aspect = 3, .kind = 5, .bpb = 4, .bw = 1, .bh = 1};
    vka_ovl_desc d35_b = d35_a; d35_b.levels = 1;
    vka_ovl_copy cp = {0};
    CHECK(vka_ovl_match(&d35_a, &d35_b, &cp) && cp.src_level == 0 && cp.dst_level == 0 && cp.nlevels == 1 && cp.nlayers == 1, "0x35 D24S8 4-mip vs 1-mip compatible");

    // Depth format mismatch (e.g. D24S8 vs D32F) must not copy
    vka_ovl_desc d34 = d35_a; d34.vk_fmt = 126; d34.aspect = 1; d34.kind = 3;
    CHECK(!vka_ovl_match(&d35_a, &d34, &cp), "D24S8 vs D32F incompatible for VkCmdCopyImage");

    // 4. Mip-level offset fallback match via vka_ovl_match (e.g. when level_child was skipped due to flags/zero-share)
    nvn_texlayout cL; nvn_tex_layout(&child, &cL);
    vka_ovl_desc sd = {.addr = 0x2000000, .size = pL.size, .layer_size = pL.layer_size, .w = 7168, .h = 7168, .depth = 1, .levels = 2, .layers = 1, .samples = 1, .vk_fmt = 126, .aspect = 1, .kind = 3, .bpb = 4, .bw = 1, .bh = 1, .tex = &parent};
    vka_ovl_desc dd = {.addr = 0x2000000 + lv1_off, .size = cL.size, .layer_size = cL.layer_size, .w = 3584, .h = 3584, .depth = 1, .levels = 1, .layers = 1, .samples = 1, .vk_fmt = 126, .aspect = 1, .kind = 3, .bpb = 4, .bw = 1, .bh = 1, .tex = &child};
    CHECK(vka_ovl_match(&sd, &dd, &cp) && cp.src_level == 1 && cp.dst_level == 0 && cp.nlevels == 1, "parent -> mip child overlap sync match");
    CHECK(vka_ovl_match(&dd, &sd, &cp) && cp.src_level == 0 && cp.dst_level == 1 && cp.nlevels == 1, "mip child -> parent overlap sync match");

    // 5. Layer slice match inside 2D array
    vka_ovl_desc arr = {.addr = 0x3000000, .size = 0x300000, .layer_size = 0x100000, .w = 512, .h = 512, .depth = 1, .levels = 1, .layers = 3, .samples = 1, .vk_fmt = 37, .aspect = 1, .kind = 0, .bpb = 4, .bw = 1, .bh = 1};
    vka_ovl_desc slc = {.addr = 0x3200000, .size = 0x100000, .layer_size = 0x100000, .w = 512, .h = 512, .depth = 1, .levels = 1, .layers = 1, .samples = 1, .vk_fmt = 37, .aspect = 1, .kind = 0, .bpb = 4, .bw = 1, .bh = 1};
    CHECK(vka_ovl_match(&arr, &slc, &cp) && cp.src_layer == 2 && cp.dst_layer == 0 && cp.nlayers == 1, "array layer 2 -> 2D slice match");

    // 6. Incompatible transient render-target pool reuse (different dimensions) -> does not copy (marked superseded instead)
    vka_ovl_desc rt_a = {.addr = 0x4000000, .size = 0x800000, .layer_size = 0x800000, .w = 1920, .h = 1080, .depth = 1, .levels = 1, .layers = 1, .samples = 1, .vk_fmt = 37, .aspect = 1, .kind = 0, .bpb = 4, .bw = 1, .bh = 1};
    vka_ovl_desc rt_b = rt_a; rt_b.w = 1280; rt_b.h = 720; rt_b.size = 0x400000;
    CHECK(!vka_ovl_match(&rt_a, &rt_b, &cp), "transient RT pool different dimensions incompatible -> superseded, not copied");

    if (!fails) printf("t_android_overlap: ok\n");
    return fails != 0;
}
