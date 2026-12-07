// Overlapping GPU-written storage tracking & subresource compatibility matching (vka_tex.c, vka_exec.c), free of Vulkan so host unit tests can verify it.
#ifndef VKA_OVERLAP_H
#define VKA_OVERLAP_H
#include "../nvn/nvn_tex.h"
#include <stdint.h>

typedef struct {
    uint64_t addr, size, layer_size;
    uint32_t w, h, depth, levels, layers, base, samples;
    uint32_t vk_fmt, aspect;
    uint8_t kind, bpb, compressed, bw, bh, dec;
    const nvn_texdesc *tex;
} vka_ovl_desc;

typedef struct {
    uint32_t src_level, src_layer, dst_level, dst_layer, nlevels, nlayers;
} vka_ovl_copy;

static inline int vka_ovl_ranges_meet(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    if (!a || !b || !an || !bn) return 0;
    return a <= b ? (b - a) < an : (a - b) < bn;
}

static inline int vka_ovl_compat(const vka_ovl_desc *s, const vka_ovl_desc *d) {
    if (!s || !d || s->samples != d->samples || s->depth != d->depth) return 0;
    if (s->depth > 1 && (s->addr != d->addr || s->w != d->w || s->h != d->h || s->base != d->base)) return 0;
    // Depth/stencil (e.g. NVN 0x35 D24S8, 0x34 D32F) and compressed formats require identical VkFormat for vkCmdCopyImage.
    if (s->kind >= 3 || d->kind >= 3) return s->vk_fmt == d->vk_fmt && s->aspect == d->aspect;
    if (s->compressed || d->compressed) return s->vk_fmt == d->vk_fmt && s->dec == d->dec && s->bw == d->bw && s->bh == d->bh;
    return s->bpb && s->bpb == d->bpb && s->aspect == d->aspect;
}

static inline int vka_ovl_match(const vka_ovl_desc *s, const vka_ovl_desc *d, vka_ovl_copy *out) {
    if (!vka_ovl_ranges_meet(s->addr, s->size, d->addr, d->size) || !vka_ovl_compat(s, d)) return 0;
    uint32_t slv = s->levels ? s->levels : 1, dlv = d->levels ? d->levels : 1;
    uint32_t sly = s->layers ? s->layers : 1, dly = d->layers ? d->layers : 1;
    if (s->addr == d->addr) {
        if (s->w != d->w || s->h != d->h || s->base != d->base) return 0;
        *out = (vka_ovl_copy){0, 0, 0, 0, slv < dlv ? slv : dlv, sly < dly ? sly : dly};
        return out->nlevels && out->nlayers;
    }
    if (s->depth > 1 || d->depth > 1 || s->base || d->base) return 0;
    if (d->addr > s->addr && d->addr - s->addr < s->size) {
        uint64_t off = d->addr - s->addr, ls = s->layer_size;
        uint32_t ly = ls ? (uint32_t)(off / ls) : 0;
        uint64_t ly_off = ls ? off % ls : off;
        if (ly >= sly) return 0;
        if (ly_off == 0 && d->w == s->w && d->h == s->h && dly <= sly - ly) {
            *out = (vka_ovl_copy){0, ly, 0, 0, slv < dlv ? slv : dlv, dly};
            return out->nlevels && out->nlayers;
        }
        if (dly == 1 && s->tex && !(s->tex->flags & 0x70)) {
            for (uint32_t lv = 0; lv < slv; lv++) {
                uint32_t sw = s->w >> lv ? s->w >> lv : 1, sh = s->h >> lv ? s->h >> lv : 1;
                if (sw == d->w && sh == d->h && nvn_tex_level_offset(s->tex, lv) == ly_off) {
                    uint32_t rem = slv - lv;
                    *out = (vka_ovl_copy){lv, ly, 0, 0, rem < dlv ? rem : dlv, 1};
                    return out->nlevels != 0;
                }
            }
        }
        return 0;
    }
    if (s->addr > d->addr && s->addr - d->addr < d->size) {
        uint64_t off = s->addr - d->addr, ls = d->layer_size;
        uint32_t ly = ls ? (uint32_t)(off / ls) : 0;
        uint64_t ly_off = ls ? off % ls : off;
        if (ly >= dly) return 0;
        if (ly_off == 0 && s->w == d->w && s->h == d->h && sly <= dly - ly) {
            *out = (vka_ovl_copy){0, 0, 0, ly, slv < dlv ? slv : dlv, sly};
            return out->nlevels && out->nlayers;
        }
        if (sly == 1 && d->tex && !(d->tex->flags & 0x70)) {
            for (uint32_t lv = 0; lv < dlv; lv++) {
                uint32_t dw = d->w >> lv ? d->w >> lv : 1, dh = d->h >> lv ? d->h >> lv : 1;
                if (dw == s->w && dh == s->h && nvn_tex_level_offset(d->tex, lv) == ly_off) {
                    uint32_t rem = dlv - lv;
                    *out = (vka_ovl_copy){0, 0, lv, ly, slv < rem ? slv : rem, 1};
                    return out->nlevels != 0;
                }
            }
        }
    }
    return 0;
}

#endif
