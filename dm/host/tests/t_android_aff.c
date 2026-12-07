// CPU topology and auto-affinity mask computation (dm/gfx/vk_android/vka_aff.h):
// 1+5+2 (Snapdragon 8 Gen 3), 1+3+4 (Snapdragon 870), big.LITTLE, homogeneous CPUs, and unknown/zero frequencies.
#include <stdio.h>
#include "../../gfx/vk_android/vka_aff.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    // 1+5+2 SoC (Snapdragon 8 Gen 3 / OPD2403: 2x2265 + 3x3148 + 2x2956 + 1x3302 MHz)
    long sd8g3[8] = {2265600, 2265600, 3148800, 3148800, 3148800, 2956800, 2956800, 3302400};
    vka_aff_masks m = vka_aff_compute(sd8g3, 8);
    CHECK(m.replay == m.prime && m.replay == 0x80u, "SD8G3 replay mask: want 0x80 (exclusive prime X4), got %#x", m.replay);
    CHECK(m.enc == 0x7cu && m.mid == 0x7cu, "SD8G3 enc/mid mask: want 0x7c (5x A720), got %#x/%#x", m.enc, m.mid);
    CHECK(m.little == 0x03u, "SD8G3 little mask: want 0x03 (2x A520), got %#x", m.little);
    CHECK(m.fast == 0xfcu, "SD8G3 fast mask: want 0xfc, got %#x", m.fast);

    // 1+3+4 SoC (Snapdragon 870: 4x1804 + 3x2419 + 1x3187 MHz)
    long sd870[8] = {1804800, 1804800, 1804800, 1804800, 2419200, 2419200, 2419200, 3187200};
    m = vka_aff_compute(sd870, 8);
    CHECK(m.replay == m.prime && m.replay == 0x80u, "SD870 replay mask: want 0x80, got %#x", m.replay);
    CHECK(m.enc == 0x70u && m.mid == 0x70u, "SD870 enc/mid mask: want 0x70, got %#x/%#x", m.enc, m.mid);
    CHECK(m.little == 0x0fu && m.fast == 0xf0u, "SD870 little/fast: %#x/%#x", m.little, m.fast);

    // 4+4 big.LITTLE (only two tiers: 0 mid cores -> replay/enc both get fast_mask)
    long bl44[8] = {1800000, 1800000, 1800000, 1800000, 2800000, 2800000, 2800000, 2800000};
    m = vka_aff_compute(bl44, 8);
    CHECK(m.replay == m.fast && m.replay == 0xf0u && m.enc == 0xf0u, "4+4 big.LITTLE: want replay=fast 0xf0, enc 0xf0, got %#x/%#x", m.replay, m.enc);
    CHECK(m.mid == 0 && m.prime == 0xf0u && m.little == 0x0fu && m.fast == 0xf0u,
          "4+4 tiers: mid=%#x prime=%#x little=%#x fast=%#x", m.mid, m.prime, m.little, m.fast);

    // 4+1+1 (3 clusters, only 1 mid core -> replay is the exclusive prime core, enc falls back to fast_mask)
    long t411[6] = {1500000, 1500000, 1500000, 1500000, 2400000, 3000000};
    m = vka_aff_compute(t411, 6);
    CHECK(m.replay == m.prime && m.replay == 0x20u && m.enc == 0x30u, "4+1+1: want replay=prime 0x20, enc 0x30, got %#x/%#x", m.replay, m.enc);

    // Homogeneous CPUs -> all zero (untouched)
    long homo[4] = {2000000, 2000000, 2000000, 2000000};
    m = vka_aff_compute(homo, 4);
    CHECK(m.replay == 0 && m.enc == 0 && m.mid == 0 && m.prime == 0 && m.little == 0 && m.fast == 0,
          "homogeneous: want 0, got %#x/%#x/%#x/%#x/%#x/%#x", m.replay, m.enc, m.mid, m.prime, m.little, m.fast);

    // Unknown / zero frequencies -> all zero
    long zeros[4] = {0, 0, 0, 0};
    m = vka_aff_compute(zeros, 4);
    CHECK(m.replay == 0 && m.enc == 0 && m.little == 0, "zeros: want 0, got %#x/%#x/%#x", m.replay, m.enc, m.little);
    m = vka_aff_compute(NULL, 4);
    CHECK(m.replay == 0 && m.enc == 0 && m.little == 0, "NULL: want 0, got %#x/%#x/%#x", m.replay, m.enc, m.little);

    printf("t_android_aff: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
