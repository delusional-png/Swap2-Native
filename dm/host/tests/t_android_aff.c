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

    // Thermal throttling on SD8G3: prime core capped at 1363 MHz < big 1401 MHz (little 1804 MHz) -> widen to mid|prime (0xfc)
    vka_aff_masks sd = vka_aff_compute(sd8g3, 8);
    int thr = 0;
    long sd8g3_red[8] = {1804800, 1804800, 1401600, 1401600, 1401600, 1401600, 1401600, 1363200};
    uint32_t rm = vka_aff_replay_for_caps(&sd, sd8g3, sd8g3_red, 8, 0, &thr);
    CHECK(thr == 1 && rm == 0xfcu, "SD8G3 red throttle: want thr=1 mask 0xfc, got thr=%d mask %#x", thr, rm);

    // Prime capped below 75% of cpuinfo_max_freq even if >= mid -> widen to 0xfc
    long sd8g3_70pct[8] = {1804800, 1804800, 2000000, 2000000, 2000000, 2000000, 2000000, 2200000};
    rm = vka_aff_replay_for_caps(&sd, sd8g3, sd8g3_70pct, 8, 0, &thr);
    CHECK(thr == 1 && rm == 0xfcu, "SD8G3 <75%% cap: want thr=1 mask 0xfc, got thr=%d mask %#x", thr, rm);

    // Hysteresis band (between 75% and 85% of 3302400: 2600000): keeps prior state
    long sd8g3_hyst[8] = {2265600, 2265600, 2400000, 2400000, 2400000, 2400000, 2400000, 2600000};
    rm = vka_aff_replay_for_caps(&sd, sd8g3, sd8g3_hyst, 8, 0, &thr);
    CHECK(thr == 0 && rm == 0x80u, "SD8G3 hyst from cool: want thr=0 mask 0x80, got thr=%d mask %#x", thr, rm);
    rm = vka_aff_replay_for_caps(&sd, sd8g3, sd8g3_hyst, 8, 1, &thr);
    CHECK(thr == 1 && rm == 0xfcu, "SD8G3 hyst from throttled: want thr=1 mask 0xfc, got thr=%d mask %#x", thr, rm);

    // Recovery (>= 85% of 3302400 and >= mid): returns to 0x80
    long sd8g3_cool[8] = {2265600, 2265600, 2800000, 2800000, 2800000, 2800000, 2800000, 3100000};
    rm = vka_aff_replay_for_caps(&sd, sd8g3, sd8g3_cool, 8, 1, &thr);
    CHECK(thr == 0 && rm == 0x80u, "SD8G3 recovered: want thr=0 mask 0x80, got thr=%d mask %#x", thr, rm);

    // Wide fallback mask on prime EINVAL: fast (mid|prime = 0xfc) on SD8G3, fast (0xf0) on 4+4, 0 on homogeneous
    CHECK(vka_aff_wide_replay(&sd) == 0xfcu, "SD8G3 wide fallback: want 0xfc, got %#x", vka_aff_wide_replay(&sd));
    vka_aff_masks bl = vka_aff_compute(bl44, 8);
    CHECK(vka_aff_wide_replay(&bl) == 0xf0u, "4+4 wide fallback: want 0xf0, got %#x", vka_aff_wide_replay(&bl));
    vka_aff_masks hm = vka_aff_compute(homo, 4);
    CHECK(vka_aff_wide_replay(&hm) == 0u, "homogeneous wide fallback: want 0, got %#x", vka_aff_wide_replay(&hm));

    printf("t_android_aff: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
