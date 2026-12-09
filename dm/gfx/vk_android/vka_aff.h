// CPU topology and auto-affinity helpers for the Vulkan replay (vka_worker.c, vka_enc.c, vka_pso.c, nxlaunch.c).
// Header-only, no Vulkan headers: dm/host/tests/t_android_aff.c tests vka_aff_compute.
#ifndef VKA_AFF_H
#define VKA_AFF_H
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

typedef struct {
    uint32_t replay;   // default replay mask: exclusive prime cluster on 3-cluster SoCs (else fast cores, never little)
    uint32_t enc;      // mid cores when >= 2 exist, else fast (keeps encoder off prime contention on 1+5+2 / 1+3+4 SoCs)
    uint32_t mid;      // middle cluster (f > lo && f < hi); 0 on 1- or 2-cluster SoCs
    uint32_t prime;    // highest-clock cluster (f == hi); 0 on homogeneous/unknown
    uint32_t little;   // lowest-clock cluster (f == lo); 0 on homogeneous/unknown
    uint32_t fast;     // mid | prime (all non-little cores)
} vka_aff_masks;

// Computes CPU affinity masks from per-CPU max frequencies in kHz (entries <= 0 are ignored/offline).
// Returns all zeros when frequencies are unknown or homogeneous.
static inline vka_aff_masks vka_aff_compute(const long *khz, int n) {
    vka_aff_masks r = {0};
    if (!khz || n <= 0) return r;
    if (n > 32) n = 32;
    long hi = 0, lo = 0;
    for (int c = 0; c < n; c++) {
        long f = khz[c];
        if (f <= 0) continue;
        if (f > hi) hi = f;
        if (!lo || f < lo) lo = f;
    }
    if (!hi || hi == lo) return r;
    uint32_t fast = 0, mid = 0, prime = 0, little = 0;
    int nmid = 0;
    for (int c = 0; c < n; c++) {
        long f = khz[c];
        if (f <= 0) continue;
        if (f == lo) {
            little |= 1u << c;
        } else {
            fast |= 1u << c;
            if (f == hi) { prime |= 1u << c; }
            else { mid |= 1u << c; nmid++; }
        }
    }
    r.mid = mid;
    r.prime = prime;
    r.little = little;
    r.fast = fast;
    r.replay = prime ? prime : fast;
    r.enc = nmid >= 2 ? mid : fast;
    return r;
}

// Reads /sys/devices/system/cpu/cpu*/cpufreq/<attr> into khz[0..max_cpus-1] and returns CPU count.
static inline int vka_aff_read_sysfs(const char *attr, long *khz, int max_cpus) {
    if (!attr || !khz || max_cpus <= 0) return 0;
    long n = sysconf(_SC_NPROCESSORS_CONF);
    if (n <= 0) return 0;
    if (n > max_cpus) n = max_cpus;
    if (n > 32) n = 32;
    for (long c = 0; c < n; c++) {
        khz[c] = 0;
        char p[96];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/%s", c, attr);
        FILE *f = fopen(p, "r");
        if (f) {
            if (fscanf(f, "%ld", &khz[c]) != 1) khz[c] = 0;
            fclose(f);
        }
    }
    return (int)n;
}

// Reads /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq and returns computed affinity masks.
static inline vka_aff_masks vka_aff_topology(void) {
    long khz[32] = {0};
    int n = vka_aff_read_sysfs("cpuinfo_max_freq", khz, 32);
    return n > 0 ? vka_aff_compute(khz, n) : (vka_aff_masks){0};
}

// Returns 1 when the prime cluster is thermally choked (prime scaling_max_freq < mid scaling_max_freq,
// or prime capped below 75% of its cpuinfo_max_freq, with 85% hysteresis for recovery).
static inline int vka_aff_prime_throttled(const vka_aff_masks *m, const long *info_khz, const long *cur_khz, int n, int was_throttled) {
    if (!m || !m->mid || !m->prime || !info_khz || !cur_khz || n <= 0) return 0;
    if (n > 32) n = 32;
    long prime_info = 0, prime_cap = 0, mid_cap = 0;
    for (int c = 0; c < n; c++) {
        uint32_t bit = 1u << c;
        if (m->prime & bit) {
            if (info_khz[c] > prime_info) prime_info = info_khz[c];
            if (cur_khz[c] > prime_cap) prime_cap = cur_khz[c];
        } else if (m->mid & bit) {
            if (cur_khz[c] > mid_cap) mid_cap = cur_khz[c];
        }
    }
    if (prime_cap <= 0) return was_throttled;
    if (mid_cap > 0 && prime_cap < mid_cap) return 1;
    if (prime_info > 0 && prime_cap * 100 < prime_info * 75) return 1;
    if (was_throttled && prime_info > 0 && prime_cap * 100 < prime_info * 85) return 1;
    return 0;
}

// Returns the replay affinity mask for the current cpufreq caps, widening to mid|prime (fast) when prime is throttled.
static inline uint32_t vka_aff_replay_for_caps(const vka_aff_masks *m, const long *info_khz, const long *cur_khz, int n, int was_throttled, int *out_throttled) {
    int thr = vka_aff_prime_throttled(m, info_khz, cur_khz, n, was_throttled);
    if (out_throttled) *out_throttled = thr;
    return (thr && m && m->fast) ? m->fast : (m ? m->replay : 0);
}

// Fallback replay mask when exclusive prime pinning fails with EINVAL (e.g. Android cpuset/hotplug): widen to mid|prime (fast), else mid.
static inline uint32_t vka_aff_wide_replay(const vka_aff_masks *m) {
    return m ? (m->fast ? m->fast : m->mid) : 0;
}

static inline uint32_t vka_aff_current_replay(const vka_aff_masks *m, const long *info_khz, int n, int was_throttled, int *out_throttled) {
    long cur[32] = {0};
    int k = vka_aff_read_sysfs("scaling_max_freq", cur, 32);
    return vka_aff_replay_for_caps(m, info_khz, cur, k < n ? k : n, was_throttled, out_throttled);
}

#if defined(__ANDROID__)
#include <sched.h>
static inline void vka_aff_pin_self(uint32_t mask) {
    if (!mask) return;
    cpu_set_t cs; CPU_ZERO(&cs);
    for (int c = 0; c < 32; c++) if (mask >> c & 1u) CPU_SET(c, &cs);
    sched_setaffinity(0, sizeof cs, &cs);
}
#endif
#endif
