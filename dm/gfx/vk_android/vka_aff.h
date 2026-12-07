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

// Reads /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq and returns computed affinity masks.
static inline vka_aff_masks vka_aff_topology(void) {
    long khz[32] = {0};
    long n = sysconf(_SC_NPROCESSORS_CONF);
    if (n <= 0) return (vka_aff_masks){0};
    if (n > 32) n = 32;
    for (long c = 0; c < n; c++) {
        char p[96];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
        FILE *f = fopen(p, "r");
        if (f) {
            if (fscanf(f, "%ld", &khz[c]) != 1) khz[c] = 0;
            fclose(f);
        }
    }
    return vka_aff_compute(khz, (int)n);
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
