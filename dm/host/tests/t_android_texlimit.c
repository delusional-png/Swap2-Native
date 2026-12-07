// The texture cache's limit and eviction policy (dm/gfx/vk_android/vka_texlimit.h): the limit follows RAM and the heap budget, the override-free floor holds, images used in
// the current or the previous frame are never candidates, and a simulated working set larger than the limit is not uploaded again frame after frame (the thrash the old
// array-order, age-1 policy caused: Mario Kart World at a 1,536 MiB limit, Ocarina of Time at 512 MiB); a 12 GB device keeps an eighth of RAM, below the reserve the
// limit takes the deficit back, and memory pressure (PSI) stops the cache's growth, then shrinks it. And the idle age and churn guard: a working set over the limit whose
// images come back every few frames is not evicted and made again (Ocarina of Time in Castle Town under a 1,280 MiB ceiling), evicted images made again stop the eviction
// for a while, and memory pressure still evicts
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../gfx/vk_android/vka_texlimit.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define MIB VKTL_MIB
#define GIB (1024 * MIB)

// A cache of n images of one size, a frame using `use` of them (ids 0..use-1, in a rotating order), evicting by the policy whenever over the limit, as vka_tex.c does on a miss
typedef struct { uint64_t last; int live, gpu; } img;
static int cmp(const void *a, const void *b) { const img *x = *(img *const *)a, *y = *(img *const *)b; return vktl_order(x->gpu, x->last, y->gpu, y->last); }
static int run(int n, int use, uint64_t each, uint64_t limit, int frames, int *uploads_last) {
    img *im = calloc((size_t)n, sizeof *im); img **c = malloc((size_t)n * sizeof *c); uint64_t bytes = 0; int uploads = 0;
    for (uint64_t f = 1; f <= (uint64_t)frames; f++) {
        int up = 0;
        for (int k = 0; k < use; k++) {
            int id = (int)((k + f * 7) % (uint64_t)use);
            if (!im[id].live) {   // a miss: prune, then make it
                if (bytes > limit) {
                    int nc = 0;
                    for (int i = 0; i < n; i++) if (im[i].live && vktl_evictable(f, im[i].last, 0, im[i].gpu, 0, 0)) c[nc++] = &im[i];
                    qsort(c, (size_t)nc, sizeof *c, cmp);
                    for (int i = 0; i < nc && bytes > vktl_target(limit); i++) { c[i]->live = 0; bytes -= each; }
                }
                im[id].live = 1; bytes += each; up++;
            }
            im[id].last = f;
        }
        uploads += up; if (f == (uint64_t)frames) *uploads_last = up;
    }
    free(im); free(c); return uploads;
}

// The idle age and the churn guard (vka_tex.c vka_tex_prune_pressure_locked, churn_note_make): n images of one size, image id used every `period` frames (at frames where
// (id + f) % period == 0); a miss prunes when over the limit (unless the guard holds), evicting the least recently used of those unused for min_age frames down to the
// target and remembering them, then makes the image, counting it as made again when it was evicted lately. Returns the uploads in frames [from, frames]
typedef struct { uint64_t uploads, evicted, remade, holds; } sim_out;
static vktl_recent g_rec;
static sim_out run_idle(int n, int period, uint64_t each, uint64_t limit, int frames, int from, uint64_t min_age, int guard, double psi) {
    img *im = calloc((size_t)n, sizeof *im); img **c = malloc((size_t)n * sizeof *c); uint64_t bytes = 0; sim_out o = {0};
    vktl_churn ch = {0}; memset(&g_rec, 0, sizeof g_rec);
    for (uint64_t f = 1; f <= (uint64_t)frames; f++) {
        for (int id = 0; id < n; id++) {
            if ((id + f) % (uint64_t)period) continue;
            if (!im[id].live) {
                if (bytes > limit && !(guard && vktl_churn_holding(&ch, f, psi, 0))) {
                    int nc = 0; uint32_t ev = 0;
                    for (int i = 0; i < n; i++) if (im[i].live && vktl_evictable_age(f, im[i].last, 0, 0, 0, 0, min_age)) c[nc++] = &im[i];
                    qsort(c, (size_t)nc, sizeof *c, cmp);
                    for (int i = 0; i < nc && bytes > vktl_target(limit); i++) { c[i]->live = 0; bytes -= each; ev++; vktl_recent_put(&g_rec, vktl_key((uint64_t)(c[i] - im) + 1, 7), f); }
                    if (ev) vktl_churn_evicted(&ch, f, ev);
                    o.evicted += ev;
                }
                if (vktl_recent_take(&g_rec, vktl_key((uint64_t)id + 1, 7), f)) { o.remade++; vktl_churn_remade(&ch, f); }
                im[id].live = 1; bytes += each;
                if (f >= (uint64_t)from) o.uploads++;
            }
            im[id].last = f;
        }
    }
    o.holds = ch.n_holds;
    free(im); free(c); return o;
}

int main(void) {
    // the limit: images plus what RAM can still give past the reserve, the budget's share past other usage, the floor
    vktl_in a = {.mem_total = 15 * GIB, .mem_avail = 4 * GIB, .img_bytes = 1 * GIB};
    CHECK(vktl_reserve(15 * GIB) == 512 * MIB, "a 15 GiB phone keeps 512 MiB");
    CHECK(vktl_limit(&a) == 1 * GIB + 4 * GIB - 512 * MIB, "RAM: images + MemAvailable - reserve (%llu MiB)", (unsigned long long)(vktl_limit(&a) >> 20));
    CHECK(vktl_reserve(64 * GIB) == 2 * GIB, "a 64 GiB machine keeps a 32nd");
    vktl_in b = a; b.heap_budget = 6 * GIB; b.heap_usage = 4 * GIB;   // 3 GiB of other use: 6 - 6/16 - 3 = 2.625 GiB
    CHECK(vktl_limit(&b) == 6 * GIB - 6 * GIB / 16 - 3 * GIB, "the budget's share is the smaller (%llu MiB)", (unsigned long long)(vktl_limit(&b) >> 20));
    vktl_in h = {.heap_size = 12 * GIB}; CHECK(vktl_limit(&h) == 6 * GIB, "no budget, no RAM figures: half the heap");
    vktl_in z = {0}; CHECK(vktl_limit(&z) == VKTL_FLOOR, "nothing known: the floor");
    vktl_in lo = {.mem_total = 4 * GIB, .mem_avail = 300 * MIB, .img_bytes = 100 * MIB}; CHECK(vktl_limit(&lo) == VKTL_FLOOR, "a tight phone: not under the floor");
    vktl_in full = {.mem_total = 15 * GIB, .mem_avail = 700 * MIB, .img_bytes = 3 * GIB}; CHECK(vktl_limit(&full) == 3 * GIB + 188 * MIB, "Mario Kart World's measured state: about its images");
    full.mem_avail = 200 * MIB;
    CHECK(vktl_limit(&full) == 3 * GIB - 312 * MIB, "below reserve: reclaim a deficit instead of accepting the entire existing cache");

    // a 12 GB device (MemTotal 11 GiB) keeps an eighth; 16 GB devices keep the old rule
    CHECK(vktl_reserve(11 * GIB) == 11 * GIB / 8, "an 11 GiB device keeps an eighth (%llu MiB)", (unsigned long long)(vktl_reserve(11 * GIB) >> 20));
    CHECK(vktl_reserve(12 * GIB) == 12 * GIB / 8 && vktl_reserve(12 * GIB + MIB) == 512 * MIB, "12 GiB is the edge");
    CHECK(vktl_reserve(0) == 512 * MIB, "MemTotal not known: the old rule");
    // the Portal's Zelda run: 6.8 GiB available at the start, so the old reserve let the images take nearly all of it
    vktl_in portal = {.mem_total = 11 * GIB, .mem_avail = 6800 * MIB, .img_bytes = 0};
    CHECK(vktl_limit(&portal) == 6800 * MIB - 11 * GIB / 8, "a fresh start on the Portal: MemAvailable less an eighth (%llu MiB)", (unsigned long long)(vktl_limit(&portal) >> 20));
    // memory pressure: below the hold mark nothing changes; at it the limit is what the cache holds; past the shrink mark an eighth less; never under the floor
    vktl_in p0 = {.mem_total = 11 * GIB, .mem_avail = 4 * GIB, .img_bytes = 2 * GIB, .psi_some10 = 1.0};
    CHECK(vktl_limit(&p0) == 2 * GIB + 4 * GIB - 11 * GIB / 8, "light pressure: the RAM rule (%llu MiB)", (unsigned long long)(vktl_limit(&p0) >> 20));
    vktl_in p1 = p0; p1.psi_some10 = VKTL_PSI_HOLD;
    CHECK(vktl_limit(&p1) == 2 * GIB, "stalling: no growth past what it holds (%llu MiB)", (unsigned long long)(vktl_limit(&p1) >> 20));
    vktl_in p2 = p0; p2.psi_some10 = 40.0;
    CHECK(vktl_limit(&p2) == 2 * GIB - 2 * GIB / 8, "stalling hard: an eighth back (%llu MiB)", (unsigned long long)(vktl_limit(&p2) >> 20));
    vktl_in p3 = {.mem_total = 11 * GIB, .mem_avail = 4 * GIB, .img_bytes = 300 * MIB, .psi_some10 = 40.0};
    CHECK(vktl_limit(&p3) == VKTL_HIGH_RAM_FLOOR, "12 GB RAM with >= 1000 MiB available keeps >= 1280 MiB floor under pressure (%llu MiB)", (unsigned long long)(vktl_limit(&p3) >> 20));
    vktl_in p3_lo = {.mem_total = 8 * GIB, .mem_avail = 4 * GIB, .img_bytes = 300 * MIB, .psi_some10 = 40.0};
    CHECK(vktl_limit(&p3_lo) == VKTL_FLOOR, "< 10 GiB device shrinks to 512 MiB floor under pressure");
    vktl_in p4 = p0; p4.psi_some10 = -1;
    CHECK(vktl_limit(&p4) == vktl_limit(&p0) && vktl_limit(&p4) == 2 * GIB + 4 * GIB - 11 * GIB / 8, "pressure not known: the RAM rule");
    vktl_in p6 = p0; p6.psi_some10 = 0; CHECK(vktl_limit(&p6) == vktl_limit(&p0), "no pressure: the RAM rule");
    // ours, not upstream's: less available than the reserve takes the deficit back with or without pressure (upstream's RAM rule only holds there), and the
    // smaller of the deficit and the pressure rule wins. 11 GiB, 700 MiB available: a deficit of 1,408 - 700 = 708 MiB
    vktl_in p5 = {.mem_total = 11 * GIB, .mem_avail = 700 * MIB, .img_bytes = 2 * GIB};
    uint64_t deficit = 11 * GIB / 8 - 700 * MIB;
    CHECK(vktl_limit(&p5) == 2 * GIB - deficit, "less available than the reserve: the deficit back (%llu MiB)", (unsigned long long)(vktl_limit(&p5) >> 20));
    p5.psi_some10 = VKTL_PSI_HOLD; CHECK(vktl_limit(&p5) == 2 * GIB - deficit, "holding under a deficit: the deficit is the smaller");
    p5.psi_some10 = VKTL_PSI_SHRINK; CHECK(vktl_limit(&p5) == 2 * GIB - deficit, "an eighth (256 MiB) back is less than the deficit: the deficit wins");
    p5.mem_avail = 1300 * MIB; CHECK(vktl_limit(&p5) == 2 * GIB - 2 * GIB / 8, "a small deficit (108 MiB): pressure's eighth wins (%llu MiB)", (unsigned long long)(vktl_limit(&p5) >> 20));
    // the budget rule and pressure: the smaller wins too
    vktl_in pb = p0; pb.heap_budget = 6 * GIB; pb.heap_usage = 4 * GIB; pb.psi_some10 = VKTL_PSI_HOLD;   // budget share 6 - 6/16 - 2 = 3.625 GiB, over the 2 GiB held
    CHECK(vktl_limit(&pb) == 2 * GIB, "the budget's share over the images: pressure holds them");
    // under pressure an eighth back at each update: repeated prunes walk the cache down to the device floor and stop there
    uint64_t imgs = 2 * GIB; int steps = 0;
    for (; steps < 64; steps++) { vktl_in s = {.mem_total = 11 * GIB, .mem_avail = 4 * GIB, .img_bytes = imgs, .psi_some10 = 30.0}; uint64_t l = vktl_limit(&s);
                                  if (l >= imgs) break; imgs = vktl_target(l); }
    CHECK(imgs <= VKTL_HIGH_RAM_FLOOR && imgs > VKTL_HIGH_RAM_FLOOR / 2 && steps < 64, "12 GB shrinking ends at 1280 MiB floor (%llu MiB after %d updates)", (unsigned long long)(imgs >> 20), steps);

    // 12 GB RAM thrash fix: MemAvailable 1200-1600 MiB stays >= 1280 MiB, hysteresis holds 1280 MiB down to 900 MiB, and scales down gracefully only below 900 MiB
    {
        vktl_in t12 = {.mem_total = 11 * GIB, .mem_avail = 1200 * MIB, .img_bytes = 600 * MIB, .psi_some10 = 25.0, .high_floor = 1};
        CHECK(vktl_limit(&t12) == VKTL_HIGH_RAM_FLOOR, "12 GB phone at 1200 MiB avail stays >= 1280 MiB (%llu MiB)", (unsigned long long)(vktl_limit(&t12) >> 20));
        CHECK(!vktl_ram_short(&t12), "12 GB phone at 1200 MiB avail is not ram_short");
        int hf = 0;
        hf = vktl_high_floor_step(hf, 11 * GIB, 1200 * MIB); CHECK(hf == 1, "high floor latches at >= 1000 MiB");
        hf = vktl_high_floor_step(hf, 11 * GIB, 950 * MIB); CHECK(hf == 1 && vktl_floor_for(11 * GIB, 950 * MIB, hf) == VKTL_HIGH_RAM_FLOOR, "hysteresis holds 1280 MiB floor at 950 MiB");
        hf = vktl_high_floor_step(hf, 11 * GIB, 850 * MIB); CHECK(hf == 0, "hysteresis releases below 900 MiB");
        uint64_t f850 = vktl_floor_for(11 * GIB, 850 * MIB, hf), f512 = vktl_floor_for(11 * GIB, 512 * MIB, hf);
        CHECK(f850 < VKTL_HIGH_RAM_FLOOR && f850 > VKTL_FLOOR && f512 == VKTL_FLOOR, "graceful scale-down below 900 MiB (%llu MiB at 850, %llu MiB at 512)", (unsigned long long)(f850 >> 20), (unsigned long long)(f512 >> 20));
        CHECK(vktl_hysteresis_limit(1500 * MIB, 1460 * MIB, VKTL_HIGH_RAM_FLOOR) == 1500 * MIB, "hysteresis suppresses < 64 MiB jitter");
        CHECK(vktl_hysteresis_limit(1500 * MIB, 1380 * MIB, VKTL_HIGH_RAM_FLOOR) == 1380 * MIB, "hysteresis accepts >= 64 MiB drop");
    }

    // candidates
    CHECK(!vktl_evictable(100, 100, 0, 0, 0, 0), "used this frame: kept");
    CHECK(!vktl_evictable(100, 99, 0, 0, 0, 0), "used the previous frame: kept");
    CHECK(vktl_evictable(100, 98, 0, 0, 0, 0), "two frames unused: a candidate");
    CHECK(!vktl_evictable(100, 50, 1, 0, 0, 0), "held: kept");
    CHECK(!vktl_evictable(100, 50, 0, 0, 1, 0), "a playing video's: kept");
    CHECK(!vktl_evictable(100, 50, 0, 0, 0, 1), "its submission not done: kept");
    CHECK(!vktl_evictable(100, 0, 0, 0, 0, 0), "never stamped: kept");
    CHECK(!vktl_evictable(100, 50, 0, 1, 0, 0) && vktl_evictable(200, 50, 0, 1, 0, 0), "GPU content: only after VKTL_GPU_FRAMES");
    CHECK(vktl_order(0, 90, 1, 10) < 0 && vktl_order(0, 10, 0, 90) < 0 && vktl_order(1, 10, 1, 90) < 0, "uploadable before GPU-only, oldest first");

    // A working set (1,800 MiB, 900 images of 2 MiB) over a 1,536 MiB limit: uploaded once, then kept over the limit, not again every frame
    int last = -1, up = run(1200, 900, 2 * MIB, 1536 * MIB, 120, &last);
    CHECK(up == 900 && last == 0, "a working set over the limit: %d uploads, %d in the last frame", up, last);
    // Under the limit: one upload each
    up = run(1200, 600, 2 * MIB, 1536 * MIB, 120, &last);
    CHECK(up == 600 && last == 0, "under the limit: one upload each (%d, last frame %d)", up, last);

    // The idle age: an image unused for fewer than VKTL_IDLE_FRAMES stays, unless memory pressure is past the shrink mark (then the old 2 frames)
    CHECK(vktl_min_idle(-1, VKTL_IDLE_FRAMES) == 60 && vktl_min_idle(VKTL_PSI_HOLD, VKTL_IDLE_FRAMES) == 60 && vktl_min_idle(VKTL_PSI_SHRINK, VKTL_IDLE_FRAMES) == VKTL_KEEP_FRAMES,
          "idle age: 60 frames, 2 past the shrink mark");
    CHECK(!vktl_evictable_age(100, 41, 0, 0, 0, 0, 60) && vktl_evictable_age(100, 40, 0, 0, 0, 0, 60), "59 frames unused: kept; 60: a candidate");
    CHECK(!vktl_evictable_age(100, 10, 0, 1, 0, 0, 60) && vktl_evictable_age(200, 10, 0, 1, 0, 0, 60), "GPU content: VKTL_GPU_FRAMES still the longer");
    CHECK(vktl_evictable(100, 98, 0, 0, 0, 0) == vktl_evictable_age(100, 98, 0, 0, 0, 0, VKTL_KEEP_FRAMES), "vktl_evictable is the 2-frame age");
    // Remembered evictions: made again within VKTL_REMAKE_FRAMES counts, later does not, and each entry counts once
    { static vktl_recent r; uint64_t k = vktl_key(0x7000001000ull, 1920 | 1080ull << 16);
      CHECK(k && k != vktl_key(0x7000001000ull, 1280 | 720ull << 16) && k != vktl_key(0x7000002000ull, 1920 | 1080ull << 16), "keys of storage and shape differ");
      vktl_recent_put(&r, k, 100); CHECK(vktl_recent_take(&r, k, 150) && !vktl_recent_take(&r, k, 151), "made again 50 frames after its eviction: once");
      vktl_recent_put(&r, k, 100); CHECK(!vktl_recent_take(&r, k, 100 + VKTL_REMAKE_FRAMES + 1), "made again much later: not counted"); }
    // Churn: many remakes against few evictions holds; a scene change that evicts thousands and gets a few back does not
    { vktl_churn ch = {0}; vktl_churn_evicted(&ch, 10, 2000); int h = 0; for (int i = 0; i < 100; i++) h |= vktl_churn_remade(&ch, 20);
      CHECK(!h && !vktl_churn_holding(&ch, 21, -1, 0), "2,000 evicted, 100 made again: no hold");
      vktl_churn c2 = {0}; vktl_churn_evicted(&c2, 10, 60); h = 0; for (int i = 0; i < VKTL_CHURN_MIN; i++) h |= vktl_churn_remade(&c2, 30);
      CHECK(h && vktl_churn_holding(&c2, 31, -1, 0) && vktl_churn_holding(&c2, 31, VKTL_PSI_HOLD - 0.1, 0) && !vktl_churn_holding(&c2, 31, VKTL_PSI_HOLD, 0) && !vktl_churn_holding(&c2, 31, -1, 1),
            "32 of 60 made again: a hold, which memory pressure or short RAM lifts");
      CHECK(!vktl_churn_holding(&c2, 30 + VKTL_CHURN_HOLD, -1, 0), "the hold ends");
      vktl_in r0 = {.mem_total = 15 * GIB, .mem_avail = 700 * MIB}, r1 = {.mem_total = 15 * GIB, .mem_avail = 400 * MIB}, r2 = {.heap_budget = 4 * GIB, .heap_usage = 4 * GIB + MIB}, r3 = {0};
      CHECK(!vktl_ram_short(&r0) && vktl_ram_short(&r1) && vktl_ram_short(&r2) && !vktl_ram_short(&r3), "RAM short: under the reserve, or the heap past its budget"); }

    // Castle Town's shape: a working set of 1,800 MiB (900 images of 2 MiB) over a 1,280 MiB limit, each image used every 10 frames. Evicting at 2 frames unused uploads
    // the set again and again (the 1,651 prunes); at 60 frames it is uploaded once and stays over the limit
    sim_out a2 = run_idle(900, 10, 2 * MIB, 1280 * MIB, 600, 200, VKTL_KEEP_FRAMES, 0, -1), a60 = run_idle(900, 10, 2 * MIB, 1280 * MIB, 600, 200, VKTL_IDLE_FRAMES, 0, -1);
    CHECK(a2.uploads > 1000, "every 10 frames at a 2-frame age: %llu uploads in frames 200-600", (unsigned long long)a2.uploads);
    CHECK(a60.uploads == 0 && a60.evicted == 0, "every 10 frames at a 60-frame age: %llu uploads, %llu evictions", (unsigned long long)a60.uploads, (unsigned long long)a60.evicted);
    // Each image every 100 frames (past the idle age): evicted and made again; the guard counts the remakes and stops evicting, so the set is uploaded about twice, not every
    // 100 frames
    sim_out b0 = run_idle(900, 100, 2 * MIB, 1280 * MIB, 1700, 400, VKTL_IDLE_FRAMES, 0, -1), b1 = run_idle(900, 100, 2 * MIB, 1280 * MIB, 1700, 400, VKTL_IDLE_FRAMES, 1, -1);
    CHECK(b0.uploads > 1000 && b0.remade > 1000, "every 100 frames, no guard: %llu uploads in frames 400-1700, %llu made again", (unsigned long long)b0.uploads, (unsigned long long)b0.remade);
    CHECK(b1.holds >= 1 && b1.uploads == 0, "every 100 frames, the guard: %llu holds, %llu uploads in frames 400-1700", (unsigned long long)b1.holds, (unsigned long long)b1.uploads);
    // Memory pressure: at the hold mark the guard does not hold (evictions go on at 60 frames); past the shrink mark the age is 2 frames again
    sim_out b2 = run_idle(900, 100, 2 * MIB, 1280 * MIB, 1700, 400, vktl_min_idle(VKTL_PSI_HOLD, VKTL_IDLE_FRAMES), 1, VKTL_PSI_HOLD);
    CHECK(b2.uploads > 1000, "pressure at the hold mark: the guard does not hold (%llu uploads)", (unsigned long long)b2.uploads);
    sim_out a3 = run_idle(900, 10, 2 * MIB, 1280 * MIB, 600, 200, vktl_min_idle(VKTL_PSI_SHRINK, VKTL_IDLE_FRAMES), 1, VKTL_PSI_SHRINK);
    CHECK(a3.evicted > 0, "pressure past the shrink mark: images 2 frames unused go again (%llu evicted)", (unsigned long long)a3.evicted);
    // Futile eviction: three quarters of two windows' evictions made again raise the idle age past any pressure; a scene change's does not, and it ends
    CHECK(vktl_min_idle_futile(VKTL_PSI_SHRINK, VKTL_IDLE_FRAMES, 0) == VKTL_KEEP_FRAMES && vktl_min_idle_futile(VKTL_PSI_SHRINK, VKTL_IDLE_FRAMES, 1) == VKTL_FUTILE_IDLE &&
          vktl_min_idle_futile(-1, 900, 1) == 900, "futile: at least VKTL_FUTILE_IDLE, whatever the pressure");
    { vktl_churn f = {0};   // a steady thrash: 200 evicted and 190 made again a window
      uint64_t fr = 10; for (int w = 0; w < 4; w++, fr += VKTL_CHURN_WINDOW) { vktl_churn_evicted(&f, fr, 200); for (int i = 0; i < 190; i++) vktl_churn_remade(&f, fr + 60); }
      CHECK(vktl_churn_futile(&f, fr) && f.n_futile == 1, "a steady thrash is futile (%llu times)", (unsigned long long)f.n_futile);
      CHECK(!vktl_churn_futile(&f, fr + 2 * VKTL_CHURN_HOLD), "and ends once nothing is made again");
      vktl_churn g = {0}; vktl_churn_evicted(&g, 10, 2000); for (int i = 0; i < 1000; i++) vktl_churn_remade(&g, 40);
      CHECK(!vktl_churn_futile(&g, 41), "half of 2,000 made again: not futile"); }
    CHECK(vktl_gpu_gate(700 * MIB, 1024 * MIB) && !vktl_gpu_gate(1100 * MIB, 1024 * MIB) && !vktl_gpu_gate(700 * MIB, 0) && !vktl_gpu_gate(0, 1024 * MIB), "the GPU-written gate follows MemAvailable");
    // Hokkaido zram deficit subtraction & Polar frame-budgeted pruning helpers
    CHECK(vktl_swap_deficit(4000 * MIB, 2500 * MIB) == 0 && vktl_swap_deficit(4000 * MIB, 1200 * MIB) == 800 * MIB && vktl_swap_deficit(0, 0) == 0, "swap deficit past half used");
    { vktl_in zs = {.mem_total = 11 * GIB, .mem_avail = 4 * GIB, .img_bytes = 2 * GIB, .swap_total = 4000 * MIB, .swap_free = 1200 * MIB};
      uint64_t expected = 2 * GIB + 4 * GIB - 11 * GIB / 8 - 800 * MIB;
      CHECK(vktl_limit(&zs) == expected, "zram deficit subtracted from limit (%llu MiB)", (unsigned long long)(vktl_limit(&zs) >> 20)); }
    CHECK(!vktl_prune_due(1000, 1000, 900, 0) && vktl_prune_due(1000, 1000, 900, 1) && !vktl_prune_due(900, 1000, 900, 1), "vktl_prune_due resumes partial prune");
    CHECK(!vktl_budget_spent(3000000ull, 0, 5000000ull) && !vktl_budget_spent(3000000ull, 7, 5000000ull) && vktl_budget_spent(3000000ull, 8, 3000000ull), "vktl_budget_spent every 8 evictions");
    if (!fails) printf("t_android_texlimit: ok\n");
    return fails != 0;
}
