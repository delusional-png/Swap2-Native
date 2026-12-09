// Internal interface of the NVN → Vulkan replay (dm/gfx/vk_android): the device (vka_dev.c), placed guest memory and pools (vka_mem.c), textures and descriptor tables (vka_tex.c),
// the command replay (vka_exec.c) and the present (vka_present.c). They stand in for nvn_mtl.m behind the mtl_* interface hle_nvn.c calls (nvn_mtl.h, nvn_obj.h).
// Vulkan comes from the headers in dm/third_party (newer than the NDK's 1.3.275: VK_EXT_map_memory_placed, VK_KHR_present_wait2); every entry point is loaded through vkGetInstanceProcAddr
#pragma once
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>
#include <android/native_window.h>
#include <vulkan/vulkan_android.h>
#include <pthread.h>
#include <stdatomic.h>
#include "../nvn/nvn_obj.h"
#include "../../host/dm.h"

#define VLOG(...) LOG("[vk] " __VA_ARGS__)
#define VRED(...) LOG("[RED] vk: " __VA_ARGS__)
#define VRED_ONCE(...) do { static _Atomic int once_; if (!atomic_exchange(&once_, 1)) VRED(__VA_ARGS__); } while (0)

#define VKA_GLOBAL_FNS(X) X(vkCreateInstance) X(vkEnumerateInstanceExtensionProperties) X(vkEnumerateInstanceLayerProperties) X(vkEnumerateInstanceVersion)
#define VKA_INSTANCE_FNS(X) \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures) X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceFormatProperties) X(vkGetPhysicalDeviceImageFormatProperties) X(vkGetPhysicalDeviceSparseImageFormatProperties) \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceExternalBufferProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkCreateAndroidSurfaceKHR) X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceSupportKHR) X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR)
#define VKA_DEVICE_FNS(X) \
    X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkQueueBindSparse) X(vkGetImageSparseMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkUnmapMemory) X(vkMapMemory2KHR) X(vkUnmapMemory2KHR) X(vkGetMemoryFdKHR) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) X(vkGetBufferDeviceAddress) \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkGetImageMemoryRequirements2) X(vkBindImageMemory) X(vkCreateImageView) X(vkDestroyImageView) \
    X(vkCreateSampler) X(vkDestroySampler) \
    X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkResetCommandBuffer) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) X(vkSignalSemaphore) \
    X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) \
    X(vkCreateEvent) X(vkDestroyEvent) X(vkSetEvent) X(vkCmdWaitEvents) \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdUpdateBuffer) X(vkCmdFillBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) \
    X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdResolveImage) X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) X(vkCmdClearAttachments) \
    X(vkCmdBeginRendering) X(vkCmdEndRendering) \
    X(vkCreateDescriptorSetLayout) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR) X(vkQueuePresentKHR) \
    X(vkGetRefreshCycleDurationGOOGLE) X(vkGetPastPresentationTimingGOOGLE) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkDestroyPipeline) X(vkCreatePipelineCache) X(vkGetPipelineCacheData) \
    X(vkCreateGraphicsPipelines) X(vkCreateComputePipelines) X(vkResetDescriptorPool) X(vkCreateBufferView) X(vkDestroyBufferView) \
    X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdBindVertexBuffers2) X(vkCmdBindIndexBuffer) \
    X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) X(vkCmdDrawIndexedIndirect) X(vkCmdDrawIndirectCount) X(vkCmdDrawIndexedIndirectCount) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdDispatchBase) \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdSetCullMode) X(vkCmdSetFrontFace) X(vkCmdSetPrimitiveTopology) \
    X(vkCmdSetDepthTestEnable) X(vkCmdSetDepthWriteEnable) X(vkCmdSetDepthCompareOp) X(vkCmdSetDepthBoundsTestEnable) X(vkCmdSetDepthBounds) X(vkCmdSetStencilTestEnable) X(vkCmdSetStencilOp) \
    X(vkCmdSetStencilCompareMask) X(vkCmdSetStencilWriteMask) X(vkCmdSetStencilReference) X(vkCmdSetDepthBias) X(vkCmdSetDepthBiasEnable) \
    X(vkCmdSetRasterizerDiscardEnable) X(vkCmdSetPrimitiveRestartEnable) X(vkCmdSetBlendConstants) X(vkCmdSetLineWidth) \
    X(vkCmdSetColorBlendEnableEXT) X(vkCmdSetColorBlendEquationEXT) X(vkCmdSetColorWriteMaskEXT) \
    X(vkCmdPushDescriptorSetKHR) X(vkCmdSetVertexInputEXT) X(vkCmdPushConstants) X(vkCmdDrawMeshTasksEXT) X(vkCmdDrawMeshTasksIndirectEXT) \
    X(vkCmdBeginQuery) X(vkCmdEndQuery)   /* (vkCmdDrawIndirectCount and vkCmdDrawIndexedIndirectCount are listed above) */
#define VKA_DECL(f) PFN_##f f;
typedef struct { PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr; VKA_GLOBAL_FNS(VKA_DECL) VKA_INSTANCE_FNS(VKA_DECL) VKA_DEVICE_FNS(VKA_DECL) } vka_fns;
extern vka_fns vk;   // a missing optional entry point is NULL

// ---------- Switches read again while the game runs (vka_ctl.c) ----------
// VKA_ENV("DM_VK_<NAME>", def) is a DM_VK_* switch's value as a number (strtod; unset or empty = def), cached per call site: one relaxed load and a compare while nothing changed.
// A live "env KEY=VALUE" control line (android/TESTING.md "Live control") bumps vka_env_gen at a frame boundary and every call site reads its switch again on its next call.
// Read switches through it, not getenv: a switch that cannot change while running (it sizes a device object, a cache) goes into vka_ctl.c's restart-only table
// A call site can run on two threads at once (the game's and the replay worker's): v is atomic (no torn read), and only one thread at a time refreshes a cache, and only to a
// newer generation (vka_env_slow), so a thread that read the value before a change cannot store it over a newer one while gen says current
typedef struct { _Atomic uint32_t gen; _Atomic double v; } vka_envc;
extern _Atomic uint32_t vka_env_gen;
double vka_env_slow(vka_envc *c, const char *key, double def);
static inline double vka_env_c(vka_envc *c, const char *key, double def) {
    return atomic_load_explicit(&c->gen, memory_order_acquire) == atomic_load_explicit(&vka_env_gen, memory_order_relaxed) ? atomic_load_explicit(&c->v, memory_order_relaxed)
                                                                                                                         : vka_env_slow(c, key, def);
}
#define VKA_ENVF(key, def) ({ static vka_envc c_; vka_env_c(&c_, key, def); })
#define VKA_ENV(key, def) ((int)VKA_ENVF(key, def))
// The reset of the replay's own command buffers (submission parts, upload batches): DM_VK_CB_RELEASE=1 (live, off by default; an experiment) hands their memory back to the
// driver at each reset (VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT), and vka_draw.c then keeps one descriptor pool a submission slot. Without it a command buffer and a
// slot's pools keep the most a submission ever took (an area load's), as Vulkan allows: the A/B for docs/reference/memory.md "Heap blocks and driver maps that grow at each
// area change (Android)", whose owner is not proven
static inline VkCommandBufferResetFlags vka_cb_reset_flags(void) { return VKA_ENV("DM_VK_CB_RELEASE", 0) ? VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT : 0; }
int vka_env_str(const char *key, char *out, size_t n);   // a string switch as live control sees it (1 = set); not cached: for switches read rarely
void vka_perf_bg_thread(int nice);
int vka_thermal_compiler_level(float *headroom_out);
void vka_floor_span(uint64_t frame, uint64_t ns);   // vka_exec.c: a submission of frame ended ns after the frame began (the adaptive floor)
void vka_floor_stats(char *b, size_t n);
void vka_floor_commit(int counted);   // DM_VK_GPU_FLOOR_AUTO=2: a submission counted by vka_floor_tail_add handed to the queue / done
void vka_floor_done(int counted);
void vka_gpu_floor(void);               // mtl_sub_begin: DM_VK_GPU_FLOOR's GPU clock floor on the queue (vka_dev.c)
void vka_ctl_sub(void);                 // mtl_sub_begin: live switches queued since the last frame are applied
void vka_ctl_frame(uint64_t f);         // mtl_set_frame: per-frame counters for "capture" and "stats"
void vka_exec_counts(uint64_t *ops, uint64_t *subs, uint64_t *rec_ns);   // vka_exec.c: clears / copies, submissions, recording time so far

// ---------- Device (vka_dev.c) ----------
typedef struct {
    VkInstance inst; VkPhysicalDevice pd; VkDevice dev; VkQueue q; uint32_t qf;
    VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties memp;
    int placed, placed_range, unmap_reserve, fd_alias /* guest-address memory without placed maps: 1 an exported fd (vka_fd_alias.h), 2 a hardware buffer (vka_ahb_alias.h) */, bda, uab, display_timing, has_android_surface, mem_budget;
    void *perf_hint;                                // vkQueueSetPerfHintQCOM (VK_QCOM_queue_perf_hint), NULL without it: vka_gpu_floor
    // The draw path's device facts: push descriptors (and how many a set may hold), vertex input dynamic state, robustness2's null descriptors, 8-bit indices,
    // instance-rate divisors, logic operations, dual-source blending, geometry and tessellation stages, depth clamp, fill mode lines, wide lines
    int indirect_count;
    int push_desc, vin_dyn, null_desc, ext_storage, idx8, divisor, logic_op, dual_src, geom, tess, depth_clamp, fill_lines, depth_bias_clamp, multi_vp, a2c;
    uint64_t ahb_cpu;   // the hardware buffer alias's CPU usage (AHARDWAREBUFFER_USAGE_CPU_*) that passed its probe (vka_ahb_alias.h; V.fd_alias 2), 0 without it
    int eds3;   // VK_EXT_extended_dynamic_state3's colour blend enable, equation and write mask, set per draw (vka_dev.c DM_VK_EDS3; vka_pso.c gkey_blendless, vka_draw.c blend_dyn)
    int depth_bounds;   // depthBounds: NVN's depth bounds test (nvnCommandBufferSetDepthBounds, vka_draw.c); without it the bounds are ignored, as before (Banana Native v0.3.51, 94009e1d)
    int minmax;   // samplerFilterMinmax (Vulkan 1.2): NVN's min / max sampler reduction (vka_tex.c sampler_of; Banana Native 02d081a2)
    int vstores, fstores;   // vertexPipelineStoresAndAtomics, fragmentStoresAndAtomics: texture-use feedback of the pool (vka_tex.c "Texture pool reads") writes from those stages
    // NVN2 task and mesh programs (VK_EXT_mesh_shader: mesh = meshShader, task = taskShader too; DM_VK_MESH=0 leaves it off): their shaders are refused without it (vka_shader.c refusal)
    // and their draws skipped. mesh_inv / task_inv: the largest workgroup (maxMeshWorkGroupInvocations / maxTaskWorkGroupInvocations); mesh_out_v / mesh_out_p: the most vertices /
    // primitives a mesh workgroup may output; task_payload: maxTaskPayloadSize; task_groups / mesh_groups: maxTaskWorkGroupCount[0] / maxMeshWorkGroupCount[0] (a draw's count)
    int fsr_att;    // DM_VK_VRS: NVN2's shading rate images as a fragment shading rate attachment (vka_vrs.c)
    uint32_t fsr_texel;   // its texel in pixels: 16 or 8
    int fsr_pipe;   // DM_VK_VRS_TEST: VK_KHR_fragment_shading_rate's pipeline rate on (a diagnostic; vka_pso.c full_pipeline)
    int pexec;   // DM_VK_PIPE_STATS: VK_KHR_pipeline_executable_properties on, compute pipelines log the driver's statistics (vka_pso.c pipe_stats)
    int mesh, task; uint32_t mesh_inv, task_inv, mesh_out_v, mesh_out_p, task_payload, task_groups, mesh_groups;
    int gpl;                                        // graphics pipeline libraries with fast linking (VK_EXT_graphics_pipeline_library): a pipeline the cache lacks is linked from stage libraries at once, the optimized one made in the background (vka_pso.c)
    int cache_ctl;                                  // pipelineCreationCacheControl: a pipeline can be asked of the cache alone (VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
    uint32_t max_push, max_vin_bindings, subgroup_size, subgroup_min, subgroup_max, subgroup_stages;   // subgroup_stages: VkShaderStageFlags with subgroup operations
    uint32_t subgroup_ops;   // VkSubgroupFeatureFlags (subgroupSupportedOperations)
    uint32_t subgroup_req_stages;                   // VkShaderStageFlags a pipeline may pin the subgroup size in (requiredSubgroupSizeStages; 0 without subgroupSizeControl)
    // The driver (VkPhysicalDeviceDriverProperties.driverID: VK_DRIVER_ID_QUALCOMM_PROPRIETARY, VK_DRIVER_ID_MESA_TURNIP, ...). A per-driver default keys on this and on
    // feature queries, never on the driver's name; each such default keeps its DM_VK_* switch (android/README.md "Custom GPU drivers")
    int driver_id;
    VkDeviceSize ub_align, sb_align, ub_range, sb_range;
    VkDeviceSize tb_align[2]; uint8_t tb_single[2]; uint32_t tb_max;   // texel buffer views, [0] uniform, [1] storage: the offset alignment (Vulkan 1.3's *TexelBufferOffsetAlignmentBytes),
                                                    // whether one texel's size suffices (*SingleTexelAlignment), and maxTexelBufferElements
    VkDeviceSize placed_align, max_alloc;
    uint32_t guest_type, local_type, upload_type;   // guest RAM (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT|HOST_CACHED, or the nearest), images, upload arenas
    VkSemaphore tl;                                 // the timeline: value n = submission n has completed
    pthread_mutex_t qmu;                            // the queue is shared by the submit and present threads
    int sparse_res;                                 // sparse residency images can be made (vka_sparse.c): binding on the queue, 2D residency, standard block shape, strict non-resident reads
    uint64_t tl_queued;                             // the highest timeline value a vkQueueSubmit so far signals (under qmu): what a later submission on the queue may wait for
} vka_dev;
extern vka_dev V;
// Custom GPU drivers (vka_driver.c): DM_VK_DRIVER=<folder with meta.json, or a .so> loads that driver through libadrenotools (restart only); unset, empty or "system" = the
// system libvulkan.so. vka_driver_open returns the libvulkan handle (NULL = use the system one); vka_driver_tag is a file-name-safe name of the custom driver in use, NULL for the system's
void *vka_driver_open(void);
const char *vka_driver_tag(void);
int vka_init(void);   // 1 = the device is up (idempotent, any thread); 0 = no Vulkan: every op logs and does nothing
uint64_t vka_host_fp(const char *who);   // the host's floating-point environment (FPCR 0) on this thread, logged with who when it had the game's; returns the FPCR it had (vka_dev.c)
void vka_fp_restore(uint64_t fpcr);
int vka_guest_fp(void);                    // DM_VK_GUEST_FPCR=1 (diagnostic): the replay keeps the game's FPCR, and the pipeline cache keeps no file (vka_pso.c)
// The pipeline cache's generation, in its file names (vka_pso.c's default, nxreplay's own): a change in how the replay compiles that the cache's own header (vendor, device,
// pipelineCacheUUID: the driver's) cannot show takes a new one. "-fp0" (2026-11-07): compiled with the host's FPCR; the files before it held pipelines compiled with the game's
#define VKA_PCACHE_GEN "-fp0"
// After VKA_PCACHE_GEN while the texture pool reads are reported (vka_tex.c "Texture pool reads", DM_VK_POOL_FB): every pipeline layout has the bitmap's third set and
// every pool-reading module is rewritten, which the cache's header cannot show either. In a file of its own, so a cache of two-set pipelines is not loaded beside the new
// ones and carried into every save (no lookup hits them again), and DM_VK_POOL_FB=0 finds its earlier file as it was (2026-11-12)
#define VKA_PCACHE_PFB "-pfb"
void vka_pcache_path(char *out, size_t n);   // the pipeline cache file of this run ("" = none or not open yet; vka_pso.c)
int vka_ok(void);
uint32_t vka_mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid);
enum { VKA_NSLOT = 16 };   // submissions recorded ahead of the GPU (vka_exec.c, vka_draw.c: their command buffers and descriptor pools). Ocarina of Time makes 10 a frame: with gates, 8 held the replay a frame behind the GPU
VkResult vka_submit(VkCommandBuffer cb, uint64_t signal, uint32_t nwait, const VkSemaphore *wait, const uint64_t *wait_vals, const VkPipelineStageFlags *stages, VkSemaphore bin_signal);
VkResult vka_submit_fence(VkCommandBuffer cb, uint64_t signal, VkFence fence, uint64_t gate);   // (vka_exec.c: an unsignalled commit's own fence; gate: the gate value it waits for, 0 = none)
// Gates (vka_dev.c; upstream Banana Native): the GPU waits for an event word the CPU sets (vka_qsched.h "Waits for the CPU"). vka_gate_add: a gate on word w (the NVN predicate
// mode / value) for the submission of fence, returns the gate semaphore value the replay's next submission waits for (0: none made, park instead); park_ns: its time (0: none).
// vka_gate_poll: open the gates that hold now (in order; any thread: nvnEventSignal calls it). vka_gate_cpu_wait: a CPU thread is about to wait for fence: the gates
// before it open (the GPU would wait for that thread). vka_gate_banned: w's gate ran out of time (park it instead). *ev: the gate's host event (VK_NULL_HANDLE: none), set
// when the gate opens; the gated work waits for it with the host's writes in its scope (vka_exec.c vka_rp_gate), destroyed once fence is done
VkSemaphore vka_gate_sem(void);
uint64_t vka_gate_add(volatile uint32_t *w, uint32_t mode, uint32_t value, uint64_t fence, uint64_t park_ns, VkEvent *ev);
void vka_gate_poll(void);
void vka_gate_cpu_wait(uint64_t fence);
int vka_gate_banned(const volatile uint32_t *w);
void vka_gate_host_stall(int on);   // 1 / 0 around the host's own long work on the present path (the game's thread waits behind it): the gates' time stands still
void vka_gate_stats(uint64_t *n_word, uint64_t *n_cpu, uint64_t *n_time, uint64_t *wait_ns);   // cumulative: opened by their word, by a CPU wait, by their time; time armed
int vka_gate_pending(void); int vka_gate_drain(uint64_t timeout_ns);   // gates not yet opened; wait until none is (the present on a driver that holds submissions back behind a gate: vka_dev.c)
int vka_gate_hold_mode(void); void vka_held_stats(uint64_t *n, uint64_t *peak);   // gates held by the host (vka_dev.c "Held submissions"): submissions held, the most at once
void vka_rp_gate(uint64_t g, VkEvent ev);   // vka_exec.c: the submission being replayed is gated at a wait (its next submission to the queue waits for gate value g, its work after the wait for ev)
uint64_t vka_worker_cpu_blocked(void);      // vka_worker.c: the highest fence CPU threads block on now (0: none)

// The fence ledger: fence n is "done" once the GPU passed it and its CPU-side effects (events, counters) have run
uint64_t vka_fence_next(void);                      // reserve the next fence value (submit thread)
uint64_t vka_fence_last(void);                      // the last fence reserved (its submission may still be recording on another thread)
uint64_t vka_fence_queued(void);                    // the last fence handed to the queue: the most a submission (the present's) may wait for without a wait-before-signal on its own queue
void vka_rp_post_done(void (*fn)(uint64_t), uint64_t arg);   // the replay thread: fn(arg) once the GPU is done with the submission being replayed (vka_exec.c, the completion thread)
// The replay (vka_exec.c), entered by the replay worker (vka_worker.c) or inline by the mtl_* calls of the submitting thread
void vka_rp_sub_begin(void);
void vka_mem_join_due(void);   // the replay thread at a submission's start: joins the parts of pools placed by parts that a range given to the GPU lies across (vka_mem.c)
void vka_rp_exec(const uint8_t *handle, uint64_t fence);   // fence: the submission's, reserved before it (0 = taken at its commit)
uint64_t vka_rp_sub_commit(uint64_t reserved);
void vka_rp_queue_activate(uint64_t serial);
void vka_rp_queue_forget(uint64_t serial);
void vka_rp_set_queue_origin(int on);
int vka_worker_on(void);                              // DM_VK_WORKER (default 1): submissions are replayed on the replay worker thread
uint64_t vka_present_reserve(void);
void vka_present_fill(uint64_t tk, const tex_t *t, double period_s, const int crop[4]);
uint64_t vka_present_inline(const tex_t *t, double period_s, const int crop[4]);
uint64_t vka_hang_ns(void);                         // how long a fence may make no progress before it is a hang (DM_VK_HANG_S, default 6 s; extended while shader compiles run)
int vka_wait_slot_fence(VkFence vf);                // waits for a command buffer slot's fence (1 = signaled, 0 = hung/lost: never reuse slot)
int vka_hung(void);
void vka_device_lost(const char *what);
int vka_queue_idle(void);                           // vkQueueWaitIdle bounded by the hang time (0 = not idle: hung or timed out)                                 // 1 = a GPU hang was declared (vka_dev.c): nothing more is submitted, waits return at once
void vka_fence_post(uint64_t fence, void *ops, int n, void (*run)(void *ops, int n));   // effects run by the completion thread when fence completes
uint64_t vka_done(void);
void vka_fence_cpu(uint64_t fence, void *ops, int n, void (*run)(void *ops, int n));   // no GPU behind it (no device, a failed submit): the effects run now and fence is done
int vka_wait_done(uint64_t fence, uint64_t timeout_ns);
int vka_worker_cpu_wait(uint64_t fence);    // vka_worker.c: a CPU thread is about to block on fence (parked queues that hold it back are released once the worker is stuck)
void vka_worker_cpu_wait_end(int was);      // vka_worker.c: that wait is over (was: vka_worker_cpu_wait's result)
// The GPU-wait trace (vka_worker.c, DM_VK_QS_TRACE): the last events of the queue scheduler and the submissions, printed when a GPU hang is declared (from upstream Banana Native)
enum { QT_SUB = 1, QT_PARK, QT_PASS, QT_RELEASE, QT_GATE, QT_FORCE, QT_SIGNAL, QT_COMMIT, QT_PART, QT_LAND, QT_PRESENT, QT_CPU_WAIT, QT_SUBMIT_ERR, QT_SLOT, QT_GATE_OPEN, QT_GATE_SUB, QT_SPARSE };
void vka_qtrace(int kind, uint64_t q, uint64_t fence, uint64_t x, uint32_t a, uint32_t b, uint32_t c, uint32_t d, const volatile void *w);
int vka_qtrace_on(void);
void vka_qtrace_dump(void);
// GPU breadcrumbs (vka_exec.c, DM_VK_CRUMBS): the GPU writes a number into host memory at each point; after a lost device the last number written says how far it got
enum { CR_PART_BEGIN = 1, CR_PART_END, CR_DISPATCH, CR_PASS_END, CR_GATE };   // (CR_GATE: past a gate's wait, level 1)
void vka_crumb(VkCommandBuffer cb, int kind, uint64_t key);
void vka_crumb_pass(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t draws, uint32_t ind, uint64_t vs, uint64_t fs);   // (CR_PASS_END with the pass's draws)
void vka_crumb_dispatch(VkCommandBuffer cb, uint64_t key, uint32_t x, uint32_t y, uint32_t z, int ind);   // (CR_DISPATCH with its grid)
int vka_crumbs_level(void);
// The compute dispatch ring (vka_draw.c, DM_VK_SKIP_CS): the last 64 dispatches, oldest first, for a GPU hang's [dm] [vk] hang-cs lines
void vka_cs_ring_dump(void);
uint64_t vka_exec_sub_seq(void);                    // vka_exec.c: the fence of the submission being replayed (or committed)
uint32_t vka_exec_queue_serial(void);               // vka_exec.c: that submission's queue serial
void vka_after(uint64_t fence, void (*fn)(void *), void *arg);   // deferred destruction: fn(arg) once fence is done

// Host-visible scratch memory for one submission (uploads, deswizzled texels, readbacks); valid until the submission's fence
typedef struct { VkBuffer buf; uint8_t *ptr; VkDeviceSize off; } vka_span;
int vka_scratch(VkDeviceSize n, VkDeviceSize align, vka_span *out);
void vka_scratch_retire(uint64_t fence);            // everything handed out since the last call belongs to fence
// Upload batches (vka_dev.c): a new image's first content recorded into a command buffer of its own, whose staging retires on its own completion. Replay thread only.
// vka_up_begin: the open batch (begun when none; NULL = none, record into the submission), and vka_scratch on this thread takes the batch's staging until vka_up_end.
// vka_up_point: in an upload's loop, cb itself, or, when cb is the batch and its staging has passed the batch budget, the batch sent and the next one (NULL: none could
// be begun, the upload stops). vka_up_cur: after such a loop, the open batch when cb was a batch. vka_up_flush: the open batch to the queue (before every part or
// submission the replay hands to the queue)
extern _Thread_local int vka_scr_up;
int vka_up_on(void);
VkCommandBuffer vka_up_begin(void);
void vka_up_end(void);
VkCommandBuffer vka_up_point(VkCommandBuffer cb);
VkCommandBuffer vka_up_cur(VkCommandBuffer cb);
void vka_up_flush(void);
void vka_up_throttle(void);                         // waits while more than DM_VK_UPLOAD_INFLIGHT_MB of batch staging is in flight (no lock held)
void vka_up_stats(uint64_t *batches, uint64_t *waits, double *wait_ms);
VkCommandBuffer vka_rp_cb(void);                    // the replay's command buffer being recorded (vka_exec.c; NULL: none)
// One "memory" line each time the replay's own memory (placed pools, images, scratch) has taken DM_VK_MEMLOG MiB more (allocations counted, frees not) (default 512, 0: none) since the last one: where the memory
// went in a game that the system stops before its first frame (Mario Kart World 1.8.0 on a 16 GB phone). Values read without the owners' locks (a log line, called under them)
void vka_mem_grew(uint64_t bytes);
void vka_bindless_counts(uint32_t *tex, uint32_t *samp, uint32_t *img);   // vka_tex.c: the pool tables' sizes on this device
void vka_dev_facts_log(void);   // vka_dev.c: the device's facts once more, in the game's log
void vka_mem_backing_note(const char *s);
extern int vka_placed_unused;   // vka_dev.c: the driver's placed maps are left for an alias this run   // vka_dev.c's sentence on the hardware buffer alias (vka_ahb_alias.h), for the line vka_mem.c logs at the first pool
uint64_t vka_scratch_bytes(uint32_t *blocks);
uint64_t vka_mem_placed_nolock(void);
uint64_t vka_tex_mem_nolock(int *n);

// Sparse residency images (vka_sparse.c): memory only behind the 64 KB tiles a sparse pool's texture has mapped
typedef struct vks_img vks_img;
int vks_on(void);                                   // the device can (V.sparse_res) and DM_VK_SPARSE_RES is not 0
int vks_va_take(uint64_t bytes);                    // sparse address space for an image of that virtual size: 1 = taken
void vks_va_give(uint64_t bytes);
uint64_t vks_va_free(void);                         // sparse address space free now (a texture left at a coarser level tries a finer one once more is free than when it failed)
vks_img *vks_new(VkImage img, uint32_t type, uint32_t w, uint32_t h, uint32_t levels, uint32_t layers, uint32_t tw, uint32_t th, uint32_t tiled);   // NULL: make it dense
int vks_tile(vks_img *s, uint32_t lv, uint32_t ly, uint32_t tx, uint32_t ty, int want);   // bind / unbind one tile of image level lv: 1 = bound now
int vks_tile_bound(vks_img *s, uint32_t lv, uint32_t ly, uint32_t tx, uint32_t ty);
uint32_t vks_tiled(const vks_img *s);               // image levels bound tile by tile (the later ones are bound whole)
uint64_t vks_img_bytes(vks_img *s);
void vks_free(vks_img *s);                          // img_destroy, before vkDestroyImage
void vks_queue_locked(uint32_t *nw, VkSemaphore *ws, uint64_t *wv, VkPipelineStageFlags *wst);   // before a vkQueueSubmit of the replay or an upload batch, under V.qmu
void vks_stats(char *b, size_t n);
uint64_t vks_bytes_nolock(void);

// ---------- Guest memory (vka_mem.c) ----------
// Guest RAM is anonymous memory; each NVN memory pool becomes placed Vulkan memory at its own address when it is made (mtl_pool_add) and anonymous again when it goes (mtl_pool_del):
// the CPU and GPU see the same bytes. A placed range is a segment with one VkBuffer over it
int vka_addr(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off, VkDeviceAddress *bda);   // 1 = [addr, addr + len) lies in one placed segment
int vka_mem_release(uintptr_t lo, uintptr_t hi);    // the host gives [lo, hi) back: segments there are given back first; 0 = the host releases the range itself
uint64_t vka_addr_run(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off);   // bytes from addr (at most len) in the segment that holds addr, 0 = none
uint64_t vka_gpu_addr_run(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off);   // the same, and an address in an NVN sparse pool through its page table (vka_mem.c)
int vka_gpu_addr(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off);   // 1 = [addr, addr + len) is one run of vka_gpu_addr_run
uint64_t vka_addr_run_need(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off, const char *why);   // vka_addr_run after placing a pool no command placed (mtl_pool_need; Banana Native 78ce310c)
// A texel buffer view of the placed guest bytes at addr (at most bytes, whole texels of texel bytes) in format f, storage or uniform: kept per segment buffer, offset,
// range and format, destroyed with the segment's buffer; *range the bytes it covers. NULL with why (a sentence) when it cannot be made
VkBufferView vka_buf_view(uint64_t addr, uint64_t bytes, VkFormat f, uint32_t texel, int storage, int atomic, uint64_t *range, char *why, size_t nwhy);
int vka_pool_bda(uint64_t addr, VkDeviceAddress *bda);   // the device address of a pool byte (the table the binding side reads)
void *vka_mem_mapped(size_t n);   // no placed maps: a mapped allocation as a segment where the driver maps it (the selftest on an emulator)
int vka_mem_chunks(uint64_t *lo, uint64_t *hi, uint64_t *bda, int max);   // the placed segments by address (guest range and device address); the count
uint64_t vka_mem_placed_bytes(uint64_t *peak);     // bytes of placed Vulkan memory now (and the peak)

// ---------- Textures (vka_tex.c) ----------
typedef struct {
    VkFormat vk;           // the image's own format (8-bit sRGB formats are stored as their UNORM twin: the present and copies move raw bytes, views add the sRGB decode)
    VkFormat view;         // the format views and clears use
    uint8_t kind;          // 0 float / unorm / snorm, 1 uint, 2 sint, 3 depth, 4 stencil, 5 depth-stencil
    uint8_t srgb;          // stored as UNORM, cleared with an sRGB-encoded colour
    uint8_t bpb, bw, bh;   // the texel block as the game stores it (a BC format decoded on the CPU keeps its blocks here: its storage and copies are made of them)
    uint8_t dec, tb;       // BC blocks decoded on the CPU for a GPU without BC textures (vka_bcdec.h): the decode (VKA_BC*, 0: none) and the decoded texel's bytes; vk is then the decoded format
} vka_fmt;
int vka_fmt_of(int nvn_format, vka_fmt *f);         // 0 = no Vulkan format (logged once per format)
// An image's memory (vka_imgmem.c): space in a shared block (blk, at off, units of 256 bytes) or a dedicated allocation (blk NULL, off 0); size = its memory requirements' size
// z: zero-shared memory (vka_imem_bind_zero; dm is the shared allocation, freed with its last image)
typedef struct { VkDeviceMemory dm; uint64_t off, size; void *blk; uint32_t units; int z; } vka_imem;
VkResult vka_imem_bind(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m);   // allocated and bound, or the error with nothing allocated
VkResult vka_imem_bind_zero(VkImage img, uint32_t type, const VkMemoryRequirements *mr, const void *key, uint32_t klen, vka_imem *m, int *fresh);   // bound to the zeroed allocation of its key (vka_zshare.h)
uint64_t vka_imem_zbytes(void); uint64_t vka_imem_zbytes_nolock(void);   // bytes of the zero-shared allocations
void vka_imem_zowned(void);   // a zero-shared image got memory of its own (vka_tex.c img_own): counted for the stats line
int vka_imem_adopt_zero(vka_imem *m);
uint64_t vka_tex_retired_bytes(void);
void vka_pso_work_stats(int *active, int *queued);
void vka_pso_compile_state(int *active, uint64_t *last_ns);
void vka_imem_free(vka_imem *m);   // after vkDestroyImage, once the GPU is done with the image
void vka_imem_stats(char *b, size_t n);
uint64_t vka_imem_allocations(void);   // VkDeviceMemory objects the images hold (blocks + dedicated)
typedef struct vka_img {
    uint64_t serial; const uint8_t *mem; nvn_texdesc d; nvn_texlayout L;
    VkImage img; vka_imem m; vka_fmt f; VkImageUsageFlags usage; VkImageAspectFlags aspect;
    uint32_t w, h, depth, layers, levels, samples; uint64_t bytes;
    int refs, inited, gpu_owned, cpu_dirty;
    int superseded;   // a GPU-written image whose storage a texture of another size was made over since (DM_VK_IMG_SUPERSEDE, vka_tex.c): evictable as if uploadable
    _Atomic uint64_t last_frame, last_fence;
    uint64_t retired_bytes;   // remains in memory accounting until deferred destruction actually runs
    uint64_t pool_frame; // A live descriptor pool slot keeps this image resident.
    int no_storage;          // remaking it with storage use was refused (img_storage_upgrade): not tried again
    int holds;               // references taken from outside the recording thread (vka_tex_acquire / vka_tex_ref: the present, frame generation, capture), which read img unlocked: the image is not remade while held (img_storage_upgrade)
    // Content from guest storage (vka_tex.c storage_mode): track = re-uploaded when the CPU writes its pages (write-protected after each upload, nvn_dirty.c),
    // stamp = the dirty-page generation taken before the last upload, span = the tracked pool range that holds the storage
    int track, wb_pending; uint64_t stamp; const void *span;
    uint64_t wb_fence;       // the fence of the submission that holds the last copy of its GPU content back into its storage (vka_tex_writeback; 0: none): vka_wbfollow.h
    uint64_t hash;           // DM_VK_NANSCAN: a hash of the storage at the last upload (vka_tex_id_check)
    uint64_t gw_seen; int from_mem; uint64_t head, up_fence; uint8_t *snap;   // head, up_fence: DM_VK_NANSCAN's storage watch   // the newest GPU write into guest memory its last upload included (vka_tex.c gw_t); content from guest storage (ST_TRACK / ST_FILL)
    // In a sparse virtual pool (hle_nvn.c nvn_sparse_*): the storage is read through the pool's 4 KB page table, never at mem (unmapped pages there are inaccessible);
    // vtrack = re-uploaded when a mapping in its range or a physical page behind it changes, vgen = the page table's generation at the last upload
    const void *vpool; int vtrack; uint64_t vgen;
    int vbind;               // a GPU-written sparse texture's residency image (vka_tex.c sparse_gpu): its tiles follow the mappings (sparse_bind), nothing uploaded
    // base: the texture's finer levels left out of the image (vka_tex.c sparse_base): image level 0 is the texture's level base, made only of the levels where pages are mapped.
    // Texture levels in views, render targets and copies go through vka_img_lv
    // vmin: the texture level its sampled views start at (vka_tex.c sparse_base: the finest level from which every level is wholly mapped)
    uint32_t base, vmin;
    // A sparse residency image (vka_sparse.c): memory only behind its mapped 64 KB tiles (rs_tw x rs_th texels), va bytes of the sparse address space; bfloor: the finest level it
    // may start at (levels left out to fit the address space, vka_tex.c img_create), a hint kept while vks_va_free() is less than bneed (the address space the next finer start asked for when it did not fit)
    struct vks_img *rs; uint32_t rs_tw, rs_th, bfloor; uint64_t va, bneed;
    void *views;             // the image views made of it (vka_view)
    int any_fmt;             // DM_VK_UBWC=0: MUTABLE_FORMAT without a list, views of any format
    VkFormat alt;            // the one other format its views may take (its sRGB twin; img_create's format list), or VK_FORMAT_UNDEFINED: views only in its own format
    VkFormat xfmt[4]; int nx; // further formats its format list takes: ones textures over the same memory were seen to view it in (vka_tex.c, learned view formats)
    uint8_t mode;            // its content at first use (vka_tex.c ST_ZERO / ST_FILL / ST_TRACK)
    uint8_t pool_fit;        // its memory requirements fit its storage in the pool (vka_tex_alias_stats): type, size and alignment
    uint8_t lin_seen;        // a linear texture's diagnostics (vka_tex.c lin_note): bit 0 its first sample logged, bit 1 its first re-upload logged, bit 2 its first GPU write logged
    uint8_t bc_src;          // an uncompressed image with a block-compressed alias over its storage: copied into it after its GPU writes (vka_tex.c bc_sync_flush)
    uint8_t pooled;          // a texture pool slot was written with one of its views (vka_tex.c write_tex): its slots are let go before it is destroyed (slots_let_go)
    // pool: the texture's pool at the image's creation, pgen its Initialize serial then (hle_nvn.c nvn_pool_live; 0: none or not live); pfin: nvn_pool_fin at the last check;
    // pdead: that pool was finalized since (vka_tex.c img_pool_dead): its storage is not read again
    const void *pool; uint64_t pgen, pfin; int pdead;
    uint8_t dcap;            // a sparse texture's dense image whose finer levels DM_VK_SPARSE_DENSE_MB left out (vka_tex.c dense_floor)
    struct vka_img *zold;    // the zero-shared image it left while a holder had it (vka_tex.c img_own): destroyed once holds drop to 0
    // Large images (DM_VK_BIGIMG_MB, vka_tex.c "Large images"): draws that bound it for sampling, other textures found over its storage (the first serials)
    uint32_t nsamp, novl; uint64_t ovl[4];
    uint32_t smap_n;         // its entries in the serial map (vka_smap.h, kept by vksm_put / vksm_del_ent): map_del_im's scan stops at the last, count_im reads it
    uint8_t cold_hinted;     // 1 once MADV_PAGEOUT/MADV_COLD was issued for this image's cold uploaded guest storage; cleared on touch or re-upload
    // A level child (vka_tex.c level_child, Banana Native a83d73a6): a texture whose storage is levels lvk.. of par's (nvn_tex_level_of), seen through par's image
    struct vka_img *par; uint32_t lvk, nkids;
    uint64_t gpu_write_seq;  // monotonic sequence of GPU writes (vka_tex.c DM_VK_OVERLAP_SYNC), for overlapping storage sync/supersede
    uint8_t ovl_dirty;       // an overlapping compatible GPU-written image was written more recently: copy before read (vka_tex_sync_overlap)
    uint8_t pfb_eager;       // created solely by POOL_FB blind-eager fallback (write_tex): subject to g_pfb_eager_bytes cap and eviction
    uint64_t pfb_eager_bytes;
} vka_img;
// Texture level lv as a level of im (a sparse texture's image starts at level im->base; a level child adds im->lvk): 0 when the image does not hold it
static inline int vka_img_lv(const vka_img *im, uint32_t *lv) {
    if (*lv < im->base) return 0;
    *lv -= im->base;
    if (*lv >= im->levels - im->lvk) return 0;
    *lv += im->lvk;
    return 1;
}
// The layers a render target view of level lv can name: a 3D texture's slices at that level (drawn into through 2D / 2D-array views, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT), else the array layers
static inline uint32_t vka_img_slices(const vka_img *im, uint32_t lv) { return im->d.target == NVN_TEXTURE_TARGET_3D ? (im->depth >> lv ? im->depth >> lv : 1) : im->layers; }
vka_img *vka_tex_get(const tex_t *t, VkCommandBuffer cb);   // the texture's image, made (and filled from guest memory, or cleared) on first use in cb; NULL = no image
// BC blocks at src (bx a row, pitch bytes a block row, rows rows) decoded and copied into level lv, layer ly of im at texel (px, py, pz), w x h texels: vka_exec.c's buffer copies into a decoded image
int vka_tex_bc_copy(VkCommandBuffer cb, vka_img *im, const uint8_t *src, size_t pitch, uint32_t bx, uint32_t rows, uint32_t nz, uint32_t lv, uint32_t ly, int32_t px, int32_t py, int32_t pz, uint32_t w, uint32_t h);
uint64_t vka_tex_mem(int *n, uint64_t *gpu_written);   // bytes of image memory now: n images, of which gpu_written bytes the GPU wrote (the rest copies pool storage)
void vka_tex_alias_stats(char *b, size_t n);        // image bytes by content (cleared, filled once, tracked) and how many of them could live on their pool storage
vka_img *vka_tex_acquire(uint64_t serial);          // a reference that keeps the image alive (the present thread), dropped with vka_tex_drop
void vka_tex_drop(vka_img *im);
int vka_tex_live_refs(vka_img **out, int max);       // references to every live image (the replayer's --dump-gpu), each dropped with vka_tex_drop
vka_img *vka_tex_ref(vka_img *im);                  // one more reference to im (dropped with vka_tex_drop)
// The GPU writes im (render target, clear, copy destination, storage image): its content is the GPU's from now on (no re-upload from storage), and a linear texture's level 0
// is copied back into its storage when the submission ends (vka_tex_writeback), where the CPU reads it as it would on the Switch
void vka_img_written_at(vka_img *im, const char *file, int line);
#define vka_img_written(im) vka_img_written_at(im, __FILE_NAME__, __LINE__)   // (the site is logged for a large image's first write, DM_VK_BIGIMG_MB)
// Before a write is recorded into im (an attachment, a clear, a copy destination, a storage image): a zero-shared image gets memory of its own, cleared (vka_tex.c img_own).
// Call it before taking a view of im for the write. Any thread that records (takes the table lock); no render pass may be open in cb unless upload batches are on
void vka_tex_own(vka_img *im, VkCommandBuffer cb);
void vka_tex_sync_overlap(vka_img *im, VkCommandBuffer cb);   // sync any newer overlapping compatible GPU-written image into im before reading/copying im
void vka_tex_big_stats(char *b, size_t n);           // the largest images the GPU has not written, with what sampled them and what lies over their storage (DM_VK_BIGIMG_MB)
int vka_rp_is_open(void);                            // a render pass is open in the replay's command buffer (vka_draw.c)
void vka_tex_writeback(VkCommandBuffer cb);   // mtl_sub_commit, after the last pass
VkImageView vka_view(vka_img *im, VkFormat fmt, VkImageViewType type, VkImageAspectFlags aspect, uint32_t level, uint32_t nlevels, uint32_t layer, uint32_t nlayers, const VkComponentMapping *swz);
void vka_tex_prepare(VkCommandBuffer cb);           // at submit begin: dirty CPU textures re-uploaded, registered descriptors written
void vka_tex_drop_pool(const void *pool);           // schedules generation-checked cleanup on the recording thread
void vka_tex_uploads(VkCommandBuffer cb);
VkDescriptorSet vka_bindless_set(void);
VkDescriptorSetLayout vka_bindless_layout(void);
// Texture pool reads (vka_tex.c, DM_VK_POOL_FB; Banana Native v0.2.9 / v0.3.11): the texture IDs shaders read through the pool, reported by the GPU, so their images are made
// when read and kept while read instead of an image for every registered texture. The bitmap is a set of its own (set 2): in the pool's set Qualcomm's driver never wrote it
#define VKA_POOL_FB_SET 2
#define VKA_POOL_FB_BINDING 0
VkDescriptorSetLayout vka_pfb_layout(void);   // the bitmap's set layout (set VKA_POOL_FB_SET of every pipeline layout), VK_NULL_HANDLE when pool reads are not reported
VkDescriptorSet vka_pfb_set(void);            // the bitmap's set, bound with the pool's set (vka_draw.c bind_sets)
unsigned vka_tex_pfb_flags(void);              // 0: off; else the VKA_PFB_* flags of vka_spv_pool_fb for every library module made (vka_shader.c's vkCreateShaderModule hook)
void vka_tex_pfb_draw(void);                   // the draw or dispatch being recorded reads the pool (vka_draw.c): this submission copies the bitmap out
void vka_tex_pfb_commit(VkCommandBuffer cb, uint64_t fence);   // the submission's end (vka_exec.c): the bitmap copied to a host slot and cleared
void vka_tex_pfb_blind(void);                  // a library module's pool reads cannot be reported (vka_shader.c): eager pool slots again (DM_VK_POOL_FB_BLIND_EAGER)
void vka_shader_pfb_hook(void);                // vka_dev.c, once the device's functions are loaded: library modules made from then on report their pool reads (vka_tex_pfb_flags)
VkShaderModule vka_shader_pfb_pick(VkShaderModule m, int a2c, int alpha_func);   // a pixel module given early tests, or its twin without them for a pipeline that needs late ones
void vka_barrier_at(VkCommandBuffer cb, const char *file, int line);   // a full memory barrier (the replay orders every transfer op after the previous one)
#define vka_barrier(cb) vka_barrier_at(cb, __FILE_NAME__, __LINE__)   // the site names the step that ends there in DM_VK_GPUPROF's report (vka_gprof.c)
// The barrier after the replay's inline uniform copies (vka_exec.c "Inline uniform updates"): TRANSFER_WRITE → every later stage and access. Everything before the copies
// already ended with a full barrier (or a pass's attachment-scoped one, vka_attachment_write_barrier), so the copies' own writes are all it has to publish. DM_VK_UB_SCOPED=0 (live): a full barrier instead (vka_barrier), for an A/B
void vka_transfer_write_barrier_at(VkCommandBuffer cb, const char *file, int line);
#define vka_transfer_write_barrier(cb) vka_transfer_write_barrier_at(cb, __FILE_NAME__, __LINE__)
// The barrier at the end of a draw pass none of whose draws wrote memory (vka_draw.c vka_rp_end, DM_VK_RP_SCOPE): the attachment stages' writes → every later stage and
// access. Not a full barrier: it settles no dispatch's pending barrier (none can be pending at a pass end: the pass's first draw settled it)
extern uint64_t vka_n_attachment_bar;
void vka_attachment_write_barrier_at(VkCommandBuffer cb, const char *file, int line);
#define vka_attachment_write_barrier(cb) vka_attachment_write_barrier_at(cb, __FILE_NAME__, __LINE__)
// The barrier a dispatch leaves pending (vka_draw.c vka_dispatch, "Dispatch order"): NVN orders one dispatch against the next only through the game's own barriers, so the
// replay records the barrier after a dispatch only before other GPU work in the same command buffer (vka_disp_settle). Any full barrier recorded into it meanwhile settles it
extern _Atomic(VkCommandBuffer) vka_disp_pend;
void vka_disp_settle(VkCommandBuffer cb);
void vka_disp_stats(char *b, size_t n, double frames);   // the replay statistics line (vka_exec.c, every 300 frames): dispatches, settled and saved barriers
// The game's barriers between compute dispatches (vka_gbar.c): a compute-to-compute barrier instead of a full one where only dispatches follow (DM_VK_BAR_NARROW)
void vka_gbar_install(void);                // vka_dev.c, after vka_enc_install: the vk table's work commands go through it
void vka_gbar_cb(VkCommandBuffer cb);       // the replay's command buffer (a submission's, or a part's)
void vka_gbar_settle(VkCommandBuffer cb);   // before it ends: what is pending, recorded
int vka_gbar_game(VkCommandBuffer cb, uint32_t bits);   // a game barrier outside a draw pass: 1 = taken, 0 = record the full barrier
void vka_gbar_pass_end(VkCommandBuffer cb);   // after an attachment-scoped pass end (vka_rp_end): counts as a full barrier there (DM_VK_RP_SCOPE_NARROW, default 1)
void vka_gbar_stats(char *b, size_t n, double frames);
// DM_VK_GPUPROF (vka_gprof.c): GPU timestamps between the steps of a profiled frame
extern int vka_gp_active;
void vka_gp_mark(VkCommandBuffer cb, const char *file, int line);
void vka_gp_pass(const char *desc);
void vka_gp_draw(uint64_t vertex, uint64_t fragment, uint64_t mesh, uint64_t task, uint32_t units, uint32_t instances, int indirect);   // the timed frame's shaders
void vka_gp_compute(uint64_t key, uint32_t x, uint32_t y, uint32_t z, int indirect);
void vka_gp_pass_begun(VkCommandBuffer cb);   // after vkCmdBeginRendering: DM_VK_GPUPROF_DRAWS times the pass's draws one by one from here
void vka_gp_part(VkCommandBuffer cb);
void vka_gp_sub_begin(VkCommandBuffer cb, uint64_t frame);
void vka_gp_commit(VkCommandBuffer cb, uint64_t fence);
void vka_gp_sub_frame(uint64_t f);
void vka_img_barrier(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to);
// The DLSS stand-in's scaling copy with its alpha from another view (vka_dlss.c; its other entry points are in vka_dlss.h): alpha_in's rectangle jx, jy, aw x ah (an
// atw x ath image) gives the output's alpha, so FSR 3.1's RGB keeps the DLSS input colour's alpha (vka_fsr3.c); vka_dlss_scale passes the colour view itself
int vka_dlss_scale_alpha(VkCommandBuffer cb, VkImageView in, int sx, int sy, int iw, int ih, uint32_t tw, uint32_t th, VkImageView alpha_in, float jx, float jy, int aw, int ah, uint32_t atw, uint32_t ath, vka_img *d, uint32_t dl, int dx, int dy, int ow, int oh, int enc);
// The control line "screenshot" (vka_ctl.c): the present copies the window texture's crop into its command buffer, then hands the texels to the PNG writer once that submission is done
void vka_ctl_shot_record(VkCommandBuffer cb, vka_img *im, int cx, int cy, int cw, int ch);
void vka_ctl_shot_done(VkFence fence);

VkImageView vka_tex_id_view(int id, VkCommandBuffer cb, uint8_t dim, int storage, VkImageLayout *layout);   // texture ID id as a view of shape dim (DMSH_VK_DIM_*); VK_NULL_HANDLE = none fits
void vka_tex_id_desc(int id, char *b, size_t n);   // texture ID id described for a [RED] line
void vka_tex_feedback(vka_img *const *ims, const uint32_t *levels, int n);   // the open pass's attachments and their levels (n 0: none; ims NULL: no pass open), for vka_tex_id_view
int vka_tex_id_in_pass(int id);   // texture ID id's image is an attachment of the open pass (vka_tex_feedback's set), may share memory with one, or is not known
int vka_tex_id_in_pass_exact(int id);   // exact range check (DM_VK_RP_EXACT_ALIAS): disjoint only when backing [addr, addr + size) is known, non-virtual, and disjoint
int vka_tex_id_buffer(int id, uint64_t *addr, uint64_t *bytes, VkFormat *fmt, uint32_t *texel);   // a buffer texture's storage, bytes and texel buffer format; 0 = not a buffer texture (or no format)
// Buffer textures read through sampled-image bindings (vka_tbuf.c): an image of 16384-texel rows (a 1D image for a 1D binding) in format f, copied from the guest memory
int vka_tex_id_is_buffer(int id);                                                // its last registration was a buffer texture (vka_tex.c; no lock)
int vka_tbuf_img_on(void);                                                      // DM_VK_TBUF_IMG (live, default 1)
int vka_tbuf_img_pending(int id, uint8_t dim, VkFormat f);                      // buffer texture id read as an image of shape dim needs its copy (outside a render pass: vka_tbuf_img_refresh)
void vka_tbuf_img_refresh(int id, uint8_t dim, VkFormat f, VkCommandBuffer cb);  // copies its guest memory into its image (outside a render pass), at most once a frame unless written since
VkImageView vka_tbuf_img_view(int id, uint8_t dim, VkFormat f);                 // that image's view once copied; VK_NULL_HANDLE = none
void vka_tbuf_wrote(uint64_t addr, uint64_t n);                                 // GPU work that writes [addr, addr+n) was recorded (vka_tex.c gw_add): copies over it are made again at their next use
int vka_tex_id_target(int id);                      // the NVN target texture ID id stands for (its view's), -1 = not registered
int vka_tex_id_can_cube(int id);                    // 1 when texture ID id's image (or registration) can form a Vulkan cube / cube-array view
int vka_tex_id_pending(int id);                     // texture ID id is registered and its image is not made yet (its first use records commands)
VkImageView vka_tex_id_view_rec(int id, VkCommandBuffer cb, uint8_t dim, int storage, VkImageLayout *layout);   // the same on the recording thread, through a memo (DM_VK_TEX_MEMO)
VkImageView vka_tex_id_view_samp_rec(int id, int sid, VkCommandBuffer cb, uint8_t dim, int storage, VkImageLayout *layout);   // the same through sampler ID sid (0: not known), whose pinned level a view of the pass's own target follows (vka_tex.c fb_view_levels)
int vka_tex_id_pending_rec(int id, uint8_t dim);
int vka_tex_id_ovl_pending(int id);                // texture ID id's image has a pending overlapping GPU-write sync (a draw ends its pass first)
int vka_tex_id_storage_pending(int id);            // texture ID id's image exists without storage use and would be remade with it at its next storage binding (a draw ends its pass first)
int vka_tex_id_int_class(int id, uint8_t *spv_fmt);   // texture ID id's integer class as a storage or sampled image (1 uint, 2 sint; 0 float, depth or none) and its storage view's SPIR-V Image Format (0 none)
VkSampler vka_samp_id_rec(int id, int iv);
VkSampler vka_samp_id(int id, int iv);              // sampler ID id; VK_NULL_HANDLE = not registered. iv: its twin for an integer view (nearest, INT border; vka_tex.c sampler_of)
VkSampler vka_samp_default(void);                   // the sampler an unbound sampler slot reads with (nearest, clamp to edge)
// The sampler at slot 0 of every sampler pool: NVN's driver writes it when the pool is initialized (linear min / mag, no mipmaps, clamp to edge: Mario vs. Donkey Kong's SDK 15.3.0
// SamplerPoolInitialize, Metroid Dread's 11.4.3, DK Bananza's NVN2 20.5.19; upstream nxnative 8e06d235). Sampler ID 0 in a handle that is not empty selects it; an empty handle
// stays unbound (vka_samp_default). Its sampler ID in a vka_res is VKA_SAMP_ZERO (vka_bind.h), which vka_samp_id takes
void vka_samp_pool_seed(int base);                  // a sampler pool at this base is bound: its slot 0 (sampler ID base, for shaders that index the pool) gets that sampler unless the game registered one

// ---------- Shaders (vka_shader.c) ----------
// The game's Vulkan shader library, <pack>/shaders/v-<DMSH_VK_CHAIN>/dmsh_vk.lib (DM_VK_SHLIB overrides the path), loaded at the first program the replay resolves.
// A shader is one library entry with its module made; it lives as long as the process
#include "vka_shlib.h"
#include "vka_bind.h"
// Formatted storage images (SULD.P / SUST.P, a float image of format Unknown in the module) and sampled textures (TEX / TLD / TLD4, a float sampled image) a compute
// dispatch binds integer textures to: retyped in its module (vka_spv_img_retype). Each entry binding << 16 | SPIR-V Image Format << 8 | class (1 uint, 2 sint), by
// binding, ended by 0 (the format 0 for a sampled image); all zero = none (vka_draw.c img_retype_of). A set 0 binding names one variable, so the entry needs no kind
#define VKA_IMGRT_MAX 16   // (8 before 2026-12-01: Unreal's compute cfbe5846dcc91303 binds more; compute prewarm records of 8 are read too, vka_pso.c)
typedef struct { uint32_t b[VKA_IMGRT_MAX]; } vka_imgrt;
// Idle shader modules: DM_VK_MOD_EVICT_MS (default VKA_MOD_EVICT_MS_DEFAULT, 0 = off) destroys a shader's module that no
// pipeline has asked for in this long, giving the driver's memory back; the next pipeline that needs it makes it again
// (vka_shader_module). A pipeline build holds the module it uses through vka_shader_mod_ref, so an eviction on another
// thread never destroys one under a build; modules shared by two variants (the base also a mesh-compute module) are kept
// while either variant still references them
#define VKA_MOD_EVICT_MS_DEFAULT 30000
typedef struct vka_shader {
    uint64_t key; const dmsh_vk_entry *e; const dmsh_vk_bind *b;
    const vka_shlib *lib;               // the library the entry is in (its header's translator answers; its other modules)
    VkShaderModule mods[DMSH_VK_MOD_MAX + 1];   // by DMSH_VK_MOD_* variant, made when a pipeline first asks (the base when the shader is made)
    uint64_t mod_used[DMSH_VK_MOD_MAX + 1];     // now_ns of the last pipeline that asked for mods[v], for idle eviction (DM_VK_MOD_EVICT_MS)
    _Atomic int mod_refs[DMSH_VK_MOD_MAX + 1];  // pipeline builds holding mods[v] (vka_shader_mod_ref); an idle eviction skips a held module
    struct vka_vinmod *vin;             // vertex modules with integer-fed inputs retyped, by masks (vka_shader_vin_module)
    struct vka_vinmod *fout;            // pixel modules with float outputs retyped for integer targets, by masks (vka_shader_fout_module)
    struct vka_imgmod *imgm;            // modules with storage and sampled images retyped for integer textures, by vka_imgrt (vka_shader_img_module)
    struct vka_texmod *texm;            // graphics modules with sampled/storage images retyped for integer textures, by tex_u/tex_s (vka_shader_tex_module)
    vka_span c1; VkDeviceSize c1_len;   // the c1 bytes in static memory (none when c1_len is 0)
    int bad;                            // refused: no module, an unknown binding, an NV-only capability (logged once with its key)
    int gs_fx;                          // a geometry shader's memory writes (vka_spv_gs_claim): above 0, its draws bind a claim buffer at VKA_GS_CLAIM_BINDING
    VkShaderModule gs_claim;            // its module with those writes under the per-primitive claim, made when a pipeline first asks
    struct vka_shader *mesh_vertex;     // persistent pulling vertex stage of a compute-emulated mesh shader
    int mesh_count_off;                 // an emulated mesh shader's group output structure: the byte offset of its primitive count (vka_mesh.inc's compaction; -1 unknown)
    int fs_inert;                       // a pixel shader's vka_spv_fs_inert answer + 1, 0 not read yet (vka_shader_fs_inert)
} vka_shader;
typedef struct { vka_shader *sh[VKA_NSTAGE]; unsigned bad; } vka_progsh;   // by NVN stage; bad: stages whose shader is refused (bit = NVN stage) or VKA_BAD_MISSING (their draws are skipped)
#define VKA_BAD_MISSING (1u << VKA_NSTAGE)   // vka_progsh.bad: a stage's shader is not in the library (its NVN stage unknown)
int vka_prog_shaders(const prog_t *p, vka_progsh *out);      // 1 = resolved (stages the program lacks are NULL); 0 = no library or no program
#define VKA_ST_UNKNOWN (1u << VKA_NSTAGE)   // vka_prog_stage_mask: a stage whose shader is not in the library (or no library)
unsigned vka_prog_stage_mask(const prog_t *p);   // the NVN stages a program's shaders take (bit = NVN stage, 6 / 7 task / mesh), from the library's index without making modules
void vka_prog_put(uint64_t serial, const vka_progsh *ps);   // a program made by the host itself (the selftest), by serial
vka_shader *vka_shader_make(const vka_shlib *L, uint64_t key);
const char *vka_shader_lib_path(void);   // the library file loaded ("" before or without one): this version's, or an older one of the same ABI
vka_shader *vka_shader_by_key(uint64_t key);   // the game library's shader of key (the library loaded first if needed); NULL = not there or refused
const vka_shlib *vka_shader_game_lib(void);   // the game's library, loaded if it is not yet; NULL = none usable
VkShaderModule vka_shader_module(vka_shader *s, int variant);
void vka_shader_mod_ref(vka_shader *s, int variant, int on);   // +1 / -1 held by a pipeline build around vkCreate*Pipelines: an idle eviction skips it
uint32_t vka_shader_sg_pin(int stage);              // DMSH_VK_STAGE_*: the subgroup size its subgroup shaders' pipelines require (vka_shader.c sg_plan), 0 = none
VkShaderModule vka_shader_cs_module(vka_shader *s);  // a compute shader's module: its DMSH_VK_MOD_SHUFFLE_LDS one where the device takes it (vka_shader.c shuffle_plan), else the base
int vka_shader_cs_variant(vka_shader *s);            // the DMSH_VK_MOD_* variant vka_shader_cs_module gives (DMSH_VK_MOD_SHUFFLE_LDS or DMSH_VK_MOD_BASE)
int vka_shader_fs_inert(vka_shader *s);   // a pixel shader whose only effect is its colour outputs: 1 always, 2 with the alpha test off, 0 not (vka_spvpatch.h vka_spv_fs_inert), read once
VkShaderModule vka_shader_gs_module(vka_shader *s);   // a geometry shader's module with its memory writes made once per primitive (vka_spv_gs_claim)
#define VKA_GS_CLAIM_BINDING (DMSH_VK_STAGE_GS * DMSH_VK_STAGE_BINDINGS + DMSH_VK_STAGE_BINDINGS - 1)   // set 0: the claim words of such a shader (the stage's last binding)
VkShaderModule vka_shader_fout_module(vka_shader *s, uint32_t umask, uint32_t smask);
int vka_shader_fout_retyped(vka_shader *s, uint32_t umask, uint32_t smask);   // 1 when that module is a rewritten one (not the base module it falls back to)   // the base pixel module with those float outputs as uint / int vectors of their bits (vka_spv_fout_retype), made once per masks
#define VKA_FS_RETYPE 4                  // vka_gkey.fs_variant beyond the library's pixel DMSH_VK_MOD_* (a pixel-shader number: 4 is also DMSH_VK_MOD_SHUFFLE_LDS of compute modules, never a pixel variant): the base pixel module with its float outputs at integer attachments retyped (vka_pso.c fout_masks)
VkShaderModule vka_shader_vin_module(vka_shader *s, uint32_t umask, uint32_t smask);   // the base module with those float inputs as uvec4 / ivec4 (vka_spv_vin_retype), made once per masks   // the module of that variant (DMSH_VK_MOD_*), made on first use; VK_NULL_HANDLE = the entry has none   // the shader of key in library L (the game's, or the selftest's own); NULL = not there or refused
VkShaderModule vka_shader_img_module(vka_shader *s, const vka_imgrt *rt);   // the compute module vka_shader_cs_module picks with the storage and sampled images of rt as integer images (vka_spv_img_retype), made once per rt
int vka_shader_img_retyped(vka_shader *s, const vka_imgrt *rt);              // 1 when that module is a rewritten one (not the unretyped module of its chosen variant, base or shuffle_lds, it falls back to)
VkShaderModule vka_shader_tex_module(vka_shader *s, int variant, uint32_t fu, uint32_t fsm, uint32_t vu, uint32_t vs, int gs_fx, uint64_t tex_u, uint64_t tex_s, int slot);
int vka_shader_tex_retyped(vka_shader *s, int variant, uint32_t fu, uint32_t fsm, uint32_t vu, uint32_t vs, int gs_fx, uint64_t tex_u, uint64_t tex_s, int slot);
int vka_shlib_check_all(const vka_shlib *L);   // every module and compute pipeline of L made (DM_VK_SHLIB_CHECK=1): the failures
int vka_static(VkDeviceSize n, VkDeviceSize align, vka_span *out);   // host-visible memory for the process's life (c1 bytes, the support and zero buffers)

// ---------- Pipelines (vka_pso.c) ----------
#include "vka_gkey.h"   // Share the exact pipeline-key layout with prewarm serialization and its tests.
typedef struct { VkPipelineLayout layout; VkDescriptorSetLayout set0; int push; uint32_t ndesc; } vka_layout;
int vka_layout_of(vka_shader *const sh[VKA_NSTAGE], int compute, vka_layout *out);   // the set-0 layout of these stages' records with the pools' set 1
VkPipeline vka_gfx_pipeline(vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, const vka_gkey *k, int waits);   // waits: with DM_VK_PSO_WAIT_MS, 1 = the draw waits (bounded) for a pipeline being made, 0 = it is skipped (vkpg_draw_waits)
VkPipeline vka_cs_pipeline(vka_shader *cs, const vka_layout *lay);
VkPipeline vka_cs_pipeline_img(vka_shader *cs, const vka_layout *lay, const vka_imgrt *rt);   // with the images of rt retyped (NULL or all zero: the base module)
void vka_pso_save(int force);         // the VkPipelineCache and the prewarm list to the app's files (DM_TEMP): due DM_VK_PCACHE_SAVE_S after the last save, on the saver thread; force = now, on the caller's
int vka_pso_warm(unsigned out[4]);              // the prewarm list made into the pipeline cache with no game (vka_pso.c "Warming with the game closed"): made, had, dropped, total; -1 no library
void vka_pso_warm_progress(unsigned out[2]);   // keys taken so far, the list's length
void vka_pso_warm_stop(void);                  // ends the warm after the compiles under way (saved)
void vka_pso_waits(uint64_t *save_ns, uint64_t *pw_wait_ns);   // cumulative: time saving the cache (saver thread), the frame path's waits for a prewarm thread making the same pipeline
double vka_gpu_span_ms(uint64_t f);   // frame f's submissions from first part's start to last part's end (vka_exec.c); -1 = not in yet

// ---------- Draws and dispatches (vka_draw.c) ----------
// The NVN state a queue keeps between submissions, as nvn_mtl.m's S (state_reset gives NVN's defaults)
typedef struct {
    vka_bstate b;
    const prog_t *bst[VKA_NSTAGE], *cprog;   // the program bound per graphics stage (NVN stage bits; [5] unused, [6] / [7] NVN2's task and mesh bits), the compute program
    blend_st blend[8]; color_st color; chmask_st chmask; ms_st ms; poly_st poly; ds_st ds;
    va_st attr[32]; int nattr; vs_st stream[16]; int nstream; NVNbufferRange vbuf[16];
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];
    p_poly_offset po; float vp[16][4]; float dr[2]; int has_vp, depth_clamp; uint8_t vp_sw[16][4];
    struct { int has, has_v; tex_t t; view_t v; } srate; int32_t srate_n, srate_pal[16]; uint64_t srate_gen;   // NVN2's shading rate image, viewport 0's palette (n 0: off) and a stamp of each bind (vka_vrs.c)
    p_depth_bounds dbnd;               // SetDepthBounds as the game passed it (resolved at the draw: nvn_dbnd.h)
    float blend_color[4], alpha_ref;
    p_prim_restart restart; int rast_discard, tf_on;
    uint64_t drv_gen[VKA_NSTAGE][3];   // monotonic generation per stage & bank (0=c0, 1=c2, 2=push) for drv_seg fast-path
    int inited;
} vka_dstate;
void vka_dstate_reset(vka_dstate *d);
// DM_VK_PASSSCAN (vka_pscan.c, a diagnostic): one frame's targets and storage images as each pass and dispatch left them
void vka_pscan_tick(VkCommandBuffer cb);
int vka_pscan_on(void);
void vka_pscan_draw(uint64_t fs);
void vka_pscan_pass(VkCommandBuffer cb, vka_img *const *im, const uint32_t *lv, const uint32_t *l0, int n);
void vka_pscan_dispatch(VkCommandBuffer cb, uint64_t key, const vka_res *r, int n);
uint64_t vka_vrs_key(const vka_dstate *d);     // the shading rate state of the draws (0: full rate): a pass is of one (vka_vrs.c)
VkImageView vka_vrs_view(const vka_dstate *d, VkCommandBuffer cb, uint32_t w, uint32_t h);   // the attachment for a pass over w x h (outside a pass); VK_NULL_HANDLE = at full rate
int vka_state_op(vka_dstate *d, uint32_t op, const void *a);   // 1 = a state record, taken
// The render pass the draws of a submission go into: opened at a draw, closed by anything that is not a draw or state (vka_rp_end), and by a new SET_RT
void vka_draw_sub_begin(VkCommandBuffer cb, unsigned slot);    // the slot's per-draw descriptor sets are free again (its last fence is done)
// Every call names its recording site (file and line): an open pass that ends is counted by site, and the statistics line every 300 frames gives the busiest sites per
// frame ("pass ends by site"), so the reason each pass ended (an inline uniform update, a copy, a dispatch, the task/mesh fallback, a chunk) can be read off the code
void vka_rp_end_at(const char *file, int line);
#define vka_rp_end() vka_rp_end_at(__FILE__, __LINE__)
// Inline uniform updates deferred inside the open pass (vka_exec.c "Inline uniform updates", DM_VK_UB_DEFER): why one at [addr, addr + size) cannot be (0 = it can, else a
// VKA_UBR_* reason), whether any is pending, a number that changes with every deferral and flush (the shadow memo's key), whether [addr, addr + size) overlaps one (size 0: to
// the end of memory), the pending bytes laid over a copy of [addr, addr + size), and their copies recorded into cb at the pass end (vka_rp_end, after its full barrier)
enum { VKA_UBR_OK, VKA_UBR_CLOSED, VKA_UBR_SWRITE, VKA_UBR_BAR, VKA_UBR_TARGET, VKA_UBR_CLEARS, VKA_UBR_N };
int vka_rp_ub_refuse(uint64_t addr, uint64_t size);
int vka_ub_active(void);
uint64_t vka_ub_seq(void);
int vka_ub_pending_overlap(uint64_t addr, uint64_t size);
void vka_ub_overlay(uint64_t addr, void *out, uint64_t size);
void vka_ub_cpu_overlay(uint64_t addr, void *out, uint64_t size);   // a CPU read of guest memory with the kept updates over it (DM_VK_UB_CPU_OVERLAY)
void vka_ub_flush_pass(VkCommandBuffer cb);
void vka_ub_hazard_end(void);   // a draw ended the pass for a pending update (counted for the replay statistics)
int vka_rp_split_ok(const p_set_rt *rt, int has_rt);
void vka_draw_cb_switch(VkCommandBuffer cb);
void vka_dyn_invalidate(void);                       // the draws' dynamic state is set again in full at the next draw (another pipeline was bound)
int vka_pass_keep(void);                             // DM_VK_PASS_KEEP=0: a SET_RT ends the pass, as before
int vka_rp_open_for(const p_set_rt *rt, int has_rt);   // a pass is open over these targets
int vka_rp_game_barrier(uint32_t bits);                // a game barrier (OP_BARRIER): 1 = taken inside the open pass (DM_VK_BAR_KEEP), 0 = the caller ends the pass and records a full barrier
int vka_rp_end_covers_barrier(void);                   // a game barrier that ends the open pass: 1 = the pass ended with a full barrier, which is the game's (DM_VK_BAR_DEDUP)
void vka_rp_bar_stats(char *b, size_t n, double frames);
void vka_rp_prep_clear(const p_set_rt *rt, int has_rt); // before a clear of these targets: a pass or pending clears of other targets end
// A clear of a bound target: everything the clear outside a pass needs (vka_clear_outside, vka_exec.c), and the value for the attachment inside one
typedef struct { int ci; vka_img *im; VkFormat fmt; VkImageAspectFlags asp; uint32_t lv, l0, nl; VkRect2D rc; int whole; VkClearValue out, in; } vka_pclear;
void vka_clear_outside(const vka_pclear *c);         // the clear on the image, outside any pass, then a barrier
// A clear of bound target c->ci (< 0: depth / stencil) into the render pass over those targets: an open one takes it as vkCmdClearAttachments; with none open it waits for
// the next draw's pass (loadOp CLEAR), or is done outside when anything else comes first (vka_rp_end). 0 = not taken: the caller ends the pass and clears outside
int vka_rp_clear(const p_set_rt *rt, int has_rt, const vka_dstate *d, const vka_pclear *c);
void vka_draw(vka_dstate *d, const p_set_rt *rt, int has_rt, const p_scissor *sc, int has_sc, const p_draw *dw, const p_draw_idx *di);
void vka_dispatch(vka_dstate *d, const p_dispatch *dp);
// Indirect mesh draw look-ahead batching (vka_draw.c / vka_exec.c): converts {count, first} records into {count, 1, 1} before a render pass opens
void vka_mdx_batch(const uint64_t *inds, int n);
int vka_mdx_has(uint64_t ind);
void vka_mdx_inval(void);
// Non-indexed indirect QUADS draws (vka_draw.c "Indirect quad draws"): their records converted on compute into VkDrawIndexedIndirectCommand copies over a shared index buffer
void vka_qdx_batch(const uint64_t *inds, int n);
int vka_qdx_has(uint64_t ind);
void vka_qdx_inval(void);
int vka_qdx_on(void);   // DM_VK_QUAD_IND (live, 1): 0 = such draws skipped, as before
// Whether the game is a Switch 2 one (NVN2: its compute reads the group counts at c0 + DMSH_C0_DISPATCH_NVN2): dm_sdk_ounce() unless set (the replayer sets it from the capture)
int vka_nvn2(void);
void vka_set_nvn2(int on);
void vka_draw_force(int on);   // draws on whatever the memory (the selftest, whose memory may be a mapped allocation)
// DM_VK_NANSCAN (vka_nanscan.c): NaN / infinite texels in each pass's float attachments, logged with the pass's shaders
int vka_nan_on(void);
// The command encoder thread (vka_enc.c, DM_VK_ENC): the replay thread's vkCmd* calls into its command buffer, made on a thread of their own
void vka_enc_install(void);                 // vka_dev.c: the vk table's vkCmd* entries go through the encoder
void vka_enc_start(VkCommandBuffer cb);     // after vkBeginCommandBuffer on the replay thread: its calls into cb are deferred (when DM_VK_ENC is on)
void vka_enc_stop(void);                    // before vkEndCommandBuffer / a submit / a pool use: every deferred call made, none deferred from now on
void vka_enc_sync(void);                    // every deferred call made (a direct call that must land in order follows)
int vka_enc_on(void);
int vka_enc_call(void (*fn)(const void *), const void *arg, size_t n);   // fn on the encoder thread in order (1), or 0: encoder off
void vka_enc_switch(VkCommandBuffer cb);    // recording goes on in cb (queued reset / begin)
void vka_enc_stats(char *b, size_t n, double frames);   // the replay statistics' line (empty when unused)
int vka_nan_split(vka_img *const *ims, int n);
int vka_nan_probe(uint64_t fs);
void vka_nan_inputs(VkCommandBuffer cb, vka_img *const *ims, const int *binds, const int *tids, int n);
vka_img *vka_tex_id_img(int id, VkCommandBuffer cb);
void vka_tex_id_dump(int id);
void vka_tex_id_check(int id);                      // DM_VK_NANSCAN: has texture ID id's storage changed since its upload, and does the tracker know
// GPU writes into guest memory, as recorded (vka_tex.c gw_t): textures over them are uploaded with their bytes, or again once they are done
void vka_tex_gw_copy(uint64_t src, uint64_t dst, uint64_t n);
void vka_tex_gw_fill(uint64_t dst, uint64_t n, uint32_t value);
void vka_tex_gw_update(uint64_t dst, uint64_t n, const void *data);
void vka_tex_gw_opaque(uint64_t dst, uint64_t n);   // bytes the host does not know at recording (shader stores, texture → buffer copies)
// [addr, addr + n) as the GPU will see it after the GPU writes not done yet: 1 = no copy or unknown-bytes write over it (safe), and read: the CPU's bytes with the inline
// updates and fills over them, in order. 0 = one is there (or not readable): the bytes are only the GPU's (an inline uniform update kept in a pass cannot be shadowed there)
int vka_tex_gw_shadow_safe(uint64_t addr, uint64_t n);
int vka_tex_gw_shadow_read(uint64_t addr, void *out, uint64_t n);
int vka_tex_id_overlaps_pending_ub(int id);   // texture ID id's storage overlaps an inline update deferred in the open pass (1 also when it cannot tell)
int vka_tex_gml_take(VkDescriptorBufferInfo *bi);  // a raw global memory write log for one draw or dispatch, read when its submission is done (0 = none free)
void vka_tex_gw_commit(uint64_t fence);
void vka_tex_watch_dispatch(uint64_t key);         // DM_VK_NANSCAN: compute shaders by submission, for the storage watch             // the writes recorded since the last commit belong to this submission
void vka_nan_draw(uint64_t vs, uint64_t fs);
void vka_nan_pass(VkCommandBuffer cb, vka_img *const *ims, const uint32_t *lvs, const uint32_t *l0s, int n);
void vka_nan_commit(uint64_t fence);
void vka_draw_stats(uint64_t *draws, uint64_t *skipped, uint64_t *dispatches, uint64_t *pipelines);

// ---------- Present (vka_present.c) ----------
int vka_origin_ll(void);
int vka_queue_origin_ll(void);   // the submitting queue's raster origin (nvnQueueBuilder flags): the winding flips with it
int vka_depth_zero(void);        // nvnDeviceSetDepthMode NEAR_IS_ZERO (else GL's near = -w)
void vka_present_init(void);
// The overlay's counts (vka_fps.c): each image the present thread handed to the swapchain (shown), the game's own or a generated one; frame generation's state
void vka_fps_note(int shown, int generated);
void vka_fps_fg(int state, int mult);
// Frame generation (vka_framegen.c; LSFG in lsfg/, GPL-3.0-or-later): for the game frame about to be presented (its window texture, crop, period and timeline value), the images
// to present before it (gen, at most VKA_FG_MAX, the present takes its own references), how long each image of this frame should stay (hold, seconds; 0 = the game's period)
// and the output period for the window's frame rate (0 = frame generation off). Present thread only
enum { VKA_FG_MAX = 3 };
int vka_fg_frame(uint64_t serial, const int *crop, double period, uint64_t fence, int format, vka_img **gen, double *hold, double *out_period);
void vka_present_picture_size(int cw, int ch, int *pw, int *ph);   // vka_present.c: the size in swapchain pixels a crop is shown at, 0 x 0 without a swapchain (present thread)
uint64_t vka_refresh_ns(void);   // vka_present.c: the panel's refresh period in ns from display timing, 0 when not known (present thread)
