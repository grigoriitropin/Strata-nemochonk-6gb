// ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs on NVIDIA GPUs (nc-cuda lane).
//
// What it is: a thin engine over the kernel library of PR #10138 (nc_kernels.cu: GDP, sparse-MQA/DSA, wide residual,
// router, bf16 GEMM) with its own .strata loader (ncx_pack.*) and codec-aware routed experts (ncx_kernels.cu).
// Trunk linears stay in their codec on the GPU: S5_K/S6_K as raw packed superblocks (GEMV decode, per-matrix BF16
// dequant for prefill), S8_K as int8 + per-64 float scales; other codecs fall back to BF16. Routed experts stay packed
// in VRAM and are decoded on the fly (S2_E8P / S3_K / MXFP4). The embedding table stays in host RAM.
//
// Modes:
//   ncx s5check    --model PACK                       decode the Section 5 golden vectors on the GPU and compare
//   ncx codeccheck                                    synthetic S5_K/S6_K decode + packed GEMV regression test
//   ncx run        --model PACK --ids 1,2,3 [--gen N] greedy decode from token ids
//   ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N]   teacher-forced top-64 + lse per position
//   ncx dumptaps --model PACK --ids ... --taps DIR    streams after every block (first 24 tokens), float32
#include "nc_kernels.cuh"
#include "nc_cpu_mxfp4.hpp"
#include "nc_sampling.hpp"
#include "ncx_arch.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_pool_policy.hpp"
#include "ncx_prefill_clamp.hpp"
#include "ncx_ram_budget.hpp"
#include "ncx_bench_json.hpp"
#include "ncx_kernels.hpp"
#include "ncx_kvarena.hpp"
#include "nc_elastic.hpp"
#include "ncx_pack.hpp"
#include "ncx_elastic_hip.hpp"
#include "ncx_peer.hpp"
#include "nc_pdl.cuh"

#ifndef NCX_VERSION
#define NCX_VERSION "0.2.35-ncx"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <iomanip>
#include <limits>
#include <list>
#include <mutex>
#include <random>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
// sp-mega 12-19: the early shared expert / parallel down projection default ON for NVIDIA; OFF for HIP (only a syntax compile ran there, and HIP had an early-path regression before)
#if defined(STRATA_USE_HIP)
#define NCX_MEGA_DEFAULT false
#else
#define NCX_MEGA_DEFAULT true
#endif
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

// --vram-reserve-mib N: VRAM left free for other programs (the app's "GPU memory for other apps"); < 0 = the arch table default (64 MiB)
static double g_vram_reserve_mib = -1;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Keep mandatory resident host buffers out of swap. On this platform cudaMallocHost/cudaHostAlloc
// map /dev/zero (deleted) shmem pages without VM_LOCKED (smaps Locked=0); under pressure the kernel
// can swap them out, stalling DMA and inflating load time. mlock is best-effort: a failure leaves
// the allocation valid and logs why.
// Drop clean page-cache pages for a one-shot startup read already copied into RAM/VRAM. Without this,
// reading ~45 GiB of expert slabs fills the little headroom left by the pinned host tier and the kernel
// starts swapping out other applications even when this process's own pages are mlocked.
static void drop_pack_cache_range(const ncx::Pack& pack, uint64_t off, uint64_t n) {
#if !defined(_WIN32)
    if (pack.fd < 0 || n == 0) return;
    const int rc = ::posix_fadvise(pack.fd, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
    if (rc != 0) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "[ncx] pack cache drop failed at %llu+%llu: %s\n",
                         (unsigned long long)off, (unsigned long long)n, std::strerror(rc));
        }
    }
#else
    (void)pack; (void)off; (void)n;
#endif
}

static bool host_lock_region(void* ptr, size_t bytes, const char* what) {
#if !defined(_WIN32)
    if (!ptr || bytes == 0) return true;
    static const uintptr_t page = []() -> uintptr_t {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 0 ? (uintptr_t)ps : (uintptr_t)4096;
    }();
    const uintptr_t addr = (uintptr_t)ptr;
    const uintptr_t base = addr & ~(page - 1);
    const size_t len = (size_t)(addr - base) + bytes;
    if (mlock(reinterpret_cast<const void*>(base), len) == 0) return true;
    std::fprintf(stderr, "[ncx] host lock: mlock %s (%.2f MiB) failed: %s; pages may be swapped\n",
                 what, bytes / 1048576.0, std::strerror(errno));
#else
    (void)ptr; (void)bytes; (void)what;
#endif
    return false;
}

// Environment flags are parsed by value (NCX_* = 0 keeps the feature off, not merely unset).
static bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}

static bool ncx_parse_double_strict(const std::string& s, double& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool ncx_parse_positive_finite(const std::string& s, double& out) {
    double v = 0.0;
    if (!ncx_parse_double_strict(s, v) || v <= 0.0) return false;
    out = v;
    return true;
}

static bool ncx_parse_positive_int(const std::string& s, int& out) {
    int value = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value <= 0) return false;
    out = value;
    return true;
}

static bool ncx_parse_nonnegative_int(const std::string& s, int& out) {
    int value = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0) return false;
    out = value;
    return true;
}

// available host RAM in bytes: MemAvailable capped by the tightest Linux cgroup v2/v1 limit, with
// reclaimable file cache subtracted from the cgroup usage (see ncx_ram_budget.hpp).
static double ncx_host_avail_bytes() {
    const ncx::rambudget::HostSample s = ncx::rambudget::load_host_sample();
    return (double)ncx::rambudget::effective_available_bytes(s);
}

struct DiskIoSample {
    uint64_t read_bytes = 0;
    uint64_t rchar = 0;
    uint64_t syscr = 0;
    bool valid = false;
};

// Best-effort process storage I/O counter (/proc/self/io). PACK slab accesses are logical reads through the
// mmap/page cache; read_bytes is the block-layer read delta where the kernel accounts it.
static DiskIoSample read_proc_self_io() {
    DiskIoSample s;
    std::ifstream f("/proc/self/io");
    if (!f) return s;
    std::string line;
    while (std::getline(f, line)) {
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string key = line.substr(0, c);
        const char* v = line.c_str() + c + 1;
        while (*v == ' ' || *v == '\t') ++v;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        if (end == v) continue;
        if (key == "read_bytes") { s.read_bytes = (uint64_t)n; s.valid = true; }
        else if (key == "rchar") s.rchar = (uint64_t)n;
        else if (key == "syscr") s.syscr = (uint64_t)n;
    }
    return s;
}

// Ask the kernel to start paging in a PACK expert slab before the CPU read loop touches it.
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
#if defined(_WIN32)
    (void)ptr;
    (void)bytes;
#else
    if (!ptr || !bytes) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = p & ~(uintptr_t)4095;
    (void)madvise(reinterpret_cast<void*>(aligned), bytes + (size_t)(p - aligned), MADV_WILLNEED);
#endif
}

// cudaMemGetInfo, made right for unified memory (nc-spark lane). On the GB10 (DGX Spark) the GPU's "free" memory is the system's
// MemFree: the page cache of the pack just read (47 GiB) counts as used, so the planner saw 54 of 122 GiB, picked a 20 GiB expert
// POOL and then read experts from SSD. The cache is reclaimable, so on an integrated GPU free = max(cudaMemGetInfo, MemAvailable).
static void ncx_mem_info(size_t* fb, size_t* tb) {
    CK(cudaMemGetInfo(fb, tb));
    static int integrated = -1;
    if (integrated < 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, 0);
        integrated = v;
    }
    if (!integrated || std::getenv("NCX_NO_UMA_AVAIL")) return;
    const double avb = ncx_host_avail_bytes();
    if (avb > 0) {
        const size_t av = (size_t)avb;
        if (av > *fb) *fb = std::min(av, *tb);
    }
}

static inline float bf2f_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)(b >> 16);
    b += 0x7FFFu + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}
static float half_bits_to_f32_host(uint16_t h) {
    uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
    if (e == 0) {
        const float f = std::ldexp((float)m, -24);
        std::memcpy(&bits, &f, 4);
        bits |= sgn;
    } else {
        bits = sgn | ((e + 112) << 23) | (m << 13);
    }
    float rf;
    std::memcpy(&rf, &bits, 4);
    return rf;
}
// Host-side debug unpack of a Q8_0 row block layout ([fp16 scale][32 int8] x width/32) to bf16 bits.
static void unpack_q8_0_rows_host(const uint8_t* raw, int nrows, int width, std::vector<uint16_t>& out) {
    const int blocks = width / 32;
    out.resize((size_t)nrows * (size_t)width);
    for (int r = 0; r < nrows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* bp = raw + ((size_t)r * (size_t)blocks + (size_t)b) * 34ull;
            uint16_t hb;
            std::memcpy(&hb, bp, 2);
            const float sc = half_bits_to_f32_host(hb);
            const uint8_t* q = bp + 2;
            for (int i = 0; i < 32; ++i) {
                out[(size_t)r * (size_t)width + (size_t)b * 32ull + (size_t)i] =
                    f2bf(sc * (float)static_cast<int8_t>(q[i]));
            }
        }
    }
}

namespace {

constexpr int H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
constexpr int kMinPoolSlots = 24;  // setup_experts refuses a pool smaller than this
constexpr int EXPERT_AQ_COLS = 8192, EXPERT_AS_COLS = 32;  // ExpertScratch::aq [P,8192] int8 planes + as [P,32] scales
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
constexpr int GDP_CORE = DQ + DK + DV + DG;  // 18432: split decay/beta packs
constexpr int GDP_FUSED = GDP_CORE + DD + DB;  // 18528: legacy packs
constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048, IDX_TILE = 32;
// Per-GDP-layer mutable running state saved by serve checkpoints and super-batch cancellation.
static size_t gdp_running_state_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }
constexpr int kKvCacheTokensDefault = 512;  // per-DSA-layer ring cache of the latest tokens (NCX_KV_CACHE_TOKENS)
constexpr int kKvWorkRowsMin = DSA_TOPK;              // one sparse query always fits in a gather work slot
constexpr int kKvWorkRowsQc = 4096;                   // QCHECK shadow gather buffers (diagnostic path, offload off)
constexpr int kKvWorkRowsMax = 65536;                 // 32 queries x top-2048 positions without deduplication
constexpr int kKvQueryGroup = 32;                     // max prefill queries deduplicated into one gather group
constexpr int kKvStats = 12;                          // device/host counters [0..3] rows, [4..6] value check, [7..8] remap check
static_assert(kKvWorkRowsMin >= DSA_TOPK && kKvWorkRowsQc >= DSA_TOPK, "KV gather buffer must hold a full sparse query");
static_assert(kKvWorkRowsMax == kKvQueryGroup * DSA_TOPK, "max gather buffer holds one full query group");

// Optional NCX_PROF=1 phase profiler: each span is bracketed by timing CUDA events on the stream that runs it.
// Spans never nest on the same stream; overlap between streams is reported separately, never added as serial time.
enum ProfTag : int {
    PT_EMBED = 0,
    PT_TRUNK_IO,
    PT_DENSE_FFN,
    PT_SHARED_FFN,
    PT_GDP_PROJ,
    PT_GDP_CONV,
    PT_GDP_REC,
    PT_GDP_ONORM,
    PT_DSA_PROJ,
    PT_DSA_PREP,
    PT_IDX_SCORE,
    PT_TOPK_SELECT,
    PT_IDX_D2H,
    PT_WAIT_KV_GATHER,
    PT_MQA_ATTENTION,
    PT_KV_GATHER,
    PT_KV_META_H2D,
    PT_WAIT_KV_SLOT,
    PT_WAIT_KV_READY,
    PT_KV_TAIL,
    PT_WAIT_KV_TAIL,
    PT_MOE_ROUTER,
    PT_MOE_DOWN,
    PT_MOE_XFER,
    PT_MOE_COMPUTE,
    PT_MOE_TAIL,
    PT_WAIT_MOE_COPY_ST,
    PT_WAIT_MOE_SLOT_STC,
    PT_MOE_META,
    PT_WAIT_MOE_PROMO,
    PT_MOE_PROMO,
    PT_OTHER,
    PT_COUNT
};
static const char* const kProfTagNames[PT_COUNT] = {
    "embed", "trunk_io", "dense_ffn", "shared_ffn",
    "gdp_proj", "gdp_conv", "gdp_rec", "gdp_onorm",
    "dsa_proj", "dsa_prep", "idx_score", "topk_select", "idx_d2h",
    "wait_kv_gather", "mqa_attention", "kv_gather", "kv_meta_h2d",
    "wait_kv_slot", "wait_kv_ready", "kv_tail", "wait_kv_tail",
    "moe_router", "moe_down", "moe_xfer", "moe_compute", "moe_tail",
    "wait_moe_copy_st", "wait_moe_slot_stc", "moe_meta", "wait_moe_promo", "moe_promo", "other"
};
static const bool kProfWaitTag[PT_COUNT] = {
    false, false, false, false,
    false, false, false, false,
    false, false, false, false, false,
    true, false, false, false,
    true, true, false, true,
    false, false, false, false, false,
    true, true, false, true, false, false
};
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f, ROUTED_SCALE = 3.16f;
// CUDA loads kernel modules lazily on the first launch after READY: measured ~10 MiB on sm_89 (cuBLAS + ncx kernels).
// Keep 16 MiB beyond the requested reserve so the configured reserve is still free during inference / KV offload.
constexpr size_t kRuntimeLoadReserve = 16ull << 20;
constexpr double kGiB = 1073741824.0;

// Device-memory allocator footprint model for the planner. cudaMalloc backs allocations from device-memory granules
// (the CUDA VMM minimum granularity on this class of GPUs): a request >= granule takes ceil(size/granule) granules,
// while requests smaller than a granule are packed into the remaining space of a granule-sized chunk. The simulator
// reproduces the measured cudaMemGetInfo footprint of the load sequence; when no granularity is available (no GPU /
// HIP) it degrades to the exact requested byte sum.
static uint64_t alloc_footprint_bytes(const std::vector<uint64_t>& sizes, uint64_t gran) {
    uint64_t sum = 0;
    for (uint64_t s : sizes) sum += s;
    if (gran == 0) return sum;
    uint64_t chunks = 0;
    std::vector<uint64_t> rem;
    rem.reserve(64);
    for (uint64_t s : sizes) {
        if (s == 0) continue;
        if (s >= gran) {
            chunks += (s + gran - 1) / gran;
            continue;
        }
        int pick = -1;
        for (size_t i = 0; i < rem.size(); ++i) {
            if (rem[i] >= s) { pick = (int)i; break; }
        }
        if (pick >= 0) {
            rem[(size_t)pick] -= s;
            if (rem[(size_t)pick] == 0) rem.erase(rem.begin() + pick);
        } else {
            ++chunks;
            rem.push_back(gran - s);
        }
    }
    return chunks * gran;
}

// Mapped pinned host memory occupies device page tables: 8-byte PTE per 4 KiB host page (1/512 of the pinned bytes;
// measured ~2 MiB per GiB on CUDA). Small allocations can be rounded by the driver; the residual is within a few MiB.
static uint64_t pinned_page_table_bytes(uint64_t host_bytes) {
    if (host_bytes == 0) return 0;
    return ((host_bytes + 4095ull) / 4096ull) * 8ull;
}

static uint64_t plan_alloc_granule_bytes() {
#if defined(STRATA_USE_HIP)
    return 0;  // HIP allocation granularity is device/runtime specific; keep the requested-size sum in plan output.
#else
    return strata::nemochonk::nc_vmm_granularity(0);
#endif
}

// Pinned H2D probe for the CPU-expert policy: best of 5 synchronous 256 MiB copies after a warm-up copy.
// The link may be asleep (ASPM / Gen1 idle): if the first measurement is slow, sleep briefly and retry
// up to 4 rounds and keep the best result (upstream PR #10436, keeping our documented 256 MiB probe).
// The transient device buffer is freed before the expert pool is sized; a failed probe is optional
// (returns 0 and clears the CUDA error state so it cannot surface at the first kernel launch).
static double probe_pinned_h2d_bandwidth_gbs() {
    const size_t nb = (size_t)256 << 20;
    void* hp = nullptr;
    void* dp = nullptr;
    cudaError_t e = cudaMallocHost(&hp, nb);
    if (e == cudaSuccess) e = cudaMalloc(&dp, nb);
    if (e == cudaSuccess) e = cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
    double best = 1e9;
    for (int round = 0; round < 4 && e == cudaSuccess; ++round) {
        double round_best = 1e9;
        for (int r = 0; r < 5 && e == cudaSuccess; ++r) {
            const double t0 = now_s();
            e = cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
            if (e == cudaSuccess) round_best = std::min(round_best, now_s() - t0);
        }
        if (e != cudaSuccess) break;
        best = std::min(best, round_best);
        const double gbs = (double)nb / best / 1e9;
        if (round >= 1 && gbs >= 10.0) break;
        if (round < 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    if (dp != nullptr) {
        const cudaError_t f = cudaFree(dp);
        if (e == cudaSuccess) e = f;
    }
    if (hp != nullptr) {
        const cudaError_t f = cudaFreeHost(hp);
        if (e == cudaSuccess) e = f;
    }
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[ncx] host link probe unavailable: %s\n", cudaGetErrorString(e));
        (void)cudaGetLastError();
        return 0.0;
    }
    return (double)nb / best / 1e9;
}

// Scratch share of a pool capacity (in max-slab slot equivalents); the same formula sizes the pool at load,
// the planner's slot split and every elastic-KV shrink.
static int pool_scratch_slots(const ncx::ArchConfig& acfg, int neq) {
    const int n = std::min(std::max(acfg.scratch_min, neq / std::max(1, acfg.scratch_div)), acfg.scratch_max);
    return std::max(1, std::min(n, neq / 2));  // a POOL needs at least one scratch slot even with NCX_SCRATCH_MAX=0
}

// Initial physical mapping of the elastic KV arena for the first forward chunk (tokens <= Tmax):
// each DSA layer reserves K/V (ATT_HD bf16) and the indexer key (IDX_HD bf16); the arena maps at least an 8 MiB
// step per region, clamped to the full-context reservation (so ctx=8192 maps the entire 80 MiB on token 1).
static uint64_t elastic_kv_initial_bytes(int ndsa, int max_ctx, int tmax, uint64_t gran, size_t idx_bpt) {
    if (ndsa <= 0 || max_ctx <= 0) return 0;
    const size_t g = gran ? (size_t)gran : 1;
    const size_t tokens = (size_t)std::min(max_ctx, std::max(1, tmax));
    auto region = [&](size_t bpt) -> size_t {
        const size_t reserved = ncx::kv_arena_round_up((size_t)max_ctx * bpt, g);
        return ncx::kv_arena_region_target(tokens, bpt, 0, reserved, g);
    };
    const size_t per_layer = region((size_t)ATT_HD * 2) + region((size_t)ATT_HD * 2) + region(idx_bpt);
    return (uint64_t)ndsa * per_layer;
}

// ---- KV offload (NCX_KV_OFFLOAD=1) host/GPU size model, shared by planner and runtime ----
enum KvGatherMode : int { KV_GATHER_DENSE = 0, KV_GATHER_UNIQ = 1, KV_GATHER_DIRECT = 2 };

static inline uint64_t align_up_256(uint64_t n) { return (n + 255ull) & ~255ull; }

// One DSA layer keeps K and V for max_ctx tokens in pinned mapped host RAM (BF16 or Q8_0 rows).
static uint64_t kv_offload_history_bytes_for(int ndsa, int max_ctx, NcKvType kv_type) {
    if (ndsa <= 0 || max_ctx <= 0) return 0;
    return (uint64_t)ndsa * (uint64_t)max_ctx * (uint64_t)nc_kv_row_bytes(ATT_HD, kv_type) * 2ull;  // K + V
}
static uint64_t kv_offload_gpu_cache_bytes_for(int ndsa, int cache_tokens, NcKvType kv_type) {
    if (ndsa <= 0 || cache_tokens <= 0) return 0;
    return (uint64_t)ndsa * (uint64_t)cache_tokens * (uint64_t)nc_kv_row_bytes(ATT_HD, kv_type) * 2ull;
}
struct KvWorkSlotLayout {
    uint64_t k_off = 0, v_off = 0, uniq_off = 0, local_off = 0;
};
struct KvWorkLayout {
    int rows = 0;
    bool in_arena = false;   // carved from d_shared_scratch (time-sliced) instead of dedicated state VRAM
    uint64_t offset = 0;     // byte offset from d_shared_scratch when in_arena
    uint64_t bytes = 0;      // total bytes of both slots (work + metadata)
    KvWorkSlotLayout slot[2];
};
// Both slots hold K/V BF16 work rows, uniq remap metadata and local remap metadata. Every sub-buffer is
// 256-byte aligned; all callers use the same layout for the planner, runtime and diagnostics.
static KvWorkLayout kv_work_layout_for_rows(int rows) {
    KvWorkLayout l;
    l.rows = rows;
    uint64_t off = 0;
    auto take = [&](uint64_t n) {
        off = align_up_256(off);
        const uint64_t o = off;
        off += n;
        return o;
    };
    for (int sl = 0; sl < 2; ++sl) {
        l.slot[sl].k_off = take((uint64_t)rows * ATT_HD * 2ull);
        l.slot[sl].v_off = take((uint64_t)rows * ATT_HD * 2ull);
        l.slot[sl].uniq_off = take((uint64_t)rows * 4ull);
        l.slot[sl].local_off = take((uint64_t)kKvQueryGroup * (uint64_t)DSA_TOPK * 4ull);
    }
    l.bytes = off;
    return l;
}
// Choose the largest available Ucap <= requested (rounded down to whole DSA_TOPK rows) whose work+metadata
// fit in the existing shared scratch arena. If even one query does not fit, fall back to a bounded dedicated
// allocation (at most the legacy 4096-row capacity, or the requested minimum when smaller).
static KvWorkLayout choose_kv_work_layout(uint64_t arena_bytes, int requested_rows) {
    int lo = DSA_TOPK, hi = requested_rows, best = 0;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (kv_work_layout_for_rows(mid).bytes <= arena_bytes) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    best = (best / DSA_TOPK) * DSA_TOPK;
    if (best >= DSA_TOPK) {
        KvWorkLayout l = kv_work_layout_for_rows(best);
        l.in_arena = true;
        l.offset = 0;
        return l;
    }
    int fb = std::min(requested_rows, kKvWorkRowsQc);
    if (fb < DSA_TOPK) fb = DSA_TOPK;
    KvWorkLayout l = kv_work_layout_for_rows(fb);
    l.in_arena = false;
    l.offset = 0;
    return l;
}
static uint64_t kv_offload_gpu_stats_bytes() {
    return (uint64_t)kKvStats * sizeof(unsigned long long);
}
static uint64_t kv_offload_host_topk_stage_bytes(int tmax) {
    return (tmax > 0 ? (uint64_t)tmax : 1ull) * (uint64_t)DSA_TOPK * 4ull;
}
static uint64_t kv_offload_host_meta_stage_bytes(int work_rows) {
    return 2ull * ((uint64_t)work_rows * 4ull + (uint64_t)kKvQueryGroup * (uint64_t)DSA_TOPK * 4ull);
}
static uint64_t kv_offload_host_pinned_stage_bytes_for(int tmax, int work_rows) {
    return kv_offload_host_topk_stage_bytes(tmax) + kv_offload_host_meta_stage_bytes(work_rows);
}
static uint64_t kv_offload_host_pinned_bytes_for(int ndsa, int max_ctx, int tmax, int work_rows, NcKvType kv_type) {
    return kv_offload_history_bytes_for(ndsa, max_ctx, kv_type) + kv_offload_host_pinned_stage_bytes_for(tmax, work_rows);
}
static uint64_t kv_offload_host_pageable_bytes_for(int max_ctx) {
    return max_ctx > 0 ? (uint64_t)max_ctx * sizeof(int32_t) : 0;  // CPU dedup position map
}
static uint64_t kv_offload_host_total_bytes_for(int ndsa, int max_ctx, int tmax, int work_rows, NcKvType kv_type) {
    return kv_offload_host_pinned_bytes_for(ndsa, max_ctx, tmax, work_rows, kv_type) + kv_offload_host_pageable_bytes_for(max_ctx);
}
// Indexer key cache row: BF16 = IDX_HD * 2 = 256 B; Q8_0 symmetric block-32 = 4 * 34 = 136 B.
static inline uint64_t idx_key_row_bytes(NcKvType type) {
    return type == NcKvType::Q8_0 ? (uint64_t)(IDX_HD / 32) * 34ull : (uint64_t)IDX_HD * 2ull;
}

// Partial indexer-key offload (NCX_IDX_OFFLOAD=1): full key history in pinned mapped host RAM per DSA layer,
// one recent ring cache per layer in VRAM, current chunk rows read in place from the row scratch.
static uint64_t idx_offload_host_bytes_for(int ndsa, int max_ctx, NcKvType idx_type) {
    if (ndsa <= 0 || max_ctx <= 0) return 0;
    return (uint64_t)ndsa * (uint64_t)max_ctx * idx_key_row_bytes(idx_type);
}
static uint64_t idx_offload_vram_bytes_for(int ndsa, int cache_tokens, NcKvType idx_type) {
    if (ndsa <= 0 || cache_tokens <= 0) return 0;
    return (uint64_t)ndsa * (uint64_t)cache_tokens * idx_key_row_bytes(idx_type);
}

// Batched BF16 row gather for the offload work buffer: one warp copies one 512-byte row (K and V, 32 uint4 loads/stores).
// Source priority: current chunk device scratch -> this layer's recent ring cache -> mapped host history.
template <int MODE>
__global__ void k_kv_gather_bf16(const bf16* __restrict__ host_k, const bf16* __restrict__ host_v,
                                 const bf16* __restrict__ cache_k, const bf16* __restrict__ cache_v,
                                 const bf16* __restrict__ cur_k, const bf16* __restrict__ cur_v,
                                 bf16* __restrict__ work_k, bf16* __restrict__ work_v,
                                 const int32_t* __restrict__ positions, int32_t* __restrict__ local_out,
                                 int n_rows, int p0, int T, int cache_c, int cache_low, int cache_high,
                                 unsigned long long* __restrict__ stats) {
    constexpr int ROW_U4 = (ATT_HD * 2) / 16;  // 32 uint4 = 512 bytes
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n_rows; row += stride) {
        int p;
        if constexpr (MODE == KV_GATHER_DENSE) {
            p = row;
        } else {
            p = positions[row];
        }
        if constexpr (MODE == KV_GATHER_DIRECT) {
            if (lane == 0) local_out[row] = (p >= 0) ? row : -1;
            if (p < 0) continue;
        }
        const uint4* sk = nullptr;
        const uint4* sv = nullptr;
        int kind = 2;
        if (p >= p0 && p < p0 + T) {
            const size_t o = (size_t)(p - p0) * ROW_U4;
            sk = reinterpret_cast<const uint4*>(cur_k) + o;
            sv = reinterpret_cast<const uint4*>(cur_v) + o;
            kind = 0;
        } else if (cache_c > 0 && p >= cache_low && p < cache_high) {
            const int slot = p % cache_c;
            const size_t o = (size_t)slot * ROW_U4;
            sk = reinterpret_cast<const uint4*>(cache_k) + o;
            sv = reinterpret_cast<const uint4*>(cache_v) + o;
            kind = 1;
        } else {
            const size_t o = (size_t)p * ROW_U4;
            sk = reinterpret_cast<const uint4*>(host_k) + o;
            sv = reinterpret_cast<const uint4*>(host_v) + o;
            kind = 2;
        }
        uint4* dk = reinterpret_cast<uint4*>(work_k) + (size_t)row * ROW_U4;
        uint4* dv = reinterpret_cast<uint4*>(work_v) + (size_t)row * ROW_U4;
        for (int u = lane; u < ROW_U4; u += 32) {
            dk[u] = sk[u];
            dv[u] = sv[u];
        }
        if (lane == 0 && stats != nullptr) {
            atomicAdd(stats + 0, 1ull);
            atomicAdd(stats + 1 + kind, 1ull);
        }
    }
}

// Debug verification of gathered work rows against canonical storage: current chunk device scratch for p in
// [p0, p0+T), otherwise the pinned host history. Detects ring-index / source-selection / copy corruption.
template <int MODE>
__global__ void k_kv_verify_bf16(const bf16* __restrict__ host_k, const bf16* __restrict__ host_v,
                                 const bf16* __restrict__ cur_k, const bf16* __restrict__ cur_v,
                                 const bf16* __restrict__ work_k, const bf16* __restrict__ work_v,
                                 const int32_t* __restrict__ positions, int n_rows, int p0, int T,
                                 unsigned long long* __restrict__ stats) {
    constexpr int ROW_U4 = (ATT_HD * 2) / 16;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n_rows; row += stride) {
        int p;
        if constexpr (MODE == KV_GATHER_DENSE) p = row;
        else p = positions[row];
        if constexpr (MODE == KV_GATHER_DIRECT) {
            if (p < 0) continue;
        }
        const size_t o = (size_t)row * ROW_U4;
        const bf16* ek;
        const bf16* ev;
        if (p >= p0 && p < p0 + T) {
            const size_t so = (size_t)(p - p0) * ROW_U4;
            ek = cur_k + so * 8;  // 8 bf16 per uint4
            ev = cur_v + so * 8;
        } else {
            const size_t so = (size_t)p * ROW_U4;
            ek = host_k + so * 8;
            ev = host_v + so * 8;
        }
        bool bad = false;
        const uint4* wk = reinterpret_cast<const uint4*>(work_k) + o;
        const uint4* wv = reinterpret_cast<const uint4*>(work_v) + o;
        const uint4* ck = reinterpret_cast<const uint4*>(ek);
        const uint4* cv = reinterpret_cast<const uint4*>(ev);
        for (int u = lane; u < ROW_U4; u += 32) {
            const uint4 a = wk[u], b = ck[u];
            const uint4 c = wv[u], d = cv[u];
            if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w || c.x != d.x || c.y != d.y || c.z != d.z || c.w != d.w)
                bad = true;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, bad);
        if (lane == 0 && stats != nullptr) {
            atomicAdd(stats + 4, 1ull);
            if (mask) atomicAdd(stats + 5, 1ull);
            if (mask) atomicAdd(stats + 6, (unsigned long long)__popc(mask));
        }
    }
}

// Verify each attention entry's local index against the original top-k row: UNIQ must satisfy
// uniq[local_idx] == orig (or both -1); DIRECT must be the identity remap (row or -1).
__global__ void k_kv_verify_remap(const int32_t* __restrict__ orig, const int32_t* __restrict__ local,
                                 const int32_t* __restrict__ uniq, int n_entries, int uniq_count, int direct,
                                 unsigned long long* __restrict__ stats) {
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n_entries; i += stride) {
        const int32_t o = orig[i];
        const int32_t l = local[i];
        bool bad;
        if (direct) {
            bad = (o < 0) ? (l != -1) : (l != i);
        } else if (o < 0) {
            bad = (l != -1);
        } else {
            bad = (l < 0 || l >= uniq_count || uniq[l] != o);
        }
        if (stats != nullptr) {
            atomicAdd(stats + 7, 1ull);
            if (bad) atomicAdd(stats + 8, 1ull);
        }
    }
}

// ---- NCX_QCHECK=1: operator-level quality metrics on the BF16 reference activations ----
static __device__ __forceinline__ float d_qc_bf16_to_f32(bf16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    std::memcpy(&raw, &x, 2);
    return __uint_as_float((uint32_t)raw << 16);
#endif
}

__global__ void k_qc_compare(const bf16* __restrict__ ref, const bf16* __restrict__ var, int64_t n, double* __restrict__ acc) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const double r = (double)d_qc_bf16_to_f32(ref[i]);
        const double v = (double)d_qc_bf16_to_f32(var[i]);
        s0 += r * r;
        s1 += v * v;
        s2 += r * v;
    }
    __shared__ double sh[3][256];
    sh[0][threadIdx.x] = s0; sh[1][threadIdx.x] = s1; sh[2][threadIdx.x] = s2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sh[0][threadIdx.x] += sh[0][threadIdx.x + off];
            sh[1][threadIdx.x] += sh[1][threadIdx.x + off];
            sh[2][threadIdx.x] += sh[2][threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(acc + 0, sh[0][0]);
        atomicAdd(acc + 1, sh[1][0]);
        atomicAdd(acc + 2, sh[2][0]);
    }
}

// Top-2048 set intersection of one query row per block (open-addressing shared hash table).
__global__ void k_qc_topk_overlap(const int32_t* __restrict__ ref, const int32_t* __restrict__ q8,
                                  int nrows, int topk, unsigned long long* __restrict__ stats) {
    constexpr int HTSZ = 4096;
    __shared__ int32_t ht[HTSZ];
    const int row = blockIdx.x;
    if (row >= nrows) return;
    for (int i = threadIdx.x; i < HTSZ; i += blockDim.x) ht[i] = -1;
    __syncthreads();
    const int32_t* a = ref + (size_t)row * (size_t)topk;
    const int32_t* b = q8 + (size_t)row * (size_t)topk;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        const int32_t key = a[i];
        if (key < 0) continue;
        uint32_t h = ((uint32_t)key * 2654435761u) & (HTSZ - 1);
        while (true) {
            const int old = atomicCAS(&ht[h], -1, key);
            if (old == -1 || old == key) break;
            h = (h + 1) & (HTSZ - 1);
        }
    }
    __syncthreads();
    unsigned int cnt = 0;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        const int32_t key = b[i];
        if (key < 0) continue;
        uint32_t h = ((uint32_t)key * 2654435761u) & (HTSZ - 1);
        while (true) {
            const int32_t old = ht[h];
            if (old == key) { ++cnt; break; }
            if (old == -1) break;
            h = (h + 1) & (HTSZ - 1);
        }
    }
    __shared__ unsigned int s[256];
    s[threadIdx.x] = cnt;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(stats + 0, (unsigned long long)s[0]);
        atomicAdd(stats + 1, 1ull);
    }
}

// Ring append after the last gather of a layer: writes only the last min(T, C) rows of the current chunk.
template <int ROW_U4>
__global__ void k_kv_ring_append_rows(const void* __restrict__ k, const void* __restrict__ v,
                                      void* __restrict__ cache_k, void* __restrict__ cache_v,
                                      int pos_start, int n_rows, int cache_c) {
    const int64_t total = (int64_t)n_rows * ROW_U4;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = (int)(i / ROW_U4);
    const int u = (int)(i % ROW_U4);
    const int slot = (pos_start + r) % cache_c;
    const size_t src = (size_t)r * ROW_U4 + (size_t)u;
    const size_t dst = (size_t)slot * ROW_U4 + (size_t)u;
    reinterpret_cast<uint4*>(cache_k)[dst] = reinterpret_cast<const uint4*>(k)[src];
    reinterpret_cast<uint4*>(cache_v)[dst] = reinterpret_cast<const uint4*>(v)[src];
}

// ---- Q8_0 KV offload kernels (272-byte rows: 8 blocks of [fp16 scale][32 int8]) ----
static __device__ __forceinline__ bf16 d_kv_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    const uint32_t i = __float_as_uint(x);
    const uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    bf16 out;
    std::memcpy(&out, &raw, 2);
    return out;
#endif
}

// Synthetic indexer key fill for the 1M last-position check (deterministic pseudo-random BF16 rows).
__global__ void k_fill_idx_synth(bf16* __restrict__ keys, int64_t n, int dim) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t)(i / dim);
        const uint32_t col = (uint32_t)(i % dim);
        uint32_t h = row * 2654435761u ^ (col + 1u) * 2246822519u;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        const float x = ((float)(h & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        keys[i] = d_kv_f32_to_bf16(x);
    }
}

// Unpack the 8 dims of one lane (lane 0..31 -> dims lane*8..lane*8+7) from a Q8_0 KV row to BF16 bits.
static __device__ __forceinline__ uint4 d_kv_q8_unpack8_bf16(const uint8_t* __restrict__ row, int lane) {
    const int blk = lane >> 2;
    const int sub = (lane & 3) << 3;
    const uint8_t* bp = row + (size_t)blk * 34;
    const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub);
    uint16_t o[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t w = qp[i];
        o[2 * i]     = __bfloat16_as_ushort(d_kv_f32_to_bf16(scale * static_cast<float>(static_cast<int8_t>(w & 0xFFu))));
        o[2 * i + 1] = __bfloat16_as_ushort(d_kv_f32_to_bf16(scale * static_cast<float>(static_cast<int8_t>(w >> 8))));
    }
    uint4 r;
    r.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
    r.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
    r.z = (uint32_t)o[4] | ((uint32_t)o[5] << 16);
    r.w = (uint32_t)o[6] | ((uint32_t)o[7] << 16);
    return r;
}

template <int MODE>
__global__ void k_kv_gather_q8(const uint8_t* __restrict__ host_k, const uint8_t* __restrict__ host_v,
                               const uint8_t* __restrict__ cache_k, const uint8_t* __restrict__ cache_v,
                               const uint8_t* __restrict__ cur_k, const uint8_t* __restrict__ cur_v,
                               bf16* __restrict__ work_k, bf16* __restrict__ work_v,
                               const int32_t* __restrict__ positions, int32_t* __restrict__ local_out,
                               int n_rows, int p0, int T, int cache_c, int cache_low, int cache_high,
                               unsigned long long* __restrict__ stats) {
    constexpr int ROW_B = (ATT_HD / 32) * 34;  // 272 bytes
    constexpr int WORK_U4 = (ATT_HD * 2) / 16; // 32 uint4 = 256 bf16 = 512 bytes
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n_rows; row += stride) {
        int p;
        if constexpr (MODE == KV_GATHER_DENSE) p = row;
        else p = positions[row];
        if constexpr (MODE == KV_GATHER_DIRECT) {
            if (lane == 0) local_out[row] = (p >= 0) ? row : -1;
            if (p < 0) continue;
        }
        const uint8_t* sk;
        const uint8_t* sv;
        int kind = 2;
        if (p >= p0 && p < p0 + T) {
            const size_t o = (size_t)(p - p0) * ROW_B;
            sk = cur_k + o;
            sv = cur_v + o;
            kind = 0;
        } else if (cache_c > 0 && p >= cache_low && p < cache_high) {
            const size_t o = (size_t)(p % cache_c) * ROW_B;
            sk = cache_k + o;
            sv = cache_v + o;
            kind = 1;
        } else {
            const size_t o = (size_t)p * ROW_B;
            sk = host_k + o;
            sv = host_v + o;
            kind = 2;
        }
        uint4* dk = reinterpret_cast<uint4*>(work_k) + (size_t)row * WORK_U4;
        uint4* dv = reinterpret_cast<uint4*>(work_v) + (size_t)row * WORK_U4;
        dk[lane] = d_kv_q8_unpack8_bf16(sk, lane);
        dv[lane] = d_kv_q8_unpack8_bf16(sv, lane);
        if (lane == 0 && stats != nullptr) {
            atomicAdd(stats + 0, 1ull);
            atomicAdd(stats + 1 + kind, 1ull);
        }
    }
}

template <int MODE>
__global__ void k_kv_verify_q8(const uint8_t* __restrict__ host_k, const uint8_t* __restrict__ host_v,
                               const uint8_t* __restrict__ cur_k, const uint8_t* __restrict__ cur_v,
                               const bf16* __restrict__ work_k, const bf16* __restrict__ work_v,
                               const int32_t* __restrict__ positions, int n_rows, int p0, int T,
                               unsigned long long* __restrict__ stats) {
    constexpr int ROW_B = (ATT_HD / 32) * 34;
    constexpr int WORK_U4 = (ATT_HD * 2) / 16;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int stride = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n_rows; row += stride) {
        int p;
        if constexpr (MODE == KV_GATHER_DENSE) p = row;
        else p = positions[row];
        if constexpr (MODE == KV_GATHER_DIRECT) {
            if (p < 0) continue;
        }
        const uint8_t* ek;
        const uint8_t* ev;
        if (p >= p0 && p < p0 + T) {
            const size_t o = (size_t)(p - p0) * ROW_B;
            ek = cur_k + o;
            ev = cur_v + o;
        } else {
            const size_t o = (size_t)p * ROW_B;
            ek = host_k + o;
            ev = host_v + o;
        }
        const uint4 ak = d_kv_q8_unpack8_bf16(ek, lane);
        const uint4 av = d_kv_q8_unpack8_bf16(ev, lane);
        const uint4 bk = reinterpret_cast<const uint4*>(work_k)[(size_t)row * WORK_U4 + lane];
        const uint4 bv = reinterpret_cast<const uint4*>(work_v)[(size_t)row * WORK_U4 + lane];
        const bool bad = ak.x != bk.x || ak.y != bk.y || ak.z != bk.z || ak.w != bk.w ||
                         av.x != bv.x || av.y != bv.y || av.z != bv.z || av.w != bv.w;
        const unsigned mask = __ballot_sync(0xffffffffu, bad);
        if (lane == 0 && stats != nullptr) {
            atomicAdd(stats + 4, 1ull);
            if (mask) atomicAdd(stats + 5, 1ull);
            if (mask) atomicAdd(stats + 6, (unsigned long long)__popc(mask));
        }
    }
}

struct KvOffloadConfig {
    bool on = false;
    int cache_tokens = 0;
};

// Shared scratch layout (device memory): the persistent scratch buffers used at different times
// share one allocation instead of rounding each up to an allocator granule. xs.a, d_gdp_wy,
// d_idx_scores and d_wscratch all live at offset 0: within a layer they are used in stream-ordered
// phases (trunk qlin dequant -> mixer indexer / WY prefill -> grouped experts), never together.
// d_idx_topk_scratch is live together with d_idx_scores in the long-context decode indexer, so it
// sits after d_idx_scores (the other buffers are unused on decode). On the sm_70/sm_75 f16tc path
// trunk_f16 reads d_wscratch and d_a16 (which aliases xs.a) at the same time: keep d_wscratch in
// its own region there.
// KV-offload gather work + metadata (two slots) are time-sliced into this same arena: the first
// gather on stkv waits ev_kv_ready (recorded on st after the indexer/top-k and qlin), each slot
// waits its previous attention event (ev_attn) before reuse, attention on st waits ev_gather, and
// the st stream serializes the next layer's arena users after the previous attention. The tail
// waits ev_kv_tail on st, so the arena is free for st writers (wscratch/xs.a/gdp_wy/next indexer,
// or f16tc d_a16) before they run.

struct SharedScratchLayout {
    uint64_t xs_a = 0, gdp_wy = 0, idx_scores = 0, idx_topk = 0, wscratch = 0;
    uint64_t idx_topk_off = 0, wscratch_off = 0, total = 0;
    bool xs_a_included = true;
};

// Row scratch layout (device memory): every per-row buffer lives in one 256-byte-aligned arena. Buffers whose
// lifetimes do not overlap are overlaid explicitly. Name offsets are the only layout authority shared by the
// planner (plan --gpu-actual) and alloc_row_scratch().
//
// Lifetime groups, all stream-ordered on the compute stream when expert_overlay is enabled:
//   - GDP mixer, DSA mixer and dense/shared FFN intermediates are mutually exclusive per layer;
//   - embedding staging/rows run before the first layer;
//   - router scratch and the pre-mixer shortcut run before the mixer (and before the routed expert phase);
//   - with expert_overlay (no Decode-overlapped mixer), the whole mixer/FFN/router/embedding union is carved from
//     the head of xs.h, which is only live during the routed expert phase; xs.h stays reserved at its full
//     [T, TOPK, IDIM] float size. On cards whose shortcut-overlap mode can run the mixer on a second stream
//     beside the experts, the union is allocated separately and xs.* stays disjoint.
// The normalized hidden buffer is reused sequentially as d_mixer, d_ffn_in and d_ffn_out.
struct RowScratchLayout {
    uint64_t total = 0;
    bool expert_overlay = false;
    uint64_t union_base = 0, union_bytes = 0;
    uint64_t normed = 0, shortcut = 0, router = 0;
    uint64_t emb_raw = 0, streams = 0, emb = 0, mixer = 0, ffn_in = 0, ffn_out = 0;
    uint64_t shared_out = 0, routed_out = 0, shared_inter = 0, dense_inter = 0;
    uint64_t gdp_fused = 0, gdp_q = 0, gdp_k = 0, gdp_v = 0, gdp_qc = 0, gdp_kc = 0, gdp_vc = 0;
    uint64_t gdp_gate = 0, gdp_decay = 0, gdp_beta = 0, gdp_o = 0, gdp_onorm = 0;
    uint64_t dsa_q = 0, dsa_k = 0, dsa_v = 0, kq = 0, vq = 0, dsa_o = 0;
    uint64_t idx_qin = 0, idx_q = 0, idx_k = 0, idx_kn = 0, idx_w = 0, idx_topk = 0;
    uint64_t split_o = 0, split_ml = 0, topk_ids = 0, topk_wts = 0;
    uint64_t latent = 0, zroute = 0, znorm = 0;
    uint64_t xs_h = 0, xs_y = 0, xs_aq = 0, xs_as = 0;
    uint64_t final_h = 0, pairs = 0;
};

static RowScratchLayout row_scratch_layout(uint64_t T, uint64_t emb_rb, bool kv_q8, bool expert_overlay) {
    auto al = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    RowScratchLayout l;
    l.expert_overlay = expert_overlay;
    const uint64_t row_h = T * (uint64_t)H * 2ull;
    const uint64_t row_lat = T * (uint64_t)LAT * 2ull;
    const uint64_t row_emb = T * emb_rb;

    // ---- GDP mixer scratch ----
    uint64_t g = 0;
    auto gnext = [&](uint64_t bytes) { const uint64_t o = al(g); g = o + bytes; return o; };
    const uint64_t off_fused = gnext(T * (uint64_t)GDP_FUSED * 2ull);
    const uint64_t off_gq = gnext(T * (uint64_t)DQ * 2ull);
    const uint64_t off_gk = gnext(T * (uint64_t)DK * 2ull);
    const uint64_t off_gv = gnext(T * (uint64_t)DV * 2ull);
    const uint64_t off_ggate = gnext(T * (uint64_t)DG * 2ull);
    const uint64_t off_gdecay = gnext(T * (uint64_t)DD * 2ull);
    const uint64_t off_gbeta = gnext(T * (uint64_t)DB * 2ull);
    const uint64_t off_go = gnext(T * (uint64_t)DG * 2ull);
    const uint64_t off_gonorm = gnext(T * (uint64_t)DG * 2ull);
    // Conv outputs qc/kc/vc overlay the post-split fused projection (same stream order; T == 1 fallback
    // redirects qc/kc/vc to the unused q/k/v projections in run_gdp()).
    uint64_t qc_off = off_fused;
    uint64_t kc_off = qc_off + al(T * (uint64_t)DQ * 2ull);
    uint64_t vc_off = kc_off + al(T * (uint64_t)DK * 2ull);
    const uint64_t gdp_end = vc_off + T * (uint64_t)DV * 2ull;
    if (gdp_end > off_fused + T * (uint64_t)GDP_FUSED * 2ull) {
        // Cannot happen for the fixed GDP dimensions; keep the layout fail-closed if they ever change.
        std::fprintf(stderr, "[ncx] GDP scratch overlay overflow: %llu > %llu\n",
                     (unsigned long long)gdp_end, (unsigned long long)(off_fused + T * (uint64_t)GDP_FUSED * 2ull));
        std::exit(2);
    }
    const uint64_t gdp_total = al(g);

    // ---- DSA mixer scratch ----
    uint64_t d = 0;
    auto dnext = [&](uint64_t bytes) { const uint64_t o = al(d); d = o + bytes; return o; };
    const uint64_t off_dsaq = dnext(T * (uint64_t)ATT_HEADS * ATT_HD * 2ull);
    const uint64_t off_dsak = dnext(T * (uint64_t)ATT_HD * 2ull);
    const uint64_t off_dsav = dnext(T * (uint64_t)ATT_HD * 2ull);
    uint64_t off_kq = 0, off_vq = 0;
    if (kv_q8) {
        const uint64_t qb = (uint64_t)(ATT_HD / 32) * 34ull;
        off_kq = dnext(T * qb);
        off_vq = dnext(T * qb);
    }
    const uint64_t off_dsao = dnext(T * (uint64_t)ATT_HEADS * ATT_HD * 2ull);
    const uint64_t off_idxqin = dnext(T * (uint64_t)H * 2ull);
    const uint64_t off_idxq = dnext(T * (uint64_t)IDX_HEADS * IDX_HD * 2ull);
    const uint64_t off_idxk = dnext(T * (uint64_t)IDX_HD * 2ull);
    const uint64_t off_idxkn = dnext(T * (uint64_t)IDX_HD * 2ull);
    const uint64_t off_idxw = dnext(T * (uint64_t)IDX_HEADS * 2ull);
    const uint64_t off_idxtopk = dnext(T * (uint64_t)DSA_TOPK * 4ull);
    const uint64_t split_slots = std::max<uint64_t>(T, 256ull);
    const uint64_t off_split_o = dnext(split_slots * (uint64_t)ATT_HEADS * ATT_HD * 4ull);
    const uint64_t off_split_ml = dnext(split_slots * (uint64_t)ATT_HEADS * 2ull * 4ull);
    const uint64_t dsa_total = al(d);

    // ---- FFN intermediates, embeddings, pre-mixer shortcut/router ----
    const uint64_t dense_inter_b = T * 12288ull * 2ull;
    const uint64_t shared_inter_b = T * (uint64_t)IDIM * 2ull;
    const uint64_t ffn_b = std::max(dense_inter_b, shared_inter_b);
    const uint64_t shortcut_b = row_h;
    const uint64_t router_b = T * (uint64_t)NEXP * 4ull;
    const uint64_t emb_b = al(row_emb) + al(row_h);
    const uint64_t shortcut_router_b = al(shortcut_b) + al(router_b);
    const uint64_t union_bytes = al(std::max(std::max(gdp_total, dsa_total),
                                              std::max(std::max(ffn_b, emb_b), shortcut_router_b)));
    const uint64_t normed_b = row_h;

    uint64_t off = 0;
    uint64_t shortcut_abs = 0, router_abs = 0;
    if (expert_overlay) {
        // xs.h hosts the time-sliced mixer/FFN/embedding union at its head and keeps its full expert size.
        const uint64_t xsh_b = T * (uint64_t)TOPK * IDIM * 4ull;
        const uint64_t need = union_bytes + al(normed_b);
        off = al(std::max(xsh_b, need));
        l.xs_h = 0;
        l.union_base = 0;
        l.union_bytes = union_bytes;
        l.normed = union_bytes;
        shortcut_abs = 0;
        router_abs = al(shortcut_b);
    } else {
        l.union_base = 0;
        l.union_bytes = union_bytes;
        off = union_bytes;
        l.normed = off; off += al(normed_b);
        shortcut_abs = off; off += al(shortcut_b);
        router_abs = off; off += al(router_b);
        // xs.h is allocated with the other expert scratch below.
    }
    auto U = [&](uint64_t local) { return l.union_base + local; };
    l.gdp_fused = U(off_fused);
    l.gdp_q = U(off_gq);
    l.gdp_k = U(off_gk);
    l.gdp_v = U(off_gv);
    l.gdp_qc = U(qc_off);
    l.gdp_kc = U(kc_off);
    l.gdp_vc = U(vc_off);
    l.gdp_gate = U(off_ggate);
    l.gdp_decay = U(off_gdecay);
    l.gdp_beta = U(off_gbeta);
    l.gdp_o = U(off_go);
    l.gdp_onorm = U(off_gonorm);
    l.dsa_q = U(off_dsaq);
    l.dsa_k = U(off_dsak);
    l.dsa_v = U(off_dsav);
    l.kq = kv_q8 ? U(off_kq) : 0;
    l.vq = kv_q8 ? U(off_vq) : 0;
    l.dsa_o = U(off_dsao);
    l.idx_qin = U(off_idxqin);
    l.idx_q = U(off_idxq);
    l.idx_k = U(off_idxk);
    l.idx_kn = U(off_idxkn);
    l.idx_w = U(off_idxw);
    l.idx_topk = U(off_idxtopk);
    l.split_o = U(off_split_o);
    l.split_ml = U(off_split_ml);
    l.dense_inter = U(0);
    l.shared_inter = U(0);
    l.emb_raw = U(0);
    l.emb = U(al(row_emb));
    l.mixer = l.normed;
    l.ffn_in = l.normed;
    l.ffn_out = l.normed;
    l.shortcut = shortcut_abs;
    l.router = router_abs;

    // ---- always-live per-row buffers and expert scratch ----
    auto next = [&](uint64_t bytes) { const uint64_t o = al(off); off = o + bytes; return o; };
    l.streams = next(T * (uint64_t)R * H * 4ull);
    l.shared_out = next(row_h);
    l.routed_out = next(row_h);
    l.topk_ids = next(T * (uint64_t)TOPK * 4ull);
    l.topk_wts = next(T * (uint64_t)TOPK * 4ull);
    l.latent = next(row_lat);
    l.zroute = next(row_lat);
    l.znorm = next(row_lat);
    l.final_h = next(row_h);
    l.pairs = next(T * (uint64_t)TOPK * 4ull);
    if (!expert_overlay) l.xs_h = next(T * (uint64_t)TOPK * IDIM * 4ull);
    l.xs_y = next(T * (uint64_t)TOPK * LAT * 4ull);
    l.xs_aq = next(T * (uint64_t)TOPK * EXPERT_AQ_COLS);
    l.xs_as = next(T * (uint64_t)TOPK * EXPERT_AS_COLS * 4ull);
    l.total = al(off);
    return l;
}

// Indexer score rows needed for one tile: pp_begin can borrow a prefill chunk larger than Tmax
// (for Tmax > 8), and the indexer loop processes chunks of up to IDX_TILE queries.
static int shared_idx_score_rows(int tmax, int pp_max) {
    int rows = std::min(tmax, IDX_TILE);
    if (tmax > 8 && pp_max > tmax) rows = std::min(IDX_TILE, std::max(tmax, pp_max));
    return rows;
}

static SharedScratchLayout shared_scratch_layout(int tmax, int max_ctx, int wy_sub_tokens, uint64_t wscratch_elems,
                                                 bool wscratch_on, bool share_xs_wscratch, int pp_max,
                                                 bool include_xs_a) {
    SharedScratchLayout l;
    const uint64_t T = (uint64_t)std::max(tmax, 0);
    const uint64_t C = (uint64_t)std::max(max_ctx, 0);
    l.xs_a = T * (uint64_t)TOPK * (uint64_t)IDIM * 4ull;
    l.xs_a_included = include_xs_a;
    l.gdp_wy = (uint64_t)nc_gdp_wy_workspace_bytes(wy_sub_tokens, GDP_HEADS);
    l.idx_scores = (uint64_t)shared_idx_score_rows(tmax, pp_max) * C * 4ull;
    // Deterministic DSA top-k scratch: fixed kNcDsaTopkScratchWords uint32 words (9280 B) for the
    // multi-block long single-row path (2048-bin histogram + state + 2 x 128 per-block counters).
    l.idx_topk = (uint64_t)kNcDsaTopkScratchWords * 4ull;
    l.wscratch = wscratch_on ? wscratch_elems * 2ull : 0ull;
    l.idx_topk_off = align_up_256(l.idx_scores);
    uint64_t main_bytes = std::max(l.gdp_wy, std::max(l.idx_scores, l.idx_topk_off + l.idx_topk));
    if (include_xs_a) main_bytes = std::max(main_bytes, l.xs_a);
    if (share_xs_wscratch) {
        l.wscratch_off = 0;
        l.total = std::max(main_bytes, l.wscratch);
    } else {
        l.wscratch_off = align_up_256(main_bytes);
        l.total = l.wscratch_off + l.wscratch;
    }
    return l;
}

// A trunk linear [N,K]: packed S5_K/S6_K superblocks kept as stored, int8 + per-64 float scale (S8_K re-laid out on
// the GPU), or plain BF16.
struct QLin {
    enum Kind : uint8_t { Q_BF16 = 0, Q_INT8 = 1, Q_PACKED = 2 };
    int N = 0, K = 0;
    Kind kind = Q_BF16;
    bool fwht = false;
    int code = 0;                 // raw codec id for Q_PACKED (C_S5_K / C_S6_K)
    int8_t* q = nullptr;
    float* sc = nullptr;
    bf16* bf = nullptr;
    const uint8_t* raw = nullptr; // packed superblocks on the GPU
    size_t raw_bytes = 0;
};

struct Gdp {
    QLin w_in, wo;
    bf16 *w_decay_bf = nullptr, *w_beta_bf = nullptr;  // split BF16 decay/beta (legacy packs keep them in w_in)
    bool split_decay = false;
    bf16 *conv_w = nullptr, *o_norm = nullptr;
    float *A_log = nullptr, *dt_bias = nullptr;
    bf16 *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    float* ssm = nullptr;
};
struct Dsa {
    QLin wq, wo;
    bf16 *wk = nullptr, *wv = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    void *kc = nullptr, *vc = nullptr, *ikc = nullptr;  // offload: kc/vc are the recent ring cache, ikc full VRAM or recent ring
    uint8_t *h_k = nullptr, *h_v = nullptr;             // pinned mapped host history [max_ctx, row_bytes]
    uint8_t *d_hk = nullptr, *d_hv = nullptr;           // device pointers to the mapped history for the gather kernel
    size_t cache_low = 0, cache_high = 0;               // valid contiguous ring window [cache_low, cache_high)
    uint8_t *h_ik = nullptr, *d_hik = nullptr;          // indexer key history in pinned mapped host RAM [max_ctx, idx_row]
    size_t idx_cache_low = 0, idx_cache_high = 0;       // valid contiguous indexer ring window [idx_cache_low, idx_cache_high)
    int dsa_idx = 0;                                     // index among DSA layers (NCX_QCHECK shadow buffers)
};
struct Layer {
    int lid = 0, mixer = 0 /*0 none,1 gdp,2 dsa*/, ffn = 0 /*0 none,1 dense,2 moe*/, moe_slot = -1;
    bf16* attn_norm = nullptr;
    float *a_read = nullptr, *a_write = nullptr, *a_ret = nullptr;
    Gdp gdp;
    Dsa dsa;
    std::vector<std::pair<const void*, size_t>> pf;  // sp-trunk: weight ranges that the L2 warm-up of the previous layer reads
    bf16* ffn_norm = nullptr;
    float *f_read = nullptr, *f_write = nullptr, *f_ret = nullptr;
    QLin d_w1, d_w2;
    float* sc_read = nullptr;
    bf16* sc_norm = nullptr;
    bf16* gate = nullptr;
    float* router_bias = nullptr;
    bf16 *down = nullptr, *up = nullptr;
    QLin sh_w1, sh_w2;
};

// routed-expert storage: either every slab resident in one exact copy of Section 4 (FULL), or a slot pool in VRAM
// fed from pinned host RAM / ordinary pageable host RAM / the mmap'd pack (POOL) with a non-evicting scratch region for prefill batches
static constexpr uint32_t kW1MxData = 4096u * 384u;
static constexpr uint32_t kW1R1d2Bytes = 4096u * 8u;
static constexpr uint32_t kW1MxBytes = 4096u * (384u + 24u);
static constexpr uint32_t kW1R1d2W2Off = kW1MxData + kW1R1d2Bytes;
static constexpr uint32_t kW2MxData = 768u * 2048u;
static constexpr uint32_t kW2MxScales = 768u * 128u;
static constexpr uint32_t kW2MxBytes = kW2MxData + kW2MxScales;
static constexpr uint32_t kW2R1d2FixedBytes = 4u + 768u + 768u * 32u;
static constexpr uint32_t kW2R1d2MaxBytes = kW2R1d2FixedBytes + 4u * kW2MxScales;
static_assert(kW2MxBytes == kW1MxBytes, "both MXFP4 expert matrices expand to the same slot size");
static inline uint32_t gpu_slab_bytes(const ncx::Expert& x) {
    const uint32_t w1 = x.c1 == ncx::C_MXFP4_R1D2 ? kW1MxBytes : x.w2off;
    const uint32_t w2 = x.c2 == ncx::C_MXFP4_W2_R1D2 ? kW2MxBytes : (x.bytes - x.w2off);
    return w1 + w2;
}

// Mirror super_alloc(): largest S in [2, 8] whose borrowed row-scratch footprint fits the tail of the
// planned hot slots. Used by plan --gpu-actual diagnostics (NCX_PLAN_DETAIL).
static int plan_max_super_s(const ncx::Pack& pack, int nhot, int nscratch, int T) {
    if (T <= 8 || nhot <= 0 || nscratch < 1) return 0;
    std::vector<int> order(pack.experts.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    std::vector<uint64_t> hot_off;
    hot_off.reserve((size_t)nhot);
    uint64_t off = 0;
    for (int i = 0; i < nhot && i < (int)order.size(); ++i) {
        hot_off.push_back(off);
        off += gpu_slab_bytes(pack.experts[(size_t)order[(size_t)i]]);
    }
    if ((int)hot_off.size() != nhot || nhot == 0) return 0;
    const uint64_t hot_end = off;
    auto al = [](uint64_t b) { return (b + 255ull) & ~255ull; };
    const uint64_t P = (uint64_t)T * TOPK;
    int best = 0;
    for (int S = 2; S <= 8; ++S) {
        const uint64_t b_streams = al((uint64_t)(S - 1) * T * R * H * 4ull);
        const uint64_t b_latent = al((uint64_t)(S - 1) * T * LAT * 2ull);
        const uint64_t b_y = al((uint64_t)(S - 1) * P * LAT * 4ull);
        const uint64_t b_ids = al((uint64_t)S * P * 4ull);
        const uint64_t b_wts = al((uint64_t)S * P * 4ull);
        const uint64_t b_final = al((uint64_t)S * T * H * 2ull);
        if (b_y < b_final) continue;
        const uint64_t need = b_streams + b_latent + b_y + b_ids + b_wts;
        int k = nhot - 1;
        while (k > 0 && hot_end - al(hot_off[(size_t)k]) < need) --k;
        const uint64_t start = al(hot_off[(size_t)k]);
        if (hot_end - start >= need) best = S;
    }
    return best;
}

struct Tier {
    bool full = true;
    uint8_t* d_pool = nullptr;
    size_t slot_bytes = 0;
    int nslots = 0, nscratch = 0, nhot = 0;  // slots [0,nhot) exact-size hot slots, [nhot,nslots) uniform scratch slots
    std::vector<size_t> slot_off;   // slot -> byte offset in d_pool
    std::vector<uint32_t> slot_cap;  // slot -> capacity in bytes
    std::vector<int> slot_g;      // slot -> global expert (-1 free)
    std::vector<int> res;         // global expert -> slot (-1 not resident)
    std::vector<uint64_t> last;   // slot -> last use clock
    uint64_t clock = 1;
    uint8_t* h_pin = nullptr;     // pinned copy of the hottest non-VRAM slabs
    std::vector<int64_t> pin_off; // global expert -> offset in h_pin (-1 not pinned)
    uint64_t pin_bytes = 0;
    std::unique_ptr<uint8_t[]> h_pageable;      // stable ordinary pageable slabs; never resized/reset while CPU jobs can refer to them
    std::vector<int64_t> pageable_off;          // global expert -> offset in h_pageable (-1 not pageable)
    uint64_t pageable_bytes = 0;
    uint64_t hits = 0, misses = 0, fetch_bytes = 0, ssd_reads = 0, scratch_fetch = 0, cpu_expert_calls = 0;
    // ssd_reads counts logical PACK slab accesses (may hit the page cache); actual storage I/O is sampled separately from /proc/self/io.
    uint64_t pack_bytes = 0;                    // logical bytes of PACK slabs requested by CPU or GPU paths
    uint64_t stage_copies = 0, stage_waits = 0; // pinned staging ring H2D copies and host waits on event reuse
    uint64_t readahead_jobs = 0, readahead_bytes = 0, readahead_fallbacks = 0;
    uint64_t pin_alloc_failures = 0, pin_alloc_attempts = 0;
    uint64_t pageable_alloc_failures = 0, pageable_alloc_attempts = 0;
    uint64_t gpu_loads_pinned = 0, gpu_loads_pageable = 0, gpu_loads_pack = 0;
    uint64_t gpu_bytes_pinned = 0, gpu_bytes_pageable = 0, gpu_bytes_pack = 0;
    uint64_t cpu_calls_pinned = 0, cpu_calls_pageable = 0, cpu_calls_pack = 0;
    uint64_t startup_pack_accesses = 0, startup_pack_bytes = 0;
    // Async promotion / concurrent CPU / fallback diagnostics (NCX_PROF and bench).
    uint64_t evictions = 0;
    uint64_t promo_submitted = 0, promo_completed = 0, promo_skipped = 0;
    uint64_t promo_skip_heat = 0, promo_skip_margin = 0, promo_skip_noslot = 0, promo_skip_budget = 0;
    uint64_t promo_bytes = 0, promo_events = 0, promo_waits = 0;
    uint64_t cpu_batches = 0, cpu_jobs = 0, cpu_overflow = 0;
    uint64_t scratch_groups = 0, tmp_scratch_experts = 0;
    double cpu_wait_s = 0, cpu_batch_s = 0;
    std::vector<float> heat;        // decayed use count per expert (seeded from the pack prior): admission / async promotion
    std::vector<uint8_t> miss_heat;  // consecutive CPU-served misses per expert (promotion into VRAM at cpu_admit / async promotion)
    static constexpr int NSTAGE = ncx::rambudget::StagingRingState::kSlots;  // pinned staging ring for pageable-RAM and PACK slabs
    uint8_t* h_stage = nullptr;
    uint64_t* d_r1d2_stage[2] = {nullptr, nullptr};  // 32 KiB per stream (st vs copy stream) for W1 MXFP4_R1D2 unpack
    uint8_t* d_w2_r1d2_stage[2] = {nullptr, nullptr};  // W2 MXFP4_W2_R1D2 compressed scale blob per stream
    bool stage_unavailable = false;   // allocation/setup failed or host budget disallowed: synchronous source-home copies
    cudaEvent_t stage_ev[NSTAGE] = {};
    ncx::rambudget::StagingRingState stage_ring;
};

// Host-side readahead pool for prefill expert copies: pageable memcpy / PACK pread jobs fill pinned
// staging slots ahead of their in-order H2D enqueue on the copy stream.
class PPReadPool {
public:
    struct Job {
        const ncx::Pack* pack = nullptr;  // non-null: pread; null: memcpy from src
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        uint64_t off = 0;
        size_t bytes = 0;
        int home = 0, slot = 0, stage = 0, g = -1;
        bool done = false, ok = false;
    };
    explicit PPReadPool(int workers) {
        const int n = std::max(1, workers);
        workers_.reserve((size_t)n);
        try {
            for (int i = 0; i < n; ++i) workers_.emplace_back([this] { run(); });
        } catch (...) {
            { std::lock_guard<std::mutex> lock(mu_); stopping_ = true; }
            work_cv_.notify_all();
            for (auto& t : workers_) if (t.joinable()) t.join();
            throw;
        }
    }
    ~PPReadPool() {
        { std::lock_guard<std::mutex> lock(mu_); stopping_ = true; }
        work_cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    PPReadPool(const PPReadPool&) = delete;
    PPReadPool& operator=(const PPReadPool&) = delete;
    void submit(Job* j) {
        { std::lock_guard<std::mutex> lock(mu_); queue_.push_back(j); }
        work_cv_.notify_one();
    }
    bool wait(Job* j) {
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [&] { return j->done; });
        return j->ok;
    }
private:
    void run() {
        for (;;) {
            Job* j = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu_);
                work_cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty()) { if (stopping_) return; continue; }
                j = queue_.front();
                queue_.pop_front();
            }
            const bool ok = j->pack ? j->pack->pread_all(j->dst, j->off, j->bytes)
                                    : (std::memcpy(j->dst, j->src, j->bytes), true);
            {
                std::lock_guard<std::mutex> lock(mu_);
                j->ok = ok;
                j->done = true;
            }
            done_cv_.notify_one();
        }
    }
    std::mutex mu_;
    std::condition_variable work_cv_, done_cv_;
    std::deque<Job*> queue_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

struct Engine;
static Engine* g_prof_engine = nullptr;
struct Engine {
    ncx::Pack pack;
    int max_ctx = 8192, Tmax = 512;
    ncx::KvArena kv_arena;      // elastic KV (NCX_ELASTIC_KV=1): mapped as the context grows, unmapped by reset()
    bool kv_elastic = false;
    size_t kv_logged = 0;
    // POOL mode with elastic KV: the expert pool is VMM-backed so KV growth unmaps pool tail chunks (and reset() maps them back).
    strata::nemochonk::NcVmmRange pool_vmm;
    bool pool_vmm_active = false;
    size_t pool_base_bytes = 0, pool_kv_borrowed = 0;
    uint64_t kv_elastic_baseline = 0;  // initial KV mapping reserved up front (pool was sized below it)
    std::vector<size_t> pool_base_off;
    std::vector<uint32_t> pool_base_cap;
    int pool_base_nhot = 0, pool_base_nscratch = 0;
    // BF16 KV offload (NCX_KV_OFFLOAD=1): full K/V history stays in pinned mapped host RAM; each DSA layer keeps
    // a bounded ring cache in VRAM plus double-buffered dense gather work buffers for selected sparse positions.
    KvOffloadConfig kvoff;
    bool idx_offload = false;             // NCX_IDX_OFFLOAD=1: BF16 indexer keys half-resident (VRAM ring + host history)
    int idx_cache_tokens = 0;             // NCX_IDX_CACHE_TOKENS (0 = no ring, current chunk only in VRAM)
    int kv_work_rows_requested = kKvWorkRowsMax;
    KvWorkLayout kv_work;                 // effective Ucap + placement chosen from the shared scratch arena
    bool kv_stats_requested = false;      // bench decode reports need the KV counters even without NCX_PROF
    bool kv_stats_enabled = false;        // counters/atomics/timers only when a diagnostic or VERIFY needs them
    NcKvType idx_type = NcKvType::BF16;  // NCX_IDX_TYPE=bf16|q8_0: indexer key cache precision
    NcKvType kv_type = NcKvType::BF16;   // NCX_KV_TYPE=bf16|q8_0: offload KV storage precision
    // NCX_QCHECK=1 diagnostics: keep the BF16 reference forward and run the INT8 operator variants on the same activations.
    bool qcheck = false;
    std::vector<uint8_t*> qc_kv_k, qc_kv_v, qc_ikc;  // per DSA layer shadow Q8 KV / indexer caches [max_ctx]
    int32_t* d_qc_topk = nullptr;                    // [Tmax, DSA_TOPK] INT8 indexer selection
    bf16* d_qc_o_var = nullptr;                      // [Tmax, ATT_HEADS, ATT_HD] variant attention output
    bf16 *d_qc_work_k = nullptr, *d_qc_work_v = nullptr;  // [kKvWorkRowsQc, ATT_HD] BF16 work rows for the Q8 gather path
    int32_t* d_qc_pos = nullptr;                     // [kKvWorkRowsQc] gathered token positions
    int32_t* d_qc_local = nullptr;                   // [kKvQueryGroup * DSA_TOPK] local remap
    double* d_qc_metrics = nullptr;                  // [ndsa][3 combos][3] sum_ref2, sum_var2, sum_ref_var
    unsigned long long* d_qc_topk_stats = nullptr;   // [ndsa][2] matched entries, rows
    struct KvSlot {
        bf16 *k = nullptr, *v = nullptr;
        int32_t *uniq = nullptr, *local = nullptr;
        cudaEvent_t ev_meta = nullptr, ev_gather = nullptr, ev_attn = nullptr;
        bool used = false, meta_used = false;
    } kv_slot[2];
    int kv_slot_cursor = 0;
    int32_t* h_kv_topk = nullptr;          // pinned D2H staging for Tmax top-k rows: Tmax * DSA_TOPK ints
    int32_t* h_kv_uniq[2] = {};            // pinned H2D metadata staging (double buffered)
    int32_t* h_kv_local[2] = {};
    std::vector<int32_t> kv_pos_map;       // pageable [max_ctx], touched entries reset after each subgroup
    bool kv_verify = false;                // NCX_KV_VERIFY=1: compare every gathered row to canonical storage
    unsigned long long* d_kv_stats = nullptr;  // [0..3] rows by source, [4..6] value verify, [7..8] remap verify
    unsigned long long h_kv_stats[kKvStats] = {};
    cudaStream_t stkv = nullptr;           // separate KV copy/gather stream
    cudaEvent_t ev_kv_ready = nullptr;     // current layer K/V + top-k ready on st
    cudaEvent_t ev_kv_time0 = nullptr;     // timing bracket around prefill top-k D2H
    cudaEvent_t ev_kv_hostsync = nullptr;  // prefill top-k D2H staging done on st (timing event)
    cudaEvent_t ev_kv_tail = nullptr;      // host append + ring update done on stkv
    // Host RAM budget snapshot: total RAM budget (explicit --ram-gib or auto avail-keep) captured once before
    // offload allocations; expert pinning subtracts the KV host footprint from this base exactly once.
    mutable bool host_snapshot_valid = false;
    mutable ncx::rambudget::HostSample host_snapshot;
    ncx::rambudget::HostBudgetResult host_budget;  // final plan used by setup_experts (startup/diagnostics)
    ncx::rambudget::HostBudgetInputs host_inputs_used;
    bool host_budget_ready = false;
    DiskIoSample load_io_start;
    int serve_max_ckpts = 0;  // serve --max-ckpts when prefix cache is on: live GDP checkpoint reserve
    int planned_nhot = 0;     // predicted VRAM hot slots from the planner, used for the host RAM priority order
    double host_allocated_gib() const;
    // Real offload work counters (used by diagnostics/bench reporting; CPU times are host seconds).
    double kv_cpu_wait_s = 0, kv_cpu_dedup_s = 0, kv_cpu_meta_s = 0, kv_cpu_slot_wait_s = 0;
    double kv_idx_copy_ms = 0;
    uint64_t kv_idx_d2h_bytes = 0, kv_idx_h2d_bytes = 0;
    uint64_t kv_gather_launches = 0, kv_query_groups = 0, kv_group_queries = 0, kv_group_unique_rows = 0, kv_dedup_entries = 0;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;  // second stream of a decode step (ShortcutMoE overlap)
    cudaStream_t st3 = nullptr;  // sp-mega: third stream of a decode window: the latent down projection runs beside the router gate + top-k
    cudaEvent_t ev_da = nullptr, ev_db = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaEvent_t ev_emb_done = nullptr;
    bool emb_inflight = false;
    cublasHandle_t cb = nullptr;
    std::vector<Layer> L;
    QLin lm_head;
    bf16 *final_norm = nullptr, *ones768 = nullptr;
    std::vector<uint8_t> emb_host;
    const ncx::Tensor* embed_t = nullptr;  // embedding rows are decoded on demand (host gather -> GPU decode)
    uint8_t *h_emb_raw = nullptr, *d_emb_raw = nullptr;
    size_t emb_row_bytes = 0;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    Tier tier;
    using TierHome = ncx::rambudget::ExpertHome;
    static constexpr TierHome HOME_PINNED = TierHome::Pinned;
    static constexpr TierHome HOME_PAGEABLE = TierHome::Pageable;
    static constexpr TierHome HOME_PACK = TierHome::Pack;
    TierHome source_home(int g) const {
        return ncx::rambudget::expert_home(g, tier.pin_off, tier.pageable_off);
    }
    bool is_homeless(int g) const {
        return source_home(g) == HOME_PACK;
    }
    bool keep_homeless = false;  // avoid evicting VRAM-only (HOME_PACK) experts while RAM-backed victims exist (#10665)
    ncx::poolpolicy::VictimLru vlru;  // O(1) bucketed LRU for hot-region victim selection (P22)
    void vlru_rebuild() {
        vlru.rebuild(tier.nhot, tier.slot_cap, tier.slot_g, tier.last, [&](int g) { return is_homeless(g); });
    }
    void vlru_touch(int s, int g) {
        vlru.touch(s, g, [&](int gx) { return is_homeless(gx); });
    }
    double vram_cap_gib = 0;        // 0 = whole GPU
    double ram_gib = -1;            // total host RAM budget (experts + KV offload/park/checkpoints/embeddings/CPU); <0 = auto avail-reserve
    int park_mib = 0;               // serve: host RAM reserved for parked conversations (0 = off; requires KV offload)
    float* d_xh = nullptr;          // [8, 12288] activation scratch for the int8 GEMV
    bf16* d_wscratch = nullptr;     // dequant scratch for M > 8
    size_t wscratch_elems = 0;
    ncx::ExpDesc* d_tab = nullptr;  // [512] per-group table in POOL mode
    ncx::ExpDesc* h_tab_ring = nullptr;  // sp-moe: pinned staging rings of the decode-step table / pair list (see pool_group)
    int* h_pairs_ring = nullptr;
    int ring_i = 0;
    cudaEvent_t ring_ev[16] = {};
    bool ring_used[16] = {};
    // sp-moe: per MoE layer table of the experts resident in the pool (base == nullptr: not resident). The decode kernels skip the pairs of absent experts, so the resident
    // experts of a layer are launched right after the router, BEFORE the host has the ids: the host round trip (D2H ids, classify, table / pair copies) is only on the path of the misses.
    ncx::ExpDesc* d_tab_all = nullptr;
    bool spec_on = std::getenv("NCX_SPEC_TAIL") != nullptr && std::atoi(std::getenv("NCX_SPEC_TAIL")) != 0;  // opt-in: queued-ahead routed tail (md5-identical, no measurable gain on a 5090: best runs 233.9 with and without, the step is GPU-throughput bound once the mixer and the experts overlap)
    // sp-moe: NCX_TL=1 timeline of the mixer / routed chains of a decode layer (GPU events: fork, mixer end on the 2nd stream, routed end, layer end)
    bool tl_on = std::getenv("NCX_TL") != nullptr;
    std::vector<cudaEvent_t> tl_ev;
    std::vector<char> tl_rec;
    double tl_acc[4] = {0, 0, 0, 0};
    long tl_n = 0;
    std::vector<ncx::ExpDesc> h_tab_all;
    std::vector<char> tab_dirty;
#if defined(STRATA_USE_HIP)
    // sp-hip 12-19: on the R9700 (Compact, bench 4096 + 128) the early launch costs decode 76.0 -> 27.5 tok/s (gen with short prompts 74 -> 72.7): off by default on HIP, NCX_EARLY=1 turns it on
    bool early_on = std::getenv("NCX_EARLY") != nullptr && std::atoi(std::getenv("NCX_EARLY")) != 0;
#else
    bool early_on = std::getenv("NCX_EARLY") == nullptr || std::atoi(std::getenv("NCX_EARLY")) != 0;
#endif
    bool miss_stc = std::getenv("NCX_MISS_STC") == nullptr || std::atoi(std::getenv("NCX_MISS_STC")) != 0;  // sp-moe: miss copies of the early path go to the copy stream
    void tab_build_layer(int slot) {
        for (int e = 0; e < NEXP; ++e) {
            const size_t g = (size_t)slot * NEXP + e;
            ncx::ExpDesc d = h_tab_meta[g];
            const int r = tier.res[g];
            d.base = (r >= 0 && r < tier.nhot) ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr;
            h_tab_all[g] = d;
        }
    }
    void tab_flush(int slot) {
        if (!d_tab_all || !tab_dirty[(size_t)slot]) return;
        tab_build_layer(slot);
        CK(cudaMemcpyAsync(d_tab_all + (size_t)slot * NEXP, h_tab_all.data() + (size_t)slot * NEXP, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
        tab_dirty[(size_t)slot] = 0;
    }
    int* d_pairs = nullptr;         // pair list scratch
    // ---- sp-pp-pool: prefill with a borrowed big chunk ----
    // A pool-mode card keeps its row scratch (activations, expert intermediates) sized for the decode-time chunk (Tmax). A prompt prefill runs in chunks of pp_max rows instead: the row scratch
    // for that chunk is carved from the tail of the hot expert slots (the coldest ones, evicted for the duration of the prefill), so every expert streamed over PCIe serves pp_max rows,
    // not Tmax. The first decode step (or pp_end) puts the evicted experts back into the very same slots, so decode sees the same pool.
#if defined(STRATA_USE_HIP)
    // measured on NVIDIA pool cards only (sp-pp-pool): the HIP builds keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER=1 ask for it
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 0; }();
#else
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 4096; }();  // 0 / <= Tmax: off
#endif
    bool pp_on = false;
#if defined(STRATA_USE_HIP)
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v != nullptr && std::atoi(v) != 0; }();
#else
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v == nullptr || std::atoi(v) != 0; }();
#endif  // prefill chunks of pool-mode cards: ids to the host before the mixer, copies start behind it
    int pp_T = 0, Tcap = 0;
    std::vector<void*> pp_saved;
    struct PPEvict { int slot; int g; uint64_t last; };
    std::vector<PPEvict> pp_ev;
    uint8_t* pp_arena = nullptr;
    double pp_t_begin = 0, pp_t_end = 0;
    size_t pp_arena_bytes = 0;
    int pp_evicted = 0, pp_old_nslots = 0, pp_old_nscratch = 0;
    size_t pp_fb0 = 0;
    long pp_miss0 = 0;
    // Layer-major multi-chunk prefill: S chunks of super_T tokens run one layer at a time so an expert slab
    // copied for any chunk serves all of them. Chunk 0 uses the ordinary row buffers; chunks 1..S-1 get
    // their cross-layer state (wide streams, latent, expert y) from a tail of the hot pool borrowed for the
    // duration of the prefill (restored by super_free, like pp_end).
    struct SuperChunk {
        float* streams = nullptr;
        __nv_bfloat16* latent = nullptr;
        int32_t* ids = nullptr;
        float* wts = nullptr;
        float* y = nullptr;
    };
    int super_S = 0;          // active layer-major chunks (0 = off)
    int super_T = 0;          // tokens per chunk
    SuperChunk* super_ch = nullptr;       // [super_S]; chunk 0 points at the engine's ordinary buffers
    float* super_streams = nullptr;       // extra streams for chunks 1..S-1 (one block each)
    __nv_bfloat16* super_final_h = nullptr;  // [S*T*H]: logits() rows of the whole super-batch
    float* super_orig_stream0 = nullptr;  // engine pointers saved while the super batch is active
    __nv_bfloat16* super_orig_latent = nullptr;
    int32_t* super_orig_ids = nullptr;
    float* super_orig_wts = nullptr;
    float* super_orig_y = nullptr;
    __nv_bfloat16* super_orig_final_h = nullptr;
    int* h_ids_sup = nullptr;             // pinned host copy of the ids of all chunks
    uint16_t* h_lat_sup = nullptr;        // pinned host latent of all chunks (CPU path)
    float* h_zf_sup = nullptr;            // float latent of all chunks (CPU path)
    std::vector<PPEvict> super_ev;
    template <class F> void row_ptrs(F f) {
        f(d_emb_raw); f(d_streams); f(d_emb); f(d_normed); f(d_shortcut); f(d_mixer); f(d_ffn_in); f(d_ffn_out); f(d_shared_out); f(d_routed_out); f(d_shared_inter); f(d_dense_inter);
        f(d_gdp_fused); f(d_gdp_q); f(d_gdp_k); f(d_gdp_v); f(d_gdp_qc); f(d_gdp_kc); f(d_gdp_vc); f(d_gdp_gate); f(d_gdp_decay); f(d_gdp_beta); f(d_gdp_o); f(d_gdp_onorm);
        f(d_dsa_q); f(d_dsa_k); f(d_dsa_v); f(d_kq); f(d_vq); f(d_dsa_o); f(d_idx_qin); f(d_idx_q); f(d_idx_k); f(d_idx_kn); f(d_idx_w); f(d_idx_topk); f(d_split_o); f(d_split_ml);
        f(d_router); f(d_topk_ids); f(d_topk_wts); f(d_latent); f(d_zroute); f(d_znorm);
        f(xs.h); f(xs.a); f(xs.y); f(xs.aq); f(xs.as); f(d_final_h); f(d_pairs);
    }
    // sp-pp-pool: the borrowed prefill chunk + deferred prefill experts are measured on Ampere / Ada / Blackwell pool cards (5070, 3060); Turing / Volta / Pascal and the rest keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER ask
    bool pp_cls_ok(const char* env) const {
        if (std::getenv(env)) return true;
        return arch.cls == ncx::ArchClass::AMPERE || arch.cls == ncx::ArchClass::ADA || arch.cls == ncx::ArchClass::BW_SMALL || arch.cls == ncx::ArchClass::BW_BIG;
    }
    void alloc_row_scratch(size_t T);
    int pp_begin(int n_tokens, int tmax, int max_forward_tokens = 0);  // returns the chunk size for a prefill of n_tokens rows (Tmax when the borrow is not possible / not useful)
    void pp_end();
    int super_alloc(int S, int T);  // borrow the tail hot slots for S-chunk layer-major prefill; returns the active S (0 = unavailable)
    void super_free();
    void run_moe_super(Layer& l, int S, const int* chunk_T);  // expert phase of one layer over S chunks: each copied expert serves all chunks
    void super_snapshot_gdp();  // enqueue a pinned host copy of the GDP running state before a super-batch
    void super_restore_gdp();   // roll the GDP state back and invalidate the DSA ring windows after a cancelled super-batch
    bool super_prefill = false;  // enabled by the CLI prefill commands and serve in main()
    // `serve` STOP between super-batch layers: abort the partial batch and roll back to the state before it.
    const std::atomic<uint64_t>* super_cancel_source = nullptr;  // serve's stop_for counter (null: no cancellation)
    uint64_t super_cancel_gen = 0;                               // current request number
    uint8_t* super_gdp_save = nullptr;                           // pinned host snapshot [gdp layers][gdp_running_state_layer_bytes()]
    bool last_forward_cancelled = false;                         // forward() rolled back a super-batch due to STOP
    int* h_cpidx_pin = nullptr;     // pinned CPU-expert pair indices (a pageable cudaMemcpyAsync is synchronous on HIP)
    int32_t* h_ids = nullptr;       // pinned [Tmax*10]
    size_t planned_bytes = 0, used_scratch = 0;
    double plan_total_gib = 0;
    bool want_golden = false;
    bool want_tkbench = false;
    // Opt-in Stage 6.2 diagnostics (inactive unless the env vars are set): dump the selected top-k rows
    // of the last NCX_DUMP_TOPK_TAIL positions per golden prompt/layer, and limit golden full-logits output.
    std::string dump_topk_path;
    int dump_topk_tail = 0, dump_topk_prompt = 0, dump_topk_from = 0, dump_topk_to = 0;
    std::vector<ncx::ExpDesc> h_tab_meta;  // per global expert: codecs, flags, w2 offset (base filled per use)
    size_t bytes_trunk = 0, bytes_experts = 0, bytes_state = 0;
    int pos = 0;
    std::string taps_dir;
    std::string calib_out;
    bool calib_trunk = false;
    std::vector<int> calib_layers;
    int calib_max_trunk_rows = 4096;
    std::unordered_map<std::string, int> calib_trunk_written;
    bool calib_error = false;
    bool calib_layer_on(int lid) const {
        if (calib_layers.empty()) return true;
        for (int x : calib_layers) if (x == lid) return true;
        return false;
    }
    void calib_dump_raw(const std::string& name, const void* d_ptr, size_t nbytes, bool is_trunk = false, int nrows = 0);

    // scratch
    float* d_streams = nullptr;
    bf16 *d_emb = nullptr, *d_normed = nullptr, *d_shortcut = nullptr, *d_mixer = nullptr, *d_ffn_in = nullptr, *d_ffn_out = nullptr,
         *d_shared_out = nullptr, *d_routed_out = nullptr, *d_shared_inter = nullptr, *d_dense_inter = nullptr;
    bf16 *d_gdp_fused = nullptr, *d_gdp_q = nullptr, *d_gdp_k = nullptr, *d_gdp_v = nullptr, *d_gdp_qc = nullptr, *d_gdp_kc = nullptr,
         *d_gdp_vc = nullptr, *d_gdp_gate = nullptr, *d_gdp_decay = nullptr, *d_gdp_beta = nullptr, *d_gdp_o = nullptr, *d_gdp_onorm = nullptr;
    void* d_gdp_wy = nullptr;        // shared scratch arena, offset 0
    uint8_t* d_shared_scratch = nullptr;  // xs.a / d_gdp_wy / d_idx_scores / d_wscratch (+ idx topk scratch)
    uint8_t* d_trunk_arena = nullptr;     // persistent trunk weights, 256-byte aligned
    size_t trunk_arena_bytes = 0, trunk_arena_used = 0;
    uint64_t trunk_arena_request = 0;     // planner estimate (256-byte aligned sum), set by build_mem_estimate
    // sp-pp-trunk: tokens per WY-prefill call. The call costs ~0.15 ms of mostly launch / latency per 32-token chunk batch, so a 64-token workspace made a
    // 2048-token chunk 32 calls per GDP layer (20% of the 4090 prefill); a bigger workspace (9.3 MB per 32 tokens) cuts the calls. NCX_WY_SUB=<tokens> overrides.
    int wy_sub() const {
        static const int cap = std::getenv("NCX_WY_SUB") ? std::atoi(std::getenv("NCX_WY_SUB")) : 512;
        const int t = ((std::max(Tmax, 1) + 31) / 32) * 32;
        return std::max(64, std::min(t, ((cap + 31) / 32) * 32));
    }
    size_t gdp_wy_bytes = 0;
    bf16 *d_dsa_q = nullptr, *d_dsa_k = nullptr, *d_dsa_v = nullptr, *d_dsa_o = nullptr, *d_idx_qin = nullptr, *d_idx_q = nullptr,
         *d_idx_k = nullptr, *d_idx_kn = nullptr, *d_idx_w = nullptr;
    uint8_t *d_kq = nullptr, *d_vq = nullptr;  // Q8_0 current-chunk KV (offload kv_type=q8_0)
    float *d_idx_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    uint32_t* d_idx_topk_scratch = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_router = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    bf16 *d_latent = nullptr, *d_zroute = nullptr, *d_znorm = nullptr;
    ncx::ExpertScratch xs;
    bf16* d_final_h = nullptr;
    float* d_logits = nullptr;
    int logit_rows = 0;
    void* d_tkflush = nullptr;        // 512 MiB L2-flush buffer of tkbench, allocated before the expert pool

    // ---- optional per-phase GPU timing (NCX_PROF=1): begin/end CUDA event spans on the executing stream
    bool use_graph = std::getenv("NCX_NO_GRAPH") == nullptr;
    bool use_fused = std::getenv("NCX_NO_FUSED") == nullptr;
    bool use_pp = false;  // sp-pp-trunk: INT8 tensor-core prefill GEMM for the S8_K trunk (M >= 32 rows); NCX_PP_TRUNK=0 = the dequant + cuBLAS path
    bool has_int8_trunk = false;  // any S8_K trunk linear loaded on the int8 path (PP workspace is only needed then)
    // CPU compute of pool misses (decode): threads (-1 auto, 0 off), promotion threshold, host buffers
    // decode copy overlap (Ampere class and any pool run): the routed branch is split around the mixer + shared expert so the PCIe copies of the missed experts run on a second stream while the mixer computes
    bool pool_overlap = std::getenv("NCX_POOL_OVERLAP") == nullptr || std::atoi(std::getenv("NCX_POOL_OVERLAP")) != 0;
    bool pool_heat = std::getenv("NCX_POOL_HEAT") != nullptr && std::atoi(std::getenv("NCX_POOL_HEAT")) != 0;  // opt-in heat-density bypass for GPU-copied misses
    // Concurrent CPU miss compute + async background VRAM promotion (upstream 284a85a82): default on.
    // Excluding NCX_CPU_ADMIT keeps the legacy threshold promotion path reachable for compatibility/A-B.
    bool async_promo = true;
    int heat_rows = 0;
    int cpu_max_pinned = 0, cpu_max_pageable = 4, promo_budget = 2;
    float admit_margin = ncx::poolpolicy::kAdmitMargin;
    std::vector<cudaEvent_t> ev_promo;
    ncx::poolpolicy::PromoPendingState promo_pending;
    std::vector<uint64_t> slot_promo_gen;
    uint64_t promo_gen = 1;
    bool pool_fuse = std::getenv("NCX_POOL_FUSE") == nullptr || std::atoi(std::getenv("NCX_POOL_FUSE")) != 0;
    cudaStream_t stc = nullptr;
    cudaEvent_t ev_copy = nullptr, ev_ids = nullptr;
    cudaEvent_t ev_cp[2] = {}, ev_comp[2] = {};  // prefill pipeline: copy of group i+1 overlaps the compute of group i
    struct PoolPending {
        std::vector<std::vector<int>> by_e;
        std::vector<int> touched, grp, cpair, res_list, tmp_scratch, seq, cpu_list;
        std::vector<ncx::NcxCpuExpertJob> cjobs;
        int base_g = 0;
        double cpu_submit_s = 0;
        bool active = false, early = false, redo = false, seq_scratch = false;
    } pp;
    std::unique_ptr<ncx::NcxCpuExpertPool> cpool;
    // two-GPU expert parallelism (ncx_peer): peer_dev >= 0 splits the routed experts over device 0 and peer_dev
    std::unique_ptr<ncx::PeerExperts> peer;
    int peer_dev = -1;
    bool peer_staged = false;
    double peer_share0 = -1, vram_cap1_gib = 0;
    void setup_experts_peer();
    int cpu_threads = -1, cpu_admit = 3;
    double link_gbs = 0;  // measured pinned H2D bandwidth at load (CPU-expert policy, nc-vast)
    double cpu_calib_ratio = std::getenv("NCX_CPU_CALIB_RATIO") ? std::atof(std::getenv("NCX_CPU_CALIB_RATIO")) : 1.0;
    bool cpu_calib = false;  // sp-itl: fast link, CPU experts kept only if the timed CPU path beats the copy path
    std::vector<uint16_t> h_lat;
    std::vector<float> h_zf, h_ycpu;
    uint16_t* h_lat_pin = nullptr;   // optional dedicated pinned staging (pageable vector is the fallback)
    float* h_ycpu_pin = nullptr;
    uint16_t* h_lat_data() { return h_lat_pin ? h_lat_pin : h_lat.data(); }
    float* h_ycpu_data() { return h_ycpu_pin ? h_ycpu_pin : h_ycpu.data(); }
    float* d_ycpu = nullptr;
    float* h_ycpu_m = nullptr;   // sp-moe: mapped pinned CPU-expert output / pair index of decode steps (T <= 6), read by the scatter kernel in place
    float* d_ycpu_m = nullptr;
    int* h_cpidx_m = nullptr;
    int* d_cpidx_m = nullptr;
    bool cpu_mapped = std::getenv("NCX_CPU_MAPPED") == nullptr || std::atoi(std::getenv("NCX_CPU_MAPPED")) != 0;
    int* d_cpidx = nullptr;
    ncx::ArchInfo arch;
    ncx::ArchConfig acfg;
    bool arch_ready = false;
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> seg_graphs;
    int32_t* d_amax_id = nullptr;
    float* d_amax_val = nullptr;
    void* d_cublas_ws = nullptr;
    int argmax_row0(bool* valid = nullptr) {
        // nc_argmax_f32 ignores NaN/Inf and leaves d_amax_val at -inf when no finite logit
        // exists.  Serve passes `valid` to turn that into its non-finite-logits diagnostic.
        nc_argmax_f32(d_logits, VOCAB, d_amax_id, d_amax_val, st);
        int32_t r = 0;
        float v = 0.f;
        CK(cudaMemcpyAsync(&r, d_amax_id, 4, cudaMemcpyDeviceToHost, st));
        if (valid) CK(cudaMemcpyAsync(&v, d_amax_val, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (valid) {
            *valid = std::isfinite(v);
            if (!*valid) return -1;
        }
        return (int)r;
    }
    bool err_trace = std::getenv("NCX_ERR_TRACE") != nullptr;
    void err_mark(const char* tag) {
        if (!err_trace) return;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) std::fprintf(stderr, "[ncx] runtime error before mark '%s' (pos %d): %s\n", tag, pos, cudaGetErrorString(e));
    }
    // decode diagnostics (NCX_PROF): decode-window sharing stats and pool layer sync/host times
    long w_pairs = 0, w_uniq = 0;
    double ht_sync = 0, ht_host = 0;
    long ht_n = 0;
    bool prof = false;
    bool prof_active = false;
    bool prof_full_frame = false;  // T > 8 prefill chunk: per-chunk JSON row; T <= 8 decode-like: accumulated summary
    cudaEvent_t prof_ref = nullptr;
    std::vector<cudaEvent_t> prof_events;
    size_t prof_used = 0;
    struct ProfOpen { int tag; size_t ev; };
    struct ProfSpanRec { int tag; uint8_t stream; size_t begin_ev, end_ev; };
    struct ProfSnap {
        double host_s = 0;
        uint64_t hits = 0, misses = 0, fetch_bytes = 0, cpu_calls = 0, scratch_fetch = 0;
        uint64_t evictions = 0, promo_submitted = 0, promo_completed = 0, promo_skipped = 0, promo_pending = 0;
        uint64_t promo_skip_heat = 0, promo_skip_margin = 0, promo_skip_noslot = 0, promo_skip_budget = 0;
        uint64_t promo_bytes = 0, promo_events = 0, promo_waits = 0;
        uint64_t pack_accesses = 0, pack_bytes = 0, stage_copies = 0, stage_waits = 0, readahead_jobs = 0;
        uint64_t gpu_loads_pinned = 0, gpu_loads_pageable = 0, gpu_loads_pack = 0;
        uint64_t cpu_calls_pinned = 0, cpu_calls_pageable = 0, cpu_calls_pack = 0;
        uint64_t pin_failures = 0, pageable_failures = 0;
        uint64_t cpu_batches = 0, cpu_jobs = 0, cpu_overflow = 0, scratch_groups = 0, tmp_scratch_experts = 0;
        double cpu_wait_s = 0, cpu_batch_s = 0;
        double cpu_dedup = 0, cpu_meta = 0, cpu_slot_wait = 0, cpu_wait = 0, idx_copy_ms = 0;
        double d2h_bytes = 0, h2d_bytes = 0;
        uint64_t gathers = 0, groups = 0, group_queries = 0, group_unique = 0, dedup_entries = 0;
        unsigned long long kv_stats[kKvStats] = {};
    };
    using ProfInterval = std::pair<double, double>;
    struct ProfPromoSpan { cudaEvent_t begin = nullptr; cudaEvent_t end = nullptr; uint64_t issue_frame = 0; };
    struct ProfDecodeFrame {
        uint64_t id = 0;
        double start_ms = 0.0, end_ms = 0.0;  // absolute profiler timeline (ms since prof_origin)
        std::vector<ProfInterval> active;     // absolute non-wait GPU intervals (spans + promotion overlap)
    };
    std::vector<ProfPromoSpan> prof_promo_spans;
    std::deque<ProfDecodeFrame> prof_decode_frames;
    cudaEvent_t prof_origin = nullptr;
    cudaEvent_t prof_frame_end = nullptr;
    bool prof_origin_ready = false;
    uint64_t prof_frame_id = 0;
    uint64_t prof_current_frame = 0;
    ProfSnap prof_before;
    ProfSnap prof_dec_prev;
    bool prof_dec_started = false;
    std::vector<ProfOpen> prof_open[3];
    std::vector<ProfSpanRec> prof_spans;
    double prof_decode_stage[3][PT_COUNT] = {};
    double prof_decode_active_ms = 0.0;   // union of non-wait spans across streams
    uint64_t prof_decode_tokens = 0;
    cudaStream_t prof_stream(int sid) const { return sid == 0 ? st : (sid == 1 ? stkv : stc); }
    ProfSnap prof_snapshot() const {
        ProfSnap p;
        p.hits = tier.hits; p.misses = tier.misses; p.fetch_bytes = tier.fetch_bytes;
        p.cpu_calls = tier.cpu_expert_calls; p.scratch_fetch = tier.scratch_fetch;
        p.evictions = tier.evictions;
        p.promo_submitted = tier.promo_submitted; p.promo_completed = tier.promo_completed;
        p.promo_skipped = tier.promo_skipped; p.promo_pending = (uint64_t)promo_pending.pending_experts();
        p.promo_skip_heat = tier.promo_skip_heat; p.promo_skip_margin = tier.promo_skip_margin;
        p.promo_skip_noslot = tier.promo_skip_noslot; p.promo_skip_budget = tier.promo_skip_budget;
        p.promo_bytes = tier.promo_bytes; p.promo_events = tier.promo_events; p.promo_waits = tier.promo_waits;
        p.pack_accesses = tier.ssd_reads; p.pack_bytes = tier.pack_bytes;
        p.stage_copies = tier.stage_copies; p.stage_waits = tier.stage_waits; p.readahead_jobs = tier.readahead_jobs;
        p.gpu_loads_pinned = tier.gpu_loads_pinned; p.gpu_loads_pageable = tier.gpu_loads_pageable; p.gpu_loads_pack = tier.gpu_loads_pack;
        p.cpu_calls_pinned = tier.cpu_calls_pinned; p.cpu_calls_pageable = tier.cpu_calls_pageable; p.cpu_calls_pack = tier.cpu_calls_pack;
        p.pin_failures = tier.pin_alloc_failures; p.pageable_failures = tier.pageable_alloc_failures;
        p.cpu_batches = tier.cpu_batches; p.cpu_jobs = tier.cpu_jobs; p.cpu_overflow = tier.cpu_overflow;
        p.scratch_groups = tier.scratch_groups; p.tmp_scratch_experts = tier.tmp_scratch_experts;
        p.cpu_wait_s = tier.cpu_wait_s; p.cpu_batch_s = tier.cpu_batch_s;
        p.cpu_dedup = kv_cpu_dedup_s; p.cpu_meta = kv_cpu_meta_s; p.cpu_slot_wait = kv_cpu_slot_wait_s;
        p.cpu_wait = kv_cpu_wait_s; p.idx_copy_ms = kv_idx_copy_ms;
        p.d2h_bytes = (double)kv_idx_d2h_bytes; p.h2d_bytes = (double)kv_idx_h2d_bytes;
        p.gathers = kv_gather_launches; p.groups = kv_query_groups; p.group_queries = kv_group_queries;
        p.group_unique = kv_group_unique_rows; p.dedup_entries = kv_dedup_entries;
        if (kvoff.on) for (int i = 0; i < kKvStats; ++i) p.kv_stats[i] = h_kv_stats[i];
        return p;
    }
    size_t prof_take_event() {
        if (prof_used >= prof_events.size()) {
            cudaEvent_t ev = nullptr;
            CK(cudaEventCreate(&ev));
            prof_events.push_back(ev);
        }
        return prof_used++;
    }
    void prof_begin_span(int tag, int sid = 0) {
        if (!prof_active) return;
        cudaStream_t s = prof_stream(sid);
        if (s == nullptr) return;
        const size_t ev = prof_take_event();
        CK(cudaEventRecord(prof_events[ev], s));
        prof_open[sid].push_back({tag, ev});
    }
    void prof_end_span(int tag, int sid = 0) {
        if (!prof_active) return;
        cudaStream_t s = prof_stream(sid);
        if (s == nullptr) return;
        if (prof_open[sid].empty() || prof_open[sid].back().tag != tag) {
            std::fprintf(stderr, "[prof] span mismatch stream %d tag %s\n", sid, kProfTagNames[tag]);
            std::abort();
        }
        const ProfOpen op = prof_open[sid].back();
        prof_open[sid].pop_back();
        const size_t ev = prof_take_event();
        CK(cudaEventRecord(prof_events[ev], s));
        prof_spans.push_back({tag, (uint8_t)sid, op.ev, ev});
    }
    static void prof_merge_intervals(std::vector<ProfInterval>& v) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i].first <= v[w].second) {
                if (v[i].second > v[w].second) v[w].second = v[i].second;
            } else {
                v[++w] = v[i];
            }
        }
        v.resize(w + 1);
    }
    static double prof_union_len(const std::vector<ProfInterval>& v) {
        double s = 0.0;
        for (const auto& x : v) s += x.second - x.first;
        return s;
    }
    double prof_abs_ms(cudaEvent_t ev) {
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, prof_origin, ev));
        return (double)ms;
    }
    // A decode frame can receive promotion overlap until every promotion issued during or before it has completed.
    void prof_finalize_decode_frames() {
        uint64_t min_pending = std::numeric_limits<uint64_t>::max();
        for (const auto& sp : prof_promo_spans) min_pending = std::min(min_pending, sp.issue_frame);
        while (!prof_decode_frames.empty() && prof_decode_frames.front().id < min_pending) {
            ProfDecodeFrame& f = prof_decode_frames.front();
            prof_merge_intervals(f.active);
            prof_decode_active_ms += prof_union_len(f.active);
            prof_decode_frames.pop_front();
        }
    }
    // Apply completed promotion GPU intervals to the decode frames they really overlap and to the current
    // full frame (if any). Returns the promotion overlap (ms) inside the current full-frame window.
    // A copy may finish after the frame-end event was recorded but before this query: max_pe extends the
    // current frame (or full_end) so that tail time is not lost.
    double prof_harvest_promo_spans(bool full_frame, double full_start, double& full_end,
                                    std::vector<ProfInterval>* full_active, bool extend_last_decode) {
        struct DonePromo { double pb, pe; };
        std::vector<DonePromo> done;
        for (size_t i = 0; i < prof_promo_spans.size();) {
            ProfPromoSpan& sp = prof_promo_spans[i];
            const cudaError_t q = cudaEventQuery(sp.end);
            if (q == cudaSuccess) {
                const double pb = prof_abs_ms(sp.begin);
                const double pe = prof_abs_ms(sp.end);
                done.push_back({pb, pe});
                CK(cudaEventDestroy(sp.begin));
                CK(cudaEventDestroy(sp.end));
                prof_promo_spans[i] = prof_promo_spans.back();
                prof_promo_spans.pop_back();
            } else {
                if (q != cudaErrorNotReady) CK(q);
                else (void)cudaGetLastError();
                ++i;
            }
        }
        double max_pe = full_frame ? full_end : 0.0;
        for (const auto& d : done) max_pe = std::max(max_pe, d.pe);
        if (full_frame) {
            full_end = max_pe;
        } else if (extend_last_decode && !prof_decode_frames.empty()) {
            ProfDecodeFrame& last = prof_decode_frames.back();
            if (max_pe > last.end_ms) last.end_ms = max_pe;
        }
        double full_promo_ms = 0.0;
        for (const auto& d : done) {
            for (auto& f : prof_decode_frames) {
                const double a = std::max(d.pb, f.start_ms), b = std::min(d.pe, f.end_ms);
                if (b > a) {
                    f.active.push_back({a, b});
                    prof_decode_stage[2][PT_MOE_PROMO] += b - a;
                }
            }
            if (full_frame && full_active) {
                const double a = std::max(d.pb, full_start), b = std::min(d.pe, full_end);
                if (b > a) {
                    full_active->push_back({a - full_start, b - full_start});
                    full_promo_ms += b - a;
                }
            }
        }
        if (full_frame && full_active) {
            // A promotion still running at the end of a full frame may overlap this frame up to its end.
            for (const auto& sp : prof_promo_spans) {
                const cudaError_t bq = cudaEventQuery(sp.begin);
                if (bq == cudaSuccess) {
                    const double pb = prof_abs_ms(sp.begin);
                    const double a = std::max(pb, full_start), b = full_end;
                    if (b > a) {
                        full_active->push_back({a - full_start, b - full_start});
                        full_promo_ms += b - a;
                    }
                } else if (bq != cudaErrorNotReady) {
                    CK(bq);
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
        prof_finalize_decode_frames();
        return full_promo_ms;
    }
    void prof_begin() {
        if (!prof_active) return;
        CK(cudaStreamSynchronize(st));
        if (stkv) CK(cudaStreamSynchronize(stkv));
        if (!prof_ref) CK(cudaEventCreate(&prof_ref));
        if (!prof_origin) CK(cudaEventCreate(&prof_origin));
        if (!prof_frame_end) CK(cudaEventCreate(&prof_frame_end));
        if (!prof_origin_ready) {
            CK(cudaEventRecord(prof_origin, st));
            prof_origin_ready = true;
        }
        if (prof_full_frame) {
            if (kvoff.on) sync_kv_offload_stats();
            prof_before = prof_snapshot();
        } else if (!prof_dec_started) {
            prof_dec_prev = prof_snapshot();
            prof_dec_started = true;
        }
        for (auto& stack : prof_open) stack.clear();
        prof_spans.clear();
        prof_used = 0;
        prof_current_frame = ++prof_frame_id;
        CK(cudaEventRecord(prof_ref, st));
        CK(cudaStreamSynchronize(st));
        const double frame_start_ms = prof_abs_ms(prof_ref);
        // If the previous frame was decode and is still retained for an unfinished promotion, its window
        // extends to this frame's start so background copy time between frames stays attributed correctly.
        if (!prof_decode_frames.empty() && prof_decode_frames.back().id + 1 == prof_current_frame) {
            ProfDecodeFrame& prevf = prof_decode_frames.back();
            if (frame_start_ms > prevf.end_ms) prevf.end_ms = frame_start_ms;
        }
        prof_before.host_s = now_s();
    }
    void prof_end(int T) {
        if (!prof_active) return;
        CK(cudaStreamSynchronize(st));
        if (stkv) CK(cudaStreamSynchronize(stkv));
        CK(cudaEventRecord(prof_frame_end, st));
        CK(cudaEventSynchronize(prof_frame_end));
        const double host_now = now_s();
        for (int sid = 0; sid < 3; ++sid) {
            if (!prof_open[sid].empty()) {
                std::fprintf(stderr, "[prof] unclosed span on stream %d tag %s\n", sid, kProfTagNames[prof_open[sid].back().tag]);
                std::abort();
            }
        }
        const double frame_start_ms = prof_abs_ms(prof_ref);
        const double frame_end_ms = prof_abs_ms(prof_frame_end);
        double stage[3][PT_COUNT] = {};
        for (const auto& sp : prof_spans) {
            float e0 = 0.f, e1 = 0.f;
            CK(cudaEventElapsedTime(&e0, prof_ref, prof_events[sp.begin_ev]));
            CK(cudaEventElapsedTime(&e1, prof_ref, prof_events[sp.end_ev]));
            const double a = e0, b = std::max<double>(e0, e1);
            stage[sp.stream][sp.tag] += b - a;
        }
        if (!prof_full_frame) {
            std::vector<ProfInterval> active;
            for (const auto& sp : prof_spans) {
                if (kProfWaitTag[sp.tag]) continue;
                float e0 = 0.f, e1 = 0.f;
                CK(cudaEventElapsedTime(&e0, prof_ref, prof_events[sp.begin_ev]));
                CK(cudaEventElapsedTime(&e1, prof_ref, prof_events[sp.end_ev]));
                const double a = e0, b = std::max<double>(e0, e1);
                active.push_back({frame_start_ms + a, frame_start_ms + b});
            }
            prof_decode_frames.push_back({prof_current_frame, frame_start_ms, frame_end_ms, std::move(active)});
            double unused_end = 0.0;
            prof_harvest_promo_spans(false, 0.0, unused_end, nullptr, true);
            for (int sid = 0; sid < 3; ++sid)
                for (int t = 0; t < PT_COUNT; ++t) prof_decode_stage[sid][t] += stage[sid][t];
            prof_decode_tokens += (uint64_t)T;
            prof_spans.clear();
            for (auto& stack : prof_open) stack.clear();
            return;
        }
        if (kvoff.on) sync_kv_offload_stats();
        const ProfSnap after = prof_snapshot();
        std::vector<ProfInterval> active;
        double sum_active = 0.0, end_ms = 0.0;
        for (const auto& sp : prof_spans) {
            float e0 = 0.f, e1 = 0.f;
            CK(cudaEventElapsedTime(&e0, prof_ref, prof_events[sp.begin_ev]));
            CK(cudaEventElapsedTime(&e1, prof_ref, prof_events[sp.end_ev]));
            const double a = e0, b = std::max<double>(e0, e1);
            if (b > end_ms) end_ms = b;
            if (!kProfWaitTag[sp.tag]) {
                active.push_back({a, b});
                sum_active += b - a;
            }
        }
        double full_end = frame_end_ms;
        const double promo_ms = prof_harvest_promo_spans(true, frame_start_ms, full_end, &active, false);
        stage[2][PT_MOE_PROMO] += promo_ms;
        sum_active += promo_ms;
        for (const auto& x : active) end_ms = std::max(end_ms, x.second);
        std::vector<ProfInterval> merged = active;
        prof_merge_intervals(merged);
        const double active_union = prof_union_len(merged);
        std::vector<ProfInterval> st_active;
        for (const auto& sp : prof_spans) {
            if (sp.stream != 0 || kProfWaitTag[sp.tag]) continue;
            float e0 = 0.f, e1 = 0.f;
            CK(cudaEventElapsedTime(&e0, prof_ref, prof_events[sp.begin_ev]));
            CK(cudaEventElapsedTime(&e1, prof_ref, prof_events[sp.end_ev]));
            st_active.push_back({e0, std::max<double>(e0, e1)});
        }
        prof_merge_intervals(st_active);
        double side_overlap[3][PT_COUNT] = {};
        for (const auto& sp : prof_spans) {
            if (sp.stream == 0 || kProfWaitTag[sp.tag]) continue;
            float e0 = 0.f, e1 = 0.f;
            CK(cudaEventElapsedTime(&e0, prof_ref, prof_events[sp.begin_ev]));
            CK(cudaEventElapsedTime(&e1, prof_ref, prof_events[sp.end_ev]));
            const double a = e0, b = std::max<double>(e0, e1);
            for (const auto& s : st_active) {
                const double lo = std::max(a, s.first), hi = std::min(b, s.second);
                if (hi > lo) side_overlap[sp.stream][sp.tag] += hi - lo;
            }
        }
        const double wall_ms = (host_now - prof_before.host_s) * 1000.0;
        const unsigned long long gath = after.gathers - prof_before.gathers;
        const unsigned long long groups = after.groups - prof_before.groups;
        const unsigned long long gqueries = after.group_queries - prof_before.group_queries;
        const unsigned long long gunique = after.group_unique - prof_before.group_unique;
        const unsigned long long dentries = after.dedup_entries - prof_before.dedup_entries;
        unsigned long long kv_rows = 0, kv_cur = 0, kv_ring = 0, kv_host = 0;
        if (kvoff.on) {
            for (int i = 0; i < 4; ++i) {
                const unsigned long long d = after.kv_stats[i] - prof_before.kv_stats[i];
                if (i == 0) kv_rows = d; else if (i == 1) kv_cur = d; else if (i == 2) kv_ring = d; else kv_host = d;
            }
        }
        const double row_pair = 2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type);
        const double read_mib = (double)kv_host * row_pair / 1048576.0;
        const double meta_mib = (after.h2d_bytes - prof_before.h2d_bytes) / 1048576.0;
        const double d2h_idx_mib = (after.d2h_bytes - prof_before.d2h_bytes) / 1048576.0;
        const double writeback_mib = kvoff.on ? (double)count_dsa_layers() * (double)T * row_pair / 1048576.0 : 0.0;
        const double payload_mib = read_mib + meta_mib + d2h_idx_mib + writeback_mib;
        const uint64_t hits = after.hits - prof_before.hits, misses = after.misses - prof_before.misses;
        const uint64_t cpu_calls = after.cpu_calls - prof_before.cpu_calls;
        const uint64_t reqs = hits + misses + cpu_calls;
        const double fetch_mib = (after.fetch_bytes - prof_before.fetch_bytes) / 1048576.0;
        const uint64_t evictions = after.evictions - prof_before.evictions;
        const uint64_t promo_submitted = after.promo_submitted - prof_before.promo_submitted;
        const uint64_t promo_completed = after.promo_completed - prof_before.promo_completed;
        const uint64_t promo_skipped = after.promo_skipped - prof_before.promo_skipped;
        const uint64_t promo_skip_heat = after.promo_skip_heat - prof_before.promo_skip_heat;
        const uint64_t promo_skip_margin = after.promo_skip_margin - prof_before.promo_skip_margin;
        const uint64_t promo_skip_noslot = after.promo_skip_noslot - prof_before.promo_skip_noslot;
        const uint64_t promo_skip_budget = after.promo_skip_budget - prof_before.promo_skip_budget;
        const double promo_mib = (after.promo_bytes - prof_before.promo_bytes) / 1048576.0;
        const uint64_t promo_events = after.promo_events - prof_before.promo_events;
        const uint64_t promo_waits = after.promo_waits - prof_before.promo_waits;
        const uint64_t cpu_batches = after.cpu_batches - prof_before.cpu_batches;
        const uint64_t cpu_jobs = after.cpu_jobs - prof_before.cpu_jobs;
        const uint64_t cpu_overflow = after.cpu_overflow - prof_before.cpu_overflow;
        const uint64_t scratch_groups = after.scratch_groups - prof_before.scratch_groups;
        const uint64_t tmp_scratch_experts = after.tmp_scratch_experts - prof_before.tmp_scratch_experts;
        const double cpu_pool_wait_ms = (after.cpu_wait_s - prof_before.cpu_wait_s) * 1000.0;
        const double cpu_pool_batch_ms = (after.cpu_batch_s - prof_before.cpu_batch_s) * 1000.0;
        const double cpu_dedup_ms = (after.cpu_dedup - prof_before.cpu_dedup) * 1000.0;
        const double cpu_meta_ms = (after.cpu_meta - prof_before.cpu_meta) * 1000.0;
        const double cpu_slot_ms = (after.cpu_slot_wait - prof_before.cpu_slot_wait) * 1000.0;
        const double cpu_copy_ms = after.idx_copy_ms - prof_before.idx_copy_ms;
        const double cpu_wait_ms = std::max(0.0, (after.cpu_wait - prof_before.cpu_wait) * 1000.0 - cpu_copy_ms);
        std::fprintf(stderr,
            "[prof] {\"pos\":%d,\"tokens\":%d,\"wall_ms\":%.3f,\"gpu_end_ms\":%.3f,"
            "\"gpu_active_union_ms\":%.3f,\"gpu_overlap_excess_ms\":%.3f,",
            pos + T, T, wall_ms, end_ms, active_union, sum_active - active_union);
        for (int sid = 0; sid < 3; ++sid) {
            const char* sn = sid == 0 ? "st" : (sid == 1 ? "stkv" : "stc");
            std::fprintf(stderr, "%s\"%s\":{", sid ? "," : "", sn);
            bool first = true;
            for (int t = 0; t < PT_COUNT; ++t) {
                if (stage[sid][t] <= 0.0) continue;
                std::fprintf(stderr, "%s\"%s\":%.3f", first ? "" : ",", kProfTagNames[t], stage[sid][t]);
                first = false;
            }
            std::fprintf(stderr, "}");
            if (sid > 0) {
                std::fprintf(stderr, ",\"%s_overlap_st\":{", sn);
                first = true;
                for (int t = 0; t < PT_COUNT; ++t) {
                    if (side_overlap[sid][t] <= 0.0) continue;
                    std::fprintf(stderr, "%s\"%s\":%.3f", first ? "" : ",", kProfTagNames[t], side_overlap[sid][t]);
                    first = false;
                }
                std::fprintf(stderr, "}");
            }
        }
        std::fprintf(stderr,
            ",\"cpu\":{\"dedup_ms\":%.3f,\"meta_ms\":%.3f,\"slot_wait_ms\":%.3f,\"d2h_copy_ms\":%.3f,"
            "\"d2h_wait_ms\":%.3f},",
            cpu_dedup_ms, cpu_meta_ms, cpu_slot_ms, cpu_copy_ms, cpu_wait_ms);
        std::fprintf(stderr,
            "\"kv\":{\"gathers\":%llu,\"groups\":%llu,\"queries\":%llu,\"unique_rows\":%llu,\"entries\":%llu,"
            "\"avg_queries_per_group\":%.3f,\"avg_unique_per_group\":%.3f,\"dedup_factor\":%.3f,"
            "\"rows\":%llu,\"rows_cur\":%llu,\"rows_ring\":%llu,\"rows_host\":%llu,"
            "\"host_rows_per_token\":%.3f,\"read_payload_mib\":%.3f,\"meta_h2d_mib\":%.3f,"
            "\"idx_d2h_mib\":%.3f,\"writeback_mib\":%.3f,\"pcie_payload_mib\":%.3f,"
            "\"pcie_payload_mib_per_token\":%.4f,\"pcie_hw_counter\":false},",
            gath, groups, gqueries, gunique, dentries,
            groups ? (double)gqueries / (double)groups : 0.0,
            groups ? (double)gunique / (double)groups : 0.0,
            gunique ? (double)dentries / (double)gunique : 0.0,
            kv_rows, kv_cur, kv_ring, kv_host,
            (double)kv_host / (double)T, read_mib, meta_mib, d2h_idx_mib, writeback_mib, payload_mib,
            payload_mib / (double)T);
        std::fprintf(stderr,
            "\"expert\":{\"hits\":%llu,\"misses\":%llu,\"cpu_calls\":%llu,\"hit_rate\":%.4f,"
            "\"fetched_mib\":%.3f,\"fetched_mib_per_token\":%.4f,"
            "\"evictions\":%llu,\"promo_submitted\":%llu,\"promo_completed\":%llu,\"promo_pending\":%llu,"
            "\"promo_skipped\":%llu,\"promo_skip_heat\":%llu,\"promo_skip_margin\":%llu,"
            "\"promo_skip_noslot\":%llu,\"promo_skip_budget\":%llu,\"promo_bytes_mib\":%.3f,"
            "\"promo_events\":%llu,\"promo_waits\":%llu,\"cpu_batches\":%llu,\"cpu_jobs\":%llu,"
            "\"cpu_pool_wait_ms\":%.3f,\"cpu_pool_batch_ms\":%.3f,\"cpu_overflow\":%llu,"
            "\"scratch_groups\":%llu,\"tmp_scratch_experts\":%llu}}\n",
            (unsigned long long)hits, (unsigned long long)misses, (unsigned long long)cpu_calls,
            reqs ? (double)hits / (double)reqs : 0.0, fetch_mib, fetch_mib / (double)T,
            (unsigned long long)evictions, (unsigned long long)promo_submitted, (unsigned long long)promo_completed,
            (unsigned long long)after.promo_pending, (unsigned long long)promo_skipped,
            (unsigned long long)promo_skip_heat, (unsigned long long)promo_skip_margin,
            (unsigned long long)promo_skip_noslot, (unsigned long long)promo_skip_budget, promo_mib,
            (unsigned long long)promo_events, (unsigned long long)promo_waits,
            (unsigned long long)cpu_batches, (unsigned long long)cpu_jobs, cpu_pool_wait_ms, cpu_pool_batch_ms,
            (unsigned long long)cpu_overflow, (unsigned long long)scratch_groups,
            (unsigned long long)tmp_scratch_experts);
        std::fflush(stderr);
        prof_spans.clear();
        for (auto& stack : prof_open) stack.clear();
    }
    void prof_print_decode() {
        if (!prof || prof_decode_tokens == 0) return;
        if (stc) CK(cudaStreamSynchronize(stc));
        if (!prof_decode_frames.empty() && prof_decode_frames.back().id == prof_current_frame) {
            CK(cudaEventRecord(prof_frame_end, st));
            CK(cudaEventSynchronize(prof_frame_end));
            const double end_ms = prof_abs_ms(prof_frame_end);
            if (end_ms > prof_decode_frames.back().end_ms) prof_decode_frames.back().end_ms = end_ms;
        }
        double unused_end = 0.0;
        prof_harvest_promo_spans(false, 0.0, unused_end, nullptr, false);
        prof_finalize_decode_frames();
        double by_tag[PT_COUNT] = {};
        double total = 0.0;
        for (int sid = 0; sid < 3; ++sid)
            for (int t = 0; t < PT_COUNT; ++t) { by_tag[t] += prof_decode_stage[sid][t]; total += prof_decode_stage[sid][t]; }
        std::fprintf(stderr, "[prof] decode %llu tokens (per token):\n", (unsigned long long)prof_decode_tokens);
        for (int t = 0; t < PT_COUNT; ++t) {
            if (by_tag[t] <= 0.0) continue;
            std::fprintf(stderr, "[prof] %-14s %8.3f ms/token (%4.1f%%)\n", kProfTagNames[t], by_tag[t] / (double)prof_decode_tokens,
                         total > 0.0 ? 100.0 * by_tag[t] / total : 0.0);
        }
        std::fprintf(stderr, "[prof] GPU active union %.3f ms/token (non-wait spans, overlap merged)\n",
                     prof_decode_active_ms / (double)prof_decode_tokens);
        std::fprintf(stderr, "[prof] tagged span sum %.3f ms/token (streams summed, waits included)\n",
                     total / (double)prof_decode_tokens);
        if (w_pairs) std::fprintf(stderr, "[prof] windows: %ld pairs, %ld distinct experts (%.1f%% shared)\n", w_pairs, w_uniq,
                                  100.0 * (1.0 - (double)w_uniq / (double)w_pairs));
        if (ht_n) std::fprintf(stderr, "[prof] pool layer step: D2H + sync wait for the router %.1f us, host work after the sync %.1f us (%ld steps)\n",
                              1e6 * ht_sync / ht_n, 1e6 * ht_host / ht_n, ht_n);
        if (prof_dec_started) {
            const ProfSnap now = prof_snapshot();
            const ProfSnap& b = prof_dec_prev;
            auto d = [](uint64_t a, uint64_t c) { return a >= c ? a - c : 0; };
            const uint64_t dh = d(now.hits, b.hits), dm = d(now.misses, b.misses), dc = d(now.cpu_calls, b.cpu_calls);
            const uint64_t dr = dh + dm + dc;
            std::fprintf(stderr,
                         "[prof] experts: hits %llu gpu_misses %llu cpu_misses %llu hit_rate %.3f evictions %llu; "
                         "promo submitted %llu completed %llu pending %llu skipped %llu (heat %llu margin %llu noslot %llu budget %llu) "
                         "h2d %.2f MiB events %llu waits %llu; cpu batches %llu jobs %llu wait %.3f ms batch %.3f ms overflow %llu; "
                         "scratch groups %llu tmp_experts %llu\n",
                         (unsigned long long)dh, (unsigned long long)dm, (unsigned long long)dc,
                         dr ? (double)dh / (double)dr : 0.0, (unsigned long long)d(now.evictions, b.evictions),
                         (unsigned long long)d(now.promo_submitted, b.promo_submitted),
                         (unsigned long long)d(now.promo_completed, b.promo_completed),
                         (unsigned long long)now.promo_pending,
                         (unsigned long long)d(now.promo_skipped, b.promo_skipped),
                         (unsigned long long)d(now.promo_skip_heat, b.promo_skip_heat),
                         (unsigned long long)d(now.promo_skip_margin, b.promo_skip_margin),
                         (unsigned long long)d(now.promo_skip_noslot, b.promo_skip_noslot),
                         (unsigned long long)d(now.promo_skip_budget, b.promo_skip_budget),
                         (double)d(now.promo_bytes, b.promo_bytes) / 1048576.0,
                         (unsigned long long)d(now.promo_events, b.promo_events),
                         (unsigned long long)d(now.promo_waits, b.promo_waits),
                         (unsigned long long)d(now.cpu_batches, b.cpu_batches),
                         (unsigned long long)d(now.cpu_jobs, b.cpu_jobs),
                         (now.cpu_wait_s - b.cpu_wait_s) * 1000.0,
                         (now.cpu_batch_s - b.cpu_batch_s) * 1000.0,
                         (unsigned long long)d(now.cpu_overflow, b.cpu_overflow),
                         (unsigned long long)d(now.scratch_groups, b.scratch_groups),
                         (unsigned long long)d(now.tmp_scratch_experts, b.tmp_scratch_experts));
            std::fprintf(stderr,
                         "[prof] RAM tier: gpu loads pinned %llu pageable %llu PACK %llu; cpu computes pinned %llu pageable %llu PACK %llu; "
                         "PACK accesses %llu (%.2f MiB); staging copies %llu waits %llu, readahead jobs %llu; startup failures pinned %llu pageable %llu; "
                         "host budget %.2f available %.2f allocated %.2f GiB\n",
                         (unsigned long long)d(now.gpu_loads_pinned, b.gpu_loads_pinned),
                         (unsigned long long)d(now.gpu_loads_pageable, b.gpu_loads_pageable),
                         (unsigned long long)d(now.gpu_loads_pack, b.gpu_loads_pack),
                         (unsigned long long)d(now.cpu_calls_pinned, b.cpu_calls_pinned),
                         (unsigned long long)d(now.cpu_calls_pageable, b.cpu_calls_pageable),
                         (unsigned long long)d(now.cpu_calls_pack, b.cpu_calls_pack),
                         (unsigned long long)d(now.pack_accesses, b.pack_accesses),
                         (double)d(now.pack_bytes, b.pack_bytes) / 1048576.0,
                         (unsigned long long)d(now.stage_copies, b.stage_copies),
                         (unsigned long long)d(now.stage_waits, b.stage_waits),
                         (unsigned long long)d(now.readahead_jobs, b.readahead_jobs),
                         (unsigned long long)now.pin_failures, (unsigned long long)now.pageable_failures,
                         host_budget_ready ? (double)host_budget.base_budget / kGiB : 0.0,
                         host_budget_ready ? (double)host_budget.available / kGiB : 0.0,
                         host_allocated_gib());
            prof_dec_started = false;
        }
        for (int sid = 0; sid < 3; ++sid)
            for (int t = 0; t < PT_COUNT; ++t) prof_decode_stage[sid][t] = 0.0;
        prof_decode_active_ms = 0.0;
        prof_decode_tokens = 0;
        prof_decode_frames.clear();
        prof_dec_started = false;
        w_pairs = w_uniq = 0;
        ht_sync = ht_host = 0.0;
        ht_n = 0;
    }
    // Measurement boundary (benchmark prefill -> decode): finish promotions issued by a small prefill tail,
    // retire their pending state, and clear decode profiler accumulators/spans.
    void reset_decode_measurement() {
        if (stc) CK(cudaStreamSynchronize(stc));
        retire_promo_pending();
        for (auto& sp : prof_promo_spans) {
            if (sp.begin) CK(cudaEventDestroy(sp.begin));
            if (sp.end) CK(cudaEventDestroy(sp.end));
        }
        prof_promo_spans.clear();
        prof_decode_frames.clear();
        for (int sid = 0; sid < 3; ++sid)
            for (int t = 0; t < PT_COUNT; ++t) prof_decode_stage[sid][t] = 0.0;
        prof_decode_active_ms = 0.0;
        prof_decode_tokens = 0;
        prof_dec_started = false;
        prof_dec_prev = ProfSnap{};
        prof_before = ProfSnap{};
        prof_spans.clear();
        for (auto& stack : prof_open) stack.clear();
        prof_used = 0;
        w_pairs = w_uniq = 0;
        ht_sync = ht_host = 0.0;
        ht_n = 0;
        prof_frame_id = 0;
        prof_current_frame = 0;
        if (prof_origin) {
            CK(cudaEventRecord(prof_origin, st));
            CK(cudaStreamSynchronize(st));
        }
    }
    // sp-pp-pool: dmode 1 = count the bytes of the allocations (arena_used), 2 = carve them from the borrowed arena (d_arena), 0 = cudaMalloc
    int dmode = 0;
    uint8_t* d_arena = nullptr;
    size_t arena_used = 0, arena_cap = 0;
    bool f16tc_possible() const {
#if defined(STRATA_USE_HIP)
        return false;
#else
        if (Tmax <= 8 || arch.sm < 70 || arch.sm >= 80) return false;
        return !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
#endif
    }
    // True when the active expert path reads ExpertScratch::a (TF32/HIP grouped prefill, old FP16 grouped
    // prefill, or the sm_120 block-scaled fallback), or when the sm_70/sm_75 trunk aliases d_a16 into it.
    // On sm_80+ INT8 grouped prefill the activation planes live in aq/as and a stays unused.
    bool expert_scratch_a_needed() const {
#if defined(STRATA_USE_HIP)
        return true;
#else
        if (!arch_ready) return true;  // offline plan has no probed arch: keep the conservative layout
        if (f16tc_possible()) return true;
        if (arch.sm >= 70 && arch.sm < 80) return true;  // oldtc grouped FP16 path
        if (acfg.grouped_prefill) {
            if (acfg.bw_experts) return true;
            if (acfg.grouped_i8 <= 0) return true;  // TF32 grouped path
        }
        return false;
#endif
    }
    // The mixer/FFN/embedding row scratch aliases the head of xs.h only when the decode shortcut-overlap path
    // cannot run the mixer on a second stream concurrently with routed experts, not in two-GPU peer mode,
    // and not when the sm_70/sm_75 FP16 trunk GEMM path aliases d_c32 into xs.h.
    bool mixer_expert_overlay() const {
        return peer_dev < 0 && !acfg.shortcut_overlap && !f16tc_possible();
    }
    void* trunk_alloc_bytes(size_t bytes, size_t* acct) {
        const size_t off = (trunk_arena_used + 255u) & ~(size_t)255u;
        if (!d_trunk_arena || off + bytes > trunk_arena_bytes) {
            std::fprintf(stderr, "trunk arena overflow: off %zu + %zu > %zu\n", off, bytes, trunk_arena_bytes);
            std::exit(2);
        }
        trunk_arena_used = off + bytes;
        if (acct) *acct += bytes;
        return d_trunk_arena + off;
    }
    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        if (dmode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t)255;
            void* q = nullptr;
            if (dmode == 2) {
                if (arena_used + b > arena_cap) { std::fprintf(stderr, "[pp-pool] arena overflow (%zu + %zu > %zu)\n", arena_used, b, arena_cap); std::exit(2); }
                q = d_arena + arena_used;
            }
            arena_used += b;
            return (T*)q;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    // KV buffers: plain device memory, or (HIP, VMM available, NCX_ELASTIC_KV=1) a reserved address range whose physical memory follows the context
#if defined(STRATA_USE_HIP)
    std::vector<ncx::ElasticBuf> ekv;
    std::vector<size_t> ekv_bpt;  // bytes per token of each elastic buffer
    bool elastic_kv = false;
    size_t ekv_logged = 0;
#endif
    bf16* kv_alloc(size_t n, int per_token_elems, size_t* acct) {
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            ncx::ElasticBuf b;
            if (b.reserve(0, n * sizeof(bf16))) {
                *acct += n * sizeof(bf16);
                ekv_bpt.push_back((size_t)per_token_elems * sizeof(bf16));
                ekv.push_back(b);
                if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] buffer %zu base %p reserved %zu\n", ekv.size() - 1, (void*)b.base(), b.reserved_bytes());
                return reinterpret_cast<bf16*>(b.base());
            }
            std::fprintf(stderr, "[ncx] elastic KV reserve failed, falling back to plain allocations\n");
            elastic_kv = false;
        }
#endif
        (void)per_token_elems;
        bf16* pk = dalloc<bf16>(n, acct);
        if (const char* kf = std::getenv("NCX_KV_FILL")) CK(cudaMemset(pk, std::atoi(kf), n * sizeof(bf16)));  // debug: poison / zero the plain KV like the elastic path does
        return pk;
    }
    void kv_ensure(int upto) {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        // the attention / indexer kernels read whole split-KV tiles past the last valid position (masked): map a margin of rows (4096-row rounding + 8192), never past the reserved range
        const int upto_m = std::min(max_ctx, ((upto + 4095) / 4096) * 4096 + 8192);
        for (size_t i = 0; i < ekv.size(); ++i) {
            if (!ekv[i].ensure(std::min((size_t)upto_m * ekv_bpt[i], ekv[i].reserved_bytes()))) { std::fprintf(stderr, "elastic KV: cannot map memory for %d tokens\n", upto_m); std::exit(2); }
        }
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        if (tot >= ekv_logged + (256u << 20)) {
            ekv_logged = tot;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "[kv] ctx %d: KV mapped %.3f GiB, GPU used %.2f GiB\n", upto, tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
#else
        (void)upto;
#endif
    }
    void kv_trim() {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        for (auto& b : ekv) b.trim(0);
        if (tot) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: KV unmapped %.3f GiB, GPU used %.2f GiB\n", tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
        ekv_logged = 0;
#endif
    }

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = pack.find(n)) return t;
        if (auto* t = pack.find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    // CPU-expert pair indices -> device through a pinned ring slot (a pageable cudaMemcpyAsync is synchronous on HIP)
    void copy_cpidx(const std::vector<int>& v) {
        // the host waits for the router ids of every layer, so the previous layer's copy has run by now (same argument as the table ring in pool_group)
        std::memcpy(h_cpidx_pin, v.data(), v.size() * 4);
        CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, v.size() * 4, cudaMemcpyHostToDevice, st));
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = (bf16*)trunk_alloc_bytes((size_t)(N * K) * 2ull, &bytes_trunk);
        const uint8_t* src = pack.ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            // Upload staging is per tensor and freed before the next one, so the 786 MiB LM head body
            // never sits in VRAM beside the rest of the trunk or the scratch buffers.
            uint8_t* stage = nullptr;
            CK(cudaMalloc(&stage, t->bytes));
            CK(cudaMemcpy(stage, src, t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_decode_bf16(t->code, stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(stage));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = (float*)trunk_alloc_bytes((size_t)n * 4ull, &bytes_trunk);
        CK(cudaMemcpy(d, pack.ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S5_K/S6_K stay as raw packed superblocks on the GPU, S8_K -> int8 + scales on the GPU,
    // anything else -> BF16.
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        w.fwht = t->fwht;
        if (t->code == ncx::C_S8_K && (K % 512) == 0) {
            const uint64_t want = (uint64_t)(N * K / 256) * 262u;
            if (t->bytes != want) {
                std::fprintf(stderr, "tensor %s: S8_K bytes %llu, expected %llu\n", name.c_str(), (unsigned long long)t->bytes, (unsigned long long)want);
                std::exit(3);
            }
            w.kind = QLin::Q_INT8;
            has_int8_trunk = true;
            w.q = (int8_t*)trunk_alloc_bytes((size_t)(N * K), &bytes_trunk);
            w.sc = (float*)trunk_alloc_bytes((size_t)(N * K / 64) * 4ull, &bytes_trunk);
            const size_t nsb = (size_t)(N * K / 256);
            const size_t sb_per_chunk = (64u << 20) / 262u;
            uint8_t* stage = nullptr;
            CK(cudaMalloc(&stage, std::min((size_t)t->bytes, sb_per_chunk * 262u)));
            for (size_t s0 = 0; s0 < nsb; s0 += sb_per_chunk) {
                const size_t n = std::min(sb_per_chunk, nsb - s0);
                CK(cudaMemcpy(stage, pack.ptr(*t) + s0 * 262u, n * 262u, cudaMemcpyHostToDevice));
                ncx::launch_relayout_s8(stage, n, w.q + s0 * 256u, w.sc + s0 * 4u, st);
                CK(cudaStreamSynchronize(st));
            }
            CK(cudaFree(stage));
        } else if ((t->code == ncx::C_S4_K || t->code == ncx::C_S5_K || t->code == ncx::C_S6_K) && (K % 256) == 0) {
            const uint64_t sbb = t->code == ncx::C_S4_K ? 134u : (t->code == ncx::C_S5_K ? 166u : 198u);
            const uint64_t want = (uint64_t)(N * K / 256) * sbb;
            if (t->bytes != want) {
                std::fprintf(stderr, "tensor %s: packed bytes %llu, expected %llu\n", name.c_str(), (unsigned long long)t->bytes, (unsigned long long)want);
                std::exit(3);
            }
            w.kind = QLin::Q_PACKED;
            w.code = t->code;
            w.raw_bytes = (size_t)t->bytes;
            uint8_t* raw = (uint8_t*)trunk_alloc_bytes((size_t)t->bytes, &bytes_trunk);
            CK(cudaMemcpy(raw, pack.ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            w.raw = raw;
        } else {
            w.kind = QLin::Q_BF16;
            w.bf = up_bf16(name, N, K);
        }
        if (w.kind != QLin::Q_BF16 && (name.find("layers.") == 0 || name == "output.weight"))
            wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* y, void* wscr) {
#if defined(STRATA_USE_HIP)
        (void)w; (void)x; (void)M; (void)y; (void)wscr;
        return false;
#else
        if (!f16tc || !d_a16 || !d_c32 || !wscr || M > Tmax || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, d_a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_elems / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, d_a16, CUDA_R_16F, w.K, &zero,
                                                  d_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            ncx::launch_slice_out_bf16(d_c32, M, nn, w.N, n0, y, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y) {
        if (w.kind == QLin::Q_BF16) { nc_bf16_linear(cb, x, w.bf, y, M, w.N, w.K, st); return; }
        if (w.kind == QLin::Q_PACKED) {
            if (M <= 8) {
                ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
                ncx::launch_gemv_packed_bf16(w.code, w.raw, d_xh, M, w.N, w.K, y, st);
            } else {
                ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, w.fwht, d_e8p, d_wscratch, st);
                nc_bf16_linear(cb, x, d_wscratch, y, M, w.N, w.K, st);
            }
            return;
        }
        if (use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else if (trunk_f16(w, x, M, y, d_wscratch)) {
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;  // f16 WMMA straight from the int8 weights (no bf16 copy of the matrix)
#endif
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            nc_bf16_linear(cb, x, d_wscratch, y, M, w.N, w.K, st);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (w.kind == QLin::Q_PACKED) {
            if (M >= 1 && M <= 8) {
                ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
                ncx::launch_gemv_packed_bf16(w.code, w.raw, d_xh, M, w.N, w.K, y, st);
                return;
            }
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.kind == QLin::Q_INT8) {
            if (use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (M >= 1 && M <= 8) {  // batch rows take the single-row GEMV's arithmetic (relu^2 in float, no bf16 round trip)
                ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
                ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
                return;
            }
        }
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin(w, x, M, y);
    }
    // sp-trunk: y = W [relu2] x, then the residual write of the wide streams (nc_wide_write). For one row the write is fused into the GEMV epilogue
    // (same per-element arithmetic, so the tokens are bit-identical); otherwise y goes to ybuf and nc_wide_write runs as before.
    // extra: optional second update row (the routed branch output), added to y in float.
    cudaStream_t stp = nullptr;  // sp-trunk: side stream of the L2 warm-up (next layer's weights are read while this layer's chain runs)
    cudaEvent_t ev_pf = nullptr, ev_pfj = nullptr;
    unsigned* d_pf_sink = nullptr;
    bool use_pf = false;
    int pf_blocks = 188;
    size_t pf_min = 0;
    int pf_mode = 0;
    bool pf_env_mode = false, pf_env_blocks = false;
    bool pf_pending = false;
    cudaEvent_t ev_rd = nullptr;  // the routed branch has read the wide streams (the mixer branch may update them)
    bool use_fuse2 = std::getenv("NCX_FUSE2") != nullptr && std::atoi(std::getenv("NCX_FUSE2")) != 0;  // fused route/up/epilogue kernels: off by default (tokens differ from the unfused path, gain < 1%)
    bool fuse_decode_ok(int T) const { return T == 1 && use_fuse2 && !peer && !acfg.trunk_dp; }
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra) {
        if (w.kind == QLin::Q_INT8 && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, false);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, false);
    }
    // y[M,N] (float) = W x[M,K] (logit batches are capped at 8 rows: packed GEMV, no sliced head scratch)
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (M > logit_rows) {
            std::fprintf(stderr, "qlin_f32: M=%d exceeds logit_rows=%d\n", M, logit_rows);
            std::exit(3);
        }
        if (w.kind == QLin::Q_BF16) { nc_bf16_linear_f32(cb, x, w.bf, y, M, w.N, w.K, st); return; }
        if (w.kind == QLin::Q_PACKED) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_packed_f32(w.code, w.raw, d_xh, M, w.N, w.K, y, st);
            return;
        }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st); return; }
        static const bool head_split = std::getenv("NCX_HEAD_SPLIT") != nullptr && std::atoi(std::getenv("NCX_HEAD_SPLIT")) != 0;
        if (M == 1 && w.N >= 65536 && head_split) {  // sp-trunk: the LM head prepares x once (the fused kernel repeats the prologue in each of its 32768 blocks)
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st); return; }
        ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
        ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
    }

    void embed_rows(const int* ids, int T, cudaEvent_t h2d_done = nullptr) {
        if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
        for (int t = 0; t < T; ++t) std::memcpy(h_emb_raw + (size_t)t * emb_row_bytes, emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
        if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
        if (h2d_done) CK(cudaEventRecord(h2d_done, st));  // the pinned staging may be rewritten after this copy
        ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
    }

    // Memory accounting shared by runtime load, live GPU plan (--gpu-actual) and offline plan.
    struct MemEstimate {
        std::vector<uint64_t> pre_allocs;  // cudaMalloc requests made before the expert tier is chosen (load order)
        uint64_t trunk = 0, trunk_aligned = 0, state = 0, scratch = 0;
        uint64_t n4 = 0, expert_table = 0, cpu_side = 0, elastic_kv_init = 0;
        uint64_t pinned_base_host = 0;
        uint64_t pinned_base_pt = 0;
        uint32_t max_slab = 0;
        size_t total_experts = 0;
        std::vector<int> order;
        bool has_int8_trunk = false;
        uint64_t wscratch_elems = 1;
        ncx::rambudget::HostBudgetInputs host_inputs;
        uint64_t expert_bank_bytes = 0;
        uint64_t staging_ring_request = 0;
        std::string error;
        // Audit detail (populated by build_mem_estimate; NCX_PLAN_DETAIL only reports it).
        int ndsa = 0, ngdp = 0, moe_layers = 0;
        uint64_t emb_rb = 0, row_total = 0, logit_rows = 1, idx_host = 0;
        bool use_pp = false;
        SharedScratchLayout ssl;
        RowScratchLayout rsl;
        std::vector<std::pair<std::string, uint64_t>> state_detail;
        std::vector<std::pair<std::string, uint64_t>> scratch_detail;
    };
    struct Plan {
        double service = 0, trunk = 0, state = 0, scratch = 0, allocator = 0, pinned = 0, experts = 0;
        double total = 0, budget = 0, free_after = 0, reserve = 0, headroom = 0;
        uint64_t experts_bytes = 0, max_slab = 0;
        bool full = false;
        int nslots = 0;
        int nhot = 0;
        bool ok = true;
        bool actual = false;
        std::string error;
        std::string detail_json;
        // Host RAM plan/diagnostics (populated by make_plan; pageable/pack counts are runtime-predicted in pool mode).
        ncx::rambudget::HostBudgetResult host;
        double ram_available = 0, ram_reserve = 0, ram_budget = 0, ram_mandatory = 0, ram_expert_budget = 0;
        uint64_t ram_pinned_bytes = 0, ram_pageable_bytes = 0, ram_stage_bytes = 0, ram_pack_bytes = 0;
        int ram_pinned_experts = 0, ram_pageable_experts = 0, ram_pack_experts = 0;
    };
    bool runtime_inited = false;
    bool kv_unbacked() const {
#if defined(STRATA_USE_HIP)
        return elastic_kv;
#else
        return kv_elastic;
#endif
    }
    bool resolve_kv_offload(std::string& err);
    int count_dsa_layers() const;
    int count_gdp_layers() const;
    uint64_t embedding_host_bytes() const;
    uint64_t all_expert_bytes() const;
    std::vector<uint32_t> expert_bytes_vector() const;
    std::vector<int> host_ram_order(const std::vector<int>& vram_order, int nhot) const;
    ncx::rambudget::HostSample host_sample_cached() const;
    ncx::rambudget::HostBudgetInputs host_budget_inputs() const;
    int budget_cpu_threads() const;
    bool budget_cpu_mapped() const;
    void log_host_ram_summary() const;
    uint64_t kv_offload_host_total_bytes() const;
    uint64_t idx_offload_host_total_bytes() const;
    void alloc_kv_offload_buffers();
    void sync_kv_offload_stats();
    void log_kv_offload_stats(const char* tag);
    void log_qcheck_stats(const char* tag);
    bool init_runtime(std::string& err);
    bool read_expert_slabs(uint8_t* dst, const std::vector<int>& chosen, const std::vector<int64_t>& offsets) const;
    const uint8_t* cpu_slab_ptr(int g) const;
    bool ensure_stage();
    std::unique_ptr<PPReadPool> prefill_read_pool;  // readahead workers for prefill (see fetch_prefill_readahead)
    bool build_mem_estimate(bool kv_is_elastic, bool pp_supported, MemEstimate& e);
    std::string plan_detail_json(const MemEstimate& e) const;
    void effective_vram_budget(uint64_t phys_total_bytes, uint64_t& budget_total_bytes, uint64_t& reserve_bytes) const;
    Plan make_plan(uint64_t phys_total_bytes, uint64_t used_now_bytes, bool actual);
    Plan plan_actual();
    Plan plan(double total_gib, double cap_gib);

    bool overlap_in_graphs = false;  // the mixer on a 2nd stream inside the captured graphs of FULL mode: follows acfg.shortcut_overlap (sp-trunk: md5-identical to the 1-stream graphs); NCX_OVERLAP_GRAPH=0/1 overrides

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    bool shrink_expert_pool_for_kv(size_t need_bytes);
    bool ensure_elastic_kv_for(int upto);
    bool restore_expert_pool_from_kv();
    void rebuild_pool_tables();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void upload_expert_slab(const ncx::Expert& x, uint8_t* dst, const uint8_t* src, cudaStream_t cs);
    void fetch_experts_batch_pinned(const int* experts, int count, const int* slots, cudaStream_t cs);
    void fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0);
    void reset_expert_counters();
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    void run_scratch_groups(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    int pick_victim_heat(const std::vector<char>& protect, uint32_t need);
    void enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect);
    void wait_promo_for_layer(int layer);
    void retire_promo_pending();
    void wait_cpu_jobs_and_scatter(int T);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T, bool skip_wo = false);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void qcheck_gather_attention(int p0, int T, const int32_t* d_mask, const int32_t* h_mask, const uint8_t* qk, const uint8_t* qv,
                                 bool use_tc, double* acc);
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false);
    void dump_topk_rows(int layer, int p0, int T);
    void logits(int row0, int n);
    void reset();
};


int Engine::count_dsa_layers() const {
    int n = 0;
    for (int lid : pack.layer_ids) {
        const std::string p = "layers." + std::to_string(lid) + ".attention.wq.weight";
        if (pack.find(p) || pack.find("model." + p)) ++n;
    }
    return n;
}

int Engine::count_gdp_layers() const {
    int n = 0;
    for (int lid : pack.layer_ids) {
        const std::string p = "layers." + std::to_string(lid) + ".attention.";
        if (pack.find(p + "w_gdp_in.weight") || pack.find("model." + p + "w_gdp_in.weight")) ++n;
    }
    return n;
}

uint64_t Engine::embedding_host_bytes() const {
    const ncx::Tensor* t = pack.find("tok_embeddings.weight");
    if (!t) t = pack.find("model.tok_embeddings.weight");
    return t ? t->bytes : 0;
}

uint64_t Engine::all_expert_bytes() const {
    uint64_t total = 0;
    for (const auto& x : pack.experts) total += x.bytes;
    return total;
}

std::vector<uint32_t> Engine::expert_bytes_vector() const {
    std::vector<uint32_t> v;
    v.reserve(pack.experts.size());
    for (const auto& x : pack.experts) v.push_back(x.bytes);
    return v;
}

std::vector<int> Engine::host_ram_order(const std::vector<int>& vram_order, int nhot) const {
    std::vector<float> p_hit;
    p_hit.reserve(pack.experts.size());
    for (const auto& x : pack.experts) p_hit.push_back(x.p_hit);
    return ncx::rambudget::host_order_from_vram_order(vram_order, nhot, p_hit, expert_bytes_vector());
}

ncx::rambudget::HostSample Engine::host_sample_cached() const {
    if (!host_snapshot_valid) {
        host_snapshot = ncx::rambudget::load_host_sample();
        host_snapshot_valid = true;
    }
    return host_snapshot;
}

int Engine::budget_cpu_threads() const {
    if (cpu_threads >= 0) return cpu_threads;
    if (const char* v = std::getenv("NCX_CPU_EXPERTS")) {
        const int n = std::atoi(v);
        return n > 0 ? n : 0;
    }
    int n = nc_physical_cpu_count();
    if (n <= 0) n = (int)std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency()));
    return n;
}

bool Engine::budget_cpu_mapped() const {
    if (budget_cpu_threads() <= 0) return false;
    return cpu_mapped;
}

ncx::rambudget::HostBudgetInputs Engine::host_budget_inputs() const {
    ncx::rambudget::HostBudgetInputs in;
    in.host = host_sample_cached();
    in.explicit_budget = ram_gib >= 0.0;
    in.explicit_gib = ram_gib;
    double keep_gib = 2.0;
    if (const char* v = std::getenv("NCX_RAM_KEEP_GIB")) {
        const double parsed = std::atof(v);
        if (std::isfinite(parsed) && parsed >= 0.0) keep_gib = parsed;
    }
    in.keep_gib = keep_gib;
    in.kv_host = kv_offload_host_total_bytes() + idx_offload_host_total_bytes();
    in.embeddings = embedding_host_bytes();
    if (serve_max_ckpts > 0) {
        // Live serve checkpoints (see ncx_ckpt_save/ncx_ckpt_bytes in ncx_serve.inc).
        const uint64_t layer_bytes = (uint64_t)gdp_running_state_layer_bytes();
        in.checkpoints = ncx::rambudget::checkpoint_reserve_bytes(layer_bytes, count_gdp_layers(), serve_max_ckpts, max_ctx);
    }
    in.parking = (kvoff.on && park_mib > 0) ? ((uint64_t)park_mib << 20) : 0;
    const int cpu_pair_rows = (int)std::max<size_t>((size_t)8 * TOPK, (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);  // decode 8 x top-k, prefill capped by the admission
    const ncx::rambudget::CpuHostModel cpu = ncx::rambudget::cpu_host_model(budget_cpu_threads(), Tmax, cpu_pair_rows, budget_cpu_mapped());
    in.cpu_workers = cpu.workers;
    in.cpu_staging = cpu.pageable_staging;
    const ncx::Tensor* et = pack.find("tok_embeddings.weight");
    if (!et) et = pack.find("model.tok_embeddings.weight");
    const uint64_t emb_row_b = et ? ncx::matrix_bytes(et->code, 1, H) : 0;
    const uint64_t pp_rows = (uint64_t)std::max((size_t)Tmax, (size_t)pp_max);
    const uint64_t h_emb_raw_b = pp_rows * emb_row_b;
    const uint64_t pair_bytes = pp_rows * (uint64_t)TOPK * 4ull;
    in.pinned_fixed = h_emb_raw_b + pair_bytes * 2ull +
                      (uint64_t)16 * NEXP * sizeof(ncx::ExpDesc) + (uint64_t)16 * 128 * sizeof(int) + cpu.pinned_fixed;
    // Small persistent host metadata (tables, heat counters, qcheck dedup map when KV offload is off).
    uint64_t metadata = (uint64_t)pack.experts.size() * sizeof(ncx::ExpDesc) *
                        ((early_on && !peer) ? 2ull : 1ull) +
                        (uint64_t)pack.experts.size() * (sizeof(float) + sizeof(uint8_t));
    if (!kvoff.on && qcheck) metadata += (uint64_t)max_ctx * sizeof(int32_t);
    in.pageable_fixed = metadata;
    in.load_peak = pack.sec_len[1] + in.embeddings + h_emb_raw_b +
                   (kvoff.on ? kv_offload_history_bytes_for(count_dsa_layers(), max_ctx, kv_type) : 0) +
                   idx_offload_host_total_bytes();
    return in;
}

uint64_t Engine::kv_offload_host_total_bytes() const {
    if (!kvoff.on) return 0;
    return kv_offload_host_total_bytes_for(count_dsa_layers(), max_ctx, Tmax, kv_work.rows, kv_type);
}

uint64_t Engine::idx_offload_host_total_bytes() const {
    if (!idx_offload) return 0;
    return idx_offload_host_bytes_for(count_dsa_layers(), max_ctx, idx_type);
}

double Engine::host_allocated_gib() const {
    if (!host_budget_ready) return 0.0;
    const auto& in = host_inputs_used;
    const uint64_t stage_b = tier.h_stage ? (uint64_t)Tier::NSTAGE * tier.slot_bytes : 0;
    return ((double)in.kv_host + (double)in.embeddings + (double)in.pinned_fixed +
            (double)in.pageable_fixed + (double)in.cpu_staging + (double)stage_b +
            (double)tier.pin_bytes + (double)tier.pageable_bytes) / kGiB;
}

void Engine::log_host_ram_summary() const {
    if (!host_budget_ready) return;
    const auto& h = host_budget;
    const auto& in = host_inputs_used;
    const uint64_t total = pack.experts.size();
    uint64_t pinned_n = 0, pageable_n = 0, bank = 0;
    for (size_t i = 0; i < total; ++i) {
        bank += pack.experts[i].bytes;
        if (i < tier.pin_off.size() && tier.pin_off[i] >= 0) ++pinned_n;
        else if (i < tier.pageable_off.size() && tier.pageable_off[i] >= 0) ++pageable_n;
    }
    const uint64_t hosted = tier.pin_bytes + tier.pageable_bytes;
    const uint64_t pack_b = bank > hosted ? bank - hosted : 0;
    const uint64_t pack_n = total > pinned_n + pageable_n ? total - pinned_n - pageable_n : 0;
    const uint64_t stage_b = tier.h_stage ? (uint64_t)Tier::NSTAGE * tier.slot_bytes : 0;
    char tiers[192];
    if (tier.full) {
        std::snprintf(tiers, sizeof tiers, "experts FULL in VRAM (no host expert tier)");
    } else {
        std::snprintf(tiers, sizeof tiers, "pinned %llu (%.2f GiB) pageable %llu (%.2f GiB) PACK %llu (%.2f GiB)",
                      (unsigned long long)pinned_n, (double)tier.pin_bytes / kGiB,
                      (unsigned long long)pageable_n, (double)tier.pageable_bytes / kGiB,
                      (unsigned long long)pack_n, (double)pack_b / kGiB);
    }
    const double allocated_gib = host_allocated_gib();
    const DiskIoSample io_now = read_proc_self_io();
    const uint64_t load_disk_bytes = (load_io_start.valid && io_now.valid && io_now.read_bytes >= load_io_start.read_bytes)
        ? io_now.read_bytes - load_io_start.read_bytes : 0;
    if (h.explicit_was_capped) {
        const double safe = h.available > h.reserve ? (double)(h.available - h.reserve) / kGiB : 0.0;
        std::fprintf(stderr, "[ncx] RAM: --ram-gib %.2f exceeds available-reserve %.2f GiB; capped to %.2f GiB\n",
                     in.explicit_gib, safe, (double)h.base_budget / kGiB);
    }
    std::fprintf(stderr,
                 "[ncx] RAM: available %.2f GiB, reserve %.2f, budget %.2f, mandatory %.2f [kv %.2f, emb %.2f, ckpt %.2f, park %.2f, cpu %.2f, pinned_base %.2f, staging %.2f], "
                 "expert budget %.2f, allocated %.2f; %s; failures pinned %llu/%llu pageable %llu/%llu; staging %s (%.2f MiB); "
                 "load_peak %.2f GiB; startup PACK %llu accesses (%.2f GiB), disk read %.2f GiB\n",
                 (double)h.available / kGiB, (double)h.reserve / kGiB, (double)h.base_budget / kGiB, (double)h.mandatory / kGiB,
                 (double)in.kv_host / kGiB, (double)in.embeddings / kGiB, (double)in.checkpoints / kGiB, (double)in.parking / kGiB,
                 (double)(in.cpu_workers + in.cpu_staging) / kGiB, (double)in.pinned_fixed / kGiB, (double)h.staging_bytes / kGiB,
                 (double)h.expert_tier_budget / kGiB, allocated_gib, tiers,
                 (unsigned long long)tier.pin_alloc_failures, (unsigned long long)tier.pin_alloc_attempts,
                 (unsigned long long)tier.pageable_alloc_failures, (unsigned long long)tier.pageable_alloc_attempts,
                 tier.stage_unavailable ? "unavailable" : tier.h_stage ? "ready" : "off", (double)stage_b / 1048576.0,
                 (double)in.load_peak / kGiB,
                 (unsigned long long)tier.startup_pack_accesses, (double)tier.startup_pack_bytes / kGiB,
                 (double)load_disk_bytes / kGiB);
}

bool Engine::resolve_kv_offload(std::string& err) {
    kvoff = KvOffloadConfig{};
    kv_verify = false;
    idx_offload = false;
    idx_cache_tokens = 0;
    idx_type = NcKvType::BF16;
    kv_type = NcKvType::BF16;
    dump_topk_path.clear();
    dump_topk_tail = dump_topk_prompt = dump_topk_from = dump_topk_to = 0;
    if (const char* v = std::getenv("NCX_DUMP_TOPK")) dump_topk_path = v;
    if (const char* v = std::getenv("NCX_DUMP_TOPK_TAIL")) {
        if (!ncx_parse_nonnegative_int(std::string(v), dump_topk_tail)) {
            err = "NCX_DUMP_TOPK_TAIL must be a non-negative integer";
            return false;
        }
    }
    if (!dump_topk_path.empty() && dump_topk_tail == 0) {
        err = "NCX_DUMP_TOPK requires NCX_DUMP_TOPK_TAIL > 0";
        return false;
    }
    auto parse_type = [&](const char* env, NcKvType& out) -> bool {
        const char* v = std::getenv(env);
        if (!v) return true;
        if (std::strcmp(v, "bf16") == 0) { out = NcKvType::BF16; return true; }
        if (std::strcmp(v, "q8_0") == 0) { out = NcKvType::Q8_0; return true; }
        err = std::string(env) + " must be bf16 or q8_0";
        return false;
    };
    if (!parse_type("NCX_IDX_TYPE", idx_type)) return false;
    if (!parse_type("NCX_KV_TYPE", kv_type)) return false;
    qcheck = env_flag_enabled("NCX_QCHECK");
    const bool off = env_flag_enabled("NCX_KV_OFFLOAD");
    if (kv_type == NcKvType::Q8_0 && !off) {
        err = "NCX_KV_TYPE=q8_0 requires NCX_KV_OFFLOAD=1";
        return false;
    }
#if defined(STRATA_USE_HIP)
    if (idx_type == NcKvType::Q8_0) {
        err = "NCX_IDX_TYPE=q8_0 is not supported in the HIP build";
        return false;
    }
#endif
    if (qcheck) {
        if (idx_type != NcKvType::BF16 || kv_type != NcKvType::BF16) {
            err = "NCX_QCHECK=1 requires NCX_IDX_TYPE=bf16 and NCX_KV_TYPE=bf16 (BF16 reference path)";
            return false;
        }
        if (off || env_flag_enabled("NCX_ELASTIC_KV")) {
            err = "NCX_QCHECK=1 requires NCX_KV_OFFLOAD=0 and NCX_ELASTIC_KV=0";
            return false;
        }
    }
    idx_offload = env_flag_enabled("NCX_IDX_OFFLOAD");
    if (idx_offload) {
        if (idx_type != NcKvType::BF16) {
            err = "NCX_IDX_OFFLOAD=1 requires NCX_IDX_TYPE=bf16";
            return false;
        }
        if (qcheck) {
            err = "NCX_IDX_OFFLOAD=1 is incompatible with NCX_QCHECK=1";
            return false;
        }
#if defined(STRATA_USE_HIP)
        err = "NCX_IDX_OFFLOAD=1 is not supported in the HIP build";
        return false;
#endif
        if (env_flag_enabled("NCX_ELASTIC_KV")) {
            err = "NCX_IDX_OFFLOAD=1 and NCX_ELASTIC_KV=1 are incompatible";
            return false;
        }
        int cache_tokens = kKvCacheTokensDefault;
        if (const char* v = std::getenv("NCX_IDX_CACHE_TOKENS")) {
            const std::string sv(v);
            if (!ncx_parse_nonnegative_int(sv, cache_tokens)) {
                err = "NCX_IDX_CACHE_TOKENS must be a non-negative integer";
                return false;
            }
        }
        if (max_ctx > 0 && cache_tokens > max_ctx) cache_tokens = max_ctx;
        idx_cache_tokens = cache_tokens;
    }
    if (!off) {
        kv_stats_enabled = false;
        return true;
    }
#if defined(STRATA_USE_HIP)
    err = "NCX_KV_OFFLOAD=1 is not supported in the HIP build";
    return false;
#endif
    if (env_flag_enabled("NCX_ELASTIC_KV")) {
        err = "NCX_KV_OFFLOAD=1 and NCX_ELASTIC_KV=1 are incompatible (both manage the DSA KV cache)";
        return false;
    }
    int cache_tokens = kKvCacheTokensDefault;
    if (const char* v = std::getenv("NCX_KV_CACHE_TOKENS")) {
        const std::string sv(v);
        if (!ncx_parse_nonnegative_int(sv, cache_tokens)) {
            err = "NCX_KV_CACHE_TOKENS must be a non-negative integer";
            return false;
        }
    }
    if (max_ctx > 0 && cache_tokens > max_ctx) cache_tokens = max_ctx;
    int work_rows = kKvWorkRowsMax;
    if (const char* v = std::getenv("NCX_KV_WORK_ROWS")) {
        const std::string sv(v);
        if (!ncx_parse_nonnegative_int(sv, work_rows) || work_rows < DSA_TOPK || work_rows > kKvWorkRowsMax) {
            err = "NCX_KV_WORK_ROWS must be an integer in [2048, 65536]";
            return false;
        }
    }
    kvoff.on = true;
    kvoff.cache_tokens = cache_tokens;
    kv_verify = env_flag_enabled("NCX_KV_VERIFY");
    kv_work_rows_requested = work_rows;
    kv_stats_enabled = kv_verify || prof || kv_stats_requested || std::getenv("NCX_KV_STATS") != nullptr;
    return true;
}

void Engine::alloc_kv_offload_buffers() {
    if (!kvoff.on) return;
    uint8_t* base = nullptr;
    if (kv_work.in_arena) {
        base = d_shared_scratch + kv_work.offset;
    } else {
        base = dalloc<uint8_t>((size_t)kv_work.bytes, &bytes_state);
    }
    for (int sl = 0; sl < 2; ++sl) {
        kv_slot[sl].k = reinterpret_cast<bf16*>(base + kv_work.slot[sl].k_off);
        kv_slot[sl].v = reinterpret_cast<bf16*>(base + kv_work.slot[sl].v_off);
        kv_slot[sl].uniq = reinterpret_cast<int32_t*>(base + kv_work.slot[sl].uniq_off);
        kv_slot[sl].local = reinterpret_cast<int32_t*>(base + kv_work.slot[sl].local_off);
    }
    d_kv_stats = dalloc<unsigned long long>(kKvStats, &bytes_state);
    CK(cudaMemset(d_kv_stats, 0, kKvStats * sizeof(unsigned long long)));
    CK(cudaMallocHost(&h_kv_topk, (size_t)Tmax * DSA_TOPK * 4ull));
    host_lock_region(h_kv_topk, (size_t)Tmax * DSA_TOPK * 4ull, "KV offload top-k staging");
    for (int sl = 0; sl < 2; ++sl) {
        const size_t uniq_b = (size_t)kv_work.rows * 4ull;
        const size_t local_b = (size_t)kKvQueryGroup * DSA_TOPK * 4ull;
        CK(cudaMallocHost(&h_kv_uniq[sl], uniq_b));
        host_lock_region(h_kv_uniq[sl], uniq_b, "KV offload metadata staging");
        CK(cudaMallocHost(&h_kv_local[sl], local_b));
        host_lock_region(h_kv_local[sl], local_b, "KV offload local-map staging");
    }
    kv_pos_map.assign((size_t)max_ctx, -1);
}

void Engine::sync_kv_offload_stats() {
    if (!kvoff.on || d_kv_stats == nullptr) return;
    CK(cudaStreamSynchronize(st));
    if (stkv != nullptr) CK(cudaStreamSynchronize(stkv));
    CK(cudaMemcpy(h_kv_stats, d_kv_stats, kKvStats * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
}

void Engine::log_kv_offload_stats(const char* tag) {
    if (!kvoff.on) return;
    if (!std::getenv("NCX_KV_STATS") && !kv_verify) return;
    sync_kv_offload_stats();
    const unsigned long long* s = h_kv_stats;
    const double rows = (double)s[0];
    const double gpu_hit = rows > 0.0 ? (double)(s[1] + s[2]) / rows : 0.0;
    const double ring_share = rows > 0.0 ? (double)s[2] / rows : 0.0;
    const double host_pair_bytes = 2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type);
    const double host_mib = (double)s[3] * host_pair_bytes / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[kv] %s: rows=%llu cur=%llu ring=%llu host=%llu | GPU hit %.1f%%, ring %.1f%%, host PCIe %.2f MiB | "
                 "verify rows=%llu bad_rows=%llu bad_u4=%llu, remap=%llu bad_remap=%llu | CPU dedup %.3fs, meta %.3fs, slot wait %.3fs, "
                 "idx wait %.3fs, idx copy %.2f ms, idx D2H %.2f MiB, idx H2D %.2f MiB\n",
                 tag, s[0], s[1], s[2], s[3], 100.0 * gpu_hit, 100.0 * ring_share, host_mib,
                 s[4], s[5], s[6], s[7], s[8], kv_cpu_dedup_s, kv_cpu_meta_s, kv_cpu_slot_wait_s, kv_cpu_wait_s, kv_idx_copy_ms,
                 (double)kv_idx_d2h_bytes / (1024.0 * 1024.0), (double)kv_idx_h2d_bytes / (1024.0 * 1024.0));
    if (kv_verify && (s[5] != 0 || s[6] != 0 || s[8] != 0)) {
        std::fprintf(stderr, "[kv-verify] FAILED: %llu bad rows, %llu bad uint4 chunks, %llu bad remap entries\n", s[5], s[6], s[8]);
        std::exit(9);
    }
}

void Engine::log_qcheck_stats(const char* tag) {
    if (!qcheck) return;
    CK(cudaStreamSynchronize(st));
    const int nd = (int)qc_kv_k.size();
    std::vector<double> met((size_t)nd * 9);
    std::vector<unsigned long long> tst((size_t)nd * 2);
    CK(cudaMemcpy(met.data(), d_qc_metrics, met.size() * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tst.data(), d_qc_topk_stats, tst.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    static const char* cname[3] = {"kv_only", "idx_only", "both"};
    double sum[3][3] = {};
    unsigned long long tmatch = 0, trows = 0;
    for (int li = 0; li < nd; ++li) {
        std::fprintf(stderr, "[qcheck] %s layer%d:", tag, li);
        const unsigned long long rows = tst[(size_t)li * 2 + 1];
        const unsigned long long match = tst[(size_t)li * 2 + 0];
        trows += rows;
        tmatch += match;
        if (rows > 0) std::fprintf(stderr, " idx_top2048 %.4f (%.1f/%d, rows=%llu)", (double)match / ((double)rows * DSA_TOPK),
                                   rows ? (double)match / (double)rows : 0.0, DSA_TOPK, rows);
        else std::fprintf(stderr, " idx_top2048 n/a");
        for (int c = 0; c < 3; ++c) {
            const double* a = &met[((size_t)li * 3 + (size_t)c) * 3];
            const double sr2 = a[0], sv2 = a[1], sr = a[2];
            sum[c][0] += sr2; sum[c][1] += sv2; sum[c][2] += sr;
            if (sr2 > 0.0 && sv2 > 0.0) {
                const double cos = sr / std::sqrt(sr2 * sv2);
                const double rel = std::sqrt(std::max(0.0, (sr2 + sv2 - 2.0 * sr) / sr2));
                std::fprintf(stderr, " | %s cos %.8f relL2 %.6f", cname[c], cos, rel);
            }
        }
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "[qcheck] %s all:", tag);
    if (trows > 0) std::fprintf(stderr, " idx_top2048 %.4f (%.1f/%d, rows=%llu)", (double)tmatch / ((double)trows * DSA_TOPK),
                                (double)tmatch / (double)trows, DSA_TOPK, trows);
    else std::fprintf(stderr, " idx_top2048 n/a");
    for (int c = 0; c < 3; ++c) {
        const double sr2 = sum[c][0], sv2 = sum[c][1], sr = sum[c][2];
        if (sr2 > 0.0 && sv2 > 0.0) {
            const double cos = sr / std::sqrt(sr2 * sv2);
            const double rel = std::sqrt(std::max(0.0, (sr2 + sv2 - 2.0 * sr) / sr2));
            std::fprintf(stderr, " | %s cos %.8f relL2 %.6f", cname[c], cos, rel);
        }
    }
    std::fprintf(stderr, "\n");
}

bool Engine::build_mem_estimate(bool kv_is_elastic, bool pp_supported, MemEstimate& e) {
    e = MemEstimate{};
    e.wscratch_elems = 1;
    auto opt = [&](const std::string& n) -> const ncx::Tensor* {
        const ncx::Tensor* t = pack.find(n);
        if (!t) t = pack.find("model." + n);
        return t;
    };
    auto need_t = [&](const std::string& n) -> const ncx::Tensor* {
        const ncx::Tensor* t = opt(n);
        if (!t) e.error = "missing tensor " + n;
        return t;
    };
    std::vector<uint64_t> state_layer;  // per-layer persistent state, allocated after the trunk arena
    auto add_trunk = [&](uint64_t b) { e.trunk += b; if (b) e.trunk_aligned += align_up_256(b); };
    auto add_state = [&](uint64_t b) { e.state += b; if (b) e.pre_allocs.push_back(b); };
    auto add_state_early = [&](uint64_t b) { e.state += b; if (b) state_layer.push_back(b); };
    auto add_scratch = [&](uint64_t b) { e.scratch += b; if (b) e.pre_allocs.push_back(b); };
    auto up_bf16 = [&](const std::string& n, int64_t N, int64_t K) -> bool {
        const ncx::Tensor* t = need_t(n);
        if (!t) return false;
        if (t->numel() != N * K) { e.error = "tensor " + n + " shape mismatch"; return false; }
        add_trunk((uint64_t)N * (uint64_t)K * 2ull);
        return true;
    };
    auto up_f32 = [&](const std::string& n, int64_t elems) -> bool {
        const ncx::Tensor* t = need_t(n);
        if (!t) return false;
        if (t->numel() != elems || t->code != ncx::C_F32) { e.error = "tensor " + n + " F32 shape mismatch"; return false; }
        add_trunk((uint64_t)elems * 4ull);
        return true;
    };
    auto up_q = [&](const std::string& n, int64_t N, int64_t K) -> bool {
        const ncx::Tensor* t = need_t(n);
        if (!t) return false;
        if (t->numel() != N * K) { e.error = "tensor " + n + " shape mismatch"; return false; }
        const uint64_t nk = (uint64_t)N * (uint64_t)K;
        bool quantized = false;
        if (t->code == ncx::C_S8_K && (K % 512) == 0) {
            add_trunk(nk);
            add_trunk((nk / 64ull) * 4ull);
            e.has_int8_trunk = true;
            quantized = true;
        } else if ((t->code == ncx::C_S4_K || t->code == ncx::C_S5_K || t->code == ncx::C_S6_K) && (K % 256) == 0) {
            add_trunk((uint64_t)t->bytes);
            quantized = true;
        } else {
            add_trunk(nk * 2ull);
        }
        if (quantized && (n.find("layers.") == 0 || n == "output.weight"))
            e.wscratch_elems = std::max(e.wscratch_elems, n == "output.weight" ? (uint64_t)0 : nk);
        return true;
    };

    // small fixed device buffers allocated right after the runtime init
    add_scratch(64ull * 4ull);  // d_amax_id
    add_scratch(64ull * 4ull);  // d_amax_val
    add_scratch(2048ull);       // d_e8p

    const ncx::Tensor* embed = need_t("tok_embeddings.weight");
    if (!embed) return false;
    const uint64_t emb_rb = ncx::matrix_bytes(embed->code, 1, H);
    if (!up_q("output.weight", VOCAB, H)) return false;
    if (!up_bf16("norm.weight", 1, H)) return false;
    if (!up_f32("wide_residual_readout.read_logit", 3)) return false;
    add_trunk((uint64_t)LAT * 2ull);  // ones768

    int ndsa = 0;
    e.ngdp = 0;
    e.moe_layers = (int)pack.moe_ids.size();
    for (int lid : pack.layer_ids) {
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (opt(p + "attention_norm.weight")) {
            if (!up_bf16(p + "attention_norm.weight", 1, H)) return false;
            if (!up_f32(p + "attention_connection.reader.read_logit", 3)) return false;
            if (!up_f32(p + "attention_connection.writer.write_logit", 3)) return false;
            if (!up_f32(p + "attention_connection.writer.discount.retention_logit", 3)) return false;
            if (opt(p + "attention.w_gdp_in.weight")) {
                ++e.ngdp;
                const bool has_decay = opt(p + "attention.w_decay.weight") != nullptr;
                const bool has_beta = opt(p + "attention.w_beta.weight") != nullptr;
                if (has_decay != has_beta) {
                    e.error = "layer " + std::to_string(lid) + ": GDP needs both attention.w_decay.weight and attention.w_beta.weight (or neither)";
                    return false;
                }
                if (has_decay) {
                    if (!up_q(p + "attention.w_gdp_in.weight", GDP_CORE, H)) return false;
                    if (!up_bf16(p + "attention.w_decay.weight", DD, H)) return false;
                    if (!up_bf16(p + "attention.w_beta.weight", DB, H)) return false;
                } else {
                    if (!up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H)) return false;
                }
                if (!up_q(p + "attention.wo.weight", H, DG)) return false;
                if (!up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4)) return false;
                if (!up_f32(p + "attention.decay.A_log", GDP_HEADS)) return false;
                if (!up_f32(p + "attention.decay.dt_bias", GDP_HEADS)) return false;
                if (!up_bf16(p + "attention.o_norm.weight", 1, DG)) return false;
                add_state_early((uint64_t)DQ * 3ull * 2ull);
                add_state_early((uint64_t)DK * 3ull * 2ull);
                add_state_early((uint64_t)DV * 3ull * 2ull);
                add_state_early((uint64_t)GDP_HEADS * (uint64_t)GDP_V * (uint64_t)GDP_QK * 4ull);
            } else {
                ++ndsa;
                if (!up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H)) return false;
                if (!up_bf16(p + "attention.wk.weight", ATT_HD, H)) return false;
                if (!up_bf16(p + "attention.wv.weight", ATT_HD, H)) return false;
                if (!up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD)) return false;
                if (!up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H)) return false;
                if (!up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H)) return false;
                if (!up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H)) return false;
                if (!up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H)) return false;
                if (!up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD)) return false;
                if (!up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD)) return false;
                if (!up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H)) return false;
                const uint64_t idx_bpt = idx_key_row_bytes(idx_type);
                const uint64_t idx_vram_tokens = idx_offload ? (uint64_t)idx_cache_tokens : (uint64_t)max_ctx;
                if (kvoff.on) {
                    const uint64_t cache_kv_bytes = kv_offload_gpu_cache_bytes_for(1, kvoff.cache_tokens, kv_type);
                    if (cache_kv_bytes > 0) {
                        add_state_early(cache_kv_bytes / 2ull);  // recent ring cache K
                        add_state_early(cache_kv_bytes / 2ull);  // recent ring cache V
                    }
                    if (idx_vram_tokens > 0) add_state_early(idx_vram_tokens * idx_bpt);
                } else if (!kv_is_elastic) {
                    add_state_early((uint64_t)max_ctx * (uint64_t)ATT_HD * 2ull);
                    add_state_early((uint64_t)max_ctx * (uint64_t)ATT_HD * 2ull);
                    if (idx_vram_tokens > 0) add_state_early(idx_vram_tokens * idx_bpt);
                }
            }
        }
        if (opt(p + "ffn_norm.weight")) {
            if (!up_bf16(p + "ffn_norm.weight", 1, H)) return false;
            if (!up_f32(p + "ffn_connection.reader.read_logit", 3)) return false;
            if (!up_f32(p + "ffn_connection.writer.write_logit", 3)) return false;
            if (!up_f32(p + "ffn_connection.writer.discount.retention_logit", 3)) return false;
            if (opt(p + "ffn.ffn.w1.weight")) {
                if (!up_q(p + "ffn.ffn.w1.weight", 12288, H)) return false;
                if (!up_q(p + "ffn.ffn.w2.weight", H, 12288)) return false;
            } else {
                if (!up_f32(p + "shortcut_moe_reader.read_logit", 3)) return false;
                if (!up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H)) return false;
                if (!up_bf16(p + "gate.weight", NEXP, H)) return false;
                if (!up_f32(p + "router_biases", NEXP)) return false;
                if (!up_bf16(p + "routed_expert_down_proj.weight", LAT, H)) return false;
                if (!up_bf16(p + "routed_expert_up_proj.weight", H, LAT)) return false;
                if (!up_q(p + "shared_experts.w1.weight", IDIM, H)) return false;
                if (!up_q(p + "shared_experts.w2.weight", H, IDIM)) return false;
            }
        }
    }

    if (e.trunk_aligned) e.pre_allocs.push_back(e.trunk_aligned);  // single persistent trunk arena
    for (uint64_t b : state_layer) if (b) e.pre_allocs.push_back(b);

    const uint64_t T = (uint64_t)Tmax;
    // shared scratch arena (allocated before the row scratch; xs.a lives inside it)
    const SharedScratchLayout ssl = shared_scratch_layout(Tmax, max_ctx, wy_sub(), e.wscratch_elems, Tmax > 8, !f16tc_possible(), pp_max,
                                                          expert_scratch_a_needed());
    kv_work = kvoff.on ? choose_kv_work_layout(ssl.total, kv_work_rows_requested) : KvWorkLayout{};
    add_scratch(ssl.total);
    // alloc_row_scratch(T): one 256-byte-aligned arena; lifetimes overlaid by RowScratchLayout.
    const RowScratchLayout rsl = row_scratch_layout(T, emb_rb, kvoff.on && kv_type == NcKvType::Q8_0, mixer_expert_overlay());
    add_scratch(rsl.total);

    const uint64_t logit_rows = want_golden ? (uint64_t)std::min(Tmax, 8) : 1ull;
    add_scratch(logit_rows * (uint64_t)VOCAB * 4ull);
    if (want_tkbench) add_scratch(512ull << 20);
    add_scratch(8ull * 12288ull * 4ull);
    const char* ppe = std::getenv("NCX_PP_TRUNK");
    const bool use_pp = e.has_int8_trunk && Tmax >= 32 && pp_supported && !(ppe && std::atoi(ppe) == 0);
    if (use_pp) {
        const uint64_t n = (uint64_t)Tmax * 12288ull;
        add_scratch(n);
        add_scratch(n);
        add_scratch(n / 128ull * 4ull);
    }
    add_scratch((uint64_t)NEXP * sizeof(ncx::ExpDesc));
    if (kvoff.on) {
        if (!kv_work.in_arena) add_state(kv_work.bytes);
        add_state(kv_offload_gpu_stats_bytes());
    }
    if (qcheck) {
        for (int i = 0; i < ndsa; ++i) {
            add_scratch((uint64_t)max_ctx * (uint64_t)nc_kv_row_bytes(ATT_HD, NcKvType::Q8_0));
            add_scratch((uint64_t)max_ctx * (uint64_t)nc_kv_row_bytes(ATT_HD, NcKvType::Q8_0));
            add_scratch((uint64_t)max_ctx * (uint64_t)idx_key_row_bytes(NcKvType::Q8_0));
        }
        add_scratch((uint64_t)Tmax * (uint64_t)DSA_TOPK * 4ull);
        add_scratch((uint64_t)Tmax * (uint64_t)ATT_HEADS * (uint64_t)ATT_HD * 2ull);
        add_scratch((uint64_t)ndsa * 9ull * sizeof(double));
        add_scratch((uint64_t)ndsa * 2ull * sizeof(unsigned long long));
        add_scratch((uint64_t)kKvWorkRowsQc * (uint64_t)ATT_HD * 2ull);
        add_scratch((uint64_t)kKvWorkRowsQc * (uint64_t)ATT_HD * 2ull);
        add_scratch((uint64_t)kKvWorkRowsQc * 4ull);
        add_scratch((uint64_t)kKvQueryGroup * (uint64_t)DSA_TOPK * 4ull);
    }

    e.ndsa = ndsa;
    e.emb_rb = emb_rb;
    e.ssl = ssl;
    e.use_pp = use_pp;
    e.logit_rows = logit_rows;
    {
        auto add = [](std::vector<std::pair<std::string, uint64_t>>& v, const std::string& n, uint64_t b) {
            if (b) v.emplace_back(n, b);
        };
        add(e.state_detail, "gdp_conv_ssm_state", (uint64_t)e.ngdp * ((uint64_t)DQ * 3 * 2 + (uint64_t)DK * 3 * 2 + (uint64_t)DV * 3 * 2 + (uint64_t)GDP_HEADS * GDP_V * GDP_QK * 4));
        e.idx_host = idx_offload ? idx_offload_host_bytes_for(ndsa, max_ctx, idx_type) : 0;
        if (kvoff.on) {
            add(e.state_detail, "idx_key_cache", idx_offload ? idx_offload_vram_bytes_for(ndsa, idx_cache_tokens, idx_type)
                                                            : (uint64_t)ndsa * (uint64_t)max_ctx * idx_key_row_bytes(idx_type));
            add(e.state_detail, "kv_ring_cache", kv_offload_gpu_cache_bytes_for(ndsa, kvoff.cache_tokens, kv_type));
            if (!kv_work.in_arena) add(e.state_detail, "kv_work_dedicated", kv_work.bytes);
            add(e.state_detail, "kv_stats", kv_offload_gpu_stats_bytes());
        } else if (!kv_is_elastic) {
            add(e.state_detail, "kv_plain_cache", (uint64_t)ndsa * (uint64_t)max_ctx * ((uint64_t)ATT_HD * 2 * 2));
            add(e.state_detail, "idx_key_cache", idx_offload ? idx_offload_vram_bytes_for(ndsa, idx_cache_tokens, idx_type)
                                                            : (uint64_t)ndsa * (uint64_t)max_ctx * idx_key_row_bytes(idx_type));
        }
        if (kv_is_elastic) add(e.state_detail, "elastic_kv_init", e.elastic_kv_init);

        e.rsl = rsl;
        e.row_total = rsl.total;
    }
    e.total_experts = pack.experts.size();
    e.n4 = pack.sec_len[4];
    uint32_t max_slab = 0;
    for (const auto& x : pack.experts) max_slab = std::max(max_slab, gpu_slab_bytes(x));
    e.max_slab = max_slab;
    e.expert_table = (uint64_t)e.total_experts * sizeof(ncx::ExpDesc);
    e.order.resize(e.total_experts);
    std::iota(e.order.begin(), e.order.end(), 0);
    std::stable_sort(e.order.begin(), e.order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });

    // Host RAM budget inputs include the fixed pinned buffers (h_emb_raw, pair/table rings, CPU staging),
    // embeddings, KV offload, checkpoints/parking and the CPU expert workers; the expert tiers add their own.
    e.host_inputs = host_budget_inputs();
    e.expert_bank_bytes = all_expert_bytes();
    e.staging_ring_request = (uint64_t)Tier::NSTAGE * max_slab;
    e.pinned_base_host = e.host_inputs.pinned_fixed + (kvoff.on ? kv_offload_host_pinned_bytes_for(ndsa, max_ctx, Tmax, kv_work.rows, kv_type) : 0) +
                         (idx_offload ? idx_offload_host_bytes_for(ndsa, max_ctx, idx_type) : 0);
    e.pinned_base_pt = pinned_page_table_bytes(e.pinned_base_host);
    e.cpu_side = (uint64_t)std::min(Tmax, 8) * (uint64_t)TOPK * ((uint64_t)LAT * 4ull + 4ull);
    if (kv_is_elastic) {
        // Elastic KV reserves VA for the whole context but maps its initial chunks before the first token:
        // count that physical mapping (ctx=8192: 80 MiB, the full reservation) against the pool budget.
        e.elastic_kv_init = elastic_kv_initial_bytes(ndsa, max_ctx, Tmax, plan_alloc_granule_bytes(), (size_t)idx_key_row_bytes(idx_type));
        e.state += e.elastic_kv_init;
    }
    trunk_arena_request = e.trunk_aligned;
    return true;
}

std::string Engine::plan_detail_json(const MemEstimate& e) const {
    const char* itn = idx_type == NcKvType::Q8_0 ? "q8_0" : "bf16";
    const char* ktn = kv_type == NcKvType::Q8_0 ? "q8_0" : "bf16";
    const uint64_t T = (uint64_t)Tmax;
    const bool kv_q8 = kvoff.on && kv_type == NcKvType::Q8_0;
    const RowScratchLayout& r = e.rsl;
    auto mib = [](uint64_t b) { return (double)b / 1048576.0; };
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    o << ",\"detail\":{";
    o << "\"tmax\":" << Tmax << ",\"pp_max\":" << pp_max << ",\"max_ctx\":" << max_ctx
      << ",\"ndsa\":" << e.ndsa << ",\"ngdp\":" << e.ngdp << ",\"moe_layers\":" << e.moe_layers
      << ",\"idx_type\":\"" << itn << "\",\"kv_type\":\"" << ktn << "\""
      << ",\"kv_offload\":" << (kvoff.on ? "true" : "false")
      << ",\"kv_cache_tokens\":" << (kvoff.on ? kvoff.cache_tokens : 0)
      << ",\"idx_offload\":" << (idx_offload ? "true" : "false")
      << ",\"idx_cache_tokens\":" << (idx_offload ? idx_cache_tokens : 0)
      << ",\"idx_host_bytes\":" << e.idx_host
      << ",\"idx_host_mib\":" << mib(e.idx_host)
      << ",\"idx_row_bytes\":" << idx_key_row_bytes(idx_type)
      << ",\"kv_row_bytes\":" << nc_kv_row_bytes(ATT_HD, kv_type)
      << ",\"expert_overlay\":" << (r.expert_overlay ? "true" : "false")
      << ",\"xs_a_resident\":" << (e.ssl.xs_a_included ? "true" : "false");
    const KvWorkLayout kw = kvoff.on ? kv_work : KvWorkLayout{};
    const SharedScratchLayout& ssl = e.ssl;
    o << ",\"shared_scratch\":{\"total_bytes\":" << ssl.total << ",\"total_mib\":" << mib(ssl.total) << ","
      << "\"xs_a\":{\"included\":" << (ssl.xs_a_included ? "true" : "false") << ",\"logical_bytes\":" << ssl.xs_a
      << ",\"mib\":" << mib(ssl.xs_a) << ",\"offset\":0},"
      << "\"gdp_wy\":{\"bytes\":" << ssl.gdp_wy << ",\"mib\":" << mib(ssl.gdp_wy) << ",\"offset\":0},"
      << "\"idx_scores\":{\"bytes\":" << ssl.idx_scores << ",\"mib\":" << mib(ssl.idx_scores) << ",\"offset\":0,"
      << "\"rows\":" << shared_idx_score_rows(Tmax, pp_max) << "},"
      << "\"wscratch\":{\"bytes\":" << ssl.wscratch << ",\"mib\":" << mib(ssl.wscratch) << ",\"offset\":" << ssl.wscratch_off << "},"
      << "\"idx_topk_scratch\":{\"bytes\":" << ssl.idx_topk << ",\"mib\":" << mib(ssl.idx_topk) << ",\"offset\":" << ssl.idx_topk_off << "},"
      << "\"kv_work\":{\"rows\":" << kw.rows << ",\"bytes\":" << kw.bytes << ",\"mib\":" << mib(kw.bytes)
      << ",\"in_arena\":" << (kw.in_arena ? "true" : "false") << ",\"offset\":" << kw.offset
      << ",\"slot0_k\":" << (uint64_t)kw.rows * ATT_HD * 2ull
      << ",\"slot0_v\":" << (uint64_t)kw.rows * ATT_HD * 2ull
      << ",\"slot0_uniq\":" << (uint64_t)kw.rows * 4ull
      << ",\"slot0_local\":" << (uint64_t)kKvQueryGroup * DSA_TOPK * 4ull
      << ",\"slot1_k\":" << (uint64_t)kw.rows * ATT_HD * 2ull
      << ",\"slot1_v\":" << (uint64_t)kw.rows * ATT_HD * 2ull
      << ",\"slot1_uniq\":" << (uint64_t)kw.rows * 4ull
      << ",\"slot1_local\":" << (uint64_t)kKvQueryGroup * DSA_TOPK * 4ull << "}}";

    o << ",\"row_scratch\":{\"total_bytes\":" << r.total << ",\"total_mib\":" << mib(r.total)
      << ",\"union_bytes\":" << r.union_bytes << ",\"union_mib\":" << mib(r.union_bytes)
      << ",\"buffers\":[";
    bool first = true;
    auto emit = [&](const char* name, uint64_t off, uint64_t bytes, const char* alias) {
        if (!first) o << ",";
        first = false;
        o << "{\"name\":\"" << name << "\",\"offset\":" << off << ",\"bytes\":" << bytes << ",\"mib\":" << mib(bytes);
        if (alias && alias[0]) o << ",\"alias\":\"" << alias << "\"";
        o << "}";
    };
    const char* ualias = r.expert_overlay ? "xs_h" : "mixer_union";
    const uint64_t row_h = T * (uint64_t)H * 2ull;
    const uint64_t row_lat = T * (uint64_t)LAT * 2ull;
    emit("d_emb_raw", r.emb_raw, T * e.emb_rb, ualias);
    emit("d_streams", r.streams, T * (uint64_t)R * H * 4ull, "");
    emit("d_emb", r.emb, row_h, ualias);
    emit("d_normed", r.normed, row_h, "d_mixer/d_ffn_in/d_ffn_out");
    emit("d_shortcut", r.shortcut, row_h, ualias);
    emit("d_mixer", r.mixer, row_h, "d_normed");
    emit("d_ffn_in", r.ffn_in, row_h, "d_normed");
    emit("d_ffn_out", r.ffn_out, row_h, "d_normed");
    emit("d_shared_out", r.shared_out, row_h, "");
    emit("d_routed_out", r.routed_out, row_h, "");
    emit("d_shared_inter", r.shared_inter, T * (uint64_t)IDIM * 2ull, "d_dense_inter");
    emit("d_dense_inter", r.dense_inter, T * 12288ull * 2ull, "mixer_union");
    emit("d_gdp_fused", r.gdp_fused, T * (uint64_t)GDP_FUSED * 2ull, ualias);
    emit("d_gdp_q", r.gdp_q, T * (uint64_t)DQ * 2ull, ualias);
    emit("d_gdp_k", r.gdp_k, T * (uint64_t)DK * 2ull, ualias);
    emit("d_gdp_v", r.gdp_v, T * (uint64_t)DV * 2ull, ualias);
    emit("d_gdp_qc", r.gdp_qc, T * (uint64_t)DQ * 2ull, "d_gdp_fused");
    emit("d_gdp_kc", r.gdp_kc, T * (uint64_t)DK * 2ull, "d_gdp_fused");
    emit("d_gdp_vc", r.gdp_vc, T * (uint64_t)DV * 2ull, "d_gdp_fused");
    emit("d_gdp_gate", r.gdp_gate, T * (uint64_t)DG * 2ull, ualias);
    emit("d_gdp_decay", r.gdp_decay, T * (uint64_t)DD * 2ull, ualias);
    emit("d_gdp_beta", r.gdp_beta, T * (uint64_t)DB * 2ull, ualias);
    emit("d_gdp_o", r.gdp_o, T * (uint64_t)DG * 2ull, ualias);
    emit("d_gdp_onorm", r.gdp_onorm, T * (uint64_t)DG * 2ull, ualias);
    emit("d_dsa_q", r.dsa_q, T * (uint64_t)ATT_HEADS * ATT_HD * 2ull, ualias);
    emit("d_dsa_k", r.dsa_k, T * (uint64_t)ATT_HD * 2ull, ualias);
    emit("d_dsa_v", r.dsa_v, T * (uint64_t)ATT_HD * 2ull, ualias);
    if (kv_q8) {
        const uint64_t qb = (uint64_t)(ATT_HD / 32) * 34ull;
        emit("d_kq", r.kq, T * qb, ualias);
        emit("d_vq", r.vq, T * qb, ualias);
    }
    emit("d_dsa_o", r.dsa_o, T * (uint64_t)ATT_HEADS * ATT_HD * 2ull, ualias);
    emit("d_idx_qin", r.idx_qin, T * (uint64_t)H * 2ull, ualias);
    emit("d_idx_q", r.idx_q, T * (uint64_t)IDX_HEADS * IDX_HD * 2ull, ualias);
    emit("d_idx_k", r.idx_k, T * (uint64_t)IDX_HD * 2ull, ualias);
    emit("d_idx_kn", r.idx_kn, T * (uint64_t)IDX_HD * 2ull, ualias);
    emit("d_idx_w", r.idx_w, T * (uint64_t)IDX_HEADS * 2ull, ualias);
    emit("d_idx_topk", r.idx_topk, T * (uint64_t)DSA_TOPK * 4ull, ualias);
    const uint64_t split_slots = std::max<uint64_t>(T, 256ull);
    emit("d_split_o", r.split_o, split_slots * (uint64_t)ATT_HEADS * ATT_HD * 4ull, ualias);
    emit("d_split_ml", r.split_ml, split_slots * (uint64_t)ATT_HEADS * 2ull * 4ull, ualias);
    emit("d_router", r.router, T * (uint64_t)NEXP * 4ull, ualias);
    emit("d_topk_ids", r.topk_ids, T * (uint64_t)TOPK * 4ull, "");
    emit("d_topk_wts", r.topk_wts, T * (uint64_t)TOPK * 4ull, "");
    emit("d_latent", r.latent, row_lat, "");
    emit("d_zroute", r.zroute, row_lat, "");
    emit("d_znorm", r.znorm, row_lat, "");
    emit("xs_h", r.xs_h, T * (uint64_t)TOPK * IDIM * 4ull, r.expert_overlay ? "hosts mixer_union" : "");
    emit("xs_y", r.xs_y, T * (uint64_t)TOPK * LAT * 4ull, "");
    emit("xs_aq", r.xs_aq, T * (uint64_t)TOPK * EXPERT_AQ_COLS, "");
    emit("xs_as", r.xs_as, T * (uint64_t)TOPK * EXPERT_AS_COLS * 4ull, "");
    emit("d_final_h", r.final_h, row_h, "");
    emit("d_pairs", r.pairs, T * (uint64_t)TOPK * 4ull, "");
    o << "]}";
    o << ",\"other_scratch\":[";
    first = true;
    auto emit2 = [&](const char* name, uint64_t bytes) {
        if (!first) o << ",";
        first = false;
        o << "{\"name\":\"" << name << "\",\"bytes\":" << bytes << ",\"mib\":" << mib(bytes) << "}";
    };
    emit2("d_amax_id+val+e8p", 64ull * 4ull * 2 + 2048ull);
    emit2("d_logits", e.logit_rows * (uint64_t)VOCAB * 4ull);
    if (want_tkbench) emit2("d_tkflush", 512ull << 20);
    emit2("d_xh", 8ull * 12288ull * 4ull);
    if (e.use_pp) {
        const uint64_t n = T * 12288ull;
        emit2("pp_trunk_ah", n);
        emit2("pp_trunk_al", n);
        emit2("pp_trunk_xs", n / 128ull * 4ull);
    }
    emit2("d_tab", (uint64_t)NEXP * sizeof(ncx::ExpDesc));
    if (qcheck) emit2("qcheck_shadow", (uint64_t)e.ndsa * ((uint64_t)max_ctx * (2ull * nc_kv_row_bytes(ATT_HD, NcKvType::Q8_0) + idx_key_row_bytes(NcKvType::Q8_0))) +
                                          (uint64_t)Tmax * DSA_TOPK * 4ull + (uint64_t)Tmax * ATT_HEADS * ATT_HD * 2ull +
                                          (uint64_t)e.ndsa * 9ull * 8ull + (uint64_t)e.ndsa * 2ull * 8ull + 2ull * kKvWorkRowsQc * ATT_HD * 2ull +
                                          (uint64_t)kKvWorkRowsQc * 4ull + (uint64_t)kKvQueryGroup * DSA_TOPK * 4ull);
    o << "],\"state_items\":[";
    first = true;
    for (const auto& it : e.state_detail) {
        if (!first) o << ",";
        first = false;
        o << "{\"name\":\"" << it.first << "\",\"bytes\":" << it.second << ",\"mib\":" << mib(it.second) << "}";
    }
    o << "],\"summary\":{\"scratch_bytes\":" << e.scratch << ",\"state_bytes\":" << e.state
      << ",\"trunk_bytes\":" << e.trunk << ",\"pinned_base_host\":" << e.pinned_base_host
      << ",\"pinned_base_pt\":" << e.pinned_base_pt << "}}";
    return o.str();
}
void Engine::effective_vram_budget(uint64_t phys_total_bytes, uint64_t& budget_total_bytes, uint64_t& reserve_bytes) const {
    const uint64_t phys_reserve = (uint64_t)(std::max(0.0, acfg.reserve_gib) * kGiB);
    budget_total_bytes = phys_total_bytes;
    reserve_bytes = phys_reserve;
    if (vram_cap_gib > 0.0) {
        const uint64_t cap_bytes = (uint64_t)(vram_cap_gib * kGiB);
        if (g_vram_reserve_mib >= 0.0) {
            // Explicit --vram-reserve-mib applies on top of min(phys_total, cap).
            budget_total_bytes = std::min<uint64_t>(phys_total_bytes, cap_bytes);
            reserve_bytes = (uint64_t)(g_vram_reserve_mib / 1024.0 * kGiB);
        } else {
            // User cap already excludes their reserve; keep physical reserve against card total only.
            const uint64_t phys_limit = phys_total_bytes > phys_reserve ? phys_total_bytes - phys_reserve : 0;
            if (cap_bytes <= phys_limit) {
                budget_total_bytes = cap_bytes;
                reserve_bytes = 0;
            } else {
                budget_total_bytes = phys_total_bytes;
                reserve_bytes = phys_reserve;
            }
        }
    }
}
Engine::Plan Engine::make_plan(uint64_t phys_total_bytes, uint64_t used_now_bytes, bool actual) {
    Plan p;
    p.actual = actual;
    uint64_t budget_total_bytes = 0, reserve = 0;
    effective_vram_budget(phys_total_bytes, budget_total_bytes, reserve);
    const uint64_t headroom = kRuntimeLoadReserve;
    p.service = (double)used_now_bytes / kGiB;
    p.budget = (double)budget_total_bytes / kGiB;
    p.reserve = (double)reserve / kGiB;
    p.headroom = (double)headroom / kGiB;
    bool kv_is_elastic = actual ? kv_unbacked() : env_flag_enabled("NCX_ELASTIC_KV");
    bool pp_supported = false;
#if !defined(STRATA_USE_HIP)
    pp_supported = actual ? (arch.sm >= 75) : true;
#endif
    MemEstimate e;
    const bool detail_on = std::getenv("NCX_PLAN_DETAIL") != nullptr;
    if (!build_mem_estimate(kv_is_elastic, pp_supported, e)) {
        p.ok = false;
        p.error = e.error.empty() ? "memory estimate failed" : e.error;
        if (detail_on) p.detail_json = plan_detail_json(e);
        return p;
    }
    if (detail_on) p.detail_json = plan_detail_json(e);
    p.trunk = (double)e.trunk / kGiB;
    p.state = (double)e.state / kGiB;
    p.scratch = (double)e.scratch / kGiB;
    p.max_slab = e.max_slab;
    const uint64_t gran = plan_alloc_granule_bytes();
    const uint64_t pre_fp = alloc_footprint_bytes(e.pre_allocs, gran);
    const uint64_t pinned_base_pt = e.pinned_base_pt;
    p.pinned = (double)pinned_base_pt / kGiB;
    const uint64_t fixed_fp = pre_fp + pinned_base_pt;
    const uint64_t kv_init = e.elastic_kv_init;
    const uint64_t future_budget = budget_total_bytes > used_now_bytes ? budget_total_bytes - used_now_bytes : 0;
    const uint64_t need_fixed = fixed_fp + kv_init + reserve + headroom;
    if (future_budget < need_fixed) {
        p.ok = false;
        p.experts = 0;
        p.total = (double)(used_now_bytes + fixed_fp + kv_init) / kGiB;
        char eb[256];
        std::snprintf(eb, sizeof(eb), "insufficient VRAM: fixed footprint %.3f GiB plus %.3f GiB reserve exceeds budget %.3f GiB",
                      (double)(used_now_bytes + fixed_fp + kv_init) / kGiB, (double)reserve / kGiB, p.budget);
        p.error = eb;
        return p;
    }
    const uint64_t avail_for_experts = future_budget - need_fixed;
    if (e.n4 + e.expert_table <= avail_for_experts) {
        const ncx::rambudget::HostBudgetResult hb = ncx::rambudget::plan_host_budget(e.host_inputs, 0, 0);
        if (!hb.ok) {
            p.ok = false;
            p.error = hb.error;
            return p;
        }
        p.host = hb;
        p.ram_available = (double)hb.available / kGiB;
        p.ram_reserve = (double)hb.reserve / kGiB;
        p.ram_budget = (double)hb.base_budget / kGiB;
        p.ram_mandatory = (double)hb.mandatory / kGiB;
        p.ram_expert_budget = (double)hb.expert_tier_budget / kGiB;
        std::vector<uint64_t> all = e.pre_allocs;
        if (e.n4) all.push_back(e.n4);
        if (e.expert_table) all.push_back(e.expert_table);
        const uint64_t total_fp = alloc_footprint_bytes(all, gran);
        const uint64_t scratch_bytes = e.scratch + e.expert_table;
        const uint64_t planned_used = used_now_bytes + total_fp + pinned_base_pt + kv_init;
        const uint64_t logical = used_now_bytes + e.trunk + e.state + scratch_bytes + pinned_base_pt + e.n4;
        p.full = true;
        p.experts = (double)e.n4 / kGiB;
        p.experts_bytes = e.n4;
        p.scratch = (double)scratch_bytes / kGiB;
        p.allocator = (double)((int64_t)planned_used - (int64_t)logical) / kGiB;
        p.total = (double)planned_used / kGiB;
        p.free_after = (double)(budget_total_bytes > planned_used ? budget_total_bytes - planned_used : 0) / kGiB;
        return p;
    }

    // POOL: account the pinned tier's device page tables and the early table before sizing the pool,
    // while final pool sizing in setup_experts() still runs after the pinned tier is actually allocated.
    const ncx::rambudget::HostBudgetResult hb = ncx::rambudget::plan_host_budget(e.host_inputs, e.expert_bank_bytes, e.staging_ring_request);
    if (!hb.ok) {
        p.ok = false;
        p.error = hb.error;
        return p;
    }
    p.host = hb;
    p.ram_available = (double)hb.available / kGiB;
    p.ram_reserve = (double)hb.reserve / kGiB;
    p.ram_budget = (double)hb.base_budget / kGiB;
    p.ram_mandatory = (double)hb.mandatory / kGiB;
    p.ram_expert_budget = (double)hb.expert_tier_budget / kGiB;
    std::vector<uint64_t> pre_pool = e.pre_allocs;
    const bool early_table = early_on && !peer;
    if (early_table && e.expert_table) pre_pool.push_back(e.expert_table);
    const uint64_t pre_pool_fp = alloc_footprint_bytes(pre_pool, gran);
    // elastic KV backs the pool with VMM granule allocations, so its size is a multiple of that granule
    const uint64_t pool_unit = (kv_is_elastic && gran != 0) ? gran : (uint64_t)16384;
    const std::vector<uint32_t> ex_bytes = expert_bytes_vector();
    int nh_used = 0, nh = 0, nscratch = 0;
    uint64_t pool_bytes = 0, pin_bytes = 0, stage_eff = 0, pinned_tier_pt = 0;
    ncx::rambudget::ExpertPlacement pin_pl;
    std::vector<int> ho_final;
    for (int iter = 0; iter < 5; ++iter) {
        ho_final = host_ram_order(e.order, nh_used);
        pin_pl = ncx::rambudget::place_experts(ho_final, ex_bytes, nullptr, hb.expert_tier_budget);
        pin_bytes = pin_pl.bytes;
        stage_eff = (pin_bytes < e.expert_bank_bytes) ? hb.staging_bytes : 0;
        pinned_tier_pt = pinned_page_table_bytes(pin_bytes + stage_eff);
        const uint64_t used_pre_est = used_now_bytes + pre_pool_fp + pinned_base_pt + pinned_tier_pt;
        const uint64_t need_pool = used_pre_est + reserve + headroom + e.cpu_side + kv_init;
        const uint64_t pool_avail = budget_total_bytes > need_pool ? budget_total_bytes - need_pool : 0;
        pool_bytes = (pool_avail / pool_unit) * pool_unit;
        const int neq = e.max_slab ? (int)std::min<size_t>(e.total_experts, (size_t)(pool_bytes / e.max_slab)) : 0;
        if (neq < kMinPoolSlots) {
            p.ok = false;
            p.experts = 0;
            p.total = (double)(used_pre_est + e.cpu_side + kv_init) / kGiB;
            char eb[256];
            std::snprintf(eb, sizeof(eb), "VRAM budget too small for the expert pool (%d slots, need at least %d)", neq, kMinPoolSlots);
            p.error = eb;
            return p;
        }
        nscratch = pool_scratch_slots(acfg, neq);
        const uint64_t hot_bytes = pool_bytes - (uint64_t)nscratch * e.max_slab;
        uint64_t off = 0;
        int nh_new = 0;
        for (int g : e.order) {
            const uint32_t b = gpu_slab_bytes(pack.experts[(size_t)g]);
            if (off + b > hot_bytes) break;
            off += b;
            ++nh_new;
        }
        nh = nh_new;
        if (nh_new == nh_used) break;
        nh_used = nh_new;
    }
    const uint64_t scratch_bytes = e.scratch + (early_table ? e.expert_table : 0) + e.cpu_side;
    p.full = false;
    p.experts = (double)pool_bytes / kGiB;
    p.experts_bytes = pool_bytes;
    p.scratch = (double)scratch_bytes / kGiB;
    p.pinned = (double)(pinned_base_pt + pinned_tier_pt) / kGiB;
    p.nhot = nh;
    p.nslots = nh + nscratch;
    p.ram_pinned_bytes = pin_bytes;
    p.ram_stage_bytes = stage_eff;
    p.ram_pinned_experts = (int)pin_pl.chosen.size();
    {
        const uint64_t budget_left = hb.expert_tier_budget > pin_bytes ? hb.expert_tier_budget - pin_bytes : 0;
        const uint64_t consumed = hb.mandatory + pin_bytes;
        ncx::rambudget::HostSample fresh;
        fresh.mem_available = hb.available > consumed ? hb.available - consumed : 0;
        fresh.probe_ok = ncx::rambudget::host_available_known(e.host_inputs.host);
        const uint64_t allow = ncx::rambudget::pageable_allowance(budget_left, fresh, e.host_inputs.keep_gib, 4.0);
        const ncx::rambudget::ExpertPlacement pg_pl = ncx::rambudget::place_experts(ho_final, ex_bytes, &pin_pl.offsets, allow);
        p.ram_pageable_bytes = pg_pl.bytes;
        p.ram_pageable_experts = (int)pg_pl.chosen.size();
        const uint64_t covered = pin_bytes + pg_pl.bytes;
        p.ram_pack_bytes = e.expert_bank_bytes > covered ? e.expert_bank_bytes - covered : 0;
        p.ram_pack_experts = (int)e.total_experts - p.ram_pinned_experts - p.ram_pageable_experts;
        if (p.ram_pack_experts < 0) p.ram_pack_experts = 0;
    }
    std::vector<uint64_t> all = pre_pool;
    if (pool_bytes) all.push_back(pool_bytes);
    const uint64_t total_fp = alloc_footprint_bytes(all, gran);
    const uint64_t planned_used = used_now_bytes + total_fp + pinned_base_pt + pinned_tier_pt + e.cpu_side + kv_init;
    const uint64_t logical = used_now_bytes + e.trunk + e.state + scratch_bytes +
                             (pinned_base_pt + pinned_tier_pt) + pool_bytes;
    p.allocator = (double)((int64_t)planned_used - (int64_t)logical) / kGiB;
    p.total = (double)planned_used / kGiB;
    p.free_after = (double)(budget_total_bytes > planned_used ? budget_total_bytes - planned_used : 0) / kGiB;
    return p;
}

Engine::Plan Engine::plan_actual() {
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const uint64_t used_now = tb >= fb ? (uint64_t)(tb - fb) : 0;
    return make_plan((uint64_t)tb, used_now, true);
}

Engine::Plan Engine::plan(double total_gib, double cap_gib) {
    const double saved_cap = vram_cap_gib;
    if (cap_gib > 0.0) vram_cap_gib = cap_gib;
    Plan p = make_plan((uint64_t)(total_gib * kGiB), 0, false);
    vram_cap_gib = saved_cap;
    return p;
}

bool Engine::init_runtime(std::string& err) {
    if (runtime_inited) return true;
    if (env_flag_enabled("NCX_ELASTIC_KV")) {
        CK(cudaSetDevice(0));
        kv_elastic = kv_arena.init(0, (size_t)max_ctx);
        std::fprintf(stderr, "[ncx] elastic KV %s (granule %.1f MiB)\n", kv_elastic ? "ON" : "unavailable: CUDA VMM not supported here, using a fixed allocation",
                     kv_arena.granule() / 1048576.0);
    }
#if defined(STRATA_USE_HIP)
    // The pool path synchronizes the stream once per MoE layer (router ids to the host): spin-wait instead of the default blocking wait
    // (the wake-up latency of a blocking wait is paid 28 times per decoded token). NCX_SPIN=0 keeps the default.
    {
        const char* sp = std::getenv("NCX_SPIN");
        if (sp == nullptr || sp[0] != '0') (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    CK(cudaSetDevice(0));
#if defined(STRATA_USE_HIP)
    {
        elastic_kv = env_flag_enabled("NCX_ELASTIC_KV") && ncx::ElasticBuf::supported(0);  // opt-in until the results match the plain allocation
        std::fprintf(stderr, "[ncx] KV cache: %s\n", elastic_kv ? "elastic (hipMemAddressReserve + 2 MiB chunks mapped as the context grows)" : "plain allocation");
    }
#endif
    if (!arch_ready) {
        ncx::detect_arch(0, arch);
        acfg = ncx::arch_table(arch.cls);
        ncx::arch_vram_rules(acfg, arch);
        ncx::arch_apply_env(acfg);
        if (g_vram_reserve_mib >= 0) acfg.reserve_gib = g_vram_reserve_mib / 1024.0;
        ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0);
        ncx::g_expert_i8 = acfg.expert_i8;
        ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
        ncx::set_gemm_wmma(acfg.wmma_gemm);
#endif
        ncx::set_grouped_prefill(acfg.grouped_prefill);
        ncx::set_bw_experts(acfg.bw_experts);
        ncx::set_grouped_f16(acfg.grouped_f16);
        ncx::set_grouped_i8(acfg.grouped_i8);
        ncx::arch_print(arch, acfg);
        arch_ready = true;
        overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
        ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0;
    }
    CK(cudaStreamCreate(&st));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_da, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_db, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_rd, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&stp, cudaStreamNonBlocking));
    ncx::dm_init_slots(st2);
    ncx::dm_set_global(acfg.dm_global);
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pfj, cudaEventDisableTiming));
    CK(cudaMalloc(&d_pf_sink, 64));
    use_pf = std::getenv("NCX_PF") ? std::atoi(std::getenv("NCX_PF")) != 0 : (arch.cls == ncx::ArchClass::BW_BIG);
    if (use_pf && !std::getenv("NCX_PF_MODE")) pf_mode = 3;  // 1 = this layer's shared experts, 2 = the next GDP layer's w_in (PRO 6000, 400-token decode: PF off 198.2, mode 2 214.2, mode 3 217.6-221.9)
    if (use_pf && !std::getenv("NCX_PF_BLOCKS")) pf_blocks = std::max(8, arch.sm_count * 11 / 50);  // 0.22 blocks per SM: 188 SMs -> 41 (PRO 6000 sweep: b16 143, b24 175, b32 210, b40 221.9, b44 221.8, b48 217.6, b56 212.3, b64 204.5)
    if (const char* v = std::getenv("NCX_PF_BLOCKS")) { pf_blocks = std::max(1, std::atoi(v)); pf_env_blocks = true; }
    if (const char* v = std::getenv("NCX_PF_MIN_MB")) pf_min = (size_t)std::atoi(v) << 20;
    if (const char* v = std::getenv("NCX_PF_MODE")) { pf_mode = std::atoi(v); pf_env_mode = true; }
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_emb_done, cudaEventDisableTiming));
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
    if (cublasSetStream(cb, st) != CUBLAS_STATUS_SUCCESS) { err = "cublasSetStream failed"; return false; }
    CK(cudaMalloc(&d_cublas_ws, 32u << 20));
    if (cublasSetWorkspace(cb, d_cublas_ws, 32u << 20) != CUBLAS_STATUS_SUCCESS) { err = "cublasSetWorkspace failed"; return false; }
    CK(cudaStreamCreateWithFlags(&stc, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&ev_cp[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
    }
    if (kvoff.on) {
        CK(cudaStreamCreateWithFlags(&stkv, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_kv_ready, cudaEventDisableTiming));
        if (kv_stats_enabled || prof) CK(cudaEventCreate(&ev_kv_time0));
        CK(cudaEventCreate(&ev_kv_hostsync));
        CK(cudaEventCreateWithFlags(&ev_kv_tail, cudaEventDisableTiming));
        for (int sl = 0; sl < 2; ++sl) {
            CK(cudaEventCreateWithFlags(&kv_slot[sl].ev_meta, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&kv_slot[sl].ev_gather, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&kv_slot[sl].ev_attn, cudaEventDisableTiming));
        }
    }
    runtime_inited = true;
    return true;
}
bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    load_io_start = read_proc_self_io();
    double t0 = now_s();
    std::string err;
    if (!resolve_kv_offload(err)) {
        std::fprintf(stderr, "ncx: %s\n", err.c_str());
        return false;
    }
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (!pack.have_e8p) {
        std::fprintf(stderr, "pack has no sq.e8p_tables\n");
        return false;
    }
    // Runtime infrastructure is part of the measured free-VRAM baseline before the plan check.
    if (!init_runtime(err)) {
        std::fprintf(stderr, "init runtime: %s\n", err.c_str());
        return false;
    }
    Plan p = plan_actual();  // snapshots host RAM availability before any pinned KV allocation
    planned_nhot = p.nhot;
    plan_total_gib = p.total;
    std::fprintf(stderr,
                 "[ncx] PLAN: service %.3f + trunk %.3f + state %.3f + scratch %.3f + allocator %.3f + pinned %.3f + experts %.3f GiB [%llu B] (%s%s) = %.3f GiB of budget %.2f GiB; free_after %.3f GiB (reserve %.3f + headroom %.3f)\n",
                 p.service, p.trunk, p.state, p.scratch, p.allocator, p.pinned, p.experts, (unsigned long long)p.experts_bytes,
                 p.full ? "full" : "pool ", p.full ? "" : std::to_string(p.nslots).c_str(), p.total, p.budget, p.free_after, p.reserve, p.headroom);
    if (!p.ok) {
        std::fprintf(stderr, "[ncx] %s\n", p.error.c_str());
        return false;
    }
    {
        const double ts = now_s();
        if (!pack.read_sec1(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        drop_pack_cache_range(pack, pack.sec_off[1], pack.sec_len[1]);
        std::fprintf(stderr, "[ncx] Section 1 (%.2f GiB) read sequentially in %.1fs\n", pack.sec_len[1] / 1073741824.0, now_s() - ts);
    }
    d_amax_id = dalloc<int32_t>(64);
    d_amax_val = dalloc<float>(64);
    d_e8p = dalloc<uint8_t>(2048);
    CK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));
    if (trunk_arena_request == 0) { std::fprintf(stderr, "trunk arena: plan did not estimate the trunk size\n"); return false; }
    trunk_arena_bytes = (size_t)trunk_arena_request;
    d_trunk_arena = dalloc<uint8_t>(trunk_arena_bytes);
    trunk_arena_used = 0;

    // ---------------- trunk ----------------
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    try {
        emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[ncx] embedding host copy allocation failed (%.2f GiB)\n", (double)embed_t->bytes / 1073741824.0);
        return false;
    }
    host_lock_region(emb_host.data(), emb_host.size(), "embeddings");
    CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(tmax, pp_max) * emb_row_bytes));
    host_lock_region(h_emb_raw, (size_t)std::max(tmax, pp_max) * emb_row_bytes, "h_emb_raw");
    lm_head = up_q("output.weight", VOCAB, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    {
        std::vector<uint16_t> ones(LAT, f2bf(1.0f));
        ones768 = (bf16*)trunk_alloc_bytes((size_t)LAT * 2ull, &bytes_trunk);
        CK(cudaMemcpy(ones768, ones.data(), LAT * 2, cudaMemcpyHostToDevice));
    }
    int moe_slot = 0, dsa_loaded = 0;
    for (int lid : pack.layer_ids) {
        Layer l;
        l.lid = lid;
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                const bool w_decay = tensor(p + "attention.w_decay.weight") != nullptr;
                const bool w_beta = tensor(p + "attention.w_beta.weight") != nullptr;
                if (w_decay != w_beta) {
                    std::fprintf(stderr, "layer %d: GDP needs both attention.w_decay.weight and attention.w_beta.weight (or neither)\n", lid);
                    return false;
                }
                g.split_decay = w_decay;
                if (g.split_decay) {
                    g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_CORE, H);
                    g.w_decay_bf = up_bf16(p + "attention.w_decay.weight", DD, H);
                    g.w_beta_bf = up_bf16(p + "attention.w_beta.weight", DB, H);
                } else {
                    g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                }
                g.wo = up_q(p + "attention.wo.weight", H, DG);
                g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                g.A_log = up_f32(p + "attention.decay.A_log", GDP_HEADS);
                g.dt_bias = up_f32(p + "attention.decay.dt_bias", GDP_HEADS);
                g.o_norm = up_bf16(p + "attention.o_norm.weight", 1, DG);
                g.q_conv = dalloc<bf16>((size_t)DQ * 3, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)DK * 3, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                g.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                d.dsa_idx = dsa_loaded++;
                d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                const size_t idx_bpt = (size_t)idx_key_row_bytes(idx_type);
                const size_t idx_elems = (size_t)max_ctx * (idx_bpt / 2);
                const size_t kv_bpt = (size_t)nc_kv_row_bytes(ATT_HD, kv_type);
                if (kvoff.on) {
                    const size_t hist_bytes = (size_t)max_ctx * kv_bpt;
                    CK(cudaHostAlloc((void**)&d.h_k, hist_bytes, cudaHostAllocMapped));
                    CK(cudaHostAlloc((void**)&d.h_v, hist_bytes, cudaHostAllocMapped));
                    host_lock_region(d.h_k, hist_bytes, "KV offload history K");
                    host_lock_region(d.h_v, hist_bytes, "KV offload history V");
                    CK(cudaHostGetDevicePointer((void**)&d.d_hk, d.h_k, 0));
                    CK(cudaHostGetDevicePointer((void**)&d.d_hv, d.h_v, 0));
                    if (kvoff.cache_tokens > 0) {
                        const size_t cache_b = (size_t)kvoff.cache_tokens * kv_bpt;
                        d.kc = dalloc<uint8_t>(cache_b, &bytes_state);
                        d.vc = dalloc<uint8_t>(cache_b, &bytes_state);
                    }
                    if (!idx_offload) d.ikc = kv_alloc(idx_elems, (int)(idx_bpt / 2), &bytes_state);
                } else if (kv_elastic) {
                    d.kc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    d.vc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    if (!idx_offload) d.ikc = (bf16*)kv_arena.add(idx_bpt);
                    if (!d.kc || !d.vc || (!idx_offload && !d.ikc)) { std::fprintf(stderr, "elastic KV: address reservation failed\n"); return false; }
                } else {
                d.kc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                d.vc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                if (!idx_offload) d.ikc = kv_alloc(idx_elems, (int)(idx_bpt / 2), &bytes_state);
                }
                if (idx_offload) {
                    const size_t idx_hist_b = (size_t)max_ctx * idx_bpt;
                    CK(cudaHostAlloc((void**)&d.h_ik, idx_hist_b, cudaHostAllocMapped));
                    host_lock_region(d.h_ik, idx_hist_b, "indexer key offload history");
                    CK(cudaHostGetDevicePointer((void**)&d.d_hik, d.h_ik, 0));
                    if (idx_cache_tokens > 0) d.ikc = dalloc<uint8_t>((size_t)idx_cache_tokens * idx_bpt, &bytes_state);
                    else d.ikc = nullptr;
                }
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_q(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_q(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
                l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        {   // L2 warm-up ranges (sp-trunk)
            auto addq = [&](const QLin& w) {
                if (w.kind == QLin::Q_INT8) { l.pf.emplace_back(w.q, (size_t)w.N * w.K); l.pf.emplace_back(w.sc, (size_t)w.N * w.K / 64 * 4); }
                else if (w.kind == QLin::Q_PACKED) l.pf.emplace_back(w.raw, w.raw_bytes);
                else if (w.kind == QLin::Q_BF16) l.pf.emplace_back(w.bf, (size_t)w.N * w.K * 2);
            };
            if (l.mixer == 1) { addq(l.gdp.w_in); addq(l.gdp.wo); }
            if (l.mixer == 2) { addq(l.dsa.wq); addq(l.dsa.wo); }
            if (l.ffn == 1) { addq(l.d_w1); addq(l.d_w2); }
            if (l.ffn == 2) {
                addq(l.sh_w1); addq(l.sh_w2);
                l.pf.emplace_back(l.gate, (size_t)NEXP * H * 2);
                l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    if (trunk_arena_bytes - trunk_arena_used > 256u) {
        std::fprintf(stderr, "trunk arena: used %zu of %zu bytes (planner/runtime layout mismatch)\n", trunk_arena_used, trunk_arena_bytes);
        return false;
    }
    pack.release_sec1();
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- scratch ----------------
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
    const SharedScratchLayout ssl = shared_scratch_layout(Tmax, max_ctx, wy_sub(), (uint64_t)wscratch_elems, Tmax > 8, !f16tc_possible(), pp_max,
                                                          expert_scratch_a_needed());
    const KvWorkLayout kwl = kvoff.on ? choose_kv_work_layout(ssl.total, kv_work_rows_requested) : KvWorkLayout{};
    if (kvoff.on && (kwl.rows != kv_work.rows || kwl.in_arena != kv_work.in_arena || kwl.bytes != kv_work.bytes)) {
        std::fprintf(stderr, "[ncx] KV work layout planner/runtime mismatch (plan %d rows %llu B, runtime %d rows %llu B)\n",
                     kv_work.rows, (unsigned long long)kv_work.bytes, kwl.rows, (unsigned long long)kwl.bytes);
        return false;
    }
    kv_work = kwl;
    if (kvoff.on && (kv_work.rows < DSA_TOPK ||
                     (kv_work.in_arena && (kv_work.offset > ssl.total || kv_work.bytes > ssl.total - kv_work.offset)))) {
        std::fprintf(stderr, "[ncx] KV work layout out of bounds: %d rows, %llu B at %llu in %llu B arena\n",
                     kv_work.rows, (unsigned long long)kv_work.bytes, (unsigned long long)kv_work.offset,
                     (unsigned long long)ssl.total);
        return false;
    }
    d_shared_scratch = dalloc<uint8_t>((size_t)ssl.total);
    gdp_wy_bytes = (size_t)ssl.gdp_wy;
    d_gdp_wy = d_shared_scratch;
    d_idx_scores = reinterpret_cast<float*>(d_shared_scratch);
    d_idx_topk_scratch = reinterpret_cast<uint32_t*>(d_shared_scratch + ssl.idx_topk_off);
    if (Tmax > 8) d_wscratch = reinterpret_cast<bf16*>(d_shared_scratch + ssl.wscratch_off);
    alloc_row_scratch((size_t)Tmax);
    Tcap = Tmax;
    logit_rows = want_golden ? std::min(Tmax, 8) : 1;
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    if (want_tkbench) d_tkflush = dalloc<uint8_t>((size_t)512 << 20);
    d_xh = dalloc<float>((size_t)8 * 12288);
#if !defined(STRATA_USE_HIP)
    f16tc = f16tc_possible();
    if (f16tc) {
        // no VRAM of its own (a pool slot is worth more on a 11-16 GB card; decode must not change): the expert activation buffers are idle while a trunk GEMM
        // runs (all on stream `st` for prefill rows; the second stream only exists for T <= 8), so the FP16 activation rows and the FP32 output tile live in them
        d_a16 = reinterpret_cast<__half*>(xs.a);  // [Tmax * TOPK * IDIM] floats >= [Tmax, 12288] halves
        c32_elems = (size_t)Tmax * TOPK * IDIM;
        d_c32 = xs.h;
    }
#endif
#if !defined(STRATA_USE_HIP)
    {
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const char* ppx = std::getenv("NCX_PP_X16");
        if (has_int8_trunk && Tmax >= 32 && !(ppe && std::atoi(ppe) == 0)) use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : 1);
    }
#endif
    d_tab = dalloc<ncx::ExpDesc>(NEXP);
    if (kvoff.on) alloc_kv_offload_buffers();
    if (qcheck) {
        const int ndsa = dsa_loaded;
        qc_kv_k.assign((size_t)ndsa, nullptr);
        qc_kv_v.assign((size_t)ndsa, nullptr);
        qc_ikc.assign((size_t)ndsa, nullptr);
        const size_t kv_b = (size_t)max_ctx * (size_t)nc_kv_row_bytes(ATT_HD, NcKvType::Q8_0);
        const size_t idx_b = (size_t)max_ctx * (size_t)idx_key_row_bytes(NcKvType::Q8_0);
        for (int i = 0; i < ndsa; ++i) {
            qc_kv_k[(size_t)i] = dalloc<uint8_t>(kv_b);
            qc_kv_v[(size_t)i] = dalloc<uint8_t>(kv_b);
            qc_ikc[(size_t)i] = dalloc<uint8_t>(idx_b);
        }
        d_qc_topk = dalloc<int32_t>((size_t)Tmax * DSA_TOPK);
        d_qc_o_var = dalloc<bf16>((size_t)Tmax * ATT_HEADS * ATT_HD);
        d_qc_metrics = dalloc<double>((size_t)ndsa * 9);
        d_qc_topk_stats = dalloc<unsigned long long>((size_t)ndsa * 2);
        d_qc_work_k = dalloc<bf16>((size_t)kKvWorkRowsQc * ATT_HD);
        d_qc_work_v = dalloc<bf16>((size_t)kKvWorkRowsQc * ATT_HD);
        d_qc_pos = dalloc<int32_t>((size_t)kKvWorkRowsQc);
        d_qc_local = dalloc<int32_t>((size_t)kKvQueryGroup * DSA_TOPK);
        kv_pos_map.assign((size_t)max_ctx, -1);
        CK(cudaMemset(d_qc_metrics, 0, (size_t)ndsa * 9 * sizeof(double)));
        CK(cudaMemset(d_qc_topk_stats, 0, (size_t)ndsa * 2 * sizeof(unsigned long long)));
    }
    const size_t cpidx_bytes = (size_t)std::max(Tmax, pp_max) * TOPK * 4;
    CK(cudaMallocHost(&h_cpidx_pin, cpidx_bytes));
    CK(cudaMallocHost(&h_ids, cpidx_bytes));
    CK(cudaMallocHost(&h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMallocHost(&h_pairs_ring, (size_t)16 * 128 * sizeof(int)));
    host_lock_region(h_cpidx_pin, cpidx_bytes, "h_cpidx_pin");
    host_lock_region(h_ids, cpidx_bytes, "h_ids");
    host_lock_region(h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc), "h_tab_ring");
    host_lock_region(h_pairs_ring, (size_t)16 * 128 * sizeof(int), "h_pairs_ring");
    for (int i = 0; i < 16; ++i) {
        CK(cudaEventCreateWithFlags(&ring_ev[i], cudaEventDisableTiming));
        ring_used[i] = false;
    }
    used_scratch = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used_scratch = tb - fb;
    }
    setup_experts();
    reset();
    {
        const size_t init_tokens = (size_t)std::min(max_ctx, std::max(1, Tmax));
        if (kv_elastic) {
            if (!kv_arena.ensure(init_tokens)) { std::fprintf(stderr, "[ncx] elastic KV: initial map failed\n"); return false; }
            bytes_state += kv_arena.mapped_bytes();
        }
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            kv_ensure((int)init_tokens);
            size_t m = 0;
            for (const auto& b : ekv) m += b.mapped_bytes();
            bytes_state += m;
        }
#endif
    }
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
#if defined(STRATA_USE_HIP)
    {
        // HIP leaves a sticky "invalid argument" from an unchecked probe during setup; the per-block cudaGetLastError() checks would report it as a
        // kernel failure. Report it once (NCX_STALE_ERR_TRACE=1) and clear it so the checks only see real launch errors.
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess && std::getenv("NCX_STALE_ERR_TRACE") != nullptr)
            std::fprintf(stderr, "[ncx] stale runtime error after load: %s\n", cudaGetErrorString(stale));
    }
#endif
    std::fprintf(stderr,
                 "[ncx] READY: trunk %.2f GiB + experts %.2f GiB (%s) + state %.2f GiB; GPU used %.2f GiB of %.2f GiB (plan %.2f GiB, delta %.0f MiB, free %.0f MiB); load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, tier.full ? "full" : "pool", bytes_state / 1073741824.0,
                 (tb - fb) / 1073741824.0, tb / 1073741824.0, plan_total_gib, ((double)(tb - fb) / 1073741824.0 - plan_total_gib) * 1024.0,
                 fb / 1048576.0, now_s() - t0);
    if (kvoff.on) {
        const int ndsa = count_dsa_layers();
        const uint64_t cache_b = kv_offload_gpu_cache_bytes_for(ndsa, kvoff.cache_tokens, kv_type);
        const uint64_t work_b = kv_work.bytes;
        const uint64_t hist_b = kv_offload_history_bytes_for(ndsa, max_ctx, kv_type);
        const uint64_t stage_b = kv_offload_host_pinned_stage_bytes_for(Tmax, kv_work.rows);
        const uint64_t map_b = kv_offload_host_pageable_bytes_for(max_ctx);
        const double ram_budget_gib = host_budget_ready ? (double)host_budget.base_budget / kGiB : 0.0;
        const double expert_budget_gib = host_budget_ready ? (double)host_budget.expert_tier_budget / kGiB : 0.0;
        std::fprintf(stderr,
                     "[ncx] KV offload: %d DSA layers, recent cache %d tok/layer (%.2f MiB), gather work %.2f MiB (Ucap %d rows, %s), KV GPU %.2f MiB; "
                     "host history %.2f GiB, pinned staging %.2f MiB, pos map %.2f MiB; host RAM budget %.2f GiB, expert tier budget %.2f GiB, park budget %d MiB\n",
                     ndsa, kvoff.cache_tokens, cache_b / 1048576.0, work_b / 1048576.0,
                     kv_work.rows, kv_work.in_arena ? "shared arena" : "dedicated", (cache_b + work_b) / 1048576.0,
                     hist_b / 1073741824.0, stage_b / 1048576.0, map_b / 1048576.0,
                     ram_budget_gib, expert_budget_gib, std::max(park_mib, 0));
    }
    if (idx_offload) {
        const int ndsa = count_dsa_layers();
        const uint64_t ring_b = idx_offload_vram_bytes_for(ndsa, idx_cache_tokens, idx_type);
        const uint64_t hist_b = idx_offload_host_bytes_for(ndsa, max_ctx, idx_type);
        std::fprintf(stderr,
                     "[ncx] indexer key offload: %d DSA layers, BF16 ring %d tok/layer (%.2f MiB), host history %.2f GiB pinned mapped\n",
                     ndsa, idx_cache_tokens, ring_b / 1048576.0, hist_b / 1073741824.0);
    }
    return true;
}

void Engine::alloc_row_scratch(size_t T) {
    const bool kv_q8 = kvoff.on && kv_type == NcKvType::Q8_0;
    const RowScratchLayout L = row_scratch_layout((uint64_t)T, (uint64_t)emb_row_bytes, kv_q8, mixer_expert_overlay());
    uint8_t* base = dalloc<uint8_t>((size_t)L.total);
    auto P = [&](uint64_t off) -> void* { return dmode == 1 ? nullptr : base + off; };
    auto PB = [&](uint64_t off) -> bf16* { return reinterpret_cast<bf16*>(P(off)); };
    auto PF = [&](uint64_t off) -> float* { return reinterpret_cast<float*>(P(off)); };
    auto PI = [&](uint64_t off) -> int32_t* { return reinterpret_cast<int32_t*>(P(off)); };
    d_emb_raw = reinterpret_cast<uint8_t*>(P(L.emb_raw));
    d_streams = PF(L.streams);
    d_emb = PB(L.emb);
    d_normed = PB(L.normed);
    d_shortcut = PB(L.shortcut);
    d_mixer = PB(L.mixer);
    d_ffn_in = PB(L.ffn_in);
    d_ffn_out = PB(L.ffn_out);
    d_shared_out = PB(L.shared_out);
    d_routed_out = PB(L.routed_out);
    d_shared_inter = PB(L.shared_inter);
    d_dense_inter = PB(L.dense_inter);
    d_gdp_fused = PB(L.gdp_fused);
    d_gdp_q = PB(L.gdp_q);
    d_gdp_k = PB(L.gdp_k);
    d_gdp_v = PB(L.gdp_v);
    d_gdp_qc = PB(L.gdp_qc);
    d_gdp_kc = PB(L.gdp_kc);
    d_gdp_vc = PB(L.gdp_vc);
    d_gdp_gate = PB(L.gdp_gate);
    d_gdp_decay = PB(L.gdp_decay);
    d_gdp_beta = PB(L.gdp_beta);
    d_gdp_o = PB(L.gdp_o);
    d_gdp_onorm = PB(L.gdp_onorm);
    d_dsa_q = PB(L.dsa_q);
    d_dsa_k = PB(L.dsa_k);
    d_dsa_v = PB(L.dsa_v);
    d_kq = kv_q8 ? reinterpret_cast<uint8_t*>(P(L.kq)) : nullptr;
    d_vq = kv_q8 ? reinterpret_cast<uint8_t*>(P(L.vq)) : nullptr;
    d_dsa_o = PB(L.dsa_o);
    d_idx_qin = PB(L.idx_qin);
    d_idx_q = PB(L.idx_q);
    d_idx_k = PB(L.idx_k);
    d_idx_kn = PB(L.idx_kn);
    d_idx_w = PB(L.idx_w);
    d_idx_topk = PI(L.idx_topk);
    d_split_o = PF(L.split_o);
    d_split_ml = PF(L.split_ml);
    d_router = PF(L.router);
    d_topk_ids = PI(L.topk_ids);
    d_topk_wts = PF(L.topk_wts);
    d_latent = PB(L.latent);
    d_zroute = PB(L.zroute);
    d_znorm = PB(L.znorm);
    xs.h = PF(L.xs_h);
    if (expert_scratch_a_needed()) {
        if (dmode == 0 && d_shared_scratch != nullptr) xs.a = reinterpret_cast<float*>(d_shared_scratch);
        else xs.a = dalloc<float>(T * TOPK * IDIM);
    } else {
        xs.a = nullptr;
    }
    xs.y = PF(L.xs_y);
    xs.aq = reinterpret_cast<int8_t*>(P(L.xs_aq));
    xs.as = PF(L.xs_as);
    d_final_h = PB(L.final_h);
    d_pairs = reinterpret_cast<int*>(P(L.pairs));
}

// Rebuild the device-side early expert tables after the pool layout changes (shrink/restore for elastic KV).
void Engine::rebuild_pool_tables() {
    if (!d_tab_all) return;
    const size_t total_experts = pack.experts.size();
    const size_t nl = total_experts / NEXP;
    if (h_tab_all.size() != total_experts) h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t sl = 0; sl < nl; ++sl) tab_build_layer((int)sl);
    CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    tab_dirty.assign(nl, 0);
}

// Elastic KV growth is paid for by the VMM-backed expert pool: unmap tail granules covering `need_bytes` and trim the
// slot layout to the remaining mapped prefix (keeping at least one hot slot and one scratch slot).
bool Engine::shrink_expert_pool_for_kv(size_t need_bytes) {
    if (need_bytes == 0 || tier.full) return true;
    if (pp_on || super_S) { std::fprintf(stderr, "[ncx] elastic KV: cannot shrink the pool during a borrowed prefill\n"); return false; }
    if (!pool_vmm_active) { std::fprintf(stderr, "[ncx] elastic KV: expert pool is not VMM-backed\n"); return false; }
    const size_t gran = pool_vmm.granularity();
    if (gran == 0) return true;
    const size_t old_bytes = pool_vmm.mapped_bytes();
    const size_t release = ((need_bytes + gran - 1) / gran) * gran;
    if (release == 0) return true;
    if (release >= old_bytes) {
        std::fprintf(stderr, "[ncx] elastic KV: pool shrink of %zu B exceeds mapped pool %zu B\n", release, old_bytes);
        return false;
    }
    const size_t keep_bytes = old_bytes - release;
    const int old_nhot = tier.nhot;
    const int total_experts = (int)pack.experts.size();
    const int neq = (int)std::min<size_t>((size_t)total_experts, keep_bytes / tier.slot_bytes);
    if (neq < kMinPoolSlots) {
        std::fprintf(stderr, "[ncx] elastic KV: pool floor reached (shrink to %.2f GiB leaves %d slots, need at least %d)\n",
                     keep_bytes / 1073741824.0, neq, kMinPoolSlots);
        return false;
    }
    const int nscratch_new = pool_scratch_slots(acfg, neq);
    const size_t scratch_bytes = (size_t)nscratch_new * tier.slot_bytes;
    if (nscratch_new < 1 || scratch_bytes > keep_bytes) {
        std::fprintf(stderr, "[ncx] elastic KV: invalid scratch share %d slots for pool %.2f GiB\n", nscratch_new, keep_bytes / 1073741824.0);
        return false;
    }
    const size_t hot_budget = keep_bytes - scratch_bytes;
    int nh_keep = 0;
    for (int i = 0; i < old_nhot; ++i) {
        if (tier.slot_off[(size_t)i] + tier.slot_cap[(size_t)i] > hot_budget) break;
        nh_keep = i + 1;
    }
    if (old_nhot > 0 && nh_keep < 1) {
        std::fprintf(stderr, "[ncx] elastic KV: no hot slot fits after shrinking the pool to %.2f GiB\n", keep_bytes / 1073741824.0);
        return false;
    }
    CK(cudaDeviceSynchronize());
    retire_promo_pending();  // stc promotions completed by the device sync
    const size_t old_chunks = pool_vmm.mapped_prefix();
    const size_t keep_chunks = keep_bytes / gran;
    for (size_t c = old_chunks; c > keep_chunks; --c) {
        const uint64_t h = pool_vmm.unmap((int64_t)(c - 1));
        if (h == 0) { std::fprintf(stderr, "[ncx] elastic KV: failed to unmap pool granule %zu\n", c - 1); return false; }
        strata::nemochonk::nc_vmm_chunk_free(h);
    }
    const size_t end_kept = nh_keep > 0 ? tier.slot_off[(size_t)nh_keep - 1] + tier.slot_cap[(size_t)nh_keep - 1] : 0;
    tier.slot_off.resize((size_t)nh_keep);
    tier.slot_cap.resize((size_t)nh_keep);
    tier.slot_g.resize((size_t)nh_keep);
    tier.last.resize((size_t)nh_keep);
    for (int i = 0; i < nscratch_new; ++i) {
        tier.slot_off.push_back(end_kept + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
    }
    tier.nhot = nh_keep;
    tier.nscratch = nscratch_new;
    tier.nslots = nh_keep + nscratch_new;
    slot_promo_gen.assign((size_t)tier.nslots, 0);
    tier.res.assign(pack.experts.size(), -1);
    for (int s = 0; s < nh_keep; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) tier.res[(size_t)g] = s;
    }
    bytes_experts = keep_bytes;
    pool_kv_borrowed += release;
    rebuild_pool_tables();
    vlru_rebuild();
    std::fprintf(stderr, "[kv] expert pool shrunk by %.2f MiB: %.2f GiB, %d hot + %d scratch slots\n", release / 1048576.0, keep_bytes / 1073741824.0, nh_keep, nscratch_new);
    return true;
}

bool Engine::ensure_elastic_kv_for(int upto) {
    if (!kv_elastic) return true;
    const size_t need_toks = (size_t)std::max(0, upto);
    const size_t grow = kv_arena.growth_bytes(need_toks);
    // The initial mapping (kv_elastic_baseline) is reserved in the pool budget; only physical growth beyond
    // that baseline is borrowed from the VMM-backed pool tail.
    const size_t mapped_target = kv_arena.mapped_bytes() + grow;
    const size_t want_borrowed = mapped_target > kv_elastic_baseline ? mapped_target - (size_t)kv_elastic_baseline : 0;
    if (want_borrowed > pool_kv_borrowed) {
        const size_t extra = want_borrowed - pool_kv_borrowed;
        if (!shrink_expert_pool_for_kv(extra)) {
            std::fprintf(stderr, "[ncx] elastic KV: cannot free %.2f MiB from the expert pool for growth to %zu tokens\n",
                         extra / 1048576.0, need_toks);
            return false;
        }
    }
    if (!kv_arena.ensure(need_toks)) {
        std::fprintf(stderr, "[ncx] elastic KV: out of memory growing to %zu tokens\n", need_toks);
        return false;
    }
    const size_t m = kv_arena.mapped_bytes();
    if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {  // one line per 128 MiB of growth
        kv_logged = m;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] pos %zu: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n",
                     need_toks, m / 1073741824.0, kv_arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
    }
    return true;
}

// reset() unmapped the KV arena again: map the borrowed pool granules back and restore the original slot layout.
bool Engine::restore_expert_pool_from_kv() {
    if (!pool_vmm_active || pool_kv_borrowed == 0) return true;
    if (pp_on || super_S) { std::fprintf(stderr, "[ncx] elastic KV: pool restore skipped during a borrowed prefill\n"); return false; }
    const size_t gran = pool_vmm.granularity();
    const size_t target_chunks = pool_base_bytes / gran;
    const size_t start_chunks = pool_vmm.mapped_prefix();
    if (start_chunks >= target_chunks) { pool_kv_borrowed = 0; return true; }
    CK(cudaDeviceSynchronize());
    retire_promo_pending();  // stc promotions completed by the device sync
    size_t mapped = start_chunks;
    while (mapped < target_chunks) {
        if (!pool_vmm.map_range((int64_t)mapped, (int64_t)(mapped + 1), []() -> uint64_t { return 0; })) break;
        ++mapped;
    }
    if (mapped < target_chunks) {
        for (size_t c = mapped; c > start_chunks; --c) {
            const uint64_t h = pool_vmm.unmap((int64_t)(c - 1));
            strata::nemochonk::nc_vmm_chunk_free(h);
        }
        std::fprintf(stderr, "[ncx] elastic KV: could not remap %.2f MiB back into the expert pool\n", (double)(target_chunks - mapped) * gran / 1048576.0);
        return false;
    }
    const int cur_nhot = tier.nhot;
    std::vector<int> g_keep(tier.slot_g.begin(), tier.slot_g.begin() + std::min<size_t>((size_t)cur_nhot, tier.slot_g.size()));
    std::vector<uint64_t> l_keep(tier.last.begin(), tier.last.begin() + std::min<size_t>((size_t)cur_nhot, tier.last.size()));
    tier.slot_off = pool_base_off;
    tier.slot_cap = pool_base_cap;
    tier.slot_g.assign((size_t)(pool_base_nhot + pool_base_nscratch), -1);
    tier.last.assign((size_t)(pool_base_nhot + pool_base_nscratch), 0);
    for (int s = 0; s < cur_nhot && s < pool_base_nhot; ++s) {
        tier.slot_g[(size_t)s] = g_keep[(size_t)s];
        tier.last[(size_t)s] = l_keep[(size_t)s];
    }
    tier.nhot = pool_base_nhot;
    tier.nscratch = pool_base_nscratch;
    tier.nslots = pool_base_nhot + pool_base_nscratch;
    slot_promo_gen.assign((size_t)tier.nslots, 0);
    tier.res.assign(pack.experts.size(), -1);
    for (int s = 0; s < tier.nhot; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) tier.res[(size_t)g] = s;
    }
    bytes_experts = pool_base_bytes;
    pool_kv_borrowed = 0;
    rebuild_pool_tables();
    vlru_rebuild();
    std::fprintf(stderr, "[kv] expert pool restored to %.2f GiB, %d hot + %d scratch slots\n", pool_base_bytes / 1073741824.0, pool_base_nhot, pool_base_nscratch);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    if (peer_dev >= 0) { setup_experts_peer(); return; }
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    const uint64_t n4 = pack.sec_len[4];
    int ndsa = 0;
    for (const auto& l : L) if (l.mixer == 2) ++ndsa;
    const uint64_t kv_init = kv_unbacked() ? elastic_kv_initial_bytes(ndsa, max_ctx, Tmax, kv_elastic ? (uint64_t)kv_arena.granule() : 0, (size_t)idx_key_row_bytes(idx_type)) : 0;
    kv_elastic_baseline = kv_init;
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    uint64_t budget_total_u64 = 0, reserve_u64 = 0;
    effective_vram_budget((uint64_t)tb, budget_total_u64, reserve_u64);
    const size_t budget_total = (size_t)budget_total_u64;
    const size_t reserve = (size_t)reserve_u64;
    const size_t avail = budget_total > used_now + reserve + kRuntimeLoadReserve + kv_init
        ? budget_total - used_now - reserve - kRuntimeLoadReserve - kv_init : 0;
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, gpu_slab_bytes(x));
    tier.slot_bytes = max_slab;
    tier.full = (n4 + (uint64_t)total_experts * sizeof(ncx::ExpDesc) <= avail);
    const uint64_t bank_total = all_expert_bytes();
    const ncx::rambudget::HostBudgetInputs h_in = host_budget_inputs();
    host_inputs_used = h_in;
    host_budget = ncx::rambudget::plan_host_budget(h_in, tier.full ? 0 : bank_total,
                                                   tier.full ? 0 : (uint64_t)Tier::NSTAGE * tier.slot_bytes);
    host_budget_ready = true;
    if (!host_budget.ok) {
        std::fprintf(stderr, "[ncx] %s\n", host_budget.error.c_str());
        std::exit(6);
    }
    // the table of every slab
    std::vector<ncx::ExpDesc> tab(total_experts);
    auto fix_flags = [&](const ncx::Expert& x) {
        // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
        // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
        // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4 || x.c1 == ncx::C_MXFP4_R1D2) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4 || x.c2 == ncx::C_MXFP4_W2_R1D2) fl &= (uint16_t)~2u;
        return fl;
    };
    for (size_t i = 0; i < total_experts; ++i) {
        const ncx::Expert& x = pack.experts[i];
        tab[i].base = nullptr;
        tab[i].w2off = x.c1 == ncx::C_MXFP4_R1D2 ? kW1MxBytes : x.w2off;
        tab[i].c1 = x.c1 == ncx::C_MXFP4_R1D2 ? (uint8_t)ncx::C_MXFP4 : x.c1;
        tab[i].c2 = x.c2 == ncx::C_MXFP4_W2_R1D2 ? (uint8_t)ncx::C_MXFP4 : x.c2;
        tab[i].flags = fix_flags(x);
    }
    h_tab_meta = tab;
    if (tier.full) {
        for (const auto& x : pack.experts) {
            if (x.c1 == ncx::C_MXFP4_R1D2 || x.c2 == ncx::C_MXFP4_W2_R1D2) {
                std::fprintf(stderr, "tier.full does not yet support compressed MXFP4 slabs\n");
                std::exit(3);
            }
        }
        planned_bytes = used_now + n4 + kv_init;
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        // sequential large pread() into pinned buffers by 4 threads, each with its own stream (disk read overlaps the copy)
        {
            const size_t CH = 128ull << 20;
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<uint64_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        drop_pack_cache_range(pack, pack.sec_off[4] + o, n);
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
        }
        for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + (pack.experts[i].off - pack.sec_off[4]);
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
        log_host_ram_summary();
        return;
    }
    // ---- POOL ----
    std::vector<int> order(total_experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    // Host RAM tiers: pinned main tier first (mapped pinned host memory consumes device page tables, so it is part of
    // the free-memory baseline that determines the VRAM pool), then ordinary pageable overflow after the pool is sized.
    tier.pin_off.assign(total_experts, -1);
    tier.pageable_off.assign(total_experts, -1);
    const std::vector<int> host_order = host_ram_order(order, planned_nhot);
    {
        const std::vector<uint32_t> ex_bytes = expert_bytes_vector();
        const auto alloc_pin = [](uint64_t b) -> uint8_t* {
            uint8_t* p = nullptr;
            const cudaError_t rc = cudaMallocHost((void**)&p, (size_t)b);
            if (rc != cudaSuccess) {
                if (p) (void)cudaFreeHost(p);
                (void)cudaGetLastError();
                return nullptr;
            }
            return p;
        };
        auto pr = ncx::rambudget::allocate_pinned_with_backoff(host_order, ex_bytes, host_budget.expert_tier_budget, alloc_pin);
        tier.pin_alloc_attempts = (uint64_t)pr.attempts;
        tier.pin_alloc_failures = (uint64_t)pr.failures;
        if (pr.failures > 0) {
            std::fprintf(stderr, "[ncx] pinned RAM tier: %d allocation failure(s); backed off to %.2f GiB\n",
                         pr.failures, (double)pr.allocated_bytes / 1073741824.0);
        }
        if (pr.ok) {
            host_lock_region(pr.ptr, (size_t)pr.allocated_bytes, "pinned expert tier");
            if (!read_expert_slabs(pr.ptr, pr.placement.chosen, pr.placement.offsets)) {
                (void)cudaFreeHost(pr.ptr);
                std::fprintf(stderr, "[ncx] pinned RAM tier: pack read failed; its experts remain on PACK/pageable\n");
            } else {
                tier.h_pin = pr.ptr;
                tier.pin_off = std::move(pr.placement.offsets);
                tier.pin_bytes = pr.allocated_bytes;
            }
        }
        if (!tier.h_pin && host_budget.expert_tier_budget >= (uint64_t)tier.slot_bytes) {
            tier.pin_off.assign(total_experts, -1);
            std::fprintf(stderr, "[ncx] pinned RAM tier: unavailable (%llu failure(s) in %llu attempt(s)); experts remain on pageable/PACK\n",
                         (unsigned long long)tier.pin_alloc_failures, (unsigned long long)tier.pin_alloc_attempts);
        }
        // Pinned staging ring for pageable/PACK slabs: allocated before measuring VRAM so its page-table cost is included.
        // If the planner assumed all experts fit pinned (no staging reserved) but cudaMallocHost failed/backed off,
        // reserve the ring from the now-unused expert budget so pageable H2D still runs asynchronously.
        const bool all_pinned = tier.pin_bytes >= bank_total;
        if (!all_pinned) {
            const uint64_t ring = (uint64_t)Tier::NSTAGE * tier.slot_bytes;
            if (!host_budget.staging_budgeted && host_budget.staging_bytes == 0 && ring > 0) {
                const uint64_t avail = host_budget.expert_tier_budget > tier.pin_bytes ? host_budget.expert_tier_budget - tier.pin_bytes : 0;
                if (ring <= avail) {
                    host_budget.staging_bytes = ring;
                    host_budget.staging_budgeted = true;
                    host_budget.mandatory += ring;
                    host_budget.expert_tier_budget -= ring;
                }
            }
            if (host_budget.staging_budgeted && host_budget.staging_bytes > 0) {
                if (!ensure_stage()) {
                    // The ring was not allocated: return its reservation to the pageable expert budget.
                    host_budget.mandatory -= host_budget.staging_bytes;
                    host_budget.expert_tier_budget += host_budget.staging_bytes;
                    host_budget.staging_bytes = 0;
                    host_budget.staging_budgeted = false;
                }
            } else {
                tier.stage_unavailable = true;
                std::fprintf(stderr, "[ncx] pinned staging: skipped (not budgeted); using synchronous source-home copies\n");
            }
        }
    }
    // Allocate the other fixed device buffers before the pool so none of them borrows from the requested VRAM reserve.
    if (early_on && !peer) d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
    // Measure the pinned H2D link before sizing the expert pool: the transient 256 MiB probe buffer cannot be
    // carved out of the VRAM budget once the pool has claimed it under a small reserve.
    if (cpu_threads < 0 && std::getenv("NCX_CPU_EXPERTS") == nullptr && acfg.cpu_off_link_gbs > 0) link_gbs = probe_pinned_h2d_bandwidth_gbs();
    const size_t cpu_decode_rows = (size_t)std::min(Tmax, 8);  // decode batches are <= 8 rows
    const size_t cpu_token_rows = (size_t)Tmax;                // latent staging: decode rows or a full prefill chunk
    // CPU-served pair staging: decode at most 8 x top-k, prefill bounded by the admission cap (kCpuPrefillMaxPairs).
    const size_t cpu_pair_rows = std::max<size_t>(cpu_decode_rows * (size_t)TOPK, (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);
    const size_t cpu_side_bytes = cpu_pair_rows * ((size_t)LAT * 4 + 4);
    size_t fb2 = 0, tb2 = 0;
    ncx_mem_info(&fb2, &tb2);
    const size_t used_pre = tb2 - fb2;
    const size_t avail_after_pin = budget_total > used_pre + reserve + kRuntimeLoadReserve + cpu_side_bytes + kv_init
        ? budget_total - used_pre - reserve - kRuntimeLoadReserve - cpu_side_bytes - kv_init : 0;
    // Exact-size packing: the hot slots are as large as the slab of the expert seeded into them (the pack mixes slab sizes from
    // 1680 to 3264 KiB), the scratch slots used by prefill batches stay uniform at the largest size.
    // Elastic KV backs the pool with VMM granules so later KV growth can unmap tail granules. On an allocation failure
    // (desktop compositor/driver fragmentation) step the pool down adaptively: at most 256 MiB, but never past half of
    // the headroom above kMinPoolSlots, so a small (~300 MiB) 1M-context pool still retries instead of exiting.
    const size_t pool_unit = (kv_elastic && kv_arena.granule() != 0) ? (size_t)kv_arena.granule() : (size_t)16384;
    size_t pool_bytes = avail_after_pin - avail_after_pin % pool_unit;
    const uint64_t min_pool_raw = (uint64_t)kMinPoolSlots * (uint64_t)tier.slot_bytes;
    const uint64_t min_pool_bytes = min_pool_raw == 0 ? 0 : ((min_pool_raw + pool_unit - 1) / pool_unit) * pool_unit;
    bool pool_allocated = false;
    for (int attempt = 0; attempt < 64 && !pool_allocated; ++attempt) {
        if ((uint64_t)pool_bytes < min_pool_bytes) {
            const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
            std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots, need at least %d)\n", neq, kMinPoolSlots);
            std::exit(6);
        }
        const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);  // slots of the largest size that would fit
        if (neq < kMinPoolSlots) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots, need at least %d)\n", neq, kMinPoolSlots); std::exit(6); }
        tier.nscratch = pool_scratch_slots(acfg, neq);
        const size_t hot_bytes = pool_bytes - (size_t)tier.nscratch * tier.slot_bytes;
        tier.slot_off.clear();
        tier.slot_cap.clear();
        size_t off = 0;
        int nh = 0;
        for (int g : order) {
            const uint32_t b = gpu_slab_bytes(pack.experts[(size_t)g]);
            if (off + b > hot_bytes) break;
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(b);
            off += b;
            ++nh;
        }
        tier.nhot = nh;
        for (int i = 0; i < tier.nscratch; ++i) {
            tier.slot_off.push_back(off);
            tier.slot_cap.push_back(tier.slot_bytes);
            off += tier.slot_bytes;
        }
        tier.nslots = nh + tier.nscratch;
        planned_bytes = used_pre + pool_bytes + kv_init;
        if (kv_elastic && kv_arena.granule() != 0) {
            if (pool_bytes == 0 || !pool_vmm.reserve(0, pool_bytes) ||
                !pool_vmm.map_range(0, pool_vmm.chunks(), []() -> uint64_t { return 0; })) {
                pool_vmm.release();
                const uint64_t next = ncx::rambudget::pool_backoff_bytes(pool_bytes, min_pool_bytes, pool_unit);
                if (next == 0) {
                    std::fprintf(stderr, "[ncx] elastic KV: VMM pool allocation failed (%.2f GiB)\n", pool_bytes / 1073741824.0);
                    std::exit(6);
                }
                std::fprintf(stderr, "[ncx] elastic KV: VMM pool allocation failed; retrying at %.2f GiB\n", next / 1073741824.0);
                pool_bytes = (size_t)next;
                continue;
            }
            tier.d_pool = reinterpret_cast<uint8_t*>(pool_vmm.base());
            pool_vmm_active = true;
            pool_base_bytes = pool_bytes;
            pool_base_off = tier.slot_off;
            pool_base_cap = tier.slot_cap;
            pool_base_nhot = tier.nhot;
            pool_base_nscratch = tier.nscratch;
            pool_kv_borrowed = 0;
            bytes_experts = pool_vmm.mapped_bytes();
            pool_allocated = true;
            break;
        }
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, pool_bytes);
        if (e == cudaSuccess) {
            tier.d_pool = reinterpret_cast<uint8_t*>(p);
            bytes_experts = pool_bytes;
            pool_allocated = true;
            break;
        }
        (void)cudaGetLastError();
        const uint64_t next = ncx::rambudget::pool_backoff_bytes(pool_bytes, min_pool_bytes, pool_unit);
        if (next == 0) {
            std::fprintf(stderr, "[ncx] VRAM allocation failed for expert pool (%.2f GiB): %s\n",
                         pool_bytes / 1073741824.0, cudaGetErrorString(e));
            std::exit(2);
        }
        std::fprintf(stderr, "[ncx] expert pool cudaMalloc failed (%s); retrying at %.2f GiB\n",
                     cudaGetErrorString(e), next / 1073741824.0);
        pool_bytes = (size_t)next;
    }
    if (!pool_allocated) {
        std::fprintf(stderr, "[ncx] VRAM allocation failed for expert pool (%.2f GiB)\n", pool_bytes / 1073741824.0);
        std::exit(2);
    }
    tier.slot_g.assign((size_t)tier.nslots, -1);
    tier.last.assign((size_t)tier.nslots, 0);
    tier.res.assign(total_experts, -1);
    tier.miss_heat.assign(total_experts, 0);
    tier.heat.assign(total_experts, 0.f);
    ncx::poolpolicy::seed_prior_heat(tier.heat, [&](size_t i) { return pack.experts[i].p_hit; });
    if (tier.pin_bytes < bank_total) {
        const uint64_t budget_left = host_budget.expert_tier_budget > tier.pin_bytes ? host_budget.expert_tier_budget - tier.pin_bytes : 0;
        if (budget_left > 0) {
            const ncx::rambudget::HostSample fresh_raw = ncx::rambudget::load_host_sample();
            uint64_t fresh_avail = ncx::rambudget::effective_available_bytes(fresh_raw);
            const uint64_t future_reserve = h_in.checkpoints + h_in.parking + h_in.cpu_staging + h_in.cpu_workers;
            fresh_avail = fresh_avail > future_reserve ? fresh_avail - future_reserve : 0;
            ncx::rambudget::HostSample fresh;
            fresh.mem_available = fresh_avail;
            fresh.probe_ok = ncx::rambudget::host_available_known(fresh_raw);
            const uint64_t allow = ncx::rambudget::pageable_allowance(budget_left, fresh, h_in.keep_gib, 4.0);
            if (allow > 0) {
                const auto alloc_pg = [](uint64_t b) -> uint8_t* { return new (std::nothrow) uint8_t[(size_t)b]; };
                auto pr = ncx::rambudget::allocate_pageable_with_backoff(host_order, expert_bytes_vector(), tier.pin_off, allow, alloc_pg);
                tier.pageable_alloc_attempts = (uint64_t)pr.attempts;
                tier.pageable_alloc_failures = (uint64_t)pr.failures;
                if (pr.failures > 0) {
                    std::fprintf(stderr, "[ncx] pageable RAM tier: %d allocation failure(s); backed off to %.2f GiB\n",
                                 pr.failures, (double)pr.allocated_bytes / 1073741824.0);
                }
                if (pr.ok) {
                    if (!read_expert_slabs(pr.ptr, pr.placement.chosen, pr.placement.offsets)) {
                        delete[] pr.ptr;
                        std::fprintf(stderr, "[ncx] pageable RAM tier: pack read failed; its experts remain on PACK\n");
                    } else {
                        tier.h_pageable.reset(pr.ptr);
                        tier.pageable_off = std::move(pr.placement.offsets);
                        tier.pageable_bytes = pr.allocated_bytes;
                    }
                } else {
                    std::fprintf(stderr, "[ncx] pageable RAM tier: unavailable (%llu failure(s) in %llu attempt(s)); experts remain on PACK\n",
                                 (unsigned long long)tier.pageable_alloc_failures, (unsigned long long)tier.pageable_alloc_attempts);
                }
            }
        }
    }
    {
        int thr = cpu_threads;
        if (thr < 0) thr = nc_physical_cpu_count();  // default: one CPU expert worker per physical core
        if (cpu_threads < 0 && thr == 0 && acfg.cpu_on_pool_frac > 0 && (double)tier.nslots < acfg.cpu_on_pool_frac * (double)total_experts) thr = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));  // sp-fleet: Turing with a small pool
#if defined(STRATA_USE_HIP)
        // AMD / HIP: computing misses on the CPU only pays when the host link is slow. Measured on the R9700 (PCIe 5.0 x16, 28 GB/s pinned H2D):
        // decode 51.4 tok/s with the CPU pool off, 41.7 with 4 threads, 35.6 with 10 (a 3.2 MiB slab copy is ~0.12 ms, cheaper than a CPU expert).
        // Probe the pinned H2D bandwidth (3 x 32 MiB, host clock) and keep the CPU pool off at >= 20 GB/s. NCX_CPU_EXPERTS=<n> overrides.
        if (thr > 0 && std::getenv("NCX_CPU_EXPERTS") == nullptr && cpu_threads < 0) {
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t pb = 32u << 20;
            if (cudaMallocHost(&hp, pb) == cudaSuccess && cudaMalloc(&dp, pb) == cudaSuccess) {
                cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double t0 = now_s();
                for (int r = 0; r < 3; ++r) cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                cudaStreamSynchronize(st);
                const double gbs = 3.0 * pb / (now_s() - t0) / 1e9;
                std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s%s\n", gbs, gbs >= 20.0 ? " -> CPU expert pool off (copy the slab instead)" : "");
                if (gbs >= 20.0) thr = 0;
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
#endif
        // Ampere class: when the pool already holds a large share of the experts the PCIe copy path is faster than computing the misses on the CPU (3090: 90.7 vs 83.7-85.5 tok/s)
        if (cpu_threads < 0 && acfg.cpu_off_pool_frac > 0 && (double)tier.nslots >= acfg.cpu_off_pool_frac * (double)total_experts) thr = 0;
        if (cpu_threads < 0 && thr > 0 && !std::getenv("NCX_CPU_EXPERTS") && link_gbs > 0) {
            // nc-vast: computing a miss on the CPU only pays when the host link is slow. On a fast link (PCIe 4 x16 / 5 x8 and up, measured
            // 22-57 GB/s: 5090, 5080, 5070 Ti, 5070, 4090, 3090 x16) copying the slab beats the CPU GEMV (4090: 93 vs 63 tok/s with the CPU path);
            // on PCIe 3 / x8 PCIe 4 (10-15 GB/s: 4070 Ti, 5060 Ti, 3090 x8) the CPU path wins by 7-13%.
            const bool fast_link = link_gbs >= acfg.cpu_off_link_gbs;
            // sp-itl: a fast link no longer switches the CPU experts off by itself: the CPU path is timed against the copy path once the pinned RAM tier exists (below)
            if (fast_link && !(std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0)) cpu_calib = true;
            else if (fast_link) thr = 0;
            else cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
            std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts %s (off at >= %.0f GB/s)\n", link_gbs, cpu_calib ? "to be timed against the copy path" : thr > 0 ? "on" : "off", acfg.cpu_off_link_gbs);
        }
        if (const char* v = std::getenv("NCX_CPU_EXPERTS")) thr = std::atoi(v);
        if (const char* v = std::getenv("NCX_CPU_ADMIT")) {
            cpu_admit = std::max(1, std::atoi(v));
            async_promo = false;  // explicit legacy threshold mode (old promotion path)
        }
        if (thr > 0) {
          try {
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign(cpu_token_rows * LAT, 0);
            h_zf.assign(cpu_token_rows * LAT, 0.f);
            h_ycpu.assign(cpu_pair_rows * LAT, 0.f);
#if defined(STRATA_USE_HIP)
            // pageable cudaMemcpyAsync is synchronous on HIP: the host would drain the stream at every CPU-expert copy. Pin the vectors (they are never resized).
            const bool reg_lat = cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable) == cudaSuccess;
            const bool reg_out = cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable) == cudaSuccess;
            if (!reg_lat || !reg_out) {
                (void)cudaGetLastError();
                std::fprintf(stderr, "[ncx] CPU host staging: pinned registration failed for%s%s; pageable fallback\n",
                             !reg_lat ? " latent" : "", !reg_out ? " output" : "");
            }
#else
            // Dedicated pinned staging for the per-layer D2H latent and H2D CPU-expert output; on allocation failure
            // keep the pageable vectors (valid fallback, slower). Failures are cleared so they do not leak into CUDA checks.
            if (cudaMallocHost((void**)&h_lat_pin, h_lat.size() * 2) != cudaSuccess) {
                h_lat_pin = nullptr;
                (void)cudaGetLastError();
            }
            if (cudaMallocHost((void**)&h_ycpu_pin, h_ycpu.size() * 4) != cudaSuccess) {
                h_ycpu_pin = nullptr;
                (void)cudaGetLastError();
            }
            if (h_lat_pin) std::memset(h_lat_pin, 0, h_lat.size() * 2);
            if (h_ycpu_pin) std::memset(h_ycpu_pin, 0, h_ycpu.size() * 4);
            if (h_lat_pin) host_lock_region(h_lat_pin, h_lat.size() * 2, "CPU latent staging");
            if (h_ycpu_pin) host_lock_region(h_ycpu_pin, h_ycpu.size() * 4, "CPU output staging");
            if (!h_lat_pin || !h_ycpu_pin) {
                char missing[64] = {};
                std::snprintf(missing, sizeof missing, "%s%s", !h_lat_pin ? " latent" : "", !h_ycpu_pin ? " output" : "");
                std::fprintf(stderr, "[ncx] CPU host staging: pinned allocation failed for%s; using pageable fallback\n", missing);
            }
#endif
            d_ycpu = dalloc<float>(cpu_pair_rows * LAT);
            d_cpidx = dalloc<int>(cpu_pair_rows);
            if (cpu_mapped) {
                const size_t nm = (size_t)6 * TOPK;
                const bool ok_m = cudaHostAlloc((void**)&h_ycpu_m, nm * LAT * 4, cudaHostAllocMapped) == cudaSuccess &&
                                  cudaHostGetDevicePointer((void**)&d_ycpu_m, h_ycpu_m, 0) == cudaSuccess &&
                                  cudaHostAlloc((void**)&h_cpidx_m, nm * 4, cudaHostAllocMapped) == cudaSuccess &&
                                  cudaHostGetDevicePointer((void**)&d_cpidx_m, h_cpidx_m, 0) == cudaSuccess;
                if (!ok_m) {
                    (void)cudaGetLastError();
                    if (h_ycpu_m) { (void)cudaFreeHost(h_ycpu_m); h_ycpu_m = nullptr; d_ycpu_m = nullptr; }
                    if (h_cpidx_m) { (void)cudaFreeHost(h_cpidx_m); h_cpidx_m = nullptr; d_cpidx_m = nullptr; }
                    cpu_mapped = false;
                } else {
                    host_lock_region(h_ycpu_m, nm * LAT * 4, "CPU mapped output staging");
                    host_lock_region(h_cpidx_m, nm * 4, "CPU mapped index staging");
                }
            }
          } catch (const std::exception& e) {
            std::fprintf(stderr, "[ncx] CPU expert pool setup failed (%s); CPU experts off\n", e.what());
            cpool.reset();
            h_lat.clear();
            h_zf.clear();
            h_ycpu.clear();
            thr = 0;
          }
        }
    }
    auto is_ram_home = [&](int g) {
        const TierHome h = source_home(g);
        return h == HOME_PINNED || h == HOME_PAGEABLE;
    };
    if (cpool) {
        const bool slow_link = (link_gbs > 0.0 && link_gbs < acfg.cpu_off_link_gbs) || !cpu_calib;
        if (!async_promo) {
            // Legacy threshold promotion path (explicit NCX_CPU_ADMIT): original CPU calibration.
            if (cpu_calib) {
                // sp-itl: time the CPU path on real pinned slabs: a layer of a decode step misses ~2-4 experts; compare the wall time of NJ jobs (all threads, the same
                // submit/wait the layer step uses) with NJ slab copies over the measured link. The CPU path stays on if it is not slower than the copies it replaces.
                const int NJ = 3;
                std::vector<int> pick;
                for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;)
                    if (is_ram_home(order[i]) && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
                if ((int)pick.size() >= NJ) {
                    std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                    for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                    std::vector<double> ts;
                    double bytes = 0;
                    for (int rep = 0; rep < 24; ++rep) {
                        std::vector<ncx::NcxCpuExpertJob> js;
                        bytes = 0;
                        for (int k = 0; k < NJ; ++k) {
                            const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                            const ncx::Expert& xg = pack.experts[(size_t)g];
                            ncx::NcxCpuExpertJob j;
                            j.slab = cpu_slab_ptr(g);
                            j.w2off = xg.w2off;
                            j.c1 = xg.c1;
                            j.c2 = xg.c2;
                            j.flags = h_tab_meta[(size_t)g].flags;
                            j.z = zt.data() + (size_t)k * LAT;
                            j.zh = nullptr;
                            j.y = yt.data() + (size_t)k * LAT;
                            js.push_back(j);
                            bytes += pack.experts[(size_t)g].bytes;
                        }
                        const double t0c = now_s();
                        cpool->run(js.data(), NJ);
                        const double dtc = now_s() - t0c;
                        if (rep >= 8) ts.push_back(dtc);  // the first reps wake the threads and touch the slabs
                    }
                    std::sort(ts.begin(), ts.end());
                    const double t_cpu = ts[ts.size() / 2];
                    const double t_copy = bytes / (link_gbs * 1e9);
                    const bool keep = t_cpu <= cpu_calib_ratio * t_copy;
                    std::fprintf(stderr, "[ncx] CPU expert timing: %d jobs %.0f us (median of %zu) vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): CPU experts %s (keep if <= %.2f x copy)\n", NJ, 1e6 * t_cpu, ts.size(), NJ,
                                 1e6 * t_copy, bytes / 1048576.0, link_gbs, keep ? "ON" : "OFF", cpu_calib_ratio);
                    if (!keep) cpool.reset();
                } else cpool.reset();
            }
        } else if (cpu_calib) {
            // Split concurrent CPU miss compute + async background VRAM promotion calibration:
            // keep cpool alive on fast links so non-pinned misses (PAGEABLE RAM / PACK) and optionally cold
            // pinned misses compute in place, overlapped with the mixer/shared/resident experts.
            const int NJ = 3;
            std::vector<int> pick;
            for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;)
                if (is_ram_home(order[i]) && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
            if ((int)pick.size() >= NJ) {
                std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                std::vector<double> ts3, ts1;
                double bytes = 0;
                for (int rep = 0; rep < 24; ++rep) {
                    std::vector<ncx::NcxCpuExpertJob> js;
                    bytes = 0;
                    for (int k = 0; k < NJ; ++k) {
                        const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                        const ncx::Expert& xg = pack.experts[(size_t)g];
                        ncx::NcxCpuExpertJob j;
                        j.slab = cpu_slab_ptr(g);
                        j.w2off = xg.w2off;
                        j.c1 = xg.c1;
                        j.c2 = xg.c2;
                        j.flags = h_tab_meta[(size_t)g].flags;
                        j.z = zt.data() + (size_t)k * LAT;
                        j.zh = nullptr;
                        j.y = yt.data() + (size_t)k * LAT;
                        js.push_back(j);
                        bytes += pack.experts[(size_t)g].bytes;
                    }
                    const double t0c = now_s();
                    cpool->run(js.data(), NJ);
                    const double dt3 = now_s() - t0c;
                    const double t01 = now_s();
                    cpool->run(js.data(), 1);
                    const double dt1 = now_s() - t01;
                    if (rep >= 8) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 2];
                const double t_cpu1 = ts1[ts1.size() / 2];
                const double t_copy3 = bytes / (link_gbs * 1e9);
                const bool fast_cpu = t_cpu3 <= cpu_calib_ratio * t_copy3;
                cpu_max_pageable = 4;
                cpu_max_pinned = fast_cpu ? 4 : 0;
                promo_budget = 2;
                std::fprintf(stderr, "[ncx] CPU expert timing: 1 job %.0f us, %d jobs %.0f us vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): split cpu_max_pinned=%d cpu_max_pageable=%d\n",
                             1e6 * t_cpu1, NJ, 1e6 * t_cpu3, NJ, 1e6 * t_copy3, bytes / 1048576.0, link_gbs, cpu_max_pinned, cpu_max_pageable);
            } else {
                cpu_max_pinned = 0;
                cpu_max_pageable = 4;
                promo_budget = 2;
            }
        } else if (slow_link) {
            cpu_max_pinned = 8;
            cpu_max_pageable = 8;
            promo_budget = 3;
        }
        if (cpool && !async_promo) {
            std::fprintf(stderr, "[ncx] CPU experts: %d threads (%s), misses of decode steps are computed in place from RAM; promotion after %d misses\n", cpool->threads(), cpool->isa(), cpu_admit);
        } else if (cpool) {
            // A fully pinned expert set with no pinned CPU misses has no work for the pool; drop idle threads.
            if (cpu_max_pinned == 0 && (cpu_max_pageable == 0 || tier.pin_bytes >= bank_total)) {
                cpool.reset();
            } else {
                std::fprintf(stderr, "[ncx] split miss policy: cpu_max_pinned=%d cpu_max_pageable=%d async_promo=on promo_budget=%d admit_margin=%.2f\n",
                             cpu_max_pinned, cpu_max_pageable, promo_budget, admit_margin);
            }
        }
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    {
        const char* kh = std::getenv("NCX_KEEP_HOMELESS");
        keep_homeless = kh ? (std::atoi(kh) != 0)
                           : (!peer && (tier.pin_bytes + tier.pageable_bytes < bank_total) && tier.nhot > 64);
    }
    const int hot_slots = tier.nhot;
    const int n_seed = std::min(hot_slots, (int)order.size());
    for (int s = 0; s < n_seed; ++s) {
        fetch_expert(order[(size_t)s], s);
        tier.res[(size_t)order[(size_t)s]] = s;
        tier.slot_g[(size_t)s] = order[(size_t)s];
        // P13: rank-ordered seed age so coldest seeded slots are evicted first instead of tying with slot 0 (hottest).
        tier.last[(size_t)s] = (uint64_t)(n_seed - s);
    }
    if (tier.clock <= (uint64_t)n_seed + 1) tier.clock = (uint64_t)n_seed + 2;
    vlru_rebuild();
    CK(cudaStreamSynchronize(st));
    tier.startup_pack_accesses = tier.ssd_reads;
    tier.startup_pack_bytes = tier.pack_bytes;
    reset_expert_counters();
    const size_t n_moe_layers = total_experts / NEXP;
    tab_dirty.assign(n_moe_layers, 0);
    ev_promo.assign(n_moe_layers, nullptr);
    promo_pending.init(n_moe_layers);
    for (size_t sl = 0; sl < n_moe_layers; ++sl) CK(cudaEventCreateWithFlags(&ev_promo[sl], cudaEventDisableTiming));
    slot_promo_gen.assign((size_t)tier.nslots, 0);
    if (early_on && !peer) {
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < n_moe_layers; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%zu B, %.2f GiB VRAM), pinned RAM %.2f GiB, pageable RAM %.2f GiB, seeded %d hot experts in %.1fs\n",
                 tier.nhot, tier.nscratch, tier.slot_bytes / 1048576.0, pool_bytes, pool_bytes / 1073741824.0,
                 tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()), now_s() - t0);
    log_host_ram_summary();
}

// sp-pp-pool: borrow the row scratch of a big prefill chunk from the coldest hot expert slots (see the members of Engine). Returns the chunk the caller should use.
// Borrow the tail hot slots for a layer-major super-batch of S chunks of T tokens. Returns the active S, or 0.
int Engine::super_alloc(int S, int T) {
    if (super_S) return super_S;
    if (S < 2 || S > 8 || T <= 8 || T > Tmax || tier.full || peer || !taps_dir.empty() || super_ch || tier.nscratch < 1) return 0;
    const size_t P = (size_t)T * TOPK;
    auto al = [](size_t b) { return (b + 255) & ~(size_t)255; };
    const size_t b_streams = al((size_t)(S - 1) * T * R * H * 4);
    const size_t b_latent = al((size_t)(S - 1) * T * LAT * 2);
    const size_t b_y = al((size_t)(S - 1) * P * LAT * 4);
    const size_t b_ids = al((size_t)S * P * 4);
    const size_t b_wts = al((size_t)S * P * 4);
    const size_t b_final = al((size_t)S * T * H * 2);
    // The final hidden rows are only written after the last layer has consumed the expert-output rows,
    // so they reuse the y arena (b_y >= 5/2 b_final for S >= 2). This saves 6*S MiB at T=1024.
    if (b_y < b_final) return 0;
    const size_t need = b_streams + b_latent + b_y + b_ids + b_wts;
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot - 1] + tier.slot_cap[(size_t)tier.nhot - 1];
    int k = tier.nhot - 1;
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return 0;
    // host staging for the super batch (pinned ids; latent staging only when the CPU expert pool exists)
    int* hids = nullptr;
    uint16_t* hlat = nullptr;
    float* hzf = nullptr;
    if (cudaMallocHost((void**)&hids, (size_t)S * P * 4) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (cpool && (cudaMallocHost((void**)&hlat, (size_t)S * T * LAT * 2) != cudaSuccess || cudaMallocHost((void**)&hzf, (size_t)S * T * LAT * 4) != cudaSuccess)) {
        (void)cudaGetLastError();
        cudaFreeHost(hids);
        if (hlat) cudaFreeHost(hlat);
        if (hzf) cudaFreeHost(hzf);
        return 0;
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    retire_promo_pending();
    super_ev.clear();
    for (int s = k; s < tier.nhot; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { super_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    vlru_rebuild();
    uint8_t* base = tier.d_pool + start;
    size_t o = 0;
    auto take = [&](size_t b) -> uint8_t* { uint8_t* p = base + o; o += b; return p; };
    super_streams = (float*)take(b_streams);
    float* latx = (float*)take(b_latent);
    float* yx = (float*)take(b_y);
    int32_t* idsx = (int32_t*)take(b_ids);
    float* wtsx = (float*)take(b_wts);
    super_final_h = (__nv_bfloat16*)yx;  // aliased with y; final norm runs after the expert outputs are consumed
    SuperChunk* ch = (SuperChunk*)std::malloc(sizeof(SuperChunk) * (size_t)S);
    if (!ch) std::exit(2);
    super_orig_stream0 = d_streams;
    super_orig_latent = (__nv_bfloat16*)d_latent;
    super_orig_ids = d_topk_ids;
    super_orig_wts = d_topk_wts;
    super_orig_y = xs.y;
    super_orig_final_h = d_final_h;
    super_ch = ch;
    super_T = T;
    for (int c = 0; c < S; ++c) {
        SuperChunk& q = ch[c];
        q.streams = c == 0 ? d_streams : super_streams + (size_t)(c - 1) * T * R * H;
        q.latent = c == 0 ? (__nv_bfloat16*)d_latent : (__nv_bfloat16*)((uint8_t*)latx + (size_t)(c - 1) * T * LAT * 2);
        q.ids = idsx + (size_t)c * P;
        q.wts = wtsx + (size_t)c * P;
        q.y = c == 0 ? xs.y : yx + (size_t)(c - 1) * P * LAT;
    }
    d_topk_ids = idsx;
    d_topk_wts = wtsx;
    d_final_h = super_final_h;
    h_ids_sup = hids;
    h_lat_sup = hlat;
    h_zf_sup = hzf;
    super_S = S;
    std::fprintf(stderr, "[super] layer-major %d x %d tokens: %.2f GiB in %d tail slots (%zu experts evicted, %d hot slots kept, pool %d slots)\n",
                 S, T, (double)need / 1073741824.0, tier.nhot - k, super_ev.size(), k, tier.nslots);
    return S;
}

void Engine::super_snapshot_gdp() {
    size_t layers = 0;
    for (const Layer& l : L) if (l.mixer == 1) ++layers;
    const size_t bytes = layers * gdp_running_state_layer_bytes();
    if (bytes == 0) return;
    if (!super_gdp_save) {
        CK(cudaMallocHost((void**)&super_gdp_save, bytes));
        host_lock_region(super_gdp_save, bytes, "super-batch cancel snapshot");
    }
    const size_t layer_b = gdp_running_state_layer_bytes();
    size_t off = 0;
    for (Layer& l : L) {
        if (l.mixer != 1) continue;
        uint8_t* b = super_gdp_save + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, st));
        off += layer_b;
    }
}

void Engine::super_restore_gdp() {
    const size_t layer_b = gdp_running_state_layer_bytes();
    size_t off = 0;
    if (super_gdp_save) {
        for (Layer& l : L) {
            if (l.mixer != 1) continue;
            const uint8_t* b = super_gdp_save + off;
            CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, st));
            off += layer_b;
        }
    }
    // The partial batch refreshed the recent ring caches (and host history rows) beyond pos0; invalidating the
    // ring window makes the next forward read the untouched host history/current chunk instead of stale slots.
    for (Layer& l : L)
        if (l.mixer == 2) {
            l.dsa.cache_low = l.dsa.cache_high = 0;
            l.dsa.idx_cache_low = l.dsa.idx_cache_high = 0;
        }
}

void Engine::super_free() {
    if (!super_S) return;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    if (super_gdp_save) { (void)cudaFreeHost(super_gdp_save); super_gdp_save = nullptr; }
    d_streams = super_orig_stream0;
    d_latent = super_orig_latent;
    xs.z = super_orig_latent;
    d_topk_ids = super_orig_ids;
    d_topk_wts = super_orig_wts;
    xs.y = super_orig_y;
    d_final_h = super_orig_final_h;
    super_S = 0;
    super_T = 0;
    std::free(super_ch);
    super_ch = nullptr;
    super_streams = nullptr;
    super_final_h = nullptr;
    if (h_ids_sup) { cudaFreeHost(h_ids_sup); h_ids_sup = nullptr; }
    if (h_lat_sup) { cudaFreeHost(h_lat_sup); h_lat_sup = nullptr; }
    if (h_zf_sup) { cudaFreeHost(h_zf_sup); h_zf_sup = nullptr; }
    // give the borrowed slots back, exactly like pp_end: untouched ones stay as they are, the rest are re-fetched
    std::vector<int> batch_g, batch_slots;
    batch_g.reserve(super_ev.size());
    batch_slots.reserve(super_ev.size());
    for (const PPEvict& v : super_ev) {
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
        if (source_home(v.g) == HOME_PINNED) { batch_g.push_back(v.g); batch_slots.push_back(v.slot); }
        else fetch_expert(v.g, v.slot, stc);
    }
    if (!batch_g.empty()) fetch_experts_batch_pinned(batch_g.data(), (int)batch_g.size(), batch_slots.data(), stc);
    std::fill(tab_dirty.begin(), tab_dirty.end(), 1);
    vlru_rebuild();
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));
    const size_t restored = super_ev.size();
    super_ev.clear();
    std::fprintf(stderr, "[super] freed, restored %zu hot slots\n", restored);
}

int Engine::pp_begin(int n_tokens, int tmax, int max_forward_tokens) {
    if (pp_on || super_S) return pp_T;
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (qcheck) return tmax;  // diagnostic shadow buffers are sized for Tmax
    if (kv_elastic && kv_arena.growth_bytes((size_t)max_ctx) > 0) return tmax;  // elastic KV growth claims pool tail granules; no borrowed arena while it can grow
    // Layer-major multi-chunk prefill: choose the largest S whose chunk state fits the borrowed tail of
    // the hot pool, bounded by the tokens that can actually be run in one forward call (checkpoints in
    // serve cut the call). Chunks are tmax rows; forward() handles a final partial chunk.
    const int span = max_forward_tokens > 0 ? std::min(n_tokens, max_forward_tokens) : n_tokens;
    if (super_prefill && !super_S && tmax == Tmax && span > tmax && !tier.full && !peer && taps_dir.empty() && calib_out.empty() && !std::getenv("NCX_PP_CHUNK")) {
        const int want = std::min(8, (span + tmax - 1) / tmax);
        for (int S = want; S >= 2; --S) {
            if (super_alloc(S, tmax) >= 2) {
                pp_T = super_S * tmax;
                Tcap = pp_T;
                return pp_T;
            }
        }
    }
    if (!std::getenv("NCX_PP_CHUNK") && (double)arch.vram_bytes < 10.5 * 1073741824.0) return tmax;  // sp-pp: the chunk-shrink logic was never run on an 8 GiB card (3070 etc.): cards under ~12 GB nominal keep the old prefill
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || pp_max <= tmax || n_tokens <= tmax || peer || !taps_dir.empty() || tier.nhot < 8) return tmax;
    static const double frac = std::getenv("NCX_PP_FRAC") ? std::atof(std::getenv("NCX_PP_FRAC")) : 0.8;  // at most this share of the hot region is borrowed
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot - 1] + tier.slot_cap[(size_t)tier.nhot - 1];
    static const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(std::getenv("NCX_PP_STAGE")) : 64;  // extra uniform staging slots for the missing experts of a layer
    const size_t extra = (size_t)std::max(0, stage_n) * tier.slot_bytes;
    int T = std::min(pp_max, n_tokens);
    size_t need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });  // the counting pass below assigns nullptr to the members: put the real ones back right after it
    for (;;) {
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)T);
        dmode = 0;
        need = arena_used + 512 + extra;
        if ((double)need <= frac * (double)hot_end || T <= 2 * tmax) break;
        T = std::max(2 * tmax, (T * 3 / 4) & ~63);
    }
    { size_t i = 0; row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; }); }
    if (T <= tmax || (double)need > frac * (double)hot_end) return tmax;
    int k = tier.nhot - 1;  // evict the tail slots [k, nhot): the largest k whose tail holds the arena
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    retire_promo_pending();
    pp_ev.clear();
    for (int s = k; s < tier.nhot; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { pp_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    vlru_rebuild();
    pp_evicted = tier.nhot - k;
    pp_old_nslots = tier.nslots;
    pp_old_nscratch = tier.nscratch;
    for (int i = 0; i < std::max(0, stage_n); ++i) {  // the staging slots are appended to the scratch region (uniform, never kept)
        tier.slot_off.push_back(start + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
        slot_promo_gen.push_back(0);
    }
    tier.nslots += std::max(0, stage_n);
    tier.nscratch += std::max(0, stage_n);
    d_arena = tier.d_pool + start + extra;
    arena_cap = hot_end - start - extra;
    arena_used = 0;
    dmode = 2;
    alloc_row_scratch((size_t)T);
    dmode = 0;
    pp_arena_bytes = arena_used;
    pp_on = true;
    pp_T = T;
    Tcap = T;
    if (f16tc) { d_a16 = reinterpret_cast<__half*>(xs.a); d_c32 = xs.h; }
    pp_t_begin = now_s();
    pp_fb0 = tier.fetch_bytes;
    pp_miss0 = (long)tier.misses;
    std::fprintf(stderr, "[pp-pool] prefill chunk %d (decode chunk %d): %.2f GiB of row scratch borrowed from %d hot slots (%d experts evicted, %.0f%% of the hot region), %.0f ms\n", T, tmax,
                 pp_arena_bytes / 1073741824.0, pp_evicted, (int)pp_ev.size(), 100.0 * (double)(hot_end - start) / (double)hot_end, 1e3 * (now_s() - t0));
    std::fprintf(stderr, "[pp-pool] + %d staging slots (%.2f GiB), scratch region now %d slots\n", std::max(0, stage_n), (double)extra / 1073741824.0, tier.nscratch);
    return T;
}

// give the slots back: the evicted experts are copied into the very same slots, the small row scratch is current again
void Engine::pp_end() {
    if (super_S) super_free();
    if (!pp_on) return;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    d_arena = nullptr;
    pp_on = false;
    Tcap = Tmax;
    if (f16tc) { d_a16 = reinterpret_cast<__half*>(xs.a); d_c32 = xs.h; }
    CK(cudaStreamSynchronize(stc));
    retire_promo_pending();
    tier.slot_off.resize((size_t)pp_old_nslots);
    tier.slot_cap.resize((size_t)pp_old_nslots);
    tier.slot_g.resize((size_t)pp_old_nslots);
    tier.last.resize((size_t)pp_old_nslots);
    slot_promo_gen.resize((size_t)pp_old_nslots, 0);
    tier.nslots = pp_old_nslots;
    tier.nscratch = pp_old_nscratch;
    const size_t fb = tier.fetch_bytes;
    std::vector<int> batch_g, batch_slots;
    batch_g.reserve(pp_ev.size());
    batch_slots.reserve(pp_ev.size());
    for (const PPEvict& v : pp_ev) {
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
        if (source_home(v.g) == HOME_PINNED) {
            batch_g.push_back(v.g);
            batch_slots.push_back(v.slot);
        } else {
            fetch_expert(v.g, v.slot, stc);
        }
    }
    if (!batch_g.empty()) fetch_experts_batch_pinned(batch_g.data(), (int)batch_g.size(), batch_slots.data(), stc);
    tier.fetch_bytes = fb;
    std::fill(tab_dirty.begin(), tab_dirty.end(), 1);
    vlru_rebuild();
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));  // everything queued on the compute stream from here on sees the restored slots
    pp_t_end = now_s();
    std::fprintf(stderr, "[pp-pool] restored %zu experts into their hot slots, %.0f ms issue (prefill %.2fs since begin)\n", pp_ev.size(), 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n", pf_gib, pf_s, pf_gib / pf_s, pf_gib * 1.073741824 / pf_s, (long)tier.misses - pp_miss0);
    pp_ev.clear();
}

bool Engine::read_expert_slabs(uint8_t* dst, const std::vector<int>& chosen, const std::vector<int64_t>& offsets) const {
    if (chosen.empty()) return true;
    if (!dst) return false;
    std::atomic<bool> ok{true};
    int ncpu = nc_physical_cpu_count();
    if (ncpu <= 0) ncpu = (int)std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency()));
    int nth = std::min<int>(16, std::max(2, ncpu * 2));
    nth = std::min<int>(nth, (int)chosen.size());
    if (nth <= 1) {
        for (int g : chosen) {
            const ncx::Expert& x = pack.experts[(size_t)g];
            if (!pack.pread_all(dst + offsets[(size_t)g], x.off, x.bytes)) return false;
            drop_pack_cache_range(pack, x.off, x.bytes);
        }
        return true;
    }
    std::vector<std::thread> th;
    try {
        th.reserve((size_t)nth);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&, t]() {
                for (size_t i = (size_t)t; i < chosen.size(); i += (size_t)nth) {
                    if (!ok.load(std::memory_order_relaxed)) break;
                    const int g = chosen[i];
                    const ncx::Expert& x = pack.experts[(size_t)g];
                    if (!pack.pread_all(dst + offsets[(size_t)g], x.off, x.bytes)) {
                        ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                    drop_pack_cache_range(pack, x.off, x.bytes);
                }
            });
        }
    } catch (...) {
        ok.store(false, std::memory_order_relaxed);  // thread creation failure: treat as read failure, join launched workers
    }
    for (auto& t : th) t.join();
    return ok.load();
}

const uint8_t* Engine::cpu_slab_ptr(int g) const {
    const TierHome h = source_home(g);
    if (h == HOME_PINNED) return tier.h_pin + tier.pin_off[(size_t)g];
    if (h == HOME_PAGEABLE) return tier.h_pageable.get() + tier.pageable_off[(size_t)g];
    const ncx::Expert& x = pack.experts[(size_t)g];
    return pack.map + x.off;
}

bool Engine::ensure_stage() {
    if (tier.h_stage) return true;
    if (tier.stage_unavailable) return false;
    const size_t bytes = (size_t)Tier::NSTAGE * tier.slot_bytes;
    if (bytes == 0) {
        tier.stage_unavailable = true;
        return false;
    }
    uint8_t* stage = nullptr;
    cudaError_t rc = cudaMallocHost((void**)&stage, bytes);
    if (rc != cudaSuccess) {
        if (stage) (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: %llu-byte allocation failed (%s); using synchronous source-home copies\n",
                     (unsigned long long)bytes, cudaGetErrorString(rc));
        return false;
    }
    cudaEvent_t events[Tier::NSTAGE] = {};
    int made = 0;
    for (; made < Tier::NSTAGE; ++made) {
        rc = cudaEventCreateWithFlags(&events[made], cudaEventDisableTiming);
        if (rc != cudaSuccess) break;
    }
    if (made != Tier::NSTAGE) {
        for (int i = 0; i < made; ++i) (void)cudaEventDestroy(events[i]);
        (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: event setup failed (%s); using synchronous source-home copies\n", cudaGetErrorString(rc));
        return false;
    }
    tier.h_stage = stage;
    for (int i = 0; i < Tier::NSTAGE; ++i) tier.stage_ev[i] = events[i];
    host_lock_region(stage, bytes, "pinned staging ring");
    return true;
}

void Engine::reset_expert_counters() {
    Tier& t = tier;
    t.hits = t.misses = t.fetch_bytes = t.ssd_reads = t.scratch_fetch = t.cpu_expert_calls = 0;
    t.pack_bytes = 0;
    t.stage_copies = t.stage_waits = 0;
    t.readahead_jobs = t.readahead_bytes = t.readahead_fallbacks = 0;
    t.gpu_loads_pinned = t.gpu_loads_pageable = t.gpu_loads_pack = 0;
    t.gpu_bytes_pinned = t.gpu_bytes_pageable = t.gpu_bytes_pack = 0;
    t.cpu_calls_pinned = t.cpu_calls_pageable = t.cpu_calls_pack = 0;
    t.evictions = 0;
    t.promo_submitted = t.promo_completed = t.promo_skipped = 0;
    t.promo_skip_heat = t.promo_skip_margin = t.promo_skip_noslot = t.promo_skip_budget = 0;
    t.promo_bytes = t.promo_events = t.promo_waits = 0;
    t.cpu_batches = t.cpu_jobs = t.cpu_overflow = 0;
    t.scratch_groups = t.tmp_scratch_experts = 0;
    t.cpu_wait_s = t.cpu_batch_s = 0.0;
}

void Engine::upload_expert_slab(const ncx::Expert& x, uint8_t* dst, const uint8_t* src, cudaStream_t cs) {
    const bool w1c = (x.c1 == ncx::C_MXFP4_R1D2);
    const bool w2c = (x.c2 == ncx::C_MXFP4_W2_R1D2);
    if (!w1c && !w2c) {
        CK(cudaMemcpyAsync(dst, src, x.bytes, cudaMemcpyHostToDevice, cs));
        return;
    }
    const uint32_t gpu_w2off = w1c ? kW1MxBytes : x.w2off;
    if (w1c) {
        const int si_st = (cs == st) ? 0 : 1;
        if (!tier.d_r1d2_stage[si_st]) CK(cudaMalloc(&tier.d_r1d2_stage[si_st], kW1R1d2Bytes));
        CK(cudaMemcpyAsync(dst, src, kW1MxData, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(tier.d_r1d2_stage[si_st], src + kW1MxData, kW1R1d2Bytes, cudaMemcpyHostToDevice, cs));
        ncx::launch_unpack_w1_r1d2_u64(tier.d_r1d2_stage[si_st], reinterpret_cast<uint64_t*>(dst + kW1MxData), 4096, cs);
    } else {
        CK(cudaMemcpyAsync(dst, src, x.w2off, cudaMemcpyHostToDevice, cs));
    }
    if (w2c) {
        const int si_st = (cs == st) ? 0 : 1;
        const uint8_t* sp = src + x.w2off;
        const uint8_t* sblob = sp + kW2MxData;
        uint32_t n_exc = 0;
        std::memcpy(&n_exc, sblob, 4);
        const size_t blob_len = (size_t)kW2R1d2FixedBytes + 4u * (size_t)n_exc;
        if (n_exc > kW2MxScales || blob_len > kW2R1d2MaxBytes ||
            (uint64_t)x.w2off + kW2MxData + blob_len > x.bytes) {
            std::fprintf(stderr, "invalid MXFP4_W2_R1D2 slab extent\n");
            std::exit(3);
        }
        if (!tier.d_w2_r1d2_stage[si_st]) CK(cudaMalloc(&tier.d_w2_r1d2_stage[si_st], kW2R1d2MaxBytes));
        CK(cudaMemcpyAsync(dst + gpu_w2off, sp, kW2MxData, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(tier.d_w2_r1d2_stage[si_st], sblob, blob_len, cudaMemcpyHostToDevice, cs));
        ncx::launch_unpack_w2_r1d2_scales(tier.d_w2_r1d2_stage[si_st], dst + gpu_w2off + kW2MxData, cs);
    } else {
        const size_t w2b = (size_t)x.bytes - x.w2off;
        CK(cudaMemcpyAsync(dst + gpu_w2off, src + x.w2off, w2b, cudaMemcpyHostToDevice, cs));
    }
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    const ncx::Expert& x = pack.experts[(size_t)g];
    const TierHome home = source_home(g);
    uint8_t* dst = tier.d_pool + tier.slot_off[(size_t)slot];
    auto note = [&](size_t bytes) {
        tier.fetch_bytes += bytes;
        if (home == HOME_PINNED) { ++tier.gpu_loads_pinned; tier.gpu_bytes_pinned += bytes; }
        else if (home == HOME_PAGEABLE) { ++tier.gpu_loads_pageable; tier.gpu_bytes_pageable += bytes; }
        else { ++tier.gpu_loads_pack; tier.gpu_bytes_pack += bytes; }
    };
    if (home == HOME_PINNED) {
        const uint8_t* src = tier.h_pin + tier.pin_off[(size_t)g];
        upload_expert_slab(x, dst, src, cs);
        note(x.bytes);
        return;
    }
    if (home == HOME_PACK) {
        ++tier.ssd_reads;
        tier.pack_bytes += x.bytes;
    }
    const bool stage_ready = ensure_stage();
    const ncx::rambudget::TransferPath path = ncx::rambudget::transfer_path(home, stage_ready);
    if (path == ncx::rambudget::TransferPath::SyncFallback) {
        const uint8_t* src = home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                   : pack.map + x.off;
        upload_expert_slab(x, dst, src, cs);
        CK(cudaStreamSynchronize(cs));
        note(x.bytes);
        return;
    }
    bool need_wait = false;
    const int si = tier.stage_ring.acquire(need_wait);
    if (need_wait) {
        ++tier.stage_waits;
        CK(cudaEventSynchronize(tier.stage_ev[si]));  // previous H2D must finish before this pinned slot is overwritten
    }
    uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
    if (home == HOME_PAGEABLE) std::memcpy(hb, tier.h_pageable.get() + tier.pageable_off[(size_t)g], x.bytes);
    else if (!pack.pread_all(hb, x.off, x.bytes)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
    upload_expert_slab(x, dst, hb, cs);
    CK(cudaEventRecord(tier.stage_ev[si], cs));
    tier.stage_ring.mark_submitted(si);
    ++tier.stage_copies;
    note(x.bytes);
}

// Batch direct H2D copies from pinned slabs. On CUDA 13+ one cudaMemcpyBatchAsync replaces the per-expert
// enqueue loop (upstream ab713866a); older toolkits and a failed batch fall back to individual copies.
void Engine::fetch_experts_batch_pinned(const int* experts, int count, const int* slots, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = st;
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    dsts.reserve((size_t)count);
    srcs.reserve((size_t)count);
    sizes.reserve((size_t)count);
    for (int i = 0; i < count; ++i) {
        const int g = experts[i];
        const ncx::Expert& x = pack.experts[(size_t)g];
        if (source_home(g) != HOME_PINNED || x.c1 == ncx::C_MXFP4_R1D2 || x.c2 == ncx::C_MXFP4_W2_R1D2) {
            fetch_expert(g, slots[i], cs);
            continue;
        }
        dsts.push_back(tier.d_pool + tier.slot_off[(size_t)slots[i]]);
        srcs.push_back(tier.h_pin + tier.pin_off[(size_t)g]);
        sizes.push_back((size_t)x.bytes);
        tier.fetch_bytes += x.bytes;
        ++tier.gpu_loads_pinned;
        tier.gpu_bytes_pinned += x.bytes;
    }
    if (dsts.empty()) return;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (dsts.size() > 1) {
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.srcLocHint.type = cudaMemLocationTypeHost;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = 0;
        size_t attr_idx = 0;
        const cudaError_t be = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attr_idx, 1, cs);
        if (be == cudaSuccess) return;
        (void)cudaGetLastError();
    }
#endif
    for (size_t i = 0; i < dsts.size(); ++i) {
        CK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice, cs));
    }
}

// Prefill copy group with host-side readahead: pinned sources keep direct async copies; pageable and PACK
// sources are prepared by host workers into pinned staging slots ahead of their in-order H2D enqueue on stc.
void Engine::fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0) {
    if (count <= 0) return;
    cudaStream_t cs = stc ? stc : st;
    bool any_nonpinned = false;
    for (int i = 0; i < count && !any_nonpinned; ++i) {
        if (source_home(base_g + experts[i]) != HOME_PINNED) any_nonpinned = true;
    }
    if (count == 1) {
        fetch_expert(base_g + experts[0], slot0, cs);
        return;
    }
    if (!any_nonpinned) {
        std::vector<int> gs((size_t)count), slots((size_t)count);
        for (int i = 0; i < count; ++i) { gs[(size_t)i] = base_g + experts[i]; slots[(size_t)i] = slot0 + i; }
        fetch_experts_batch_pinned(gs.data(), count, slots.data(), cs);
        return;
    }
    if (!ensure_stage()) {
        ++tier.readahead_fallbacks;
        for (int i = 0; i < count; ++i) fetch_expert(base_g + experts[i], slot0 + i, cs);
        return;
    }
    if (!prefill_read_pool) {
        int ncpu = nc_physical_cpu_count();
        if (ncpu <= 0) ncpu = (int)std::min<unsigned>(8u, std::max(1u, std::thread::hardware_concurrency()));
        const int nw = std::max(1, std::min(4, ncpu));
        try {
            prefill_read_pool.reset(new PPReadPool(nw));
        } catch (...) {
            prefill_read_pool.reset();
            ++tier.readahead_fallbacks;
            for (int i = 0; i < count; ++i) fetch_expert(base_g + experts[i], slot0 + i, cs);
            return;
        }
    }
    PPReadPool::Job jobs[Tier::NSTAGE];
    int head = 0, tail = 0, outstanding = 0;
    bool read_ok = true;
    auto note_enqueued = [&](const PPReadPool::Job& j) {
        tier.fetch_bytes += j.bytes;
        ++tier.stage_copies;
        tier.readahead_bytes += j.bytes;
        const TierHome home = (TierHome)j.home;
        if (home == HOME_PAGEABLE) { ++tier.gpu_loads_pageable; tier.gpu_bytes_pageable += j.bytes; }
        else { ++tier.gpu_loads_pack; tier.gpu_bytes_pack += j.bytes; }
    };
    auto finish = [&](bool enqueue) -> bool {
        PPReadPool::Job& j = jobs[head];
        const bool ok = prefill_read_pool->wait(&j);
        head = (head + 1) % Tier::NSTAGE;
        --outstanding;
        if (!ok) return false;
        if (!enqueue) return true;
        uint8_t* dst = tier.d_pool + tier.slot_off[(size_t)j.slot];
        upload_expert_slab(pack.experts[(size_t)j.g], dst, j.dst, cs);
        CK(cudaEventRecord(tier.stage_ev[j.stage], cs));
        tier.stage_ring.mark_submitted(j.stage);
        note_enqueued(j);
        return true;
    };
    for (int i = 0; i < count && read_ok; ++i) {
        const int g = base_g + experts[i];
        const int slot = slot0 + i;
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED) { fetch_expert(g, slot, cs); continue; }
        if (outstanding == Tier::NSTAGE && !finish(true)) { read_ok = false; break; }
        bool need_wait = false;
        const int si = tier.stage_ring.acquire(need_wait);
        if (need_wait) {
            ++tier.stage_waits;
            CK(cudaEventSynchronize(tier.stage_ev[si]));
        }
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = (int)home;
        j.slot = slot;
        j.stage = si;
        j.g = g;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) {
            j.pack = &pack;
            j.off = x.off;
            ++tier.ssd_reads;
            tier.pack_bytes += x.bytes;
        } else {
            j.src = tier.h_pageable.get() + tier.pageable_off[(size_t)g];
        }
        prefill_read_pool->submit(&j);
        ++outstanding;
        ++tier.readahead_jobs;
    }
    while (read_ok && outstanding) {
        if (!finish(true)) read_ok = false;
    }
    if (!read_ok) {
        prefill_read_pool.reset();
        std::fprintf(stderr, "expert read failed\n");
        std::exit(8);
    }
}

// least recently used slot that is not protected (hot region only unless allow_scratch)
int Engine::pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need) {
    static const bool fast_lru = !std::getenv("NCX_FAST_LRU") || std::atoi(std::getenv("NCX_FAST_LRU")) != 0;
    if (fast_lru && hot_region && vlru.ready && vlru.nhot_cap == tier.nhot) {
        return vlru.pick_victim(tier.last, protect, slot_promo_gen, promo_gen, need, keep_homeless);
    }
    const int lo = hot_region ? 0 : tier.nhot;
    const int hi = hot_region ? tier.nhot : tier.nslots;
    return ncx::poolpolicy::pick_victim_lru(lo, hi, hot_region, tier.slot_cap, tier.slot_g, tier.last, protect,
                                            slot_promo_gen, promo_gen, need, hot_region && keep_homeless,
                                            [&](int g) { return is_homeless(g); });
}

// Heat-density victim selection: lowest heat/bytes among unprotected hot slots, exact-size first,
// free slots first, ties by LRU; slots promoted in the current token generation are skipped.
int Engine::pick_victim_heat(const std::vector<char>& protect, uint32_t need) {
    return ncx::poolpolicy::pick_victim_heat(
        tier.nhot, tier.slot_cap, tier.slot_g, tier.last, protect, slot_promo_gen, promo_gen,
        tier.heat, [&](size_t g) { return gpu_slab_bytes(pack.experts[g]); }, need,
        keep_homeless, [&](int g) { return is_homeless(g); });
}

void Engine::wait_promo_for_layer(int layer) {
    if (layer < 0 || (size_t)layer >= ev_promo.size()) return;
    if (!promo_pending.pending((size_t)layer)) return;
    if (prof_active) prof_begin_span(PT_WAIT_MOE_PROMO, 0);
    if (ev_promo[(size_t)layer]) CK(cudaStreamWaitEvent(st, ev_promo[(size_t)layer], 0));
    if (prof_active) prof_end_span(PT_WAIT_MOE_PROMO, 0);
    const int done = promo_pending.take((size_t)layer);
    tier.promo_completed += (uint64_t)done;
    ++tier.promo_waits;
}

void Engine::retire_promo_pending() {
    const int done = promo_pending.retire_all();
    if (done > 0) tier.promo_completed += (uint64_t)done;
}

// Async background VRAM promotion on stc (zero current-token stall when queued after ev_copy):
// promotes CPU-computed misses whose decayed heat-density beats the coldest unprotected VRAM hot
// slot by admit_margin, bounded by promo_budget. The target layer's table is rebuilt after the event
// is waited at the next decode step.
void Engine::enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect) {
    if (!async_promo || candidates.empty() || tier.nhot <= 0 || !stc) return;
    if (l.moe_slot < 0 || (size_t)l.moe_slot >= ev_promo.size()) return;
    if (promo_budget <= 0) {
        tier.promo_skipped += (uint64_t)candidates.size();
        tier.promo_skip_budget += (uint64_t)candidates.size();
        return;
    }
    const int base_g = l.moe_slot * NEXP;
    const auto plan = ncx::poolpolicy::plan_async_promos(
        candidates, base_g, promo_budget, tier.nhot, tier.res, tier.heat, tier.miss_heat,
        [&](size_t g) { return gpu_slab_bytes(pack.experts[g]); }, tier.slot_cap, tier.slot_g, tier.last,
        protect, slot_promo_gen, promo_gen, admit_margin, keep_homeless, [&](int g) { return is_homeless(g); });
    tier.promo_skip_heat += (uint64_t)plan.skipped_heat;
    tier.promo_skip_margin += (uint64_t)plan.skipped_margin;
    tier.promo_skip_noslot += (uint64_t)plan.skipped_no_slot;
    tier.promo_skip_budget += (uint64_t)plan.skipped_budget;
    tier.promo_skipped += (uint64_t)(plan.skipped_heat + plan.skipped_margin + plan.skipped_no_slot + plan.skipped_budget);
    if (plan.items.empty()) return;
    // The input layer cannot have an unretired pending event: its phase-1 entry waits/clears it.
    if (promo_pending.pending((size_t)l.moe_slot)) wait_promo_for_layer(l.moe_slot);
    cudaEvent_t pbeg = nullptr, pend = nullptr;
    if (prof_active) {
        CK(cudaEventCreate(&pbeg));
        CK(cudaEventCreate(&pend));
        CK(cudaEventRecord(pbeg, stc));
    }
    int admitted = 0;
    for (const auto& it : plan.items) {
        const int g = base_g + it.expert;
        const int s = it.slot;
        const int gv = tier.slot_g[(size_t)s];
        protect[(size_t)s] = 1;
        if ((size_t)s < slot_promo_gen.size()) slot_promo_gen[(size_t)s] = promo_gen;
        if (gv >= 0) {
            tier.res[(size_t)gv] = -1;
            tab_dirty[(size_t)(gv / NEXP)] = 1;
            ++tier.evictions;
        }
        fetch_expert(g, s, stc);
        tier.res[(size_t)g] = s;
        tier.slot_g[(size_t)s] = g;
        tier.last[(size_t)s] = tier.clock++;
        vlru_touch(s, g);
        tier.miss_heat[(size_t)g] = 0;
        tab_dirty[(size_t)l.moe_slot] = 1;
        tier.promo_bytes += pack.experts[(size_t)g].bytes;
        ++admitted;
    }
    if (prof_active) {
        if (admitted > 0) {
            CK(cudaEventRecord(pend, stc));
            prof_promo_spans.push_back({pbeg, pend, prof_current_frame});
        } else {
            CK(cudaEventDestroy(pbeg));
            CK(cudaEventDestroy(pend));
        }
    }
    if (admitted > 0) {
        CK(cudaEventRecord(ev_promo[(size_t)l.moe_slot], stc));
        ++tier.promo_events;
        tier.promo_submitted += (uint64_t)admitted;
        promo_pending.add((size_t)l.moe_slot, admitted);
    }
}

void Engine::wait_cpu_jobs_and_scatter(int T) {
    if (pp.cjobs.empty()) return;
    const bool diag = prof || kv_stats_requested;
    const double t0 = diag ? now_s() : 0.0;
    cpool->wait();
    if (diag) {
        const double t1 = now_s();
        tier.cpu_wait_s += t1 - t0;
        if (pp.cpu_submit_s > 0.0) tier.cpu_batch_s += std::max(0.0, t1 - pp.cpu_submit_s);
    }
    pp.cpu_submit_s = 0.0;
    if (cpu_mapped && T <= 6) {  // sp-moe: the CPU experts wrote into mapped pinned memory; the scatter kernel reads it in place
        std::memcpy(h_cpidx_m, pp.cpair.data(), pp.cpair.size() * 4);
        ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)pp.cjobs.size(), xs.y, st);
    } else {
        CK(cudaMemcpyAsync(d_ycpu, h_ycpu_data(), pp.cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
        copy_cpidx(pp.cpair);
        ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)pp.cjobs.size(), xs.y, st);
    }
}

// MoE routed branch in POOL mode: needs the router ids on the host
void Engine::pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    // sp-moe: a decode step (T <= 8) stages the table and the pair list in PINNED ring buffers: cudaMemcpyAsync from pageable memory is staged by the driver and
    // blocks the host for ~10-20 us each (2 per layer, 28 layers), while the GPU idles behind it. Each ring slot records an event after its H2D copies and the host waits
    // for that event before reusing the slot, so a layer that makes many scratch-fallback calls cannot overwrite pinned staging still read by the copy engine.
    // Prefill groups keep the pageable path (several groups per layer, no wait between them).
    const bool ring = (T <= 8) && h_tab_ring != nullptr;
    std::vector<ncx::ExpDesc> tab_v;
    std::vector<int> pairs_v;
    ncx::ExpDesc* tab = nullptr;
    int* pairs = nullptr;
    int npairs = 0;
    if (ring) {
        ring_i = (ring_i + 1) & 15;
        if (ring_used[ring_i]) CK(cudaEventSynchronize(ring_ev[ring_i]));
        tab = h_tab_ring + (size_t)ring_i * NEXP;
        pairs = h_pairs_ring + (size_t)ring_i * 128;
    } else {
        tab_v.assign((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        pairs_v.reserve((size_t)T * TOPK);
        tab = tab_v.data();
    }
    if (ring) for (int e = 0; e < NEXP; ++e) tab[e] = ncx::ExpDesc{nullptr, 0, 0, 0, 0};
    for (int e : experts) {
        const int g = base_g + e;
        ncx::ExpDesc d = h_tab_meta[(size_t)g];
        d.base = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]];
        tab[(size_t)e] = d;
        for (int p : by_e[(size_t)e]) { if (ring) pairs[npairs++] = p; else pairs_v.push_back(p); }
    }
    if (!ring) { pairs = pairs_v.data(); npairs = (int)pairs_v.size(); }
    prof_begin_span(PT_MOE_META, 0);
    CK(cudaMemcpyAsync(d_tab, tab, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pairs, pairs, (size_t)npairs * 4, cudaMemcpyHostToDevice, st));
    if (ring) {
        CK(cudaEventRecord(ring_ev[ring_i], st));
        ring_used[ring_i] = true;
    }
    prof_end_span(PT_MOE_META, 0);
    ncx::set_expert_rows(T);
    prof_begin_span(PT_MOE_COMPUTE, 0);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
    prof_end_span(PT_MOE_COMPUTE, 0);
}

// Sequential scratch-region processing for decode batches when the hot region cannot hold all missing experts at once:
// each group is fetched into the uniform scratch slots and computed, waiting for the previous group before reusing them.
void Engine::run_scratch_groups(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    if (experts.empty()) return;
    if (tier.nscratch < 1) { std::fprintf(stderr, "expert pool has no scratch slots\n"); std::exit(7); }
    const int cap = tier.nscratch;
    size_t pos = 0;
    int gi = 0;
    while (pos < experts.size()) {
        ++tier.scratch_groups;
        std::vector<int> grp;
        while (pos < experts.size() && (int)grp.size() < cap) grp.push_back(experts[pos++]);
        const int h = gi & 1;
        if (gi > 0) {
            prof_begin_span(PT_WAIT_MOE_SLOT_STC, 2);
            CK(cudaStreamWaitEvent(stc, ev_comp[(size_t)((gi - 1) & 1)], 0));  // do not overwrite scratch while the previous group computes
            prof_end_span(PT_WAIT_MOE_SLOT_STC, 2);
        }
        prof_begin_span(PT_MOE_XFER, 2);
        for (int j = 0; j < (int)grp.size(); ++j) {
            const int e = grp[(size_t)j];
            const int g = base_g + e;
            const int s = tier.nhot + j;
            fetch_expert(g, s, stc);
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            ++tier.misses;
            ++tier.scratch_fetch;
        }
        prof_end_span(PT_MOE_XFER, 2);
        CK(cudaEventRecord(ev_cp[(size_t)h], stc));
        prof_begin_span(PT_WAIT_MOE_COPY_ST, 0);
        CK(cudaStreamWaitEvent(st, ev_cp[(size_t)h], 0));
        prof_end_span(PT_WAIT_MOE_COPY_ST, 0);
        pool_group(grp, by_e, base_g, T);
        CK(cudaEventRecord(ev_comp[(size_t)h], st));
        for (int e : grp) {
            const int g = base_g + e;
            const int s = tier.res[(size_t)g];
            if (s >= tier.nhot) {  // scratch slots are not kept in the pool
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
        }
        ++gi;
    }
}

void Engine::run_moe_pool(Layer& l, int T, int phase) {
    if (phase == 2) {  // finish of a decode step whose copies were issued by phase 3: wait for them, run the experts, collect the CPU experts, combine
        if (pp.seq_scratch) {
            if (!pp.res_list.empty()) {
                pool_group(pp.res_list, pp.by_e, pp.base_g, T);
                pp.res_list.clear();
            }
            run_scratch_groups(pp.seq, pp.by_e, pp.base_g, T);
            pp.seq.clear();
            pp.seq_scratch = false;
            if (T <= 8 && async_promo && !pp.cpu_list.empty()) {
                // Sequential scratch fallback: promotion copies are queued after the scratch copies on stc
                // and only touch hot slots owned by the protected resident experts.
                std::vector<char> protect((size_t)tier.nslots, 0);
                for (int e = 0; e < NEXP; ++e) {
                    if (pp.by_e[(size_t)e].empty()) continue;
                    const int s = tier.res[(size_t)(pp.base_g + e)];
                    if (s >= 0 && s < tier.nhot) protect[(size_t)s] = 1;
                }
                enqueue_async_promos(l, pp.cpu_list, protect);
            }
            pp.cpu_list.clear();
        } else {
            if (!pp.grp.empty()) {
                prof_begin_span(PT_WAIT_MOE_COPY_ST, 0);
                CK(cudaStreamWaitEvent(st, ev_copy, 0));
                prof_end_span(PT_WAIT_MOE_COPY_ST, 0);
            }
            if (!pp.res_list.empty() || !pp.grp.empty()) {
                std::vector<int> all(pp.res_list);
                all.insert(all.end(), pp.grp.begin(), pp.grp.end());
                pool_group(all, pp.by_e, pp.base_g, T);
                pp.res_list.clear();
            }
            pp.cpu_list.clear();
        }
        for (int ss : pp.tmp_scratch) {  // scratch-served misses are not kept
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
            tier.last[(size_t)ss] = 0;
        }
        pp.tmp_scratch.clear();
        wait_cpu_jobs_and_scatter(T);
        ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
        pp.active = false;
        return;
    }
    const int P = T * TOPK;
    const bool decode_like = (T <= 8);
    const bool use_cpu = cpool && decode_like && (!async_promo || cpu_max_pinned > 0 || cpu_max_pageable > 0);
    // CPU-assisted prefill (strategy B): the least-loaded misses of a prefill chunk compute on the CPU
    // beside the pf_pipe copies; the admission below decides how many.
    const bool prefill_cpu = cpool && !decode_like;
    const double ht_a = prof ? now_s() : 0.0;
    if (phase != 3 && phase != 5) {
        if (decode_like) {
            wait_promo_for_layer(l.moe_slot);
            tab_flush(l.moe_slot);
        }
        pp.early = early_on && d_tab_all && decode_like && !peer && taps_dir.empty();
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu || prefill_cpu) CK(cudaMemcpyAsync(h_lat_data(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        xs.z = d_latent;
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
            prof_begin_span(PT_MOE_COMPUTE, 0);  // the resident experts' compute is part of the MoE compute of the step, not of the miss path
            ncx::set_expert_rows(T);
            ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, P, TOPK, CLAMP, d_e8p, xs, st);
            prof_end_span(PT_MOE_COMPUTE, 0);
        }
        if (phase == 1) return;  // request only: the host waits for the ids in phase 3, after the mixer and the shared expert are queued
        if (phase == 4) {  // optimistic first half (ov path): the combine is queued as if no expert missed; the host checks the ids in phase 5 and only a layer with a miss repeats it
            ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
            return;
        }
        CK(cudaEventSynchronize(ev_ids));  // only the ids/latent copies are needed, not the mixer/shared queued behind them
        if (!decode_like) {  // a prefill following decode must wait for background promotions before reading tier.res
            wait_promo_for_layer(l.moe_slot);
            tab_flush(l.moe_slot);
        }
    } else {
        // phase 3 (deferred prefill/after phase 1) and phase 5: a layer may still have a promotion pending.
        wait_promo_for_layer(l.moe_slot);
        tab_flush(l.moe_slot);
        CK(cudaEventSynchronize(ev_ids));
    }
    const double ht_b = prof ? now_s() : 0.0;
    const int base_g = l.moe_slot * NEXP;
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) { auto& v = by_e[(size_t)h_ids[p]]; if (v.empty()) pp.touched.push_back(h_ids[p]); v.push_back(p); }
    if (prof && T > 1 && T <= 8) { w_pairs += P; w_uniq += (long)pp.touched.size(); }
    if (decode_like && (pool_heat || async_promo)) {
        if (l.moe_slot == 0) {
            heat_rows += T;
            if (heat_rows >= 64) {
                ncx::poolpolicy::decay_heat(tier.heat);
                heat_rows = 0;
            }
        }
        for (int e : pp.touched) tier.heat[(size_t)(base_g + e)] += 1.0f;
    }
    std::vector<int> present;
    present.reserve(pp.touched.size());
    for (int e = 0; e < NEXP; ++e) if (!by_e[(size_t)e].empty()) present.push_back(e);
    auto split = ncx::poolpolicy::classify_misses(
        present, base_g, tier.res, [&](int g) { return source_home(g) == HOME_PINNED; },
        use_cpu, async_promo, cpu_max_pinned, cpu_max_pageable, cpu_admit,
        tier.heat, tier.miss_heat);
    tier.cpu_overflow += split.cpu_overflow;
    std::vector<int> resident = std::move(split.resident);
    std::vector<int> missing = std::move(split.missing);
    std::vector<int> cpu_list = std::move(split.cpu);
    if (prefill_cpu && !missing.empty()) {
        // Strategy B: hand the experts with the fewest routed tokens to the CPU. The CPU chain runs
        // beside the copy engine, so one expert is admitted only while max(copies, CPU) does not grow.
        std::vector<std::pair<int, int>> cand;  // (tokens, expert)
        cand.reserve(missing.size());
        for (int e : missing) cand.emplace_back((int)by_e[(size_t)e].size(), e);
        std::sort(cand.begin(), cand.end());
        const int nc = (int)std::min<size_t>(cand.size(), (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);
        std::vector<int> kcnt((size_t)nc);
        std::vector<ncx::poolpolicy::CpuExpertCost> kcost((size_t)nc);
        double slab_sum = 0;
        for (int i = 0; i < nc; ++i) {
            const int g = base_g + cand[(size_t)i].second;
            kcnt[(size_t)i] = cand[(size_t)i].first;
            kcost[(size_t)i] = ncx::poolpolicy::cpu_expert_cost(pack.experts[(size_t)g].c1, pack.experts[(size_t)g].c2);
            slab_sum += (double)pack.experts[(size_t)g].bytes;
        }
        const double copy_us = (link_gbs > 0 && nc > 0) ? slab_sum / (double)nc / (link_gbs * 1e9) * 1e6 : 260.0;
        const ncx::poolpolicy::PrefillCpuPlan plan = ncx::poolpolicy::plan_prefill_cpu(kcnt.data(), kcost.data(), nc, copy_us, ncx::poolpolicy::kCpuPrefillMaxPairs, ncx::poolpolicy::kCpuPrefillMaxPairs);
        std::vector<char> to_cpu((size_t)NEXP, 0);
        for (int i = 0; i < plan.admitted; ++i) to_cpu[(size_t)cand[(size_t)i].second] = 1;
        std::vector<int> rest;
        rest.reserve(missing.size() - (size_t)plan.admitted);
        for (int e : missing) { if (to_cpu[(size_t)e]) cpu_list.push_back(e); else rest.push_back(e); }
        missing.swap(rest);
        if (prof) {
            int admitted_pairs = 0;
            for (int i = 0; i < plan.admitted; ++i) admitted_pairs += kcnt[(size_t)i];
            std::fprintf(stderr, "[pf-cpu] admit %d/%zu experts (%d pairs): copies %.1f -> %.1f ms, cpu %.1f ms (copy %.0f us/expert)\n",
                         plan.admitted, cand.size(), admitted_pairs, 0.001 * copy_us * (double)cand.size(), 0.001 * plan.copy_us, 0.001 * plan.cpu_us, copy_us);
        }
    }
    pp.cpu_list = cpu_list;
    // Can all missing experts be admitted (hot slots + cold-miss temp scratch for pool_heat) in one batch?
    auto hot_fits = [&](const std::vector<int>& miss, bool protect_resident) -> bool {
        if (miss.empty()) return true;
        std::vector<char> prot((size_t)tier.nslots, 0);
        if (protect_resident) for (int e : resident) {
            const int s = tier.res[(size_t)(base_g + e)];
            if (s >= 0) prot[(size_t)s] = 1;
        }
        return ncx::poolpolicy::simulate_hot_fits(
            miss, base_g, tier.nhot, tier.nslots - tier.nhot, tier.slot_cap, tier.slot_g,
            tier.last, tier.clock, tier.heat,
            [&](size_t g) { return gpu_slab_bytes(pack.experts[g]); }, prot, slot_promo_gen, promo_gen, pool_heat,
            keep_homeless, [&](int g) { return is_homeless(g); });
    };
    bool missed_scratch = false;
    auto run_group = [&](const std::vector<int>& experts) { pool_group(experts, by_e, base_g, T); };
    // sp-pp-pool: a prefill chunk issues the copies of its first two groups of missing experts BEFORE anything else is launched (they run on the copy engine while the mixer / the resident experts compute)
    const bool pf_pipe = !decode_like && pool_overlap && tier.nscratch >= 2 && !missing.empty();
    const int pf_half = pf_pipe ? tier.nscratch / 2 : 0, pf_sbase = tier.nslots - tier.nscratch;
    size_t pf_next = 0;
    int pf_gi = 0;
    std::vector<int> pf_grp[2];
    auto pf_issue = [&]() {  // copy group pf_gi (half pf_gi & 1 of the scratch region) on the copy stream
        const int h = pf_gi & 1;
        if (pf_next >= missing.size()) { pf_grp[h].clear(); ++pf_gi; return; }
        if (pf_gi >= 2) {
            prof_begin_span(PT_WAIT_MOE_SLOT_STC, 2);
            CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));  // the compute of group pf_gi-2 has finished reading this half
            prof_end_span(PT_WAIT_MOE_SLOT_STC, 2);
        }
        pf_grp[h].clear();
        prof_begin_span(PT_MOE_XFER, 2);
        const int slot0 = pf_sbase + h * pf_half;
        const int count = (int)std::min<size_t>((size_t)pf_half, missing.size() - pf_next);
        static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;  // timing probe only (wrong tokens): the prefill expert uploads are skipped = the compute-only bound
        if (!nocopy) fetch_prefill_readahead(missing.data() + pf_next, count, base_g, slot0);
        for (int n = 0; n < count; ++n) {
            const int e = missing[pf_next++];
            const int g = base_g + e;
            const int s = slot0 + n;
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            ++tier.misses;
            ++tier.scratch_fetch;
            pf_grp[h].push_back(e);
        }
        prof_end_span(PT_MOE_XFER, 2);
        CK(cudaEventRecord(ev_cp[h], stc));
        ++pf_gi;
    };
#if !defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }
#endif
    // resident experts first: no copies
    if (!resident.empty()) {
        for (int e : resident) {
            const int g = base_g + e;
            const int rs = tier.res[(size_t)g];
            tier.last[(size_t)rs] = tier.clock++;
            vlru_touch(rs, g);
            ++tier.hits;
        }
        if (pp.early) {}  // already running (early launch)
        else if (phase == 3 && pool_fuse && decode_like) pp.res_list = resident;  // launched together with the promoted misses in phase 2 (one launch pair, no idle wait for the copies)
        else run_group(resident);
    }
#if defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }  // sp-hip: AMD launches the resident group first, then queues the first two copy groups (the E12 order, copies before the resident launch, cost the 7900 XT 21% of its 4K prefill)
#endif
    // CPU experts: start them now so they run while the GPU works on the resident group and the promoted misses
    std::vector<ncx::NcxCpuExpertJob>& cjobs = pp.cjobs;
    std::vector<int>& cpair = pp.cpair;
    cjobs.clear();
    cpair.clear();
    if (!cpu_list.empty()) {
        const uint16_t* hlat = h_lat_data();
        for (int i = 0; i < T * LAT; ++i) h_zf[(size_t)i] = bf2f_host(hlat[i]);
        float* hy = h_ycpu_data();
        for (int e : cpu_list) {
            const int g = base_g + e;
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            const uint8_t* slab = home == HOME_PINNED ? tier.h_pin + tier.pin_off[(size_t)g]
                                  : home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                          : pack.map + x.off;
            if (home == HOME_PACK) {
                ++tier.ssd_reads;
                tier.pack_bytes += x.bytes;
                ++tier.cpu_calls_pack;
                ncx_prefetch_mmap(slab, x.bytes);
            } else if (home == HOME_PAGEABLE) {
                ++tier.cpu_calls_pageable;
            } else {
                ++tier.cpu_calls_pinned;
            }
            for (int p : by_e[(size_t)e]) {
                ncx::NcxCpuExpertJob j;
                j.slab = slab;
                j.w2off = x.w2off;
                j.c1 = x.c1;
                j.c2 = x.c2;
                j.flags = h_tab_meta[(size_t)g].flags;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 6) ? h_ycpu_m : hy) + cjobs.size() * LAT;
                cjobs.push_back(j);
                cpair.push_back(p);
            }
            ++tier.cpu_expert_calls;
        }
        const size_t cpu_stage_bound = std::max<size_t>((size_t)8 * TOPK, (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);
        if (cjobs.size() > cpu_stage_bound) {  // staging (h_ycpu / d_ycpu / d_cpidx) is sized to this bound
            std::fprintf(stderr, "CPU expert staging overflow: %zu jobs > %zu\n", cjobs.size(), cpu_stage_bound);
            std::exit(7);
        }
        ++tier.cpu_batches;
        tier.cpu_jobs += cjobs.size();
        pp.cpu_submit_s = (prof || kv_stats_requested) ? now_s() : 0.0;
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    if (phase == 3 && decode_like) {
        // decode with copy overlap: missed experts on GPU are admitted into the hot region (or scratch if cold) and copied on stc
        // while CPU-computed misses run in parallel and hot CPU misses promote asynchronously in the background on stc.
        pp.grp.clear();
        pp.tmp_scratch.clear();
        pp.seq.clear();
        pp.seq_scratch = false;
        if (!missing.empty() && !hot_fits(missing, true)) {
            // Not enough hot slots for all missing experts at once: phase 2 processes them sequentially through the scratch region.
            pp.seq = missing;
            pp.seq_scratch = true;
            pp.base_g = base_g;
            pp.active = true;
            if (prof) { ht_sync += ht_b - ht_a; ht_host += now_s() - ht_b; ++ht_n; }
            return;
        }
        std::vector<char> protect((size_t)tier.nslots, 0);
        for (int e : resident) {
            const int s = tier.res[(size_t)(base_g + e)];
            if (s >= 0) protect[(size_t)s] = 1;
        }
        if (!missing.empty()) prof_begin_span(PT_MOE_XFER, 2);
        for (int e : missing) {
            const int g = base_g + e;
            const uint32_t bytes_g = gpu_slab_bytes(pack.experts[(size_t)g]);
            int s = pool_heat ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, true, bytes_g);
            if (pool_heat && s >= 0) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = ncx::poolpolicy::density(tier.heat[(size_t)g], bytes_g);
                    const double dv = ncx::poolpolicy::density(tier.heat[(size_t)gv], gpu_slab_bytes(pack.experts[(size_t)gv]));
                    if (dg <= dv * admit_margin) {
                        fetch_expert(g, ss, stc);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tier.last[(size_t)ss] = tier.clock++;
                        pp.tmp_scratch.push_back(ss);
                        ++tier.misses;
                        ++tier.scratch_fetch;
                        ++tier.tmp_scratch_experts;
                        pp.grp.push_back(e);
                        continue;
                    }
                }
            }
            if (s < 0) {
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (ss < tier.nslots) {
                    fetch_expert(g, ss, stc);
                    tier.res[(size_t)g] = ss;
                    tier.slot_g[(size_t)ss] = g;
                    tier.last[(size_t)ss] = tier.clock++;
                    pp.tmp_scratch.push_back(ss);
                    ++tier.misses;
                    ++tier.scratch_fetch;
                    ++tier.tmp_scratch_experts;
                    pp.grp.push_back(e);
                    continue;
                }
                std::fprintf(stderr, "expert pool deadlock (overlap)\n");
                std::exit(7);
            }
            protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                tab_dirty[(size_t)(gv / NEXP)] = 1;
                ++tier.evictions;
            }
            fetch_expert(g, s, stc);
            tier.res[(size_t)g] = s;
            tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            vlru_touch(s, g);
            ++tier.misses;
            pp.grp.push_back(e);
        }
        if (!missing.empty()) prof_end_span(PT_MOE_XFER, 2);
        if (!pp.grp.empty()) CK(cudaEventRecord(ev_copy, stc));
        // Background promotions are queued AFTER ev_copy so phase 2 only waits for the current token's miss copies.
        if (async_promo && !pp.cpu_list.empty()) enqueue_async_promos(l, pp.cpu_list, protect);
        pp.cpu_list.clear();
        pp.base_g = base_g;
        pp.active = true;
        if (prof) { ht_sync += ht_b - ht_a; ht_host += now_s() - ht_b; ++ht_n; }
        return;
    }
    if (pf_pipe) {
        // prefill batch: the scratch region is two halves; the copy of group i+2 (copy stream) overlaps the expert compute of groups i / i+1
        int gdone = 0;
        while (gdone < pf_gi) {
            const int h = gdone & 1;
            if (!pf_grp[h].empty()) {
                prof_begin_span(PT_WAIT_MOE_COPY_ST, 0);
                CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
                prof_end_span(PT_WAIT_MOE_COPY_ST, 0);
                run_group(pf_grp[h]);
                CK(cudaEventRecord(ev_comp[h], st));
                for (int e : pf_grp[h]) {  // scratch slots are not kept (the kernel already holds its table)
                    const int g = base_g + e;
                    const int s = tier.res[(size_t)g];
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)s] = -1;
                    tier.last[(size_t)s] = 0;
                }
            }
            ++gdone;
            if (pf_next < missing.size()) pf_issue();  // refills the half that group gdone-1 just released (the copy waits for its compute event)
        }
        missing.clear();
    }
    // missing experts: decode steps admit them into the hot region (or scratch if cold), prefill batches use the scratch region
    std::vector<char> bg_protect((size_t)tier.nslots, 0);
    if (decode_like) for (int e : resident) {
        const int s = tier.res[(size_t)(base_g + e)];
        if (s >= 0 && s < tier.nhot) bg_protect[(size_t)s] = 1;
    }
    const bool decode_cc = decode_like && pp.early && miss_stc;
    if (decode_like && !missing.empty() && !hot_fits(missing, decode_cc)) {
        run_scratch_groups(missing, by_e, base_g, T);
        missing.clear();
        missed_scratch = true;
    }
    size_t i = 0;
    while (i < missing.size()) {
        std::vector<int> grp;
        std::vector<int> tmp_sc;
        std::vector<char> protect((size_t)tier.nslots, 0);
        const bool hot = decode_like;
        // sp-moe: with the early launch the resident experts already run on `st`; the miss copies go to the copy stream NOW (the copy engine at full rate beside the resident kernels and the
        // mixer) and the miss kernels wait for them by event. The slots of this layer's resident experts are protected (their kernels read them concurrently).
        const bool cc = decode_cc;
        if (cc) for (int e : resident) {
            const int s = tier.res[(size_t)(base_g + e)];
            if (s >= 0) protect[(size_t)s] = 1;
        }
        const int cap = hot ? tier.nslots : tier.nscratch;
        const int xfer_sid = cc ? 2 : 0;
        prof_begin_span(PT_MOE_XFER, xfer_sid);
        while (i < missing.size() && (int)grp.size() < cap) {
            const int e = missing[i++];
            const int g = base_g + e;
            const uint32_t bytes_g = gpu_slab_bytes(pack.experts[(size_t)g]);
            int s = (hot && pool_heat) ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, hot, bytes_g);
            if (s < 0) {
                if (hot) {
                    const int ss = tier.nhot + (int)tmp_sc.size();
                    if (ss < tier.nslots) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tier.last[(size_t)ss] = tier.clock++;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        ++tier.scratch_fetch;
                        ++tier.tmp_scratch_experts;
                        grp.push_back(e);
                        continue;
                    }
                }
                --i;
                break;
            }
            if (hot && pool_heat) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)tmp_sc.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = ncx::poolpolicy::density(tier.heat[(size_t)g], bytes_g);
                    const double dv = ncx::poolpolicy::density(tier.heat[(size_t)gv], gpu_slab_bytes(pack.experts[(size_t)gv]));
                    if (dg <= dv * admit_margin) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tier.last[(size_t)ss] = tier.clock++;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        ++tier.scratch_fetch;
                        ++tier.tmp_scratch_experts;
                        grp.push_back(e);
                        continue;
                    }
                }
            }
            protect[(size_t)s] = 1;
            bg_protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                if (hot) tab_dirty[(size_t)(gv / NEXP)] = 1;
                ++tier.evictions;
            }
            fetch_expert(g, s, cc ? stc : st);
            tier.res[(size_t)g] = s;
            if (hot) tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            if (hot) vlru_touch(s, g);
            ++tier.misses;
            if (!hot) ++tier.scratch_fetch;
            grp.push_back(e);
        }
        prof_end_span(PT_MOE_XFER, xfer_sid);
        if (grp.empty()) {
            if (hot) {
                std::vector<int> rest(missing.begin() + (std::ptrdiff_t)i, missing.end());
                run_scratch_groups(rest, by_e, base_g, T);
                missing.clear();
                missed_scratch = true;
                break;
            }
            std::fprintf(stderr, "expert pool deadlock\n");
            std::exit(7);
        }
        if (cc) {
            CK(cudaEventRecord(ev_copy, stc));
            prof_begin_span(PT_WAIT_MOE_COPY_ST, 0);
            CK(cudaStreamWaitEvent(st, ev_copy, 0));
            prof_end_span(PT_WAIT_MOE_COPY_ST, 0);
        }
        run_group(grp);
        for (int ss : tmp_sc) {
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
            tier.last[(size_t)ss] = 0;
        }
        if (!hot) {  // scratch slots are not kept: forget them so the next batch may reuse them
            for (int e : grp) {
                const int g = base_g + e;
                const int s = tier.res[(size_t)g];
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
        }
    }
    if (decode_like && async_promo && !pp.cpu_list.empty()) enqueue_async_promos(l, pp.cpu_list, bg_protect);
    pp.cpu_list.clear();
    wait_cpu_jobs_and_scatter(T);
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty() || missed_scratch;
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

// Expert phase of one layer for an S-chunk layer-major prefill: the missed experts are the union over all
// chunks, each is copied once into the scratch region and every chunk that uses it computes while it is
// resident (the weights are decoded per (expert, chunk) call, the slab crosses PCIe once).
void Engine::run_moe_super(Layer& l, int S, const int* chunk_T) {
    const int cap_T = super_T, Pmax = cap_T * TOPK, base_g = l.moe_slot * NEXP;
    for (int c = 0; c < S; ++c)
        CK(cudaMemcpyAsync(h_ids_sup + (size_t)c * Pmax, super_ch[c].ids, (size_t)chunk_T[c] * TOPK * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(ev_ids, st));
    CK(cudaEventSynchronize(ev_ids));

    std::vector<std::vector<std::vector<int>>> by((size_t)S, std::vector<std::vector<int>>((size_t)NEXP));
    std::vector<int> ksum((size_t)NEXP, 0);
    std::vector<int> present;
    std::vector<uint8_t> seen((size_t)NEXP, 0);
    for (int c = 0; c < S; ++c) {
        const int P = chunk_T[c] * TOPK;
        for (int p = 0; p < P; ++p) {
            const int e = h_ids_sup[(size_t)c * Pmax + p];
            by[(size_t)c][(size_t)e].push_back(p);
            ++ksum[(size_t)e];
            if (!seen[(size_t)e]) { seen[(size_t)e] = 1; present.push_back(e); }
        }
    }
    std::vector<int> resident, missing;
    for (int e : present) {
        const int g = base_g + e;
        if (tier.res[(size_t)g] >= 0) resident.push_back(e); else missing.push_back(e);
    }
    std::vector<int> cpu_list;
    if (cpool && !missing.empty()) {
        std::vector<std::pair<int, int>> cand;
        cand.reserve(missing.size());
        for (int e : missing) cand.emplace_back(ksum[(size_t)e], e);
        std::sort(cand.begin(), cand.end());
        const int nc = (int)std::min<size_t>(cand.size(), (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);
        std::vector<int> kcnt((size_t)nc);
        std::vector<ncx::poolpolicy::CpuExpertCost> kcost((size_t)nc);
        double slab_sum = 0;
        for (int i = 0; i < nc; ++i) {
            const int g = base_g + cand[(size_t)i].second;
            kcnt[(size_t)i] = cand[(size_t)i].first;
            kcost[(size_t)i] = ncx::poolpolicy::cpu_expert_cost(pack.experts[(size_t)g].c1, pack.experts[(size_t)g].c2);
            slab_sum += (double)pack.experts[(size_t)g].bytes;
        }
        const double copy_us = (link_gbs > 0 && nc > 0) ? slab_sum / (double)nc / (link_gbs * 1e9) * 1e6 : 260.0;
        const ncx::poolpolicy::PrefillCpuPlan plan = ncx::poolpolicy::plan_prefill_cpu(
            kcnt.data(), kcost.data(), nc, copy_us, ncx::poolpolicy::kCpuPrefillMaxPairs, ncx::poolpolicy::kCpuPrefillMaxPairs);
        std::vector<char> to_cpu((size_t)NEXP, 0);
        for (int i = 0; i < plan.admitted; ++i) to_cpu[(size_t)cand[(size_t)i].second] = 1;
        std::vector<int> rest;
        rest.reserve(missing.size() - (size_t)plan.admitted);
        for (int e : missing) { if (to_cpu[(size_t)e]) cpu_list.push_back(e); else rest.push_back(e); }
        missing.swap(rest);
        if (prof)
            std::fprintf(stderr, "[pf-cpu] super %dx%d admit %d/%zu experts (%d pairs): copies %.1f -> %.1f ms, cpu %.1f ms\n",
                         S, chunk_T[0], plan.admitted, cand.size(), plan.admitted_pairs, 0.001 * copy_us * (double)cand.size(),
                         0.001 * plan.copy_us, 0.001 * plan.cpu_us);
    }
    std::vector<ncx::NcxCpuExpertJob> cjobs;
    std::vector<int> cpair, cj_begin((size_t)S + 1, 0);
    if (!cpu_list.empty()) {
        for (int c = 0; c < S; ++c)
            CK(cudaMemcpyAsync(h_lat_sup + (size_t)c * cap_T * LAT, super_ch[c].latent, (size_t)chunk_T[c] * LAT * 2, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_ids, st));
        CK(cudaEventSynchronize(ev_ids));
        for (int c = 0; c < S; ++c) {
            const size_t off = (size_t)c * cap_T * LAT;
            for (int i = 0; i < chunk_T[c] * LAT; ++i) h_zf_sup[off + (size_t)i] = bf2f_host(h_lat_sup[off + (size_t)i]);
        }
        const size_t bound = std::max<size_t>((size_t)8 * TOPK, (size_t)ncx::poolpolicy::kCpuPrefillMaxPairs);
        float* hy = h_ycpu_data();
        cjobs.reserve((size_t)std::min<int>(ncx::poolpolicy::kCpuPrefillMaxPairs, S * Pmax));
        for (int c = 0; c < S; ++c) {
            cj_begin[(size_t)c] = (int)cjobs.size();
            for (int e : cpu_list) {
                if (by[(size_t)c][(size_t)e].empty()) continue;
                const int g = base_g + e;
                const TierHome home = source_home(g);
                const uint8_t* slab = home == HOME_PINNED ? tier.h_pin + tier.pin_off[(size_t)g]
                                      : home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                              : pack.map + pack.experts[(size_t)g].off;
                if (home == HOME_PACK) {
                    ++tier.ssd_reads; tier.pack_bytes += pack.experts[(size_t)g].bytes; ++tier.cpu_calls_pack;
                    ncx_prefetch_mmap(slab, pack.experts[(size_t)g].bytes);
                } else if (home == HOME_PAGEABLE) ++tier.cpu_calls_pageable;
                else ++tier.cpu_calls_pinned;
                for (int p : by[(size_t)c][(size_t)e]) {
                    ncx::NcxCpuExpertJob j;
                    const ncx::Expert& xg = pack.experts[(size_t)g];
                    j.slab = slab; j.w2off = xg.w2off;
                    j.c1 = xg.c1; j.c2 = xg.c2; j.flags = h_tab_meta[(size_t)g].flags;
                    j.z = h_zf_sup + ((size_t)c * cap_T + (size_t)(p / TOPK)) * LAT;
                    j.zh = nullptr;
                    j.y = hy + cjobs.size() * LAT;
                    cjobs.push_back(j);
                    cpair.push_back(p);
                }
                ++tier.cpu_expert_calls;
            }
        }
        cj_begin[(size_t)S] = (int)cjobs.size();
        if (cjobs.size() > bound) { std::fprintf(stderr, "CPU expert staging overflow: %zu jobs\n", cjobs.size()); std::exit(7); }
        ++tier.cpu_batches;
        tier.cpu_jobs += cjobs.size();
        pp.cpu_submit_s = (prof || kv_stats_requested) ? now_s() : 0.0;
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    auto set_chunk = [&](int c) {
        xs.z = super_ch[c].latent;
        xs.y = super_ch[c].y;
        d_topk_ids = super_ch[c].ids;
        d_topk_wts = super_ch[c].wts;
    };
    for (int c = 0; c < S; ++c) {
        std::vector<int> res_c;
        for (int e : resident) if (!by[(size_t)c][(size_t)e].empty()) res_c.push_back(e);
        if (res_c.empty()) continue;
        for (int e : res_c) {
            const int g = base_g + e;
            const int rs = tier.res[(size_t)g];
            ++tier.hits;
            tier.last[(size_t)rs] = tier.clock++;
            vlru_touch(rs, g);
        }
        set_chunk(c);
        pool_group(res_c, by[(size_t)c], base_g, chunk_T[c]);
    }
    if (!missing.empty()) {
        const int nb = tier.nscratch >= 2 ? 2 : 1;
        const int half = std::max(1, tier.nscratch / nb);
        const int sbase = tier.nslots - tier.nscratch;
        std::vector<std::vector<int>> grp_list;
        for (size_t i = 0; i < missing.size(); i += (size_t)half)
            grp_list.emplace_back(missing.begin() + (std::ptrdiff_t)i,
                                  missing.begin() + (std::ptrdiff_t)std::min(missing.size(), i + (size_t)half));
        const int ng = (int)grp_list.size();
        auto issue = [&](int gi) {
            const int h = gi % nb;
            if (gi >= nb) CK(cudaStreamWaitEvent(stc, ev_comp[(size_t)h], 0));
            prof_begin_span(PT_MOE_XFER, 2);
            const int slot0 = sbase + h * half;
            const std::vector<int>& grp = grp_list[(size_t)gi];
            for (int n = 0; n < (int)grp.size(); ++n) {
                const int e = grp[(size_t)n];
                const int g = base_g + e;
                const int s = slot0 + n;
                fetch_expert(g, s, stc);
                tier.res[(size_t)g] = s;
                tier.slot_g[(size_t)s] = g;
                ++tier.misses;
                ++tier.scratch_fetch;
            }
            prof_end_span(PT_MOE_XFER, 2);
            CK(cudaEventRecord(ev_cp[(size_t)h], stc));
        };
        // Scratch regions are shared across layers: before this layer overwrites them, wait for the previous
        // layer's compute (recorded on st by its last groups) to finish reading them.
        for (int h = 0; h < nb; ++h) CK(cudaStreamWaitEvent(stc, ev_comp[(size_t)h], 0));
        if (ng > 0) issue(0);
        if (nb > 1 && ng > 1) issue(1);
        for (int gi = 0; gi < ng; ++gi) {
            const int h = gi % nb;
            prof_begin_span(PT_WAIT_MOE_COPY_ST, 0);
            CK(cudaStreamWaitEvent(st, ev_cp[(size_t)h], 0));
            prof_end_span(PT_WAIT_MOE_COPY_ST, 0);
            const std::vector<int>& grp = grp_list[(size_t)gi];
            for (int c = 0; c < S; ++c) {
                std::vector<int> gc;
                for (int e : grp) if (!by[(size_t)c][(size_t)e].empty()) gc.push_back(e);
                if (gc.empty()) continue;
                set_chunk(c);
                pool_group(gc, by[(size_t)c], base_g, chunk_T[c]);
            }
            CK(cudaEventRecord(ev_comp[(size_t)h], st));
            for (int e : grp) {
                const int g = base_g + e;
                const int s = tier.res[(size_t)g];
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
            if (gi + nb < ng) issue(gi + nb);
        }
    }
    if (!cpu_list.empty()) {
        const double t0 = (prof || kv_stats_requested) ? now_s() : 0.0;
        cpool->wait();
        if (prof || kv_stats_requested) {
            const double t1 = now_s();
            tier.cpu_wait_s += t1 - t0;
            if (pp.cpu_submit_s > 0.0) tier.cpu_batch_s += std::max(0.0, t1 - pp.cpu_submit_s);
        }
        pp.cpu_submit_s = 0.0;
        if (!cjobs.empty()) {
            const size_t total = cjobs.size();
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu_data(), total * LAT * 4, cudaMemcpyHostToDevice, st));
            std::memcpy(h_cpidx_pin, cpair.data(), total * 4);
            CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, total * 4, cudaMemcpyHostToDevice, st));
            for (int c = 0; c < S; ++c) {
                const int b = cj_begin[(size_t)c], e2 = cj_begin[(size_t)c + 1];
                if (e2 <= b) continue;
                ncx::launch_scatter_rows(d_ycpu + (size_t)b * LAT, d_cpidx + b, e2 - b, super_ch[c].y, st);
            }
        }
    }
}

void Engine::reset() {
    if (pp_on) pp_end();
    if (super_S) super_free();
    pos = 0;
    if (stc) CK(cudaStreamSynchronize(stc));
    retire_promo_pending();
    if (!tier.heat.empty()) {
        ncx::poolpolicy::reset_admission_state(tier.heat, tier.miss_heat, [&](size_t i) { return pack.experts[i].p_hit; });
        heat_rows = 0;
    }
    std::fill(slot_promo_gen.begin(), slot_promo_gen.end(), 0);
    promo_gen = 1;
    for (auto& l : L) {
        if (l.mixer == 1) {
            CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
        }
    }
    CK(cudaStreamSynchronize(st));
    if (qcheck) {
        CK(cudaMemsetAsync(d_qc_metrics, 0, (size_t)qc_kv_k.size() * 9 * sizeof(double), st));
        CK(cudaMemsetAsync(d_qc_topk_stats, 0, (size_t)qc_kv_k.size() * 2 * sizeof(unsigned long long), st));
    }
    if (idx_offload) {
        for (auto& l : L)
            if (l.mixer == 2) {
                l.dsa.idx_cache_low = 0;
                l.dsa.idx_cache_high = 0;
            }
    }
    if (kvoff.on) {
        if (stkv != nullptr) CK(cudaStreamSynchronize(stkv));
        for (auto& l : L) {
            if (l.mixer == 2) {
                l.dsa.cache_low = 0;
                l.dsa.cache_high = 0;
            }
        }
        for (int sl = 0; sl < 2; ++sl) {
            kv_slot[sl].used = false;
            kv_slot[sl].meta_used = false;
        }
        kv_slot_cursor = 0;
    }
    kv_trim();
    if (kv_elastic) {  // the context is empty again: give the KV memory back
        const size_t before = kv_arena.mapped_bytes();
        kv_arena.shrink(0);
        kv_logged = 0;
        if (before > 0) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: unmapped %.3f GiB (mapped now %.3f GiB); device used %.2f GiB\n", before / 1073741824.0,
                         kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
        }
        (void)restore_expert_pool_from_kv();
    }
}

void Engine::calib_dump_raw(const std::string& name, const void* d_ptr, size_t nbytes, bool is_trunk, int nrows) {
    if (calib_out.empty() || nbytes == 0) return;
    if (is_trunk) {
        int& w = calib_trunk_written[name];
        if (calib_max_trunk_rows > 0 && w >= calib_max_trunk_rows) return;
        if (calib_max_trunk_rows > 0 && nrows > 0 && w + nrows > calib_max_trunk_rows) {
            const size_t row_b = nbytes / (size_t)nrows;
            nrows = calib_max_trunk_rows - w;
            nbytes = (size_t)nrows * row_b;
        }
        w += nrows;
    }
    static std::vector<uint8_t> buf;
    if (buf.size() < nbytes) buf.resize(nbytes);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(buf.data(), d_ptr, nbytes, cudaMemcpyDeviceToHost));
    std::string path = calib_out + "/" + name;
    FILE* fp = std::fopen(path.c_str(), "ab");
    if (!fp) { std::fprintf(stderr, "[calib] cannot open %s\n", path.c_str()); calib_error = true; return; }
    if (std::fwrite(buf.data(), 1, nbytes, fp) != nbytes) {
        std::fprintf(stderr, "[calib] short write %s\n", path.c_str());
        calib_error = true;
    }
    if (std::fclose(fp) != 0) {
        std::fprintf(stderr, "[calib] close failed %s\n", path.c_str());
        calib_error = true;
    }
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo) {
    Gdp& g = l.gdp;
    err_mark("g_pre");
    if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
        calib_dump_raw("gdp_L" + std::to_string(l.lid) + "_x.bin", d_normed, (size_t)T * H * 2, true, T);
    }
    prof_begin_span(PT_GDP_PROJ, 0);
    qlin(g.w_in, d_normed, T, d_gdp_fused);
    if (g.split_decay) {
        nc_bf16_linear(cb, d_normed, g.w_decay_bf, d_gdp_decay, T, DD, H, st);
        nc_bf16_linear(cb, d_normed, g.w_beta_bf, d_gdp_beta, T, DB, H, st);
    }
    err_mark("g_in");
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + DQ;
        pv = pk + DK;
        pg = pv + DV;
        if (!g.split_decay) {
            pd = pg + DG;
            pb = pd + DD;
        }
    } else if (g.split_decay) {
        nc_split_4_bf16(d_gdp_fused, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, T, st);
    } else {
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, T, st);
    }
    prof_end_span(PT_GDP_PROJ, 0);
#if !defined(STRATA_USE_HIP)
    // sp-mega: conv + recurrence + o-norm of a decode token in one launch (bit-identical; NCX_GDP_FUSE=0 = the three launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
    if (gdp_fuse && T == 1 && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)g.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, g.q_conv, g.conv_w, pk, g.k_conv, g.conv_w + (size_t)DQ * 4, pv, g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, pd, pb, g.A_log,
                        g.dt_bias, g.ssm, pg, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS, st);
        err_mark("g_fused");
        if (skip_wo) return;
        if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
        calib_dump_raw("gdp_L" + std::to_string(l.lid) + "_wo_x.bin", d_gdp_onorm, (size_t)T * DG * 2, true, T);
    }
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    prof_begin_span(PT_GDP_CONV, 0);
    // qc/kc/vc alias the consumed fused projection for T > 1. A T == 1 call does not run the split kernel
    // (pq/pk/pv point into the fused rows), so its conv outputs use the otherwise idle d_gdp_q/k/v buffers.
    bf16* qc = d_gdp_qc;
    bf16* kc = d_gdp_kc;
    bf16* vc = d_gdp_vc;
    if (T == 1) { qc = d_gdp_q; kc = d_gdp_k; vc = d_gdp_v; }
    nc_gdp_conv1d_silu_qkv(pq, qc, g.q_conv, g.conv_w, DQ, pk, kc, g.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, vc,
                           g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st);
    err_mark("g_conv");
    prof_end_span(PT_GDP_CONV, 0);
    prof_begin_span(PT_GDP_REC, 0);
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;
    const bool use_wy = (T >= 32) && !no_wy && acfg.gdp_wy;
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, qc, kc, vc, pd, pb, g.A_log, g.dt_bias, g.ssm,
                                      d_gdp_o, T, GDP_HEADS, -1e30f, st, false, false)) {
        nc_gdp_recurrence(qc, kc, vc, pd, pb, g.A_log, g.dt_bias, g.ssm, d_gdp_o, T, GDP_HEADS, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, false, false);
    }
    err_mark("g_rec");
    prof_end_span(PT_GDP_REC, 0);
    prof_begin_span(PT_GDP_ONORM, 0);
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, GDP_HEADS, GDP_V, EPS, st);
    err_mark("g_onorm");
    prof_end_span(PT_GDP_ONORM, 0);
    if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
        calib_dump_raw("gdp_L" + std::to_string(l.lid) + "_wo_x.bin", d_gdp_onorm, (size_t)T * DG * 2, true, T);
    }
    if (skip_wo) return;
    prof_begin_span(PT_GDP_PROJ, 0);
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
    prof_end_span(PT_GDP_PROJ, 0);
}

void Engine::qcheck_gather_attention(int p0, int T, const int32_t* d_mask, const int32_t* h_mask, const uint8_t* qk, const uint8_t* qv,
                                     bool use_tc, double* acc) {
    const int64_t n_elem = (int64_t)T * ATT_HEADS * ATT_HD;
    // The shadow Q8 cache holds the full history; section selection uses the host branch (no current-chunk/ring hit).
    const int p0_bad = 0x3fffffff;
    if (p0 + T <= DSA_TOPK) {
        const int n_rows = p0 + T;
        const int blocks = std::max(1, (n_rows + 7) / 8);
        k_kv_gather_q8<KV_GATHER_DENSE><<<blocks, 256, 0, st>>>(
            qk, qv, nullptr, nullptr, nullptr, nullptr, d_qc_work_k, d_qc_work_v, nullptr, nullptr,
            n_rows, p0_bad, 0, 0, 0, 0, nullptr);
        nc_mqa_attention(d_dsa_q, d_qc_work_k, d_qc_work_v, nullptr, DSA_TOPK, d_qc_o_var, d_split_o, d_split_ml,
                         p0, T, ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc, -1);
    } else if (T <= 8) {
        const int per = std::max(1, kKvWorkRowsQc / DSA_TOPK);
        for (int t0 = 0; t0 < T; t0 += per) {
            const int tc = std::min(per, T - t0);
            const int n_rows = tc * DSA_TOPK;
            const int blocks = std::max(1, (n_rows + 7) / 8);
            k_kv_gather_q8<KV_GATHER_DIRECT><<<blocks, 256, 0, st>>>(
                qk, qv, nullptr, nullptr, nullptr, nullptr, d_qc_work_k, d_qc_work_v,
                d_mask + (size_t)t0 * DSA_TOPK, d_qc_local, n_rows, p0_bad, 0, 0, 0, 0, nullptr);
            nc_mqa_attention(d_dsa_q + (size_t)t0 * ATT_HEADS * ATT_HD, d_qc_work_k, d_qc_work_v, d_qc_local, DSA_TOPK,
                             d_qc_o_var + (size_t)t0 * ATT_HEADS * ATT_HD, d_split_o, d_split_ml,
                             p0, tc, ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc, T);
        }
    } else {
        if (h_mask == nullptr) {
            std::fprintf(stderr, "qcheck: missing host sparse mask for query grouping\n");
            std::exit(7);
        }
        std::vector<int32_t> uniq, local;
        uniq.reserve((size_t)kKvWorkRowsQc);
        local.reserve((size_t)kKvQueryGroup * DSA_TOPK);
        int q = 0;
        while (q < T) {
            uniq.clear();
            local.clear();
            const int q_start = q;
            int qcnt = 0;
            while (q < T && qcnt < kKvQueryGroup) {
                const int32_t* row = h_mask + (size_t)q * DSA_TOPK;
                size_t new_cnt = 0;
                for (int i = 0; i < DSA_TOPK; ++i) {
                    const int32_t p = row[i];
                    if (p >= 0) {
                        if (p >= max_ctx) {
                            std::fprintf(stderr, "qcheck: sparse index %d out of range [0, %d)\n", p, max_ctx);
                            std::exit(7);
                        }
                        if (kv_pos_map[(size_t)p] < 0) ++new_cnt;
                    }
                }
                if (uniq.size() + new_cnt > (size_t)kKvWorkRowsQc) {
                    if (qcnt == 0) {
                        std::fprintf(stderr, "qcheck: single query exceeds the gather work buffer\n");
                        std::exit(7);
                    }
                    break;
                }
                for (int i = 0; i < DSA_TOPK; ++i) {
                    const int32_t p = row[i];
                    if (p < 0) {
                        local.push_back(-1);
                        continue;
                    }
                    int32_t li = kv_pos_map[(size_t)p];
                    if (li < 0) {
                        li = (int32_t)uniq.size();
                        kv_pos_map[(size_t)p] = li;
                        uniq.push_back(p);
                    }
                    local.push_back(li);
                }
                ++qcnt;
                ++q;
            }
            CK(cudaStreamSynchronize(st));  // d_qc_pos / d_qc_local are reused by the next gather group
            CK(cudaMemcpy(d_qc_pos, uniq.data(), uniq.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qc_local, local.data(), local.size() * 4, cudaMemcpyHostToDevice));
            for (int32_t p : uniq) kv_pos_map[(size_t)p] = -1;
            const int n_rows = (int)uniq.size();
            const int blocks = std::max(1, (n_rows + 7) / 8);
            k_kv_gather_q8<KV_GATHER_UNIQ><<<blocks, 256, 0, st>>>(
                qk, qv, nullptr, nullptr, nullptr, nullptr, d_qc_work_k, d_qc_work_v,
                d_qc_pos, nullptr, n_rows, p0_bad, 0, 0, 0, 0, nullptr);
            nc_mqa_attention(d_dsa_q + (size_t)q_start * ATT_HEADS * ATT_HD, d_qc_work_k, d_qc_work_v, d_qc_local, DSA_TOPK,
                             d_qc_o_var + (size_t)q_start * ATT_HEADS * ATT_HD, d_split_o, d_split_ml,
                             p0, qcnt, ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc, T);
        }
    }
    const int blocks = (int)std::min<int64_t>(1024, (n_elem + 255) / 256);
    k_qc_compare<<<blocks, 256, 0, st>>>(d_dsa_o, d_qc_o_var, n_elem, acc);
}

void Engine::dump_topk_rows(int layer, int p0, int T) {
    if (dump_topk_path.empty() || dump_topk_to <= dump_topk_from) return;
    const int lo = std::max(p0, dump_topk_from);
    const int hi = std::min(p0 + T, dump_topk_to);
    if (lo >= hi) return;
    const int nrows = hi - lo;
    std::vector<int32_t> h((size_t)nrows * DSA_TOPK);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h.data(), d_idx_topk + (size_t)(lo - p0) * DSA_TOPK, h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    struct DumpRec { int32_t magic, prompt, layer, pos, nrows, topk; };
    static_assert(sizeof(DumpRec) == 24, "DSA top-k dump record layout");
    const DumpRec rec{0x4b504f54, dump_topk_prompt, layer, lo, nrows, DSA_TOPK};
    FILE* fp = std::fopen(dump_topk_path.c_str(), "ab");
    if (!fp) { std::fprintf(stderr, "[topk-dump] cannot open %s\n", dump_topk_path.c_str()); std::exit(8); }
    const bool ok = std::fwrite(&rec, sizeof rec, 1, fp) == 1 && std::fwrite(h.data(), sizeof(int32_t), h.size(), fp) == h.size();
    if (std::fclose(fp) != 0 || !ok) { std::fprintf(stderr, "[topk-dump] write failed: %s\n", dump_topk_path.c_str()); std::exit(8); }
}

void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo) {
    prof_begin_span(PT_DSA_PROJ, 0);
    if (!calib_out.empty() && calib_trunk) {
        calib_dump_raw("dsa_S" + std::to_string(d.dsa_idx) + "_wq_x.bin", d_normed, (size_t)T * H * 2, true, T);
    }
    qlin(d.wq, d_normed, T, d_dsa_q);
    nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H, st);
    prof_end_span(PT_DSA_PROJ, 0);
    const int32_t* sparse = nullptr;
    const int32_t* sparse_q8 = nullptr;
    const bool idx_off = idx_offload;
    const int idx_C = idx_off ? idx_cache_tokens : 0;
    const size_t idx_upto = (size_t)p0 + (size_t)T;
    const bool idx_contiguous = idx_off && (d.idx_cache_high == (size_t)p0);
    const int idx_old_low = idx_contiguous ? (int)d.idx_cache_low : 0;
    const int idx_old_high = idx_contiguous ? (int)d.idx_cache_high : 0;
    NcDsaIdxSource idx_src;
    if (idx_off) {
        idx_src.cur = d_idx_kn;
        idx_src.host = d.d_hik;
        idx_src.ring = d.ikc;
        idx_src.cur_pos_start = p0;
        idx_src.cur_tokens = T;
        idx_src.cache_c = idx_C;
        idx_src.cache_low = idx_old_low;
        idx_src.cache_high = idx_old_high;
    }
    auto idx_offload_tail = [&]() {
        if (!idx_off) return;
        const size_t rb = (size_t)idx_key_row_bytes(idx_type);
        if (T > 0) CK(cudaMemcpyAsync(d.h_ik + (size_t)p0 * rb, d_idx_kn, (size_t)T * rb, cudaMemcpyDeviceToHost, st));
        if (idx_C > 0) nc_idx_k_ring_append(d_idx_kn, d.ikc, p0, T, IDX_HD, idx_C, st);
        if (idx_C <= 0) {
            d.idx_cache_low = d.idx_cache_high = 0;
        } else {
            size_t new_low;
            if (idx_contiguous) {
                const size_t cand = idx_upto > (size_t)idx_C ? idx_upto - (size_t)idx_C : 0;
                new_low = std::max(d.idx_cache_low, cand);
            } else {
                new_low = (T >= idx_C) ? (idx_upto - (size_t)idx_C) : (size_t)p0;
            }
            if (new_low > idx_upto) new_low = idx_upto;
            d.idx_cache_low = new_low;
            d.idx_cache_high = idx_upto;
        }
    };
    if (!kvoff.on) {
        prof_begin_span(PT_DSA_PREP, 0);
        nc_kv_cache_append(d_dsa_k, d_dsa_v, d.kc, d.vc, p0, T, ATT_HD, st, NcKvType::BF16);
        nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
        if (!idx_off) nc_idx_k_cache_append(d_idx_kn, d.ikc, p0, T, IDX_HD, st, idx_type);
        prof_end_span(PT_DSA_PREP, 0);
        if (qcheck) {
            const int qc_id = d.dsa_idx;
            nc_kv_cache_append(d_dsa_k, d_dsa_v, qc_kv_k[(size_t)qc_id], qc_kv_v[(size_t)qc_id], p0, T, ATT_HD, st, NcKvType::Q8_0);
            nc_idx_k_cache_append(d_idx_kn, qc_ikc[(size_t)qc_id], p0, T, IDX_HD, st, NcKvType::Q8_0);
        }
        if (p0 + T > DSA_TOPK) {
            prof_begin_span(PT_DSA_PROJ, 0);
            nc_bf16_linear(cb, d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H, st);
            nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
            nc_bf16_linear(cb, d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H, st);
            prof_end_span(PT_DSA_PROJ, 0);
            for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
                const int tc = std::min(IDX_TILE, T - t0);
                nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                    d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                    nc_device_sm_version(0) >= 80, false, idx_type, idx_off ? &idx_src : nullptr);  // sm_80+ tensor-core scoring + deterministic ordered top-k
            }
            dump_topk_rows(d.dsa_idx, p0, T);
            sparse = d_idx_topk;
            if (qcheck) {
                const int qc_id = d.dsa_idx;
                for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
                    const int tc = std::min(IDX_TILE, T - t0);
                    nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, qc_ikc[(size_t)qc_id], d_idx_scores,
                                        d_qc_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                        nc_device_sm_version(0) >= 80, false, NcKvType::Q8_0);
                }
                sparse_q8 = d_qc_topk;
                k_qc_topk_overlap<<<T, 256, 0, st>>>(d_idx_topk, d_qc_topk, T, DSA_TOPK, d_qc_topk_stats + (size_t)qc_id * 2);
            }
        }
        idx_offload_tail();
        prof_begin_span(PT_MQA_ATTENTION, 0);
        nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                         NcKvType::BF16, nc_device_sm_version(0) >= 80);  // tiled cp.async+mma MQA prefill is sm_80+ only
        prof_end_span(PT_MQA_ATTENTION, 0);
        if (qcheck) {
            const int qc_id = d.dsa_idx;
            const uint8_t* qk = qc_kv_k[(size_t)qc_id];
            const uint8_t* qv = qc_kv_v[(size_t)qc_id];
            const int64_t n_elem = (int64_t)T * ATT_HEADS * ATT_HD;
            const bool use_tc_q = nc_device_sm_version(0) >= 80;
            std::vector<int32_t> h_sparse, h_sparse_q8;
            const int32_t* h_smask = nullptr;
            const int32_t* h_qmask = nullptr;
            if (T > 8 && sparse != nullptr) {  // CPU dedup of the offload UNIQ path reads the top-k rows on the host
                h_sparse.resize((size_t)T * DSA_TOPK);
                CK(cudaMemcpy(h_sparse.data(), sparse, h_sparse.size() * 4ull, cudaMemcpyDeviceToHost));
                h_smask = h_sparse.data();
                if (sparse_q8 != nullptr) {
                    h_sparse_q8.resize((size_t)T * DSA_TOPK);
                    CK(cudaMemcpy(h_sparse_q8.data(), sparse_q8, h_sparse_q8.size() * 4ull, cudaMemcpyDeviceToHost));
                    h_qmask = h_sparse_q8.data();
                }
            }
            // Q8 KV variants go through the real offload sequence: Q8 gather/unpack -> BF16 work rows -> BF16 attention.
            qcheck_gather_attention(p0, T, sparse, h_smask, qk, qv, use_tc_q, d_qc_metrics + ((size_t)qc_id * 3 + 0) * 3);
            if (sparse_q8 != nullptr) {
                nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse_q8, DSA_TOPK, d_qc_o_var, d_split_o, d_split_ml,
                                 p0, T, ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc_q, -1);
                const int blocks = (int)std::min<int64_t>(1024, (n_elem + 255) / 256);
                k_qc_compare<<<blocks, 256, 0, st>>>(d_dsa_o, d_qc_o_var, n_elem, d_qc_metrics + ((size_t)qc_id * 3 + 1) * 3);
                qcheck_gather_attention(p0, T, sparse_q8, h_qmask, qk, qv, use_tc_q, d_qc_metrics + ((size_t)qc_id * 3 + 2) * 3);
            }
        }
    } else {
        const bool kv_diag = prof || kv_stats_enabled;
        unsigned long long* gather_stats = kv_diag ? d_kv_stats : nullptr;
        prof_begin_span(PT_DSA_PREP, 0);
        nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
        if (!idx_off) nc_idx_k_cache_append(d_idx_kn, d.ikc, p0, T, IDX_HD, st, idx_type);
        prof_end_span(PT_DSA_PREP, 0);
        if (p0 + T > DSA_TOPK) {
            prof_begin_span(PT_DSA_PROJ, 0);
            nc_bf16_linear(cb, d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H, st);
            nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
            nc_bf16_linear(cb, d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H, st);
            prof_end_span(PT_DSA_PROJ, 0);
            for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
                const int tc = std::min(IDX_TILE, T - t0);
                nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                    d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                    nc_device_sm_version(0) >= 80, false, idx_type, idx_off ? &idx_src : nullptr);
            }
            dump_topk_rows(d.dsa_idx, p0, T);
            sparse = d_idx_topk;
        }
        idx_offload_tail();
        const bool kv_q8 = (kv_type == NcKvType::Q8_0);
        const size_t kv_row_b = (size_t)nc_kv_row_bytes(ATT_HD, kv_type);
        if (kv_q8) {
            // Quantize the current chunk once; gather, ring cache and host history all read these packed rows,
            // so the KV representation is identical regardless of the source (cache size independent).
            prof_begin_span(PT_DSA_PREP, 0);
            nc_kv_cache_append(d_dsa_k, d_dsa_v, d_kq, d_vq, 0, T, ATT_HD, st, NcKvType::Q8_0);
            prof_end_span(PT_DSA_PREP, 0);
        }
        const bool use_tc = nc_device_sm_version(0) >= 80;
        // The KV work slots alias d_shared_scratch (qlin wscratch, indexer scores, WY workspace, grouped
        // activations, f16tc d_a16). ev_kv_ready orders the first stkv gather after all st users of the
        // arena in this layer; sl.ev_attn orders slot overwrites after the previous attention reader.
        CK(cudaEventRecord(ev_kv_ready, st));
        const int C = kvoff.cache_tokens;
        const size_t upto = (size_t)p0 + (size_t)T;
        const bool contiguous = (d.cache_high == (size_t)p0);
        const int old_low = contiguous ? (int)d.cache_low : 0;
        const int old_high = contiguous ? (int)d.cache_high : 0;

        auto launch_gather = [&](int mode, int slot, int t0, int tc, int n_rows,
                                 const int32_t* d_positions, int h_uniq_count, const int32_t* h_uniq,
                                 const int32_t* h_local, int h_local_count) {
            KvSlot& sl = kv_slot[slot];
            if (prof_active) {
                ++kv_gather_launches;
                ++kv_query_groups;
                kv_group_queries += (uint64_t)tc;
                kv_group_unique_rows += (uint64_t)n_rows;
                kv_dedup_entries += (uint64_t)(mode == KV_GATHER_UNIQ ? h_local_count : n_rows);
            }
            if (sl.used) {
                prof_begin_span(PT_WAIT_KV_SLOT, 1);
                CK(cudaStreamWaitEvent(stkv, sl.ev_attn, 0));  // do not overwrite the slot while attention reads it
                prof_end_span(PT_WAIT_KV_SLOT, 1);
            }
            prof_begin_span(PT_WAIT_KV_READY, 1);
            CK(cudaStreamWaitEvent(stkv, ev_kv_ready, 0));
            prof_end_span(PT_WAIT_KV_READY, 1);
            const int32_t* kpos = nullptr;
            int32_t* klocal = nullptr;
            if (mode == KV_GATHER_UNIQ) {
                if (h_uniq_count > kv_work.rows || h_local_count > kKvQueryGroup * DSA_TOPK) {
                    std::fprintf(stderr, "kv offload: metadata bounds exceeded (%d rows, %d idx)\n", h_uniq_count, h_local_count);
                    std::exit(7);
                }
                if (sl.meta_used) {  // only UNIQ writes pinned staging: wait for the previous H2D copy from this slot's host buffer
                    const double sw0 = kv_diag ? now_s() : 0.0;
                    CK(cudaEventSynchronize(sl.ev_meta));
                    if (kv_diag) kv_cpu_slot_wait_s += now_s() - sw0;
                }
                const double mc0 = kv_diag ? now_s() : 0.0;
                std::memcpy(h_kv_uniq[slot], h_uniq, (size_t)h_uniq_count * 4ull);
                std::memcpy(h_kv_local[slot], h_local, (size_t)h_local_count * 4ull);
                if (kv_diag) {
                    kv_cpu_meta_s += now_s() - mc0;
                    kv_idx_h2d_bytes += (uint64_t)(h_uniq_count + h_local_count) * 4ull;
                }
                prof_begin_span(PT_KV_META_H2D, 1);
                CK(cudaMemcpyAsync(sl.uniq, h_kv_uniq[slot], (size_t)h_uniq_count * 4ull, cudaMemcpyHostToDevice, stkv));
                CK(cudaMemcpyAsync(sl.local, h_kv_local[slot], (size_t)h_local_count * 4ull, cudaMemcpyHostToDevice, stkv));
                CK(cudaEventRecord(sl.ev_meta, stkv));
                prof_end_span(PT_KV_META_H2D, 1);
                sl.meta_used = true;
                kpos = sl.uniq;
            } else if (mode == KV_GATHER_DIRECT) {
                kpos = d_positions;
                klocal = sl.local;
            }
            const int blocks = std::max(1, (n_rows + 7) / 8);
            prof_begin_span(PT_KV_GATHER, 1);
            if (kv_q8) {
                const uint8_t* ck = reinterpret_cast<const uint8_t*>(d.kc);
                const uint8_t* cv = reinterpret_cast<const uint8_t*>(d.vc);
                if (mode == KV_GATHER_DENSE) {
                    k_kv_gather_q8<KV_GATHER_DENSE><<<blocks, 256, 0, stkv>>>(
                        d.d_hk, d.d_hv, ck, cv, d_kq, d_vq, sl.k, sl.v, nullptr, nullptr,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                } else if (mode == KV_GATHER_UNIQ) {
                    k_kv_gather_q8<KV_GATHER_UNIQ><<<blocks, 256, 0, stkv>>>(
                        d.d_hk, d.d_hv, ck, cv, d_kq, d_vq, sl.k, sl.v, kpos, nullptr,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                } else {
                    k_kv_gather_q8<KV_GATHER_DIRECT><<<blocks, 256, 0, stkv>>>(
                        d.d_hk, d.d_hv, ck, cv, d_kq, d_vq, sl.k, sl.v, kpos, klocal,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                }
            } else {
                const bf16* hk = reinterpret_cast<const bf16*>(d.d_hk);
                const bf16* hv = reinterpret_cast<const bf16*>(d.d_hv);
                const bf16* ck = reinterpret_cast<const bf16*>(d.kc);
                const bf16* cv = reinterpret_cast<const bf16*>(d.vc);
                if (mode == KV_GATHER_DENSE) {
                    k_kv_gather_bf16<KV_GATHER_DENSE><<<blocks, 256, 0, stkv>>>(
                        hk, hv, ck, cv, d_dsa_k, d_dsa_v, sl.k, sl.v, nullptr, nullptr,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                } else if (mode == KV_GATHER_UNIQ) {
                    k_kv_gather_bf16<KV_GATHER_UNIQ><<<blocks, 256, 0, stkv>>>(
                        hk, hv, ck, cv, d_dsa_k, d_dsa_v, sl.k, sl.v, kpos, nullptr,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                } else {
                    k_kv_gather_bf16<KV_GATHER_DIRECT><<<blocks, 256, 0, stkv>>>(
                        hk, hv, ck, cv, d_dsa_k, d_dsa_v, sl.k, sl.v, kpos, klocal,
                        n_rows, p0, T, C, old_low, old_high, gather_stats);
                }
            }
            if (kv_verify) {
                if (kv_q8) {
                    if (mode == KV_GATHER_DENSE) {
                        k_kv_verify_q8<KV_GATHER_DENSE><<<blocks, 256, 0, stkv>>>(
                            d.d_hk, d.d_hv, d_kq, d_vq, sl.k, sl.v, nullptr, n_rows, p0, T, d_kv_stats);
                    } else if (mode == KV_GATHER_UNIQ) {
                        k_kv_verify_q8<KV_GATHER_UNIQ><<<blocks, 256, 0, stkv>>>(
                            d.d_hk, d.d_hv, d_kq, d_vq, sl.k, sl.v, kpos, n_rows, p0, T, d_kv_stats);
                    } else {
                        k_kv_verify_q8<KV_GATHER_DIRECT><<<blocks, 256, 0, stkv>>>(
                            d.d_hk, d.d_hv, d_kq, d_vq, sl.k, sl.v, kpos, n_rows, p0, T, d_kv_stats);
                    }
                } else {
                    const bf16* hk = reinterpret_cast<const bf16*>(d.d_hk);
                    const bf16* hv = reinterpret_cast<const bf16*>(d.d_hv);
                    if (mode == KV_GATHER_DENSE) {
                        k_kv_verify_bf16<KV_GATHER_DENSE><<<blocks, 256, 0, stkv>>>(
                            hk, hv, d_dsa_k, d_dsa_v, sl.k, sl.v, nullptr, n_rows, p0, T, d_kv_stats);
                    } else if (mode == KV_GATHER_UNIQ) {
                        k_kv_verify_bf16<KV_GATHER_UNIQ><<<blocks, 256, 0, stkv>>>(
                            hk, hv, d_dsa_k, d_dsa_v, sl.k, sl.v, kpos, n_rows, p0, T, d_kv_stats);
                    } else {
                        k_kv_verify_bf16<KV_GATHER_DIRECT><<<blocks, 256, 0, stkv>>>(
                            hk, hv, d_dsa_k, d_dsa_v, sl.k, sl.v, kpos, n_rows, p0, T, d_kv_stats);
                    }
                }
                if (mode == KV_GATHER_UNIQ) {
                    const int entries = tc * DSA_TOPK;
                    const int rb = std::max(1, (entries + 255) / 256);
                    k_kv_verify_remap<<<rb, 256, 0, stkv>>>(
                        sparse + (size_t)t0 * DSA_TOPK, sl.local, sl.uniq, entries, h_uniq_count, 0, d_kv_stats);
                } else if (mode == KV_GATHER_DIRECT) {
                    const int rb = std::max(1, (n_rows + 255) / 256);
                    k_kv_verify_remap<<<rb, 256, 0, stkv>>>(
                        sparse + (size_t)t0 * DSA_TOPK, sl.local, nullptr, n_rows, 0, 1, d_kv_stats);
                }
            }
            prof_end_span(PT_KV_GATHER, 1);
            CK(cudaEventRecord(sl.ev_gather, stkv));
            sl.used = true;
            prof_begin_span(PT_WAIT_KV_GATHER, 0);
            CK(cudaStreamWaitEvent(st, sl.ev_gather, 0));
            prof_end_span(PT_WAIT_KV_GATHER, 0);
            prof_begin_span(PT_MQA_ATTENTION, 0);
            if (mode == KV_GATHER_DENSE) {
                nc_mqa_attention(d_dsa_q, sl.k, sl.v, nullptr, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml,
                                 p0, T, ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc, -1);
            } else {
                nc_mqa_attention(d_dsa_q + (size_t)t0 * ATT_HEADS * ATT_HD, sl.k, sl.v, sl.local, DSA_TOPK,
                                 d_dsa_o + (size_t)t0 * ATT_HEADS * ATT_HD, d_split_o, d_split_ml, p0, tc,
                                 ATT_HEADS, ATT_HD, st, nullptr, NcKvType::BF16, use_tc, T);
            }
            prof_end_span(PT_MQA_ATTENTION, 0);
            CK(cudaEventRecord(sl.ev_attn, st));
        };

        if (p0 + T <= DSA_TOPK) {
            const int slot = kv_slot_cursor++ & 1;
            launch_gather(KV_GATHER_DENSE, slot, 0, T, (int)upto, nullptr, 0, nullptr, nullptr, 0);
        } else if (T <= 8) {
            const int per = std::max(1, kv_work.rows / DSA_TOPK);
            for (int t0 = 0; t0 < T; t0 += per) {
                const int tc = std::min(per, T - t0);
                const int slot = kv_slot_cursor++ & 1;
                launch_gather(KV_GATHER_DIRECT, slot, t0, tc, tc * DSA_TOPK,
                              sparse + (size_t)t0 * DSA_TOPK, 0, nullptr, nullptr, 0);
            }
        } else {
            std::vector<int32_t> uniq;
            std::vector<int32_t> local;
            uniq.reserve((size_t)kv_work.rows);
            local.reserve((size_t)kKvQueryGroup * DSA_TOPK);
            for (int b0 = 0; b0 < T; b0 += Tmax) {
                const int nb = std::min(Tmax, T - b0);
                const size_t bytes = (size_t)nb * (size_t)DSA_TOPK * 4ull;
                const double tw0 = kv_diag ? now_s() : 0.0;
                prof_begin_span(PT_IDX_D2H, 0);
                if (kv_diag) CK(cudaEventRecord(ev_kv_time0, st));
                CK(cudaMemcpyAsync(h_kv_topk, d_idx_topk + (size_t)b0 * DSA_TOPK, bytes, cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev_kv_hostsync, st));
                prof_end_span(PT_IDX_D2H, 0);
                CK(cudaEventSynchronize(ev_kv_hostsync));
                if (kv_diag) {
                    float copy_ms = 0.0f;
                    CK(cudaEventElapsedTime(&copy_ms, ev_kv_time0, ev_kv_hostsync));
                    kv_idx_copy_ms += copy_ms;
                    kv_cpu_wait_s += now_s() - tw0;
                    kv_idx_d2h_bytes += bytes;
                }
                int q = 0;
                while (q < nb) {
                    const double td0 = kv_diag ? now_s() : 0.0;
                    uniq.clear();
                    local.clear();
                    const int q_start = q;
                    int qcnt = 0;
                    while (q < nb && qcnt < kKvQueryGroup) {
                        const int32_t* row = h_kv_topk + (size_t)q * DSA_TOPK;
                        size_t new_cnt = 0;
                        for (int i = 0; i < DSA_TOPK; ++i) {
                            const int32_t p = row[i];
                            if (p >= 0) {
                                if (p >= max_ctx) {
                                    std::fprintf(stderr, "kv offload: sparse index %d out of range [0, %d)\n", p, max_ctx);
                                    std::exit(7);
                                }
                                if (kv_pos_map[(size_t)p] < 0) ++new_cnt;
                            }
                        }
                        if (uniq.size() + new_cnt > (size_t)kv_work.rows) {
                            if (qcnt == 0) {
                                std::fprintf(stderr, "kv offload: single query exceeds the gather work buffer\n");
                                std::exit(7);
                            }
                            break;
                        }
                        for (int i = 0; i < DSA_TOPK; ++i) {
                            const int32_t p = row[i];
                            if (p < 0) {
                                local.push_back(-1);
                                continue;
                            }
                            int32_t li = kv_pos_map[(size_t)p];
                            if (li < 0) {
                                li = (int32_t)uniq.size();
                                kv_pos_map[(size_t)p] = li;
                                uniq.push_back(p);
                            }
                            local.push_back(li);
                        }
                        ++qcnt;
                        ++q;
                    }
                    if (kv_diag) kv_cpu_dedup_s += now_s() - td0;
                    if (qcnt > 0) {
                        const int t0 = b0 + q_start;
                        const int slot = kv_slot_cursor++ & 1;
                        launch_gather(KV_GATHER_UNIQ, slot, t0, qcnt, (int)uniq.size(), nullptr,
                                      (int)uniq.size(), uniq.data(), local.data(), qcnt * DSA_TOPK);
                        for (int32_t p : uniq) kv_pos_map[(size_t)p] = -1;
                    }
                }
            }
        }

        // Tail after all gathers: append every new row to host history, then update the ring with only the last min(T, C) rows.
        prof_begin_span(PT_KV_TAIL, 1);
        if (kv_q8) {
            CK(cudaMemcpyAsync(d.h_k + (size_t)p0 * kv_row_b, d_kq, (size_t)T * kv_row_b, cudaMemcpyDeviceToHost, stkv));
            CK(cudaMemcpyAsync(d.h_v + (size_t)p0 * kv_row_b, d_vq, (size_t)T * kv_row_b, cudaMemcpyDeviceToHost, stkv));
        } else {
            CK(cudaMemcpyAsync(d.h_k + (size_t)p0 * kv_row_b, d_dsa_k, (size_t)T * kv_row_b, cudaMemcpyDeviceToHost, stkv));
            CK(cudaMemcpyAsync(d.h_v + (size_t)p0 * kv_row_b, d_dsa_v, (size_t)T * kv_row_b, cudaMemcpyDeviceToHost, stkv));
        }
        if (C > 0) {
            const int m = std::min(T, C);
            const int src0 = T - m;
            if (m > 0) {
                if (kv_q8) {
                    constexpr int ROW_U4 = ((ATT_HD / 32) * 34) / 16;  // 17
                    const int64_t total_u4 = (int64_t)m * ROW_U4;
                    const int blocks = (int)((total_u4 + 255) / 256);
                    k_kv_ring_append_rows<ROW_U4><<<blocks, 256, 0, stkv>>>(
                        d_kq + (size_t)src0 * kv_row_b, d_vq + (size_t)src0 * kv_row_b,
                        d.kc, d.vc, p0 + src0, m, C);
                } else {
                    constexpr int ROW_U4 = (ATT_HD * 2) / 16;  // 32
                    const int64_t total_u4 = (int64_t)m * ROW_U4;
                    const int blocks = (int)((total_u4 + 255) / 256);
                    k_kv_ring_append_rows<ROW_U4><<<blocks, 256, 0, stkv>>>(
                        d_dsa_k + (size_t)src0 * ATT_HD, d_dsa_v + (size_t)src0 * ATT_HD,
                        d.kc, d.vc, p0 + src0, m, C);
                }
            }
        }
        CK(cudaEventRecord(ev_kv_tail, stkv));
        prof_end_span(PT_KV_TAIL, 1);
        prof_begin_span(PT_WAIT_KV_TAIL, 0);
        CK(cudaStreamWaitEvent(st, ev_kv_tail, 0));  // st reuses the arena (wo/next layer) only after all gathers finish
        prof_end_span(PT_WAIT_KV_TAIL, 0);
        if (C <= 0) {
            d.cache_low = d.cache_high = 0;
        } else {
            size_t new_low;
            if (contiguous) {
                const size_t cand = upto > (size_t)C ? upto - (size_t)C : 0;
                new_low = std::max(d.cache_low, cand);
            } else {
                new_low = (T >= C) ? (upto - (size_t)C) : (size_t)p0;
            }
            if (new_low > upto) new_low = upto;
            d.cache_low = new_low;
            d.cache_high = upto;
        }
    }
    if (!calib_out.empty() && calib_trunk) {
        calib_dump_raw("dsa_S" + std::to_string(d.dsa_idx) + "_wo_x.bin", d_dsa_o, (size_t)T * (ATT_HEADS * ATT_HD) * 2, true, T);
    }
    if (skip_wo) return;
    qlin(d.wo, d_dsa_o, T, d_mixer);
}

void Engine::forward(const int* ids, int T) {
    if ((pp_on || super_S) && T <= 8) pp_end();  // decode steps / short batches run on the captured graphs of the small scratch
    last_forward_cancelled = false;
    ++promo_gen;
    if (T > ((pp_on || super_S) ? Tcap : Tmax) || pos + T > max_ctx) {
        std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits (pp_on=%d super_S=%d Tcap=%d Tmax=%d max_ctx=%d)\n",
                     T, pos, pp_on ? 1 : 0, super_S, Tcap, Tmax, max_ctx);
        std::fflush(stderr);
        std::exit(4);
    }
    prof_active = prof;
    prof_full_frame = (T > 8);  // keep aligned with decode_like (T <= 8): T=8 may issue async promotions
    if (prof_active) prof_begin();
    if (prof_active) prof_begin_span(PT_EMBED, 0);
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    const double th_fwd0 = fwd_time ? now_s() : 0.0;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic && !ensure_elastic_kv_for(pos + T)) std::exit(5);
    err_mark("start");
    kv_ensure(pos + T);
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    const bool super_batch = super_S > 1 && T > super_T && T <= super_S * super_T;
    int super_ct[8] = {};
    int super_nch = 0;
    if (super_batch) {
        super_nch = (T + super_T - 1) / super_T;
        for (int c = 0; c < super_nch; ++c) super_ct[c] = std::min(super_T, T - c * super_T);
        for (int c = 0; c < super_nch; ++c) {
            const int Tc = super_ct[c];
            embed_rows(ids + (size_t)c * super_T, Tc, c + 1 < super_nch ? ev_ids : nullptr);
            if (c + 1 < super_nch) CK(cudaEventSynchronize(ev_ids));  // h_emb_raw is shared by the chunks
            nc_embed_to_wide_streams(d_emb, super_ch[c].streams, Tc, H, R, st);
        }
    } else {
        embed_rows(ids, T);
        nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    }
    if (prof_active) prof_end_span(PT_EMBED, 0);
    int bi = 0;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    bool rd_wait = false;
    auto mixer_body = [&](Layer& l) {
        if ((dbgp & 4) && l.mixer == 1) return;
        prof_begin_span(PT_TRUNK_IO, 0);
        nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, false, nullptr);
        prof_end_span(PT_TRUNK_IO, 0);
        if (l.mixer == 1) run_gdp(l, T, true);
        else run_dsa(l.dsa, pos, T, true);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        prof_begin_span(l.mixer == 1 ? PT_GDP_PROJ : PT_DSA_PROJ, 0);
        qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), T, false, l.a_write, l.a_ret, d_mixer, nullptr);
        prof_end_span(l.mixer == 1 ? PT_GDP_PROJ : PT_DSA_PROJ, 0);
        err_mark(l.mixer == 1 ? "mixer_gdp" : "mixer_dsa");
    };
    // sp-mega: the shared expert depends on the mixer only (it reads the POST-mixer stream); the routed output joins it in the final write.
    // With the mixer on the second stream, the shared expert chain runs there right behind it and beside the routed branch; the write
    // (routed + shared, the same nc_wide_write call the unfused qlin_write makes) follows the join. NCX_SH_EARLY=0 turns it off.
    static const bool sh_early_on = std::getenv("NCX_SH_EARLY") ? std::atoi(std::getenv("NCX_SH_EARLY")) != 0 : NCX_MEGA_DEFAULT;
    bool sh_early_done = false;
    static const bool down_par_on = std::getenv("NCX_DOWN_PAR") ? std::atoi(std::getenv("NCX_DOWN_PAR")) != 0 : NCX_MEGA_DEFAULT;
    auto shared_early = [&](Layer& l) {
        if (!sh_early_on || fuse_decode_ok(T) || (dbgp & 8)) return;
        nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
        if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
            calib_dump_raw("sh_L" + std::to_string(l.lid) + "_w1_x.bin", d_ffn_in, (size_t)T * H * 2, true, T);
        }
        qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
        if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
            calib_dump_raw("sh_L" + std::to_string(l.lid) + "_w2pre_x.bin", d_shared_inter, (size_t)T * IDIM * 2, true, T);
        }
        qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out);
        sh_early_done = true;
    };
    static const bool ht_on = std::getenv("NCX_HT") != nullptr;
    static double ht_acc[8] = {};
    static long ht_cnt = 0;
    double ht_t[8] = {};
    auto hts = [&](int i) { if (ht_on && T == 1) ht_t[i] = now_s(); };
    auto tl = [&](const Layer& l, int i) {
        if (!tl_on || T != 1) return;
        const size_t li = (size_t)(&l - L.data());
        if (tl_ev.empty()) { tl_ev.resize(L.size() * 4); for (auto& e : tl_ev) CK(cudaEventCreate(&e)); tl_rec.assign(L.size(), 0); }
        CK(cudaEventRecord(tl_ev[li * 4 + (size_t)i], st));
        tl_rec[li] = 1;
    };
    auto moe_tail = [&](Layer& l, bool fr_) {
        if (fr_) nc_rmsnorm_up_fused(d_zroute, ones768, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
            nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
            nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
        }
    };
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        // The routed experts read the PRE-mixer residual (ShortcutMoE), so a decode batch runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !peer && (!tier.full || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && pool_overlap && !ov && (T <= 8 || (pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 10.5 * 1073741824.0))) && taps_dir.empty() && !peer;
        const bool spec_tail = spec_on && ov && !tier.full && early_on && d_tab_all && taps_dir.empty();
        // sp-trunk: L2 warm-up of the next layer's weights on a side stream (decode only), joined at the end of this layer
        const bool pfw = use_pf && T == 1 && !prof && !peer;
        if (pfw) {
            CK(cudaEventRecord(ev_pf, st));
            CK(cudaStreamWaitEvent(stp, ev_pf, 0));
            const size_t li = (size_t)(&l - L.data());
            const int pfm = pf_mode;  // mode 3 / 0.22 blocks per SM in both memory modes (pool proxy, PRO 6000 at a 30 GiB cap: b32 195.2, b37 204.0, b41 203.7, b48 198.0, mode 2 b48 198.2, PF off 182.5)
            const int pfb = pf_blocks;
            // pf_mode bits: 1 = this layer's shared expert (needed after the mixer + routed chains, ~100 us from now, while the DRAM is idle),
            // 2 = the next GDP layer's input matrix + scales, 4 = the first 96 MiB of the LM head from the last layer, 16 = every range of the next layer
            // sp-mega: with the shared expert running right behind the mixer (NCX_SH_EARLY) the layer-start warm-up of its weights (bit 1) hurts: the DRAM is busy with the w_in GEMV and the routed experts (PRO 6000: all steps on 201.5 tok/s with mode 3, 233.5 with mode 2)
            const bool sh_will_early = sh_early_on && ov && !fuse_decode_ok(T);
            auto pf_w = [&](const QLin& w, size_t max_bytes) {
                if (w.kind == QLin::Q_INT8) {
                    ncx::launch_l2_prefetch(w.q, std::min((size_t)w.N * w.K, max_bytes), d_pf_sink, pfb, stp);
                    if (max_bytes >= (size_t)w.N * w.K)
                        ncx::launch_l2_prefetch(w.sc, std::min((size_t)w.N * w.K / 64 * 4, max_bytes), d_pf_sink, pfb, stp);
                } else if (w.kind == QLin::Q_PACKED) {
                    ncx::launch_l2_prefetch(w.raw, std::min(w.raw_bytes, max_bytes), d_pf_sink, pfb, stp);
                }
            };
            if ((pfm & 1) && l.ffn == 2 && !sh_will_early) {
                pf_w(l.sh_w1, (size_t)l.sh_w1.N * l.sh_w1.K);
                pf_w(l.sh_w2, (size_t)l.sh_w2.N * l.sh_w2.K);
            }
            if ((pfm & 2) && li + 1 < L.size() && L[li + 1].mixer == 1)
                pf_w(L[li + 1].gdp.w_in, (size_t)L[li + 1].gdp.w_in.N * L[li + 1].gdp.w_in.K);
            if ((pfm & 4) && li + 1 == L.size()) pf_w(lm_head, (size_t)96 << 20);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            err_mark("pre");
            prof_begin_span(PT_MOE_ROUTER, 0);
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            if (fr) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
                if (ov) { CK(cudaEventRecord(ev_fork, st)); tl(l, 0); }
                nc_route_down_fused(d_streams, l.sc_read, l.sc_norm, l.gate, l.down, d_router, d_latent, NEXP, LAT, EPS, st);
                if (ov) {
                    CK(cudaEventRecord(ev_rd, st));
                    if (!spec_tail) {  // spec_tail: the mixer is queued after the routed chain (below), so the GPU starts the routed chain without waiting for the host to launch the mixer
                        std::swap(st, st2);
                        CK(cudaStreamWaitEvent(st, ev_fork, 0));
                        rd_wait = true;
                        mixer_body(l); shared_early(l);
                        rd_wait = false;
                        CK(cudaEventRecord(ev_join, st));
                        tl(l, 1);
                        std::swap(st, st2);
                    }
                }
                nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            } else {
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, false, nullptr);
            if (ov && down_par_on && !(dbgp & 16)) {  // sp-mega: the latent down projection only needs the shortcut: run it beside the router gate + top-k
                dpar = true;
                CK(cudaEventRecord(ev_da, st));
                std::swap(st, st3);
                CK(cudaStreamWaitEvent(st, ev_da, 0));
                nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
                CK(cudaEventRecord(ev_db, st));
                std::swap(st, st3);
            }
            if (ov) {
                CK(cudaEventRecord(ev_fork, st));
                tl(l, 0);
                if (!spec_tail) {
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    mixer_body(l); shared_early(l);
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
            }
            if (!(dbgp & 16)) {
            nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, T, NEXP, H, st);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            prof_end_span(PT_MOE_ROUTER, 0);
            err_mark("moe_router");
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !(dbgp & 16)) {
                prof_begin_span(PT_MOE_DOWN, 0);
                nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
                prof_end_span(PT_MOE_DOWN, 0);
            }
            if (!calib_out.empty() && calib_layer_on(l.lid)) {
                const std::string pfx = "moe_L" + std::to_string(l.lid);
                calib_dump_raw(pfx + "_z.bin", d_latent, (size_t)T * LAT * 2);
                calib_dump_raw(pfx + "_ids.bin", d_topk_ids, (size_t)T * TOPK * 4);
                calib_dump_raw(pfx + "_wts.bin", d_topk_wts, (size_t)T * TOPK * 4);
            }
            if (peer) {
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
            } else if (tier.full) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1)) {
                    prof_begin_span(PT_MOE_COMPUTE, 0);
                    ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                               d_zroute, st);
                    prof_end_span(PT_MOE_COMPUTE, 0);
                }
            } else if (defer_pool) {
                run_moe_pool(l, T, 1);
                hts(1);
            } else if (spec_tail) {
                // sp-moe: the routed tail (combine, norm, up projection) is queued right behind the early expert launch, BEFORE the host has looked at the ids; a layer whose ids
                // show a miss repeats combine + tail after the miss work. The mixer runs on the 2nd stream meanwhile, so the routed chain is no longer the critical path.
                run_moe_pool(l, T, 4);
                moe_tail(l, fr);
                {  // the mixer, on the 2nd stream, queued only now
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    if (fr) rd_wait = true;
                    mixer_body(l); shared_early(l);
                    rd_wait = false;
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
                run_moe_pool(l, T, 5);
                if (pp.redo) moe_tail(l, fr);
            } else {
                run_moe_pool(l, T);
            }
            if (!defer_pool) {
                err_mark("moe_experts");
                prof_begin_span(PT_MOE_TAIL, 0);
                if (!peer && !spec_tail) moe_tail(l, fr);  // peer mode joins GPU1 after the mixer and the shared expert (below) so the two overlap
                prof_end_span(PT_MOE_TAIL, 0);
                err_mark("moe_norm_up");
            }
        }
        if (ov) tl(l, 2);
        if (ov) CK(cudaStreamWaitEvent(st, ev_join, 0));
        else if (l.mixer) mixer_body(l);
        hts(2);
        if (l.ffn == 1) {
            prof_begin_span(PT_DENSE_FFN, 0);
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
                calib_dump_raw("dense_L" + std::to_string(l.lid) + "_w1_x.bin", d_ffn_in, (size_t)T * H * 2, true, T);
            }
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
                calib_dump_raw("dense_L" + std::to_string(l.lid) + "_w2_x.bin", d_dense_inter, (size_t)T * 12288 * 2, true, T);
            }
            qlin_write(l.d_w2, d_dense_inter, T, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
            prof_end_span(PT_DENSE_FFN, 0);
        } else if (l.ffn == 2 && sh_early_done) {
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
            hts(3);
        } else if (l.ffn == 2) {
            prof_begin_span(PT_SHARED_FFN, 0);
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            if (!(dbgp & 8)) {
                if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
                    calib_dump_raw("sh_L" + std::to_string(l.lid) + "_w1_x.bin", d_ffn_in, (size_t)T * H * 2, true, T);
                }
                qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
                if (!calib_out.empty() && calib_trunk && calib_layer_on(l.lid)) {
                    calib_dump_raw("sh_L" + std::to_string(l.lid) + "_w2pre_x.bin", d_shared_inter, (size_t)T * IDIM * 2, true, T);
                }
            }
            const bool late_write = defer_pool || peer;  // the routed output is produced after the shared expert: no epilogue fusion
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            prof_end_span(PT_SHARED_FFN, 0);
            hts(3);
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                err_mark("moe_experts");
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
                err_mark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
            }
            if (late_write) nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
        }
        err_mark(l.ffn == 1 ? "ffn_dense" : (l.ffn == 2 ? "ffn_moe_rest" : "other"));
        hts(6);
        if (ht_on && T == 1 && l.ffn == 2 && defer_pool) {
            ht_acc[0] += ht_t[1] - ht_t[0]; ht_acc[1] += ht_t[2] - ht_t[1]; ht_acc[2] += ht_t[3] - ht_t[2]; ht_acc[3] += ht_t[4] - ht_t[3];
            ht_acc[4] += ht_t[5] - ht_t[4]; ht_acc[5] += ht_t[6] - ht_t[5]; ++ht_cnt;
            if (ht_cnt % 1792 == 0) std::fprintf(stderr, "[ht] per MoE layer (us, host clock): start->pool1 %.0f, mixer enqueue %.0f, shared enqueue %.0f, wait+classify %.0f, phase2 launch %.0f, tail %.0f\n", 1e6 * ht_acc[0] / ht_cnt, 1e6 * ht_acc[1] / ht_cnt, 1e6 * ht_acc[2] / ht_cnt, 1e6 * ht_acc[3] / ht_cnt, 1e6 * ht_acc[4] / ht_cnt, 1e6 * ht_acc[5] / ht_cnt);
        }
        if (ov) tl(l, 3);
        if (pfw) pf_pending = true;
    };
    if (super_batch) {
        const int S = super_nch, Tsup = T, pos0 = pos;
        const std::atomic<uint64_t>* cancel_src = super_cancel_source;
        const uint64_t cancel_min = super_cancel_gen;
        if (cancel_src) super_snapshot_gdp();
        auto cancel_requested = [&]() { return cancel_src && cancel_src->load(std::memory_order_relaxed) >= cancel_min; };
        auto abort_super_batch = [&]() {
            super_restore_gdp();
            d_streams = super_orig_stream0;
            d_latent = super_orig_latent;
            xs.z = super_orig_latent;
            xs.y = super_orig_y;
            d_topk_ids = super_orig_ids;
            d_topk_wts = super_orig_wts;
            d_final_h = super_orig_final_h;
            T = Tsup;
            pos = pos0;
            if (prof_active) { prof_end(T); prof_active = false; }
            last_forward_cancelled = true;
        };
        for (Layer& l : L) {
            if (cancel_requested()) { abort_super_batch(); return; }
            if (l.ffn == 2) {
                // front half of each chunk: pre-mixer residual + router (+ latent down projection)
                for (int c = 0; c < S; ++c) {
                    if (cancel_requested()) { abort_super_batch(); return; }
                    T = super_ct[c];
                    pos = pos0 + c * super_T;
                    d_streams = super_ch[c].streams;
                    d_latent = super_ch[c].latent;
                    d_topk_ids = super_ch[c].ids;
                    d_topk_wts = super_ch[c].wts;
                    xs.z = d_latent;
                    xs.y = super_ch[c].y;
                    err_mark("pre");
                    prof_begin_span(PT_MOE_ROUTER, 0);
                    nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, false, nullptr);
                    nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, T, NEXP, H, st);
                    nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
                    nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
                    prof_end_span(PT_MOE_ROUTER, 0);
                }
                if (cancel_requested()) { abort_super_batch(); return; }
                // one expert pass for the union of the chunks
                run_moe_super(l, S, super_ct);
                if (cancel_requested()) { abort_super_batch(); return; }
                // back half of each chunk: combine, mixer, routed tail, shared expert, wide write
                for (int c = 0; c < S; ++c) {
                    if (cancel_requested()) { abort_super_batch(); return; }
                    T = super_ct[c];
                    pos = pos0 + c * super_T;
                    d_streams = super_ch[c].streams;
                    d_latent = super_ch[c].latent;
                    d_topk_ids = super_ch[c].ids;
                    d_topk_wts = super_ch[c].wts;
                    xs.z = d_latent;
                    xs.y = super_ch[c].y;
                    prof_begin_span(PT_MOE_COMPUTE, 0);
                    ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
                    prof_end_span(PT_MOE_COMPUTE, 0);
                    err_mark("moe_experts");
                    mixer_body(l);
                    prof_begin_span(PT_SHARED_FFN, 0);
                    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
                    qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
                    qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out);
                    prof_end_span(PT_SHARED_FFN, 0);
                    prof_begin_span(PT_MOE_TAIL, 0);
                    nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
                    nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
                    prof_end_span(PT_MOE_TAIL, 0);
                    err_mark("moe_norm_up");
                    nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
                }
            } else {
                for (int c = 0; c < S; ++c) {
                    if (cancel_requested()) { abort_super_batch(); return; }
                    T = super_ct[c];
                    pos = pos0 + c * super_T;
                    d_streams = super_ch[c].streams;
                    d_latent = super_ch[c].latent;
                    d_topk_ids = super_ch[c].ids;
                    d_topk_wts = super_ch[c].wts;
                    xs.z = d_latent;
                    xs.y = super_ch[c].y;
                    run_layer(l);
                }
            }
        }
        for (int c = 0; c < S; ++c) {
            T = super_ct[c];
            prof_begin_span(PT_TRUNK_IO, 0);
            nc_wide_read_rmsnorm(super_ch[c].streams, readout, final_norm, super_final_h + (size_t)c * super_T * H, T, H, R, EPS, st, false, nullptr);
            prof_end_span(PT_TRUNK_IO, 0);
        }
        d_streams = super_orig_stream0;
        d_latent = super_orig_latent;
        xs.z = super_orig_latent;
        xs.y = super_orig_y;
        d_topk_ids = super_orig_ids;
        d_topk_wts = super_orig_wts;
        T = Tsup;
        pos = pos0 + Tsup;
        if (prof_active) { prof_end(T); prof_active = false; }
        return;
    }
    // T == 1 decode in FULL mode: the position-independent runs of layers (everything but the DSA layers, whose kernels take
    // the KV position as an argument) are captured once as CUDA graphs and replayed with one launch per run
    const bool graphs = use_graph && acfg.graphs && T <= acfg.graph_max_t && tier.full && (!peer || peer->use_direct(T)) && taps_dir.empty() && !prof;
    const int nl = (int)L.size();
    for (int i = 0; i < nl;) {
        if (graphs && L[(size_t)i].mixer != 2) {
            int j = i;
            while (j < nl && L[(size_t)j].mixer != 2) ++j;
            const uint64_t key = ((uint64_t)i * 1000 + (uint64_t)j) * 64 + (uint64_t)T;
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) run_layer(L[(size_t)k]);
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            CK(cudaGraphLaunch(ge, st));
            bi += j - i;
            i = j;
            continue;
        }
        run_layer(L[(size_t)i]);
        if (!taps_dir.empty() && pos == 0) {
            const int nt = std::min(T, 24);
            std::vector<float> h((size_t)nt * R * H);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), d_streams, h.size() * 4, cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/block_%02d.bin", taps_dir.c_str(), bi);
            FILE* f = std::fopen(fn, "wb");
            if (f) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
            if (L[(size_t)i].mixer == 2) {  // KV rows of the DSA layers (debug: elastic/offload vs plain KV)
                const Dsa& dd = L[(size_t)i].dsa;
                const struct { const void* p; int w; const char* n; size_t rb; } kvs[] = {
                    {dd.kc, ATT_HD, "k", (size_t)nc_kv_row_bytes(ATT_HD, kv_type)},
                    {dd.vc, ATT_HD, "v", (size_t)nc_kv_row_bytes(ATT_HD, kv_type)},
                    {dd.ikc, IDX_HD, "ik", (size_t)idx_key_row_bytes(idx_type)}};
                for (const auto& kv : kvs) {
                    std::vector<uint8_t> raw((size_t)nt * kv.rb);
                    std::vector<uint16_t> hk((size_t)nt * (size_t)kv.w);
                    if (kvoff.on && kv.n[0] != 'i') {  // full K/V history lives in pinned host RAM, not in the VRAM ring
                        const uint8_t* src = kv.n[0] == 'k' ? dd.h_k : dd.h_v;
                        std::memcpy(raw.data(), src, raw.size());
                    } else if (idx_offload && kv.n[0] == 'i') {  // full BF16 indexer keys live in pinned host RAM
                        std::memcpy(raw.data(), dd.h_ik, raw.size());
                    } else {
                        CK(cudaMemcpy(raw.data(), kv.p, raw.size(), cudaMemcpyDeviceToHost));
                    }
                    if (kv.rb == (size_t)kv.w * 2ull) std::memcpy(hk.data(), raw.data(), raw.size());
                    else unpack_q8_0_rows_host(raw.data(), nt, kv.w, hk);
                    std::snprintf(fn, sizeof fn, "%s/kv_%02d_%s.bin", taps_dir.c_str(), bi, kv.n);
                    FILE* g = std::fopen(fn, "wb");
                    if (g) { std::fwrite(hk.data(), 2, hk.size(), g); std::fclose(g); }
                }
            }
        }
        ++bi;
        cudaError_t e = cudaGetLastError();
#if defined(STRATA_USE_HIP)
        // hipBLASLt probes solutions it does not ship for the card ("Cannot find the function Cijk_...") and leaves hipErrorInvalidValue sticky in the
        // runtime; results are unaffected (checked by the golden run), so it is not a kernel failure. NCX_ERR_TRACE=1 names where it appears.
        if (e == cudaErrorInvalidValue) e = cudaSuccess;
#endif
        if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error after block %d (lid %d): %s\n", bi - 1, L[(size_t)i].lid, cudaGetErrorString(e)); std::exit(5); }
        ++i;
    }
    if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
    if (prof_active) prof_begin_span(PT_TRUNK_IO, 0);
    nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, false, nullptr);
    err_mark("lastnorm");
    if (prof_active) prof_end_span(PT_TRUNK_IO, 0);
    if (prof_active) { prof_end(T); prof_active = false; }
    pos += T;
    if (tl_on && T == 1 && !tl_ev.empty()) {
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamSynchronize(st2));
        double mix = 0, rt = 0, tot = 0, mx = 0;
        int nlay = 0;
        for (size_t li = 0; li < L.size(); ++li) {
            if (!tl_rec[li]) continue;
            tl_rec[li] = 0;
            float a = 0, b = 0, c = 0;
            CK(cudaEventElapsedTime(&a, tl_ev[li * 4 + 0], tl_ev[li * 4 + 1]));
            CK(cudaEventElapsedTime(&b, tl_ev[li * 4 + 0], tl_ev[li * 4 + 2]));
            CK(cudaEventElapsedTime(&c, tl_ev[li * 4 + 0], tl_ev[li * 4 + 3]));
            mix += a; rt += b; tot += c; mx += std::max(a, b); ++nlay;
        }
        tl_acc[0] += mix; tl_acc[1] += rt; tl_acc[2] += tot; tl_acc[3] += mx; ++tl_n;
        if (tl_n % 64 == 0) std::fprintf(stderr, "[tl] per token over %d overlapped layers (ms): mixer chain %.3f, routed chain %.3f, max of the two %.3f, fork->layer end %.3f; the routed chain is exposed by %.3f ms (max - mixer)\n", nlay, tl_acc[0] / tl_n, tl_acc[1] / tl_n, tl_acc[3] / tl_n, tl_acc[2] / tl_n, (tl_acc[3] - tl_acc[0]) / tl_n);
    }
    if (fwd_time && T == 1) {
        static double acc = 0, gacc = 0;
        static int n = 0;
        cudaEventRecord(eb, st);
        const double th1 = now_s();
        cudaEventSynchronize(eb);
        float ms = 0;
        cudaEventElapsedTime(&ms, ea, eb);
        acc += th1 - th_fwd0;
        gacc += ms;
        if (++n % 64 == 0) std::fprintf(stderr, "[fwd-time] host enqueue %.3f ms, GPU0 forward span %.3f ms per T=1 step (%d steps)\n", 1e3 * acc / n, gacc / n, n);
    }
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
    if (!calib_out.empty() && calib_trunk) {
        calib_dump_raw("lm_head_x.bin", d_final_h + (size_t)row0 * H, (size_t)n * H * 2, true, n);
    }
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
}

#include "ncx_serve.inc"
#include "ncx_tkbench.inc"
#include "ncx_peer_engine.inc"

// ---------------------------------------------------------------------------------------------
void top64(const float* row, int* ids, float* vals, float* lse) {
    static thread_local std::vector<int> idx;
    idx.resize(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::sort(idx.begin(), idx.begin() + 64, [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int i = 0; i < 64; ++i) { ids[i] = idx[i]; vals[i] = row[idx[i]]; }
    double m = vals[0], s = 0;
    for (int i = 0; i < VOCAB; ++i) s += std::exp((double)row[i] - m);
    *lse = (float)(m + std::log(s));
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), (unsigned)p.profile, p.size / 1073741824.0);
    for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

// Synthetic 1M-history indexer check: fill the last-position context, run BF16 and Q8_0 scoring + top-2048,
// and compare score accuracy / selection overlap. No model load and no long prefill.
int cmd_idxcheck(int ctx) {
    if (ctx < 4096) { std::fprintf(stderr, "idxcheck: --ctx must be >= 4096\n"); return 2; }
    CK(cudaSetDevice(0));
    const int H = IDX_HD, heads = IDX_HEADS;
    const size_t keys = (size_t)ctx;
    const size_t bf16_bytes = keys * H * 2;
    const size_t q8_bytes = keys * ((size_t)(H / 32) * 34);
    bf16* d_kbf = nullptr;
    uint8_t* d_kq8 = nullptr;
    float* d_s_bf = nullptr;
    float* d_s_q8 = nullptr;
    uint32_t* d_topk_scratch = nullptr;
    int32_t* d_top_bf = nullptr;
    int32_t* d_top_q8 = nullptr;
    bf16* d_q = nullptr;
    bf16* d_w = nullptr;
    CK(cudaMalloc(&d_kbf, bf16_bytes));
    CK(cudaMalloc(&d_kq8, q8_bytes));
    CK(cudaMalloc(&d_s_bf, keys * 4));
    CK(cudaMalloc(&d_s_q8, keys * 4));
    CK(cudaMalloc(&d_topk_scratch, (2052ull + keys) * 4));
    CK(cudaMalloc(&d_top_bf, (size_t)DSA_TOPK * 4));
    CK(cudaMalloc(&d_top_q8, (size_t)DSA_TOPK * 4));
    CK(cudaMalloc(&d_q, (size_t)heads * H * 2));
    CK(cudaMalloc(&d_w, (size_t)heads * 2));
    k_fill_idx_synth<<<256, 256>>>(d_kbf, (int64_t)keys * H, H);
    for (size_t p = 0; p < keys; p += 65536) {
        const int n = (int)std::min<size_t>(65536, keys - p);
        nc_idx_k_cache_append(d_kbf + p * H, d_kq8, (int)p, n, H, 0, NcKvType::Q8_0);
    }
    std::vector<uint16_t> hq((size_t)heads * H), hw((size_t)heads);
    for (size_t i = 0; i < hq.size(); ++i) {
        uint32_t h = (uint32_t)i * 2654435761u + 12345u;
        h ^= h >> 15; h *= 0x7feb352du; h ^= h >> 16;
        hq[i] = f2bf(((float)(h & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f);
    }
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f2bf(0.25f + 0.125f * (float)i);
    CK(cudaMemcpy(d_q, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    const int pos = ctx - 1;
    nc_dsa_indexer_topk(d_q, d_w, d_kbf, d_s_bf, d_top_bf, pos, 1, heads, H, DSA_TOPK, 0, d_topk_scratch,
                        false, false, NcKvType::BF16);
    nc_dsa_indexer_topk(d_q, d_w, d_kq8, d_s_q8, d_top_q8, pos, 1, heads, H, DSA_TOPK, 0, d_topk_scratch,
                        false, false, NcKvType::Q8_0);
    CK(cudaDeviceSynchronize());
    std::vector<float> sb(keys), sq(keys);
    std::vector<int32_t> tb(DSA_TOPK), tq(DSA_TOPK);
    CK(cudaMemcpy(sb.data(), d_s_bf, keys * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sq.data(), d_s_q8, keys * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tb.data(), d_top_bf, (size_t)DSA_TOPK * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tq.data(), d_top_q8, (size_t)DSA_TOPK * 4, cudaMemcpyDeviceToHost));
    double dot = 0.0, nb = 0.0, nq = 0.0, diff2 = 0.0;
    bool finite = true;
    for (size_t i = 0; i < keys; ++i) {
        finite = finite && std::isfinite(sb[i]) && std::isfinite(sq[i]);
        dot += (double)sb[i] * (double)sq[i];
        nb += (double)sb[i] * (double)sb[i];
        nq += (double)sq[i] * (double)sq[i];
        const double d = (double)sb[i] - (double)sq[i];
        diff2 += d * d;
    }
    std::vector<char> seen_bf(keys, 0), seen_q(keys, 0);
    int valid_bf = 0, unique_bf = 0, valid_q = 0, unique_q = 0, matched = 0;
    for (int i = 0; i < DSA_TOPK; ++i) {
        if (tb[i] < 0 || tb[i] >= ctx) continue;
        ++valid_bf;
        if (!seen_bf[(size_t)tb[i]]) { seen_bf[(size_t)tb[i]] = 1; ++unique_bf; }
    }
    for (int i = 0; i < DSA_TOPK; ++i) {
        if (tq[i] < 0 || tq[i] >= ctx) continue;
        ++valid_q;
        if (!seen_q[(size_t)tq[i]]) {
            seen_q[(size_t)tq[i]] = 1;
            ++unique_q;
            if (seen_bf[(size_t)tq[i]]) ++matched;
        }
    }
    const double cos = (nb > 0 && nq > 0) ? dot / std::sqrt(nb * nq) : 0.0;
    const double rel = nb > 0 ? std::sqrt(diff2 / nb) : 0.0;
    const double overlap = (double)matched / (double)DSA_TOPK;
    constexpr double kMinOverlap = 0.95;
    constexpr double kMaxRelL2 = 0.01;
    const bool ok = finite && valid_bf == DSA_TOPK && unique_bf == DSA_TOPK && valid_q == DSA_TOPK &&
                    unique_q == DSA_TOPK && overlap >= kMinOverlap && rel <= kMaxRelL2;
    std::printf("idxcheck: ctx=%d pos=%d top2048_overlap=%.6f (%d/%d, valid_bf=%d unique_bf=%d valid_q=%d unique_q=%d) "
                "score_cos=%.8f relL2=%.6f (need overlap>=%.2f, relL2<=%.2f) finite=%d %s\n",
                ctx, pos, overlap, matched, DSA_TOPK, valid_bf, unique_bf, valid_q, unique_q, cos, rel,
                kMinOverlap, kMaxRelL2, finite ? 1 : 0, ok ? "OK" : "FAIL");
    CK(cudaFree(d_kbf)); CK(cudaFree(d_kq8)); CK(cudaFree(d_s_bf)); CK(cudaFree(d_s_q8));
    CK(cudaFree(d_topk_scratch)); CK(cudaFree(d_top_bf)); CK(cudaFree(d_top_q8)); CK(cudaFree(d_q)); CK(cudaFree(d_w));
    return ok ? 0 : 1;
}

// Synthetic regression test for the packed S5_K/S6_K path (no pack file needed):
// independent host bit-unpack + dot reference against the GPU decoder and packed GEMV, M = 1..8,
// plus the xprep + FWHT128 route used by qlin.
int cmd_codeccheck() {
    CK(cudaSetDevice(0));
    const int N = 7, K = 512, nsb = N * K / 256;
    int bad = 0;
    for (int code : {ncx::C_S4_K, ncx::C_S5_K, ncx::C_S6_K}) {
        const int sb_bytes = (code == ncx::C_S4_K) ? 134 : (code == ncx::C_S5_K) ? 166 : 198;
        const size_t raw_bytes = (size_t)nsb * sb_bytes;
        std::vector<uint8_t> raw(raw_bytes);
        uint32_t seed = (code == ncx::C_S4_K) ? 0x55aa3311u : (code == ncx::C_S5_K) ? 0x12345678u : 0x9abcdef1u;
        auto next = [&]() { seed = seed * 1664525u + 1013904223u; return (uint8_t)(seed >> 24); };
        std::vector<float> wref((size_t)N * K);
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* p = raw.data() + (size_t)sb * sb_bytes;
            p[0] = 0x00; p[1] = 0x3C;  // FP16 D = 1.0
            p[2] = 255; p[3] = 180; p[4] = 73; p[5] = 21;
            for (int i = 6; i < sb_bytes; ++i) p[i] = next();
            float eff[4];
            for (int g = 0; g < 4; ++g) eff[g] = (float)p[2 + g] * (1.0f / 255.0f);
            for (int t = 0; t < 256; ++t) {
                const int lo = (p[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
                const int hi = (code == ncx::C_S4_K) ? 0
                             : (code == ncx::C_S5_K) ? ((p[134 + (t >> 3)] >> (t & 7)) & 1)
                                                     : ((p[134 + (t >> 2)] >> (2 * (t & 3))) & 3);
                const float off = (code == ncx::C_S4_K) ? 7.5f : (code == ncx::C_S5_K) ? 15.5f : 31.5f;
                const float q = (float)(lo | (hi << 4)) - off;
                wref[(size_t)sb * 256 + t] = q * eff[t >> 6];
            }
        }
        uint8_t* d_raw = nullptr;
        float* d_dec = nullptr;
        float* d_xh = nullptr;
        float* d_yf = nullptr;
        __nv_bfloat16* d_yb = nullptr;
        __nv_bfloat16* d_xb = nullptr;
        CK(cudaMalloc(&d_raw, raw_bytes));
        CK(cudaMalloc(&d_dec, (size_t)N * K * 4));
        CK(cudaMalloc(&d_xh, (size_t)8 * K * 4));
        CK(cudaMalloc(&d_yf, (size_t)8 * N * 4));
        CK(cudaMalloc(&d_yb, (size_t)8 * N * 2));
        CK(cudaMalloc(&d_xb, (size_t)8 * K * 2));
        CK(cudaMemcpy(d_raw, raw.data(), raw_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(code, d_raw, N, K, false, nullptr, d_dec, 0);
        CK(cudaStreamSynchronize(0));
        std::vector<float> dec((size_t)N * K);
        CK(cudaMemcpy(dec.data(), d_dec, dec.size() * 4, cudaMemcpyDeviceToHost));
        bool finite_vals = true;
        for (float v : dec) finite_vals = finite_vals && std::isfinite(v);
        double dnum = 0, dden = 0;
        for (size_t i = 0; i < dec.size(); ++i) {
            const double diff = (double)dec[i] - (double)wref[i];
            dnum += diff * diff; dden += (double)wref[i] * (double)wref[i];
        }
        const double decode_rel = std::sqrt(dnum / std::max(dden, 1e-30));

        std::vector<float> xh((size_t)8 * K);
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = std::sin((float)i * 0.17f + 0.3f);
        CK(cudaMemcpy(d_xh, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        double worst_f32 = 0, worst_bf16 = 0;
        std::vector<uint16_t> yb16((size_t)8 * N);
        for (int M = 1; M <= 8; ++M) {
            std::vector<float> ref((size_t)M * N, 0.f);
            for (int m = 0; m < M; ++m)
                for (int r = 0; r < N; ++r) {
                    double s = 0;
                    for (int c = 0; c < K; ++c) s += (double)wref[(size_t)r * K + c] * (double)xh[(size_t)m * K + c];
                    ref[(size_t)m * N + r] = (float)s;
                }
            ncx::launch_gemv_packed_f32(code, d_raw, d_xh, M, N, K, d_yf, 0);
            ncx::launch_gemv_packed_bf16(code, d_raw, d_xh, M, N, K, d_yb, 0);
            CK(cudaStreamSynchronize(0));
            std::vector<float> yf((size_t)M * N);
            CK(cudaMemcpy(yf.data(), d_yf, yf.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yb16.data(), d_yb, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
            double nf = 0, df = 0, nb = 0, db = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double yfi = (double)yf[i];
                const double ybi = (double)bf2f_host(yb16[i]);
                if (!std::isfinite(yfi) || !std::isfinite(ybi)) finite_vals = false;
                const double dfv = yfi - (double)ref[i];
                const double dbv = ybi - (double)ref[i];
                nf += dfv * dfv; df += (double)ref[i] * (double)ref[i];
                nb += dbv * dbv; db += (double)ref[i] * (double)ref[i];
            }
            const double rel_f32 = std::sqrt(nf / std::max(df, 1e-30));
            const double rel_bf16 = std::sqrt(nb / std::max(db, 1e-30));
            if (!std::isfinite(rel_f32) || !std::isfinite(rel_bf16)) finite_vals = false;
            worst_f32 = std::max(worst_f32, rel_f32);
            worst_bf16 = std::max(worst_bf16, rel_bf16);
        }

        // xprep + FWHT128 route (qlin): bf16 x -> launch_xprep(fwht=true) -> packed GEMV f32.
        const int M = 3;
        std::vector<uint16_t> xb16((size_t)M * K);
        for (size_t i = 0; i < xb16.size(); ++i) xb16[i] = f2bf(0.4f * std::sin((float)i * 0.23f + 0.1f));
        std::vector<float> xref((size_t)M * K);
        for (size_t i = 0; i < xb16.size(); ++i) xref[i] = bf2f_host(xb16[i]);
        for (int m = 0; m < M; ++m)
            for (int cb = 0; cb < K; cb += 128)
                for (int len = 1; len < 128; len <<= 1)
                    for (int i = 0; i < 128; i += 2 * len)
                        for (int j = 0; j < len; ++j) {
                            float u = xref[(size_t)m * K + cb + i + j], v = xref[(size_t)m * K + cb + i + j + len];
                            xref[(size_t)m * K + cb + i + j] = u + v;
                            xref[(size_t)m * K + cb + i + j + len] = u - v;
                        }
        for (float& v : xref) v *= 0.08838834764831845f;
        CK(cudaMemcpy(d_xb, xb16.data(), xb16.size() * 2, cudaMemcpyHostToDevice));
        ncx::launch_xprep(d_xb, M, K, true, d_xh, 0);
        ncx::launch_gemv_packed_f32(code, d_raw, d_xh, M, N, K, d_yf, 0);
        CK(cudaStreamSynchronize(0));
        std::vector<float> yf((size_t)M * N);
        CK(cudaMemcpy(yf.data(), d_yf, yf.size() * 4, cudaMemcpyDeviceToHost));
        for (float v : yf) finite_vals = finite_vals && std::isfinite(v);
        double nfw = 0, dfw = 0;
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < N; ++r) {
                double s = 0;
                for (int c = 0; c < K; ++c) s += (double)wref[(size_t)r * K + c] * (double)xref[(size_t)m * K + c];
                const double diff = (double)yf[(size_t)m * N + r] - s;
                nfw += diff * diff; dfw += s * s;
            }
        const double fwht_rel = std::sqrt(nfw / std::max(dfw, 1e-30));
        if (!std::isfinite(fwht_rel)) finite_vals = false;
        const bool ok = finite_vals && decode_rel < 1e-6 && worst_f32 < 1e-4 && worst_bf16 < 1e-2 && fwht_rel < 1e-4;
        std::printf("code=%s finite=%d decode_rel=%.3e gemv_f32=%.3e gemv_bf16=%.3e xprep_fwht_f32=%.3e %s\n",
                    code == ncx::C_S4_K ? "S4_K" : (code == ncx::C_S5_K ? "S5_K" : "S6_K"),
                    finite_vals ? 1 : 0, decode_rel, worst_f32, worst_bf16, fwht_rel, ok ? "OK" : "FAIL");
        if (!ok) ++bad;
        cudaFree(d_raw); cudaFree(d_dec); cudaFree(d_xh); cudaFree(d_yf); cudaFree(d_yb); cudaFree(d_xb);
    }
    {
        const int R2 = 3, K2 = 512;
        std::vector<uint16_t> wb((size_t)R2 * K2);
        for (size_t i = 0; i < wb.size(); ++i) wb[i] = f2bf(0.37f * std::sin((float)i * 0.13f + 0.2f));
        uint8_t* d_in = nullptr;
        __nv_bfloat16* d_out = nullptr;
        CK(cudaMalloc(&d_in, wb.size() * 2));
        CK(cudaMalloc(&d_out, wb.size() * 2));
        CK(cudaMemcpy(d_in, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
        ncx::launch_decode_bf16(ncx::C_BF16, d_in, R2, K2, false, nullptr, d_out, 0);
        CK(cudaStreamSynchronize(0));
        std::vector<uint16_t> got(wb.size());
        CK(cudaMemcpy(got.data(), d_out, wb.size() * 2, cudaMemcpyDeviceToHost));
        int mismatches = 0;
        for (size_t i = 0; i < wb.size(); ++i) mismatches += (got[i] != wb[i]);
        const int T2 = 3, d0 = 7, d1 = 5, d2 = 3, d3 = 4, dt = d0 + d1 + d2 + d3;
        std::vector<uint16_t> fused((size_t)T2 * dt);
        for (size_t i = 0; i < fused.size(); ++i) fused[i] = f2bf((float)((int)(i % 97) - 48) * 0.03125f);
        uint16_t* d_fused = nullptr;
        uint16_t *d_o0 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_o3 = nullptr;
        CK(cudaMalloc(&d_fused, fused.size() * 2));
        CK(cudaMalloc(&d_o0, (size_t)T2 * d0 * 2));
        CK(cudaMalloc(&d_o1, (size_t)T2 * d1 * 2));
        CK(cudaMalloc(&d_o2, (size_t)T2 * d2 * 2));
        CK(cudaMalloc(&d_o3, (size_t)T2 * d3 * 2));
        CK(cudaMemcpy(d_fused, fused.data(), fused.size() * 2, cudaMemcpyHostToDevice));
        nc_split_4_bf16((const __nv_bfloat16*)d_fused, (__nv_bfloat16*)d_o0, d0, (__nv_bfloat16*)d_o1, d1,
                        (__nv_bfloat16*)d_o2, d2, (__nv_bfloat16*)d_o3, d3, T2, 0);
        CK(cudaStreamSynchronize(0));
        std::vector<uint16_t> o0((size_t)T2 * d0), o1((size_t)T2 * d1), o2((size_t)T2 * d2), o3((size_t)T2 * d3);
        CK(cudaMemcpy(o0.data(), d_o0, o0.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_o1, o1.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o2.data(), d_o2, o2.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o3.data(), d_o3, o3.size() * 2, cudaMemcpyDeviceToHost));
        int split_bad = 0;
        for (int t = 0; t < T2; ++t) {
            for (int c = 0; c < d0; ++c) split_bad += (o0[(size_t)t * d0 + c] != fused[(size_t)t * dt + c]);
            for (int c = 0; c < d1; ++c) split_bad += (o1[(size_t)t * d1 + c] != fused[(size_t)t * dt + d0 + c]);
            for (int c = 0; c < d2; ++c) split_bad += (o2[(size_t)t * d2 + c] != fused[(size_t)t * dt + d0 + d1 + c]);
            for (int c = 0; c < d3; ++c) split_bad += (o3[(size_t)t * d3 + c] != fused[(size_t)t * dt + d0 + d1 + d2 + c]);
        }
        const bool bf_ok = mismatches == 0 && split_bad == 0;
        std::printf("code=BF16 decode_mismatches=%d split4_mismatches=%d %s\n", mismatches, split_bad, bf_ok ? "OK" : "FAIL");
        if (!bf_ok) ++bad;
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_fused); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o3);
    }
    // Permanent regression test for MXFP4_R1D2: geometry checks, GPU SWAR unpack bit-exactness,
    // and sentinel-guard verification that unpacking into a gpu_slab_bytes(x) slot never overwrites its neighbor.
    {
        const bool geom_ok = ncx::matrix_bytes(ncx::C_MXFP4_R1D2, 4096, 768) == kW1R1d2W2Off &&
                             ncx::matrix_bytes(ncx::C_MXFP4_R1D2, 768, 4096) == 0;
        const size_t w2b = 12288u * 102u;
        const size_t gpu_sz = kW1MxBytes + w2b;
        const size_t guard_sz = 65536u;
        std::vector<uint8_t> orig_sc(4096u * 24u), got_sc(4096u * 24u), guard(guard_sz);
        std::vector<uint64_t> packed(4096u);
        for (int r = 0; r < 4096; ++r) {
            const uint8_t base = (uint8_t)(120 + (r & 7));
            uint64_t w = base;
            for (int c = 0; c < 24; ++c) {
                const uint8_t d = (uint8_t)((r * 7 + c * 3) & 3);
                orig_sc[(size_t)r * 24 + c] = (uint8_t)(base + d);
                w |= ((uint64_t)d) << (8 + c * 2);
            }
            packed[(size_t)r] = w;
        }
        uint8_t* d_slot = nullptr;
        uint64_t* d_stage = nullptr;
        CK(cudaMalloc(&d_slot, gpu_sz + guard_sz));
        CK(cudaMalloc(&d_stage, kW1R1d2Bytes));
        CK(cudaMemset(d_slot, 0xA5, gpu_sz + guard_sz));
        CK(cudaMemcpy(d_stage, packed.data(), kW1R1d2Bytes, cudaMemcpyHostToDevice));
        ncx::launch_unpack_w1_r1d2_u64(d_stage, reinterpret_cast<uint64_t*>(d_slot + kW1MxData), 4096, 0);
        CK(cudaStreamSynchronize(0));
        CK(cudaMemcpy(got_sc.data(), d_slot + kW1MxData, got_sc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(guard.data(), d_slot + gpu_sz, guard_sz, cudaMemcpyDeviceToHost));
        int sc_bad = 0, guard_bad = 0;
        for (size_t i = 0; i < orig_sc.size(); ++i) sc_bad += (orig_sc[i] != got_sc[i]);
        for (size_t i = 0; i < guard_sz; ++i) guard_bad += (guard[i] != 0xA5u);
        const bool r1d2_ok = geom_ok && sc_bad == 0 && guard_bad == 0;
        std::printf("code=MXFP4_R1D2 geom=%d scale_mismatches=%d guard_mismatches=%d %s\n",
                    geom_ok ? 1 : 0, sc_bad, guard_bad, r1d2_ok ? "OK" : "FAIL");
        if (!r1d2_ok) ++bad;
        cudaFree(d_slot);
        cudaFree(d_stage);
    }
    // Permanent regression test for MXFP4_W2_R1D2: geometry + slot size, GPU unpack bit-exactness
    // for weights and scales, n_exc > 0, and 0xA5 guard beyond the 204-page MX/MX slot.
    {
        const uint32_t R = 768, C = 128;
        const size_t w2_data_b = (size_t)R * (C * 16), w2_sc_b = (size_t)R * C;
        std::vector<uint8_t> w2data(w2_data_b), sc(w2_sc_b), got_sc(w2_sc_b), got_w2(w2_data_b), guard(65536);
        for (size_t i = 0; i < w2data.size(); ++i) w2data[i] = (uint8_t)(i * 73u + 11u);
        for (uint32_t r = 0; r < R; ++r) {
            const int base = 120 + (int)(r % 9u);
            for (uint32_t c = 0; c < C; ++c) {
                uint8_t v = (uint8_t)(base + ((r * 3u + c * 5u) % 3u));
                if ((r % 64u) == 0u && (c % 32u) == 0u) v = 250;
                if (r == R - 1 && c == C - 1) v = 255;
                sc[(size_t)r * C + c] = v;
            }
        }
        std::vector<uint8_t> bases(R), deltas((size_t)R * 32u, 0);
        std::vector<uint32_t> exc;
        for (uint32_t r = 0; r < R; ++r) {
            uint8_t lo = 255;
            for (uint32_t c = 0; c < C; ++c) lo = std::min(lo, sc[(size_t)r * C + c]);
            bases[r] = lo;
            uint8_t codes[C];
            for (uint32_t c = 0; c < C; ++c) {
                const uint8_t s = sc[(size_t)r * C + c];
                const int d = (int)s - (int)lo;
                if (d > 2) {
                    codes[c] = 3;
                    exc.push_back(((r * C + c) << 8) | s);
                } else {
                    codes[c] = (uint8_t)d;
                }
            }
            for (uint32_t b = 0; b < 32; ++b) {
                const uint8_t* q = codes + 4 * b;
                deltas[(size_t)r * 32 + b] = (uint8_t)(q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6));
            }
        }
        const uint32_t n_exc = (uint32_t)exc.size();
        std::vector<uint8_t> blob(kW2R1d2FixedBytes + 4u * n_exc);
        std::memcpy(blob.data(), &n_exc, 4);
        std::memcpy(blob.data() + 4, bases.data(), R);
        std::memcpy(blob.data() + 4 + R, deltas.data(), deltas.size());
        std::memcpy(blob.data() + kW2R1d2FixedBytes, exc.data(), (size_t)n_exc * 4);
        const size_t slot_sz = (size_t)kW1MxBytes + kW2MxBytes;
        const size_t guard_sz = guard.size();
        bool geom_ok = ncx::matrix_bytes(ncx::C_MXFP4_W2_R1D2, 4096, 768) == 0 &&
                       ncx::matrix_bytes(ncx::C_MXFP4_W2_R1D2, 768, 4096) == 0;
        ncx::Expert xe{};
        xe.c1 = (uint8_t)ncx::C_MXFP4_R1D2;
        xe.c2 = (uint8_t)ncx::C_MXFP4_W2_R1D2;
        xe.w2off = kW1R1d2W2Off;
        xe.bytes = (uint32_t)((kW1R1d2W2Off + w2_data_b + blob.size() + 16383u) & ~(size_t)16383u);
        geom_ok = geom_ok && gpu_slab_bytes(xe) == slot_sz;
        uint8_t* d_slot = nullptr;
        uint8_t* d_blob = nullptr;
        CK(cudaMalloc(&d_slot, slot_sz + guard_sz));
        CK(cudaMalloc(&d_blob, blob.size()));
        CK(cudaMemset(d_slot, 0xA5, slot_sz + guard_sz));
        CK(cudaMemcpy(d_slot + kW1MxBytes, w2data.data(), w2_data_b, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        ncx::launch_unpack_w2_r1d2_scales(d_blob, d_slot + kW1MxBytes + kW2MxData, 0);
        CK(cudaStreamSynchronize(0));
        CK(cudaMemcpy(got_sc.data(), d_slot + kW1MxBytes + kW2MxData, w2_sc_b, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_w2.data(), d_slot + kW1MxBytes, w2_data_b, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(guard.data(), d_slot + slot_sz, guard_sz, cudaMemcpyDeviceToHost));
        int sc_bad = 0, w_bad = 0, guard_bad = 0;
        for (size_t i = 0; i < w2_sc_b; ++i) sc_bad += (sc[i] != got_sc[i]);
        for (size_t i = 0; i < w2_data_b; ++i) w_bad += (w2data[i] != got_w2[i]);
        for (size_t i = 0; i < guard_sz; ++i) guard_bad += (guard[i] != 0xA5u);
        const bool w2_ok = geom_ok && n_exc > 0 && sc_bad == 0 && w_bad == 0 && guard_bad == 0;
        std::printf("code=MXFP4_W2_R1D2 geom=%d n_exc=%u scale_mismatches=%d weight_mismatches=%d guard_mismatches=%d %s\n",
                    geom_ok ? 1 : 0, n_exc, sc_bad, w_bad, guard_bad, w2_ok ? "OK" : "FAIL");
        if (!w2_ok) ++bad;
        cudaFree(d_slot);
        cudaFree(d_blob);
    }
    std::printf("codeccheck: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int cmd_s5check(const std::string& model) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CK(cudaSetDevice(0));
    uint8_t* d_e8p = nullptr;
    CK(cudaMalloc(&d_e8p, 2048));
    if (pk.have_e8p) CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    if (pk.s5.empty()) { std::printf("no Section 5 records\n"); return 1; }
    const float* x = (const float*)(pk.s5_blob + pk.s5_x_off);
    int bad = 0;
    for (auto& r : pk.s5) {
        const int n = r.n_elems;
        uint8_t* d_enc = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_enc, r.enc_bytes));
        CK(cudaMalloc(&d_out, (size_t)n * 4));
        CK(cudaMemcpy(d_enc, pk.s5_blob + r.enc_off, r.enc_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(r.code_id, d_enc, 1, n, false, d_e8p, d_out, 0);
        std::vector<float> dec((size_t)n);
        CK(cudaMemcpy(dec.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const uint16_t* ref16 = (const uint16_t*)(pk.s5_blob + r.dec_off);
        double maxd = 0, maxref = 0;
        for (int i = 0; i < n; ++i) {
            // fp16 -> float
            uint16_t h = ref16[i];
            uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
            if (e == 0) { float f = std::ldexp((float)m, -24); std::memcpy(&bits, &f, 4); bits |= sgn; }
            else bits = sgn | ((e + 112) << 23) | (m << 13);
            float rf;
            std::memcpy(&rf, &bits, 4);
            maxd = std::max(maxd, (double)std::fabs(rf - dec[(size_t)i]));
            maxref = std::max(maxref, (double)std::fabs(rf));
        }
        double dot = 0, doth = 0;
        std::vector<float> xh(x, x + n);
        for (int cb2 = 0; cb2 < n; cb2 += 128) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        float u = xh[cb2 + i + j], v = xh[cb2 + i + j + len];
                        xh[cb2 + i + j] = u + v;
                        xh[cb2 + i + j + len] = u - v;
                    }
            for (int i = 0; i < 128; ++i) xh[cb2 + i] *= 0.08838834764831845f;
        }
        for (int i = 0; i < n; ++i) { dot += (double)dec[(size_t)i] * x[i]; doth += (double)dec[(size_t)i] * xh[(size_t)i]; }
        const bool ok = maxd <= 2e-3 * std::max(1.0, maxref) && std::fabs(dot - r.dot_f32) < 5e-3 && std::fabs(doth - r.dot_fwht) < 5e-3;
        std::printf("%-7s code=%d n=%d max|dec-ref16|=%.3e (max|ref|=%.3f) dot=%.5f (want %.5f) dot_fwht=%.5f (want %.5f) %s\n", r.code.c_str(),
                    r.code_id, n, maxd, maxref, dot, r.dot_f32, doth, r.dot_fwht, ok ? "OK" : "MISMATCH");
        if (!ok) ++bad;
        cudaFree(d_enc);
        cudaFree(d_out);
    }
    std::printf("s5check: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

#if defined(STRATA_USE_HIP)
__global__ void k_vmm_fill(uint32_t* p, size_t n, uint32_t tag) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = tag ^ (uint32_t)(i * 2654435761u);
}
static int ncx_vmmtest() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t bytes = 2u << 20;
    constexpr int NB = 6;
    ncx::ElasticBuf eb[NB];
    for (int i = 0; i < NB; ++i) {
        if (!eb[i].reserve(0, bytes) || !eb[i].ensure(bytes)) { std::printf("buffer %d: reserve/ensure failed\n", i); return 1; }
        std::printf("buffer %d base %p\n", i, (void*)eb[i].base());
    }
    std::printf("mapped; launching fill kernels\n");
    for (int i = 0; i < NB; ++i) k_vmm_fill<<<256, 256>>>((uint32_t*)eb[i].base(), bytes / 4, 0x1000u * (i + 1));
    CK(cudaDeviceSynchronize());
    std::printf("kernels done\n");
    int bad = 0;
    for (int i = 0; i < NB; ++i) {
        std::vector<uint32_t> h(bytes / 4);
        CK(cudaMemcpy(h.data(), eb[i].base(), bytes, cudaMemcpyDeviceToHost));
        size_t nbad = 0;
        for (size_t k = 0; k < h.size(); ++k) if (h[k] != ((0x1000u * (i + 1)) ^ (uint32_t)(k * 2654435761u))) ++nbad;
        std::printf("buffer %d: %zu of %zu words wrong after kernel fill + D2H copy\n", i, nbad, h.size());
        bad += nbad != 0;
    }
    uint32_t* pa = nullptr;
    CK(cudaMalloc(&pa, bytes));
    k_vmm_fill<<<256, 256>>>(pa, bytes / 4, 0x77u);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(bytes / 4);
    CK(cudaMemcpy(h.data(), pa, bytes, cudaMemcpyDeviceToHost));
    size_t nbad = 0;
    for (size_t k = 0; k < h.size(); ++k) if (h[k] != (0x77u ^ (uint32_t)(k * 2654435761u))) ++nbad;
    std::printf("plain cudaMalloc: %zu wrong\n", nbad);
    std::printf(bad ? "VMMTEST FAIL\n" : "VMMTEST OK\n");
    return bad;
}
#endif

#include "ncx_pptest.inc"

static void print_ncx_help(FILE* fp) {
    std::fprintf(fp,
        "ncx %s - NemoChonk .strata runtime\n"
        "\n"
        "Usage:\n"
        "  ncx <command> [options]\n"
        "  ncx --help | -h | help\n"
        "  ncx --version | -v\n"
        "\n"
        "Commands:\n"
        "  serve       Run line-protocol server on stdin/stdout (also --serve)\n"
        "  plan        Print VRAM/RAM allocation plan JSON\n"
        "  info        Print pack metadata (also --info FILE [--kv])\n"
        "  run         Run single prompt (--ids ... --gen N)\n"
        "  golden      Dump golden logits/top-k (--prompts FILE --out FILE [--full-logits-out FILE])\n"
        "  dumptaps    Dump intermediate layer taps (--taps DIR)\n"
        "  calib       Dump calibration activations (--calib-trunk --calib-layers ...)\n"
        "  s5check     Verify Section 5 golden codec vectors in a pack\n"
        "  codeccheck  Run codec decoder/GEMV self-test (no model)\n"
        "  idxcheck    Run DSA indexer top-k check\n"
        "  pptest      Run INT8 MMA trunk prefill test (no model)\n"
        "  gbench      Run trunk GEMV microbench (no model)\n"
        "\n"
        "Common options:\n"
        "  --model PACK              Path to .strata pack\n"
        "  --ctx N                   Context window in tokens (default: 8192)\n"
        "  --tmax N                  Max prefill chunk (default: 512 on <10 GiB GPUs)\n"
        "  --cpu-experts N           CPU expert worker threads (default: auto)\n"
        "  --vram-gib X              Cap usable VRAM in GiB\n"
        "  --vram-reserve-mib X      Reserved VRAM headroom in MiB (default: 64)\n"
        "  --ram-gib X               Override host RAM budget in GiB\n"
        "  --gpu-actual              plan: probe actual free VRAM on GPU 0\n"
        "  --gpu-total-gib X         plan: assume GPU total VRAM in GiB\n"
        "  --taps golden|tkbench     plan: include golden or tkbench buffers\n"
        "\n"
        "Serve / prefix-cache options:\n"
        "  --prefix-cache 0|1        Enable prefix cache (default: 1)\n"
        "  --max-ckpts N             Max live checkpoints (default: 12)\n"
        "  --ckpt-every N            Checkpoint stride in tokens (default: 4096)\n"
        "  --ckpt-root-min N         Min tokens before root checkpoint (default: 2048)\n"
        "  --park-mib N              RAM budget for parked conversations, 0=off (default: 2048)\n"
        "  --park-min-tokens N       Min tokens before parking (default: 1024)\n"
        "\n"
        "Key environment variables:\n"
        "  NCX_KV_OFFLOAD=0|1        Keep KV history in pinned RAM (default: 0; required for parking)\n"
        "  NCX_KV_TYPE=bf16|q8_0     Offloaded KV precision (default: bf16; q8_0 needs offload=1)\n"
        "  NCX_IDX_TYPE=bf16|q8_0    DSA indexer key precision (default: bf16)\n"
        "  NCX_IDX_OFFLOAD=0|1       BF16 indexer RAM+VRAM ring offload (default: 0)\n"
        "  NCX_KV_CACHE_TOKENS=N     VRAM ring tokens for KV offload (default: 512)\n"
        "  NCX_IDX_CACHE_TOKENS=N    VRAM ring tokens for indexer offload (default: 512)\n"
        "  NCX_CPU_EXPERTS=N         Override CPU expert thread count (0=GPU-only)\n"
        "  NCX_ELASTIC_KV=0|1        VMM elastic KV arena (default: 0)\n"
        "  NCX_PLAN_DETAIL=1         Include detailed buffer map in plan JSON\n",
        NCX_VERSION);
}

int main(int argc, char** argv) {
    if (argc < 2) { print_ncx_help(stderr); return 1; }
    {
        const std::string a1 = argv[1];
        if (a1 == "--help" || a1 == "-h" || a1 == "help") { print_ncx_help(stdout); return 0; }
    }
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    int ckpt_every_arg = 4096, ckpt_root_min_arg = 2048;
    int park_mib_arg = 2048, park_min_tokens_arg = 1024;
    // strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
    if (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v") {
#if defined(STRATA_USE_HIP)
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, HIP)\n", NCX_VERSION);
#else
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, CUDA)\n", NCX_VERSION);
#endif
        return 0;
    }
    int arg_start = 2;
    std::string cmd = argv[1];
    if (cmd.rfind("--", 0) == 0) {
        arg_start = 1;
        cmd = "";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--serve") cmd = "serve";
            else if (std::string(argv[i]) == "--info" && cmd.empty()) cmd = "info";
        }
        if (cmd.empty()) { std::fprintf(stderr, "ncx: no command (use serve / --serve, --info FILE, --version)\n"); return 1; }
    }
    if (cmd == "pptest") return cmd_pptest();  // sp-pp-trunk: INT8 MMA trunk prefill GEMM unit test (no model)
    if (cmd == "codeccheck") return cmd_codeccheck();  // packed S5_K/S6_K decoder + GEMV regression test (no model)
    if (cmd == "gbench") return ncx::gemv_bench_main();  // trunk GEMV microbench (no model)
#if defined(STRATA_USE_HIP)
    if (cmd == "vmmtest") return ncx_vmmtest();  // elastic KV buffers: independence + kernel write / read-back
#endif
    std::string model, ids_s, prompts, out, taps, teacher_dir, calib_layers_s, full_logits_out;
    bool info_kv = false, calib_trunk_flag = false;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0, calib_max_trunk_rows = 4096;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
    bool gpu_actual = false;
    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--model" || a == "--info") model = nx();
        else if (a == "--kv") info_kv = true;
        else if (a == "--ids") ids_s = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") out = nx();
        else if (a == "--full-logits-out") full_logits_out = nx();
        else if (a == "--teacher-dir") teacher_dir = nx();
        else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(nx().c_str());
        else if (a == "--prefix-cache") prefix_cache_arg = std::atoi(nx().c_str());
        else if (a == "--max-ckpts") max_ckpts_arg = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--ckpt-every" || a == "--ckpt-root-min" || a == "--park-mib" || a == "--park-min-tokens") {
            int* dst = a == "--ckpt-every" ? &ckpt_every_arg
                     : a == "--ckpt-root-min" ? &ckpt_root_min_arg
                     : a == "--park-mib" ? &park_mib_arg : &park_min_tokens_arg;
            if (!ncx_parse_nonnegative_int(nx(), *dst)) {
                std::fprintf(stderr, "ncx: %s must be a non-negative integer\n", a.c_str());
                return 2;
            }
        }
        else if (a == "--taps") taps = nx();
        else if (a == "--calib-trunk") calib_trunk_flag = true;
        else if (a == "--calib-layers") calib_layers_s = nx();
        else if (a == "--calib-max-trunk-rows") calib_max_trunk_rows = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx" || a == "--tmax") {
            if (!ncx_parse_positive_int(nx(), a == "--ctx" ? ctx : tmax)) {
                std::fprintf(stderr, "ncx: %s must be a positive integer\n", a.c_str());
                return 2;
            }
        }
        else if (a == "--vram-gib") {
            if (!ncx_parse_positive_finite(nx(), vram_cap)) {
                std::fprintf(stderr, "ncx: --vram-gib must be a positive finite number\n");
                return 2;
            }
        }
        else if (a == "--gpu-total-gib") {
            if (!ncx_parse_positive_finite(nx(), plan_total)) {
                std::fprintf(stderr, "ncx: --gpu-total-gib must be a positive finite number\n");
                return 2;
            }
        }
        else if (a == "--gpu-actual") gpu_actual = true;
        else if (a == "--ram-gib") {
            if (!ncx_parse_positive_finite(nx(), ram_gib_arg)) {
                std::fprintf(stderr, "ncx: --ram-gib must be a positive finite number\n");
                return 2;
            }
        }
        else if (a == "--vram-reserve-mib") {
            if (!ncx_parse_double_strict(nx(), g_vram_reserve_mib)) {
                std::fprintf(stderr, "ncx: --vram-reserve-mib must be a finite number\n");
                return 2;
            }
        }
        else if (a == "--peer-device") peer_dev_arg = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_dev_arg = -2;
        else if (a == "--peer-staged") peer_staged_arg = true;
        else if (a == "--peer-share0") {
            if (!ncx_parse_positive_finite(nx(), peer_share0_arg) || peer_share0_arg >= 1.0) {
                std::fprintf(stderr, "ncx: --peer-share0 must be strictly between 0 and 1\n");
                return 2;
            }
        }
        else if (a == "--vram-gib1") {
            if (!ncx_parse_positive_finite(nx(), vram_cap1)) {
                std::fprintf(stderr, "ncx: --vram-gib1 must be a positive finite number\n");
                return 2;
            }
        }
        else if (a == "--serve") {}
        else { std::fprintf(stderr, "ncx: unknown option '%s'\n", a.c_str()); return 2; }
    }
    if (peer_dev_arg == -2) {  // --peer-auto: the next visible CUDA device (the primary is the first one CUDA lists = the fastest)
        int nd = 0;
        cudaGetDeviceCount(&nd);
        peer_dev_arg = nd >= 2 ? 1 : -1;
    }
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; if (!std::getenv("NCX_TMAX") && ai0.vram_bytes < (size_t)10 << 30) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "idxcheck") return cmd_idxcheck(ctx);
    if (cmd == "info") return cmd_info(model, info_kv);
    if (cmd == "plan") {
        if (gpu_actual && plan_total > 0) {
            std::fprintf(stderr, "ncx: --gpu-actual and --gpu-total-gib are mutually exclusive\n");
            return 2;
        }
        Engine pe;
        std::string err;
        pe.max_ctx = ctx;
        pe.Tmax = tmax;
        pe.want_golden = (taps == "golden");
        pe.want_tkbench = (taps == "tkbench");
        pe.ram_gib = ram_gib_arg;
        pe.vram_cap_gib = vram_cap;
        pe.park_mib = prefix_cache_arg != 0 ? std::max(park_mib_arg, 0) : 0;
        pe.serve_max_ckpts = prefix_cache_arg != 0 ? max_ckpts_arg : 0;
        pe.cpu_threads = cpu_experts_arg;
        if (!pe.resolve_kv_offload(err)) { std::fprintf(stderr, "ncx: %s\n", err.c_str()); return 2; }
        if (!pe.pack.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        Engine::Plan p;
        if (gpu_actual) {
            if (!pe.init_runtime(err)) { std::fprintf(stderr, "init runtime: %s\n", err.c_str()); return 1; }
            p = pe.plan_actual();
        } else {
            ncx::arch_apply_env(pe.acfg);
            if (g_vram_reserve_mib >= 0) pe.acfg.reserve_gib = g_vram_reserve_mib / 1024.0;
            const double total_gib = plan_total > 0 ? plan_total : 94.97;
            p = pe.plan(total_gib, vram_cap);
        }
        if (!p.ok) {
            std::printf("{\"ok\":false,\"error\":\"%s\"}\n", p.error.c_str());
            return 1;
        }
        const double ram_committed = ((double)p.host.mandatory + (double)p.ram_pinned_bytes + (double)p.ram_pageable_bytes) / kGiB;
        std::string plan_extra;
        if (std::getenv("NCX_PLAN_DETAIL")) {
            char eb[256];
            const int ndsa_plan = pe.count_dsa_layers();
            const uint64_t idx_cache = pe.idx_offload
                ? idx_offload_vram_bytes_for(ndsa_plan, pe.idx_cache_tokens, pe.idx_type)
                : (uint64_t)ndsa_plan * (uint64_t)pe.max_ctx * idx_key_row_bytes(pe.idx_type);
            const uint64_t idx_host = pe.idx_offload ? idx_offload_host_bytes_for(ndsa_plan, pe.max_ctx, pe.idx_type) : 0;
            const int max_super_s = p.full ? 0 : plan_max_super_s(pe.pack, p.nhot, p.nslots - p.nhot, tmax);
            std::snprintf(eb, sizeof eb, ",\"pool_hot_slots\":%d,\"pool_scratch_slots\":%d,\"max_super_s\":%d,\"slot_bytes\":%llu,\"idx_cache_bytes\":%llu,\"idx_cache_mib\":%.3f,\"idx_host_bytes\":%llu,\"idx_host_mib\":%.3f,\"idx_offload\":%s",
                          p.nhot, p.nslots - p.nhot, max_super_s, (unsigned long long)p.max_slab,
                          (unsigned long long)idx_cache, (double)idx_cache / 1048576.0,
                          (unsigned long long)idx_host, (double)idx_host / 1048576.0, pe.idx_offload ? "true" : "false");
            plan_extra = eb;
            plan_extra += p.detail_json;
        }
        std::printf("{\"mode\":\"%s\",\"service_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"scratch_gib\":%.3f,\"allocator_gib\":%.3f,\"pinned_gib\":%.3f,"
                    "\"experts_gib\":%.3f,\"experts_bytes\":%llu,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_used_gib\":%.3f,\"planned_start_vram_gib\":%.3f,"
                    "\"free_after_gib\":%.3f,\"reserve_gib\":%.3f,\"headroom_gib\":%.3f,\"runtime_headroom_gib\":%.3f,\"budget_gib\":%.2f,"
                    "\"ram_available_gib\":%.3f,\"ram_reserve_gib\":%.3f,\"ram_budget_gib\":%.3f,\"ram_mandatory_gib\":%.3f,"
                    "\"ram_expert_budget_gib\":%.3f,\"ram_committed_gib\":%.3f,\"ram_load_peak_gib\":%.3f,"
                    "\"ram_pinned_gib\":%.3f,\"ram_pageable_gib\":%.3f,\"ram_stage_gib\":%.3f,\"ram_pack_gib\":%.3f,"
                    "\"ram_pinned_experts\":%d,\"ram_pageable_experts\":%d,\"ram_pack_experts\":%d%s}\n",
                    p.actual ? "actual" : "offline", p.service, p.trunk, p.state, p.scratch, p.allocator, p.pinned, p.experts,
                    (unsigned long long)p.experts_bytes, p.full ? "full" : "pool", p.nslots, p.total, p.total, p.free_after,
                    p.reserve, p.headroom, p.headroom, p.budget,
                    p.ram_available, p.ram_reserve, p.ram_budget, p.ram_mandatory, p.ram_expert_budget, ram_committed,
                    (double)p.host.load_peak_bytes / kGiB, (double)p.ram_pinned_bytes / kGiB, (double)p.ram_pageable_bytes / kGiB,
                    (double)p.ram_stage_bytes / kGiB, (double)p.ram_pack_bytes / kGiB,
                    p.ram_pinned_experts, p.ram_pageable_experts, p.ram_pack_experts, plan_extra.c_str());
        return 0;
    }
    if (cmd == "kbench" && peer_dev_arg >= 0) {
        std::fprintf(stderr, "kbench: unsupported with --peer-device/--peer-auto (experts are split across GPUs)\n");
        return 2;
    }
    Engine e;
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = env_flag_enabled("NCX_PROF");
    g_prof_engine = (e.prof || e.err_trace) ? &e : nullptr;
    if (e.err_trace) {
        ncx::g_probe = [](const char* t) { if (g_prof_engine) g_prof_engine->err_mark(t); };
    } else {
        ncx::g_probe = nullptr;
    }
    if (e.prof) {
        g_dsa_probe = [](int what) {
            if (!g_prof_engine || !g_prof_engine->prof_active) return;
            switch (what) {
                case 0: g_prof_engine->prof_begin_span(PT_IDX_SCORE, 0); break;
                case 1: g_prof_engine->prof_end_span(PT_IDX_SCORE, 0); break;
                case 2: g_prof_engine->prof_begin_span(PT_TOPK_SELECT, 0); break;
                default: g_prof_engine->prof_end_span(PT_TOPK_SELECT, 0); break;
            }
        };
    } else {
        g_dsa_probe = nullptr;
    }
    e.vram_cap_gib = vram_cap;
    e.peer_dev = peer_dev_arg;
    e.peer_staged = peer_staged_arg;
    e.peer_share0 = peer_share0_arg;
    e.vram_cap1_gib = vram_cap1;
    e.ram_gib = ram_gib_arg;
    e.park_mib = cmd == "serve" && prefix_cache_arg != 0 ? std::max(park_mib_arg, 0) : 0;
    e.serve_max_ckpts = cmd == "serve" && prefix_cache_arg != 0 ? max_ckpts_arg : 0;
    e.want_golden = (cmd == "golden");
    e.want_tkbench = (cmd == "tkbench");
    if (cmd == "calib") {
        if (prompts.empty() || out.empty()) { std::fprintf(stderr, "ncx calib requires --prompts and --out\n"); return 1; }
        e.calib_out = out;
        e.calib_trunk = calib_trunk_flag;
        e.calib_max_trunk_rows = calib_max_trunk_rows;
        if (!calib_layers_s.empty()) {
            std::stringstream ss(calib_layers_s);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) e.calib_layers.push_back(std::atoi(tok.c_str()));
        }
        std::error_code ec;
        std::filesystem::create_directories(out, ec);
        if (ec) { std::fprintf(stderr, "cannot create calib dir: %s\n", ec.message().c_str()); return 1; }
    }
    e.kv_stats_requested = (cmd == "bench");
    e.super_prefill = cmd == "bench" || cmd == "longctx" || cmd == "golden" || cmd == "run" || cmd == "dumptaps" || cmd == "gen" || cmd == "serve";
    if (!e.load(model, ctx, tmax)) return 1;
    tmax = e.Tmax;  // propagate any tight-VRAM long-context Tmax clamp (#11238)
    if (cmd == "serve") {
        NcxServeOpts sopts;
        sopts.prefix_cache = prefix_cache_arg != 0;
        sopts.max_ckpts = max_ckpts_arg;
        sopts.ckpt_every = ckpt_every_arg;
        sopts.ckpt_root_min = ckpt_root_min_arg;
        sopts.park_mib = park_mib_arg;
        sopts.park_min_tokens = park_min_tokens_arg;
        return run_serve_ncx(e, tmax, sopts);
    }
    if (cmd == "tkbench") return cmd_tkbench(e);
    if (cmd == "kbench") {
        const int Tk = std::max(1, gen ? gen : 1);
        if (Tk > tmax) { std::fprintf(stderr, "kbench: --gen %d exceeds --tmax %d\n", Tk, tmax); return 2; }
        // kbench: time launch_expert_pairs for T tokens x 10 experts of one codec pair class (all layers' slabs are resident in FULL mode)
        if (!e.tier.full) {
            // POOL mode (cards under the pack size): upload the 512 slabs of MoE slot 3 into a private buffer and point d_exp at them
            std::vector<ncx::ExpDesc> t3((size_t)NEXP);
            size_t tot = 0;
            std::vector<size_t> offs((size_t)NEXP);
            for (int ex = 0; ex < NEXP; ++ex) { offs[(size_t)ex] = tot; tot += (e.pack.expert(3, ex).bytes + 255) & ~(size_t)255; }
            uint8_t* dbuf = nullptr;
            CK(cudaMalloc(&dbuf, tot));
            std::vector<uint8_t> hb;
            for (int ex = 0; ex < NEXP; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                hb.resize(x.bytes);
                if (!e.pack.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "kbench: read failed\n"); return 1; }
                CK(cudaMemcpy(dbuf + offs[(size_t)ex], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                t3[(size_t)ex] = e.h_tab_meta[(size_t)(3 * NEXP + ex)];
                t3[(size_t)ex].base = dbuf + offs[(size_t)ex];
            }
            ncx::ExpDesc* dt = nullptr;
            CK(cudaMalloc(&dt, t3.size() * sizeof(ncx::ExpDesc)));
            CK(cudaMemcpy(dt, t3.data(), t3.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            e.d_exp = dt - 3 * NEXP;  // kbench indexes slot 3 only
            std::fprintf(stderr, "[kbench] pool mode: layer-3 slabs (%.2f GiB) uploaded privately\n", tot / 1073741824.0);
        }
        {
            std::vector<float> wts((size_t)Tk * TOPK, 1.0f / (float)TOPK);
            CK(cudaMemcpy(e.d_topk_wts, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        struct Cls { int c1, c2; const char* name; };
        const Cls classes[] = {{7, 7, "E8P/E8P"}, {7, 3, "E8P/S3"}, {3, 3, "S3/S3"}, {3, 9, "S3/MX"}, {9, 9, "MX/MX"}, {-1, -1, "mixed"}};
        for (const Cls& c : classes) {
            std::vector<int> pick;
            pick.reserve((size_t)10 * Tk);
            for (int ex = 0; ex < NEXP && (int)pick.size() < 10 * Tk; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                if (c.c1 < 0 || (x.c1 == c.c1 && x.c2 == c.c2)) pick.push_back(ex);
            }
            if (pick.empty()) {
                std::fprintf(stderr, "kbench: skipping %s: no experts of this codec pair in layer 3\n", c.name);
                continue;
            }
            const size_t have = pick.size();
            for (size_t i = have; (int)pick.size() < 10 * Tk; ++i) pick.push_back(pick[i % have]);
            std::vector<int32_t> ids(pick.begin(), pick.begin() + 10 * Tk);
            CK(cudaMemcpy(e.d_topk_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<bf16> z((size_t)Tk * LAT);
            for (size_t i = 0; i < z.size(); ++i) { uint16_t b = f2bf(0.5f * std::sin(0.37f * (float)i)); std::memcpy(&z[i], &b, 2); }
            CK(cudaMemcpy(e.d_latent, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
            {   // int8 expert path vs the float path: relative L2 of the per-pair outputs
                const int saved = ncx::g_expert_i8;
                std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                e.xs.z = e.d_latent;
                ncx::g_expert_i8 = 0;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved > 0 ? saved : 1;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(yb.data(), e.xs.y, yb.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved;
                double worst = 0, mean = 0;
                for (size_t pi = 0; pi < ids.size(); ++pi) {
                    double nd = 0, nr = 0;
                    for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                    const double r = std::sqrt(nd / std::max(1e-30, nr));
                    worst = std::max(worst, r);
                    mean += r / (double)ids.size();
                }
                std::printf("      int8 path vs float path: per-pair relL2 mean %.4f worst %.4f\n", mean, worst);
            }
            if (Tk >= 32) {   // sp-pp: grouped prefill experts: TF32 mma (ncx_expert_grouped.inc) and INT8 mma (ncx_expert_grouped_i8.inc) vs the per-pair float kernels, plus timing
                const size_t ny = ids.size() * 768;
                std::vector<float> yref(ny), yv(ny);
                const int saved_i8 = ncx::g_expert_i8;
                ncx::set_expert_rows(Tk);
                e.xs.z = e.d_latent;
                auto run_mode = [&](int tf32_on, int i8mode, std::vector<float>& out, double* us) {
                    ncx::set_grouped_prefill(tf32_on != 0);
                    ncx::set_grouped_i8(i8mode);
                    ncx::g_expert_i8 = tf32_on ? saved_i8 : 0;
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaStreamSynchronize(e.st));
                    CK(cudaMemcpy(out.data(), e.xs.y, ny * 4, cudaMemcpyDeviceToHost));
                    cudaEvent_t g0, g1;
                    CK(cudaEventCreate(&g0)); CK(cudaEventCreate(&g1));
                    CK(cudaEventRecord(g0, e.st));
                    for (int w = 0; w < 20; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(g1, e.st));
                    CK(cudaEventSynchronize(g1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, g0, g1));
                    *us = 1000.0 * ms / 20;
                    CK(cudaEventDestroy(g0)); CK(cudaEventDestroy(g1));
                };
                double us_ref = 0;
                run_mode(0, 0, yref, &us_ref);
                std::printf("      grouped prefill T=%d per-pair float kernels: %.1f us/layer-call\n", Tk, us_ref);
                const char* nm[3] = {"TF32 grouped   ", "INT8 grouped x1 ", "INT8 grouped x16"};
                for (int m = 0; m < 3; ++m) {
                    double us = 0;
                    run_mode(1, m, yv, &us);
                    double nd = 0, nr = 0, worst = 0;
                    for (size_t pi = 0; pi < ids.size(); ++pi) {
                        double d1 = 0, r1 = 0;
                        for (int j = 0; j < 768; ++j) { const double a1 = yref[pi * 768 + j], b1 = yv[pi * 768 + j]; d1 += (a1 - b1) * (a1 - b1); r1 += a1 * a1; }
                        nd += d1; nr += r1;
                        worst = std::max(worst, std::sqrt(d1 / std::max(1e-30, r1)));
                    }
                    std::printf("      %s vs float: relL2 %.5f worst-pair %.5f, %.1f us/layer-call (%.2fx vs per-pair float)\n", nm[m], std::sqrt(nd / std::max(1e-30, nr)), worst, us, us_ref / us);
                }
                ncx::set_grouped_i8(0);
                ncx::set_grouped_prefill(true);
                ncx::g_expert_i8 = saved_i8;
            }
            if (std::getenv("NCX_KBENCH_BW") && Tk >= 32) {   // sp-pp-bw: grouped TF32 path vs the sm_120 block-scaled MXFP4 path (same pairs), relL2 and time per layer call
                const bool bw_was_on = ncx::bw_experts_enabled();
                ncx::set_bw_experts(true);
                if (!ncx::bw_experts_enabled()) {
                    std::fprintf(stderr, "kbench: skipping BW comparison: sm_120a block-scaled MXFP4 experts are unavailable on this GPU\n");
                } else {
                    ncx::set_grouped_prefill(true);
                    ncx::set_expert_rows(Tk);
                    std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                    e.xs.z = e.d_latent;
                    float tms[2] = {0, 0};
                    cudaEvent_t t0, t1;
                    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
                    for (int mode = 0; mode < 2; ++mode) {
                        ncx::set_bw_experts(mode == 1);
                        CK(cudaMemset(e.xs.y, 0, yb.size() * 4));
                        ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                        CK(cudaStreamSynchronize(e.st));
                        CK(cudaMemcpy(mode ? yb.data() : ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                        for (int w = 0; w < 3; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                        CK(cudaEventRecord(t0, e.st));
                        for (int w = 0; w < 50; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                        CK(cudaEventRecord(t1, e.st));
                        CK(cudaEventSynchronize(t1));
                        CK(cudaEventElapsedTime(&tms[mode], t0, t1));
                    }
                    CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
                    double worst = 0, mean = 0;
                    size_t nz = 0;
                    for (size_t pi = 0; pi < ids.size(); ++pi) {
                        double nd = 0, nr = 0;
                        for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                        const double r = std::sqrt(nd / std::max(1e-30, nr));
                        worst = std::max(worst, r);
                        mean += r / (double)ids.size();
                        if (nr > 0) ++nz;
                    }
                    std::printf("      BW (mxf8f6f4) vs grouped TF32: per-pair relL2 mean %.4f worst %.4f (%zu/%zu pairs non-zero); time/layer-call TF32 %.1f us, BW %.1f us\n", mean, worst, nz, ids.size(), 1000.0 * tms[0] / 50, 1000.0 * tms[1] / 50);
                    ncx::set_grouped_prefill(false);
                }
                ncx::set_bw_experts(bw_was_on);
            }
            uint64_t bytes = 0;
            for (int v : ids) bytes += e.pack.expert(3, v).bytes;
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            for (int w = 0; w < 5; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(a, e.st));
            const int it = 100;
            for (int w = 0; w < it; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(b, e.st));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaEventDestroy(a));
            CK(cudaEventDestroy(b));
            std::printf("kbench T=%d %-8s %zu pairs, %.2f MB of slabs: %.1f us/layer-call = %.0f GB/s\n", Tk, c.name, ids.size(), bytes / 1e6, 1000.0 * ms / it,
                        (double)bytes / (1e-3 * ms / it) / 1e9);
            {   // streaming upper bound: the same slabs read with plain 16-byte loads
                std::vector<uint32_t> nb(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) nb[i] = e.pack.expert(3, ids[i]).bytes;
                uint32_t* d_nb = nullptr;
                unsigned long long* d_sink = nullptr;
                CK(cudaMalloc(&d_nb, nb.size() * 4));
                CK(cudaMalloc(&d_sink, 8));
                CK(cudaMemcpy(d_nb, nb.data(), nb.size() * 4, cudaMemcpyHostToDevice));
                for (int bx : {8, 16, 32}) {
                    cudaEvent_t s0, s1;
                    CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
                    for (int w = 0; w < 5; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s0, e.st));
                    for (int w = 0; w < 100; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s1, e.st));
                    CK(cudaEventSynchronize(s1));
                    float sm = 0;
                    CK(cudaEventElapsedTime(&sm, s0, s1));
                    CK(cudaEventDestroy(s0));
                    CK(cudaEventDestroy(s1));
                    std::printf("      stream-only (16 B loads, %d blocks per slab): %.1f us = %.0f GB/s\n", bx, 10.0 * sm, (double)bytes / (1e-5 * sm) / 1e9);
                }
                CK(cudaFree(d_nb)); CK(cudaFree(d_sink));
            }
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            float t_w1 = 0, t_w2 = 0, t_c = 0;
            const int it2 = 100;
            e.xs.z = e.d_latent;
            for (int mode = 1; mode <= 2; ++mode) {
                ncx::g_expert_mode = mode;
                float tm = 0;
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, Tk * TOPK, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    tm += a1;
                }
                (mode == 1 ? t_w1 : t_w2) = tm;
            }
            ncx::g_expert_mode = 0;
            {
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_combine(e.xs.y, e.d_topk_wts, Tk, TOPK, e.d_zroute, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    t_c += a1;
                }
            }
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
            std::printf("      w1 alone %.1f us, w2 alone %.1f us, combine alone %.1f us (event-timed one launch at a time)\n", 1000.0 * t_w1 / it2, 1000.0 * t_w2 / it2, 1000.0 * t_c / it2);
        }
        return 0;
    }
    if (cmd == "longctx") {
        // longctx --prompts prompts.json --ids 131072,262144,524288,1048576 --gen 32 --ctx N [--out file.json] (nc-spark lane)
        // ONE prefill pass over a long context with checkpoints: at each size the prefill rate of the segment just done, the decode
        // rate at that depth, the elastic KV mapped (NCX_ELASTIC_KV=1) and the device's used memory; at the end reset() gives the KV back.
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "131072" : ids_s);
        auto kv_line = [&](const char* what, int at) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[long] %s at pos %d: KV mapped %.3f GiB (elastic %s), device used %.2f GiB of %.2f GiB\n", what, at,
                         e.kv_arena.mapped_bytes() / 1073741824.0, e.kv_elastic ? "on" : "off", (tb - fb) / 1073741824.0, tb / 1073741824.0);
        };
        std::string res = "[";
        e.reset();
        kv_line("start", 0);
        for (int sz : sizes) {
            if (sz > e.max_ctx) { std::fprintf(stderr, "[long] size %d exceeds --ctx %d, stopped\n", sz, e.max_ctx); break; }
            const int seg0 = e.pos;
            CK(cudaDeviceSynchronize());
            const double t0 = now_s();
            double tp = t0;
            int pp = e.pos, last_t = 0;
            const int ppc = e.pp_begin(sz - e.pos, tmax);
            std::vector<int> ids((size_t)std::max(ppc, tmax));
            while (e.pos < sz) {
                const int T = std::min(ppc, sz - e.pos);
                for (int i = 0; i < T; ++i) ids[(size_t)i] = corpus[(size_t)(e.pos + i) % corpus.size()];
                e.forward(ids.data(), T);
                last_t = T;
                if (e.pos / 32768 != pp / 32768 && e.pos < sz) {
                    CK(cudaDeviceSynchronize());
                    const double tn = now_s();
                    std::fprintf(stderr, "[long] pos %d: last %d tokens at %.1f tok/s\n", e.pos, e.pos - pp, (e.pos - pp) / (tn - tp));
                    tp = tn;
                    pp = e.pos;
                }
            }
            e.logits(last_t - 1, 1);
            e.pp_end();
            CK(cudaDeviceSynchronize());
            const double dt = now_s() - t0;
            const int seg_tokens = e.pos - seg0;
            std::fprintf(stderr, "[long] prefill to %d: %d tokens in %.1fs = %.1f tok/s\n", e.pos, seg_tokens, dt, seg_tokens / dt);
            kv_line("after prefill", e.pos);
            int last = e.argmax_row0();
            const int gen_n = gen > 0 ? gen : 32;
            e.reset_decode_measurement();
            const double d0 = now_s();
            for (int g = 0; g < gen_n; ++g) {
                e.forward(&last, 1);
                e.logits(0, 1);
                last = e.argmax_row0();
            }
            CK(cudaDeviceSynchronize());
            const double ddt = now_s() - d0;
            std::fprintf(stderr, "[long] decode %d tokens at depth %d: %.2f tok/s\n", gen_n, e.pos, gen_n / ddt);
            e.prof_print_decode();
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            char buf[512];
            std::snprintf(buf, sizeof buf, "%s{\"ctx\":%d,\"prefill_segment_tokens\":%d,\"prefill_s\":%.1f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"kv_mapped_gib\":%.3f,\"device_used_gib\":%.2f}",
                          res.size() > 1 ? "," : "", sz, seg_tokens, dt, seg_tokens / dt, gen_n / ddt, e.kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
            res += buf;
            if (!out.empty()) { std::ofstream o(out); o << res << "]\n"; }
        }
        res += "]";
        if (!out.empty()) { std::ofstream o(out); o << res << "\n"; }
        std::printf("%s\n", res.c_str());
        e.log_kv_offload_stats("longctx");
        e.reset();
        kv_line("after reset", 0);
        return 0;
    }
    if (cmd == "bench") {
        // bench --prompts prompts.json --prefill 4096,32768 --gen 128 [--json out.json] : prefill tok/s at each size, decode tok/s
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "4096" : ids_s);
        const bool deep_decode = std::getenv("NCX_BENCH_DEEP") && std::atoi(std::getenv("NCX_BENCH_DEEP")) != 0;
        std::vector<float> row(VOCAB);
        std::string res = "{";
        struct BenchStats {
            uint64_t hits = 0, loads = 0, computes = 0, requests = 0;
            double hit = 0.0, pcie = 0.0, cpu = 0.0;
            uint64_t evictions = 0;
            uint64_t promo_submitted = 0, promo_completed = 0, promo_pending = 0, promo_skipped = 0;
            uint64_t promo_skip_heat = 0, promo_skip_margin = 0, promo_skip_noslot = 0, promo_skip_budget = 0;
            uint64_t promo_bytes = 0, promo_events = 0, promo_waits = 0;
            uint64_t cpu_batches = 0, cpu_jobs = 0, cpu_overflow = 0, scratch_groups = 0, tmp_scratch_experts = 0;
            double cpu_wait_s = 0, cpu_batch_s = 0;
        };
        auto stats_now = [&]() {
            BenchStats st;
            if (e.tier.full) { st.hit = 1.0; return st; }
            st.hits = e.tier.hits;
            st.loads = e.tier.misses;
            st.computes = e.tier.cpu_expert_calls;
            st.requests = st.hits + st.loads + st.computes;
            if (st.requests) {
                st.hit = (double)st.hits / (double)st.requests;
                st.pcie = (double)st.loads / (double)st.requests;
                st.cpu = (double)st.computes / (double)st.requests;
            }
            st.evictions = e.tier.evictions;
            st.promo_submitted = e.tier.promo_submitted;
            st.promo_completed = e.tier.promo_completed;
            st.promo_pending = (uint64_t)e.promo_pending.pending_experts();
            st.promo_skipped = e.tier.promo_skipped;
            st.promo_skip_heat = e.tier.promo_skip_heat;
            st.promo_skip_margin = e.tier.promo_skip_margin;
            st.promo_skip_noslot = e.tier.promo_skip_noslot;
            st.promo_skip_budget = e.tier.promo_skip_budget;
            st.promo_bytes = e.tier.promo_bytes;
            st.promo_events = e.tier.promo_events;
            st.promo_waits = e.tier.promo_waits;
            st.cpu_batches = e.tier.cpu_batches;
            st.cpu_jobs = e.tier.cpu_jobs;
            st.cpu_overflow = e.tier.cpu_overflow;
            st.scratch_groups = e.tier.scratch_groups;
            st.tmp_scratch_experts = e.tier.tmp_scratch_experts;
            st.cpu_wait_s = e.tier.cpu_wait_s;
            st.cpu_batch_s = e.tier.cpu_batch_s;
            return st;
        };
        std::vector<std::pair<int, double>> pf;
        for (int sz : sizes) {
            std::vector<int> ids((size_t)sz);
            for (int i = 0; i < sz; ++i) ids[(size_t)i] = corpus[(size_t)i % corpus.size()];
            e.reset();
            CK(cudaDeviceSynchronize());
            double t0 = now_s();
            const int ppc = e.pp_begin(sz, tmax);
            for (int o = 0; o < sz; o += ppc) {
                int T = std::min(ppc, sz - o);
                e.forward(ids.data() + o, T);
                if (o + T == sz) { e.logits(T - 1, 1); }
            }
            e.pp_end();  // the restore of the borrowed slots is part of the prefill time
            CK(cudaDeviceSynchronize());
            double dt = now_s() - t0;
            pf.emplace_back(sz, sz / dt);
            std::fprintf(stderr, "[bench] prefill %d tokens: %.2fs = %.1f tok/s\n", sz, dt, sz / dt);
            if (deep_decode && sz == sizes.back()) {  // NCX_BENCH_DEEP=1: keep the cache of the last prefill and decode from its end
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        // decode: continue greedily from the first prompt (or, with NCX_BENCH_DEEP=1, from the end of the last prefill = decode at depth)
        if (!deep_decode) e.reset();
        if (!deep_decode) {
            std::vector<int> ids;
            for (auto& v : j.arr[0].get("ids")->arr) ids.push_back((int)v.i64());
            const int n = (int)ids.size();
            const int ppc = e.pp_begin(n, e.Tmax);
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                if (o + T == n) e.logits(T - 1, 1);
            }
            e.pp_end();
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        }
        int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        e.reset_decode_measurement();  // drain prefill-tail promotions and clear decode profiler state
        e.reset_expert_counters();
        unsigned long long kv_dec0[kKvStats] = {};
        const double kv_cpu0[5] = {e.kv_cpu_dedup_s, e.kv_cpu_meta_s, e.kv_cpu_slot_wait_s, e.kv_cpu_wait_s, e.kv_idx_copy_ms};
        const uint64_t kv_idx_d2h0 = e.kv_idx_d2h_bytes, kv_idx_h2d0 = e.kv_idx_h2d_bytes;
        if (e.kvoff.on) {
            e.sync_kv_offload_stats();
            std::memcpy(kv_dec0, e.h_kv_stats, sizeof(kv_dec0));
        }
        const DiskIoSample io0 = read_proc_self_io();
        double t0 = now_s();
        for (int g = 0; g < gen; ++g) {
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        double dt = now_s() - t0;
        const DiskIoSample io1 = read_proc_self_io();
        const uint64_t disk_read_delta = (io0.valid && io1.valid && io1.read_bytes >= io0.read_bytes)
            ? io1.read_bytes - io0.read_bytes : 0;
        e.prof_print_decode();
        if (e.kvoff.on) {
            e.sync_kv_offload_stats();
            unsigned long long d[kKvStats] = {};
            for (int i = 0; i < kKvStats; ++i) d[i] = e.h_kv_stats[i] - kv_dec0[i];
            const double krows = (double)d[0];
            const double khit = krows > 0.0 ? (double)(d[1] + d[2]) / krows : 0.0;
            const double krow_pair = 2.0 * (double)nc_kv_row_bytes(ATT_HD, e.kv_type);
            const double khost_mib_total = (double)d[3] * krow_pair / (1024.0 * 1024.0);
            const double khost_mib_tok = gen > 0 ? khost_mib_total / gen : 0.0;
            const double kwrite_mib_tok = (double)e.count_dsa_layers() * krow_pair / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "[bench] KV offload decode: rows=%llu cur=%llu ring=%llu host=%llu (GPU hit %.1f%%, host PCIe %.3f MiB/token, %.3f MiB total; writeback %.4f MiB/token); "
                         "idx D2H/H2D %.2f/%.2f MiB, CPU dedup=%.3fs, slot wait=%.3fs\n",
                         d[0], d[1], d[2], d[3], 100.0 * khit, khost_mib_tok, khost_mib_total, kwrite_mib_tok,
                         (double)(e.kv_idx_d2h_bytes - kv_idx_d2h0) / (1024.0 * 1024.0),
                         (double)(e.kv_idx_h2d_bytes - kv_idx_h2d0) / (1024.0 * 1024.0),
                         e.kv_cpu_dedup_s - kv_cpu0[0], e.kv_cpu_slot_wait_s - kv_cpu0[2]);
        }
        e.log_kv_offload_stats("bench");
        const BenchStats st = stats_now();
        std::fprintf(stderr,
                     "[bench] decode %d tokens: %.2fs = %.2f tok/s (expert VRAM hits %.3f [%llu], PCIe loads %.3f [%llu], CPU computes %.3f [%llu], fetched %.2f GiB, SSD/PACK accesses %llu; "
                     "evictions %llu, promo submitted %llu completed %llu pending %llu skipped %llu [heat %llu margin %llu noslot %llu budget %llu] h2d %.2f MiB events %llu waits %llu; "
                     "cpu batches %llu jobs %llu wait %.3f ms batch %.3f ms overflow %llu; scratch groups %llu tmp %llu; "
                     "loads pinned %llu pageable %llu PACK %llu; cpu pinned %llu pageable %llu PACK %llu; PACK %.2f MiB; disk %.2f MiB; "
                     "staging %llu copies %llu waits; readahead %llu jobs %.2f MiB)\n",
                     gen, dt, gen / dt, st.hit, (unsigned long long)st.hits, st.pcie, (unsigned long long)st.loads, st.cpu,
                     (unsigned long long)st.computes, e.tier.fetch_bytes / 1073741824.0, (unsigned long long)e.tier.ssd_reads,
                     (unsigned long long)st.evictions, (unsigned long long)st.promo_submitted,
                     (unsigned long long)st.promo_completed, (unsigned long long)st.promo_pending,
                     (unsigned long long)st.promo_skipped, (unsigned long long)st.promo_skip_heat,
                     (unsigned long long)st.promo_skip_margin, (unsigned long long)st.promo_skip_noslot,
                     (unsigned long long)st.promo_skip_budget, (double)st.promo_bytes / 1048576.0,
                     (unsigned long long)st.promo_events, (unsigned long long)st.promo_waits,
                     (unsigned long long)st.cpu_batches, (unsigned long long)st.cpu_jobs,
                     st.cpu_wait_s * 1000.0, st.cpu_batch_s * 1000.0, (unsigned long long)st.cpu_overflow,
                     (unsigned long long)st.scratch_groups, (unsigned long long)st.tmp_scratch_experts,
                     (unsigned long long)e.tier.gpu_loads_pinned, (unsigned long long)e.tier.gpu_loads_pageable,
                     (unsigned long long)e.tier.gpu_loads_pack, (unsigned long long)e.tier.cpu_calls_pinned,
                     (unsigned long long)e.tier.cpu_calls_pageable, (unsigned long long)e.tier.cpu_calls_pack,
                     (double)e.tier.pack_bytes / 1048576.0, (double)disk_read_delta / 1048576.0,
                     (unsigned long long)e.tier.stage_copies, (unsigned long long)e.tier.stage_waits,
                     (unsigned long long)e.tier.readahead_jobs, (double)e.tier.readahead_bytes / 1048576.0);
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        double ram_used = 0;
        {
            std::ifstream st("/proc/self/status");
            std::string k;
            while (std::getline(st, k)) if (k.rfind("VmRSS:", 0) == 0) ram_used = std::atof(k.c_str() + 6) / 1048576.0;
        }
        if (!ncx::appendf(res, "\"prefill_tok_s\":{")) {
            std::fprintf(stderr, "[bench] failed to format prefill JSON\n");
            return 1;
        }
        for (size_t i = 0; i < pf.size(); ++i) {
            if (!ncx::appendf(res, "%s\"%d\":%.1f", i ? "," : "", pf[i].first, pf[i].second)) {
                std::fprintf(stderr, "[bench] failed to format prefill JSON\n");
                return 1;
            }
        }
        ncx::BenchTail tail;
        tail.decode_tok_s = gen / dt;
        tail.decode_tokens = gen;
        tail.vram_used_gib = (tb - fb) / 1073741824.0;
        tail.vram_free_mib = fb / 1048576.0;
        tail.ram_used_gib = ram_used;
        tail.ssd_reads = e.tier.ssd_reads != 0;
        tail.ssd_read_count = e.tier.ssd_reads;
        tail.expert_hit_rate = st.hit;
        tail.expert_pcie_share = st.pcie;
        tail.expert_cpu_share = st.cpu;
        tail.expert_vram_hits = st.hits;
        tail.expert_pcie_loads = st.loads;
        tail.expert_cpu_computes = st.computes;
        tail.expert_requests = st.requests;
        tail.expert_mode = e.tier.full ? "full" : "pool";
        tail.expert_bytes_fetched_decode_gib = e.tier.fetch_bytes / 1073741824.0;
        tail.expert_evictions = st.evictions;
        tail.expert_promo_submitted = st.promo_submitted;
        tail.expert_promo_completed = st.promo_completed;
        tail.expert_promo_pending = st.promo_pending;
        tail.expert_promo_skipped = st.promo_skipped;
        tail.expert_promo_skip_heat = st.promo_skip_heat;
        tail.expert_promo_skip_margin = st.promo_skip_margin;
        tail.expert_promo_skip_noslot = st.promo_skip_noslot;
        tail.expert_promo_skip_budget = st.promo_skip_budget;
        tail.expert_promo_bytes_mib = (double)st.promo_bytes / 1048576.0;
        tail.expert_promo_events = st.promo_events;
        tail.expert_promo_waits = st.promo_waits;
        tail.expert_cpu_batches = st.cpu_batches;
        tail.expert_cpu_jobs = st.cpu_jobs;
        tail.expert_cpu_pool_wait_ms = st.cpu_wait_s * 1000.0;
        tail.expert_cpu_pool_batch_ms = st.cpu_batch_s * 1000.0;
        tail.expert_cpu_overflow = st.cpu_overflow;
        tail.expert_scratch_groups = st.scratch_groups;
        tail.expert_tmp_scratch = st.tmp_scratch_experts;
        tail.expert_gpu_loads_pinned = e.tier.gpu_loads_pinned;
        tail.expert_gpu_loads_pageable = e.tier.gpu_loads_pageable;
        tail.expert_gpu_loads_pack = e.tier.gpu_loads_pack;
        tail.expert_cpu_pinned = e.tier.cpu_calls_pinned;
        tail.expert_cpu_pageable = e.tier.cpu_calls_pageable;
        tail.expert_cpu_pack = e.tier.cpu_calls_pack;
        tail.expert_pack_accesses = e.tier.ssd_reads;
        tail.expert_pack_access_bytes = e.tier.pack_bytes;
        tail.expert_disk_read_bytes = disk_read_delta;
        tail.expert_stage_copies = e.tier.stage_copies;
        tail.expert_stage_waits = e.tier.stage_waits;
        tail.expert_readahead_jobs = e.tier.readahead_jobs;
        tail.expert_readahead_bytes = e.tier.readahead_bytes;
        {
            uint64_t pn = 0, gn = 0, bank = 0;
            for (size_t i = 0; i < e.pack.experts.size(); ++i) {
                bank += e.pack.experts[i].bytes;
                if (i < e.tier.pin_off.size() && e.tier.pin_off[i] >= 0) ++pn;
                else if (i < e.tier.pageable_off.size() && e.tier.pageable_off[i] >= 0) ++gn;
            }
            const uint64_t hosted = e.tier.pin_bytes + e.tier.pageable_bytes;
            tail.expert_pinned_experts = pn;
            tail.expert_pageable_experts = gn;
            tail.expert_pack_experts = e.pack.experts.size() > pn + gn ? e.pack.experts.size() - pn - gn : 0;
            tail.expert_pinned_gib = (double)e.tier.pin_bytes / 1073741824.0;
            tail.expert_pageable_gib = (double)e.tier.pageable_bytes / 1073741824.0;
            tail.expert_pack_gib = bank > hosted ? (double)(bank - hosted) / 1073741824.0 : 0.0;
        }
        tail.expert_pin_failures = e.tier.pin_alloc_failures;
        tail.expert_pageable_failures = e.tier.pageable_alloc_failures;
        if (e.host_budget_ready) {
            tail.ram_available_gib = (double)e.host_budget.available / kGiB;
            tail.ram_reserve_gib = (double)e.host_budget.reserve / kGiB;
            tail.ram_budget_gib = (double)e.host_budget.base_budget / kGiB;
            tail.ram_mandatory_gib = (double)e.host_budget.mandatory / kGiB;
            tail.ram_allocated_gib = e.host_allocated_gib();
        }
        tail.max_ctx = ctx;
        tail.tmax = tmax;
        if (!ncx::append_bench_tail_json(res, tail)) {
            std::fprintf(stderr, "[bench] failed to format bench JSON tail\n");
            return 1;
        }
        std::printf("%s\n", res.c_str());
        if (!out.empty()) { std::ofstream fo(out); fo << res << "\n"; }
        return 0;
    }
    if (cmd == "gen") {
        // gen --prompts prompts.json --first-prompt A --max-prompts N --gen G : greedy continuation of the rendered prompts
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<float> row(VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            e.reset();
            double t0 = now_s();
            const int ppc = e.pp_begin((int)ids.size(), tmax);
            for (size_t o = 0; o < ids.size(); o += (size_t)ppc) {
                int T = (int)std::min<size_t>((size_t)ppc, ids.size() - o);
                e.forward(ids.data() + o, T);
                if (o + T == ids.size()) {
                    e.logits(T - 1, 1);
                    CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                }
            }
    double t1 = now_s();
            int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            std::vector<int> outv;
            for (int g = 0; g < gen; ++g) {
                outv.push_back(last);
                if (last == 2) break;  // </s>
                e.forward(&last, 1);
                e.logits(0, 1);
            last = e.argmax_row0();
            }
            double t2 = now_s();
            std::printf("GEN %s prefill %zu tok %.3fs | decode %zu tok %.3fs (%.1f tok/s) :", id.c_str(), ids.size(), t1 - t0, outv.size(), t2 - t1,
                        outv.size() / std::max(1e-9, t2 - t1));
            for (int t : outv) std::printf(" %d", t);
            std::printf("\n");
            std::fflush(stdout);
            e.log_kv_offload_stats(id.c_str());
            e.log_qcheck_stats(id.c_str());
        }
        return 0;
    }
    if (cmd == "run" || cmd == "dumptaps") {
        std::vector<int> ids = parse_ids(ids_s);
        double t0 = now_s();
        std::vector<float> row(VOCAB);
        int last = 0;
        const int ppc = e.pp_begin((int)ids.size(), tmax);
        for (size_t o = 0; o < ids.size(); o += (size_t)ppc) {
            int T = (int)std::min<size_t>((size_t)ppc, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) {
                e.logits(T - 1, 1);
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
    double t1 = now_s();
        std::printf("prefill %zu tokens: %.3fs (%.1f tok/s)\n", ids.size(), t1 - t0, ids.size() / (t1 - t0));
        std::printf("gen:");
        double tg = now_s();
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            std::fflush(stdout);
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", gen, now_s() - tg, gen / (now_s() - tg));
        else std::printf(" %d\n", last);
        e.log_kv_offload_stats("run");
        e.log_qcheck_stats("run");
        return 0;
    }
    if (cmd == "calib") {
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        int done = 0;
        long total_tok = 0;
        double t_all = now_s();
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            double t0 = now_s();
            e.reset();
            const int n = (int)ids.size();
            const int ppc = e.pp_begin(n, tmax);
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                if (e.calib_trunk && (e.calib_max_trunk_rows == 0 || e.calib_trunk_written["lm_head_x.bin"] < e.calib_max_trunk_rows)) {
                    for (int r0 = 0; r0 < T; r0 += std::max(1, e.logit_rows)) {
                        const int m = std::min(e.logit_rows, T - r0);
                        e.logits(r0, m);
                        if (e.calib_max_trunk_rows > 0 && e.calib_trunk_written["lm_head_x.bin"] >= e.calib_max_trunk_rows) break;
                    }
                }
            }
            total_tok += n;
            std::fprintf(stderr, "[calib] %s: %d tokens in %.1fs (total %ld)\n", id.c_str(), n, now_s() - t0, total_tok);
        }
        std::fprintf(stderr, "[calib] done: %d prompts, %ld tokens in %.1fs -> %s\n", done, total_tok, now_s() - t_all, out.c_str());
        if (e.calib_error) {
            std::fprintf(stderr, "[calib] FAILED: one or more activation dump writes failed\n");
            return 1;
        }
        return 0;
    }
    if (cmd == "golden") {
        int full_tail = 0;
        if (const char* v = std::getenv("NCX_FULL_LOGITS_TAIL")) {
            if (!ncx_parse_nonnegative_int(std::string(v), full_tail)) {
                std::fprintf(stderr, "NCX_FULL_LOGITS_TAIL must be a non-negative integer\n");
                return 2;
            }
        }
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        { std::error_code ec; std::filesystem::create_directories(out, ec); if (ec) { std::fprintf(stderr, "cannot create output dir: %s\n", ec.message().c_str()); return 1; } }
        FILE* ffull = nullptr;
        unsigned long long full_rows = 0;
        if (!full_logits_out.empty()) {
            ffull = std::fopen(full_logits_out.c_str(), "wb");
            if (!ffull) { std::fprintf(stderr, "cannot open --full-logits-out: %s\n", full_logits_out.c_str()); return 1; }
        }
        std::vector<float> host((size_t)e.logit_rows * VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            std::vector<int> teach;  // teacher top-64 ids per position (teacher-forced KL)
            if (!teacher_dir.empty()) {
                FILE* ft = std::fopen((teacher_dir + "/" + id + ".tids.bin").c_str(), "rb");
                if (!ft) { std::fprintf(stderr, "no teacher file for %s, skipped\n", id.c_str()); continue; }
                int tn = 0;
                if (std::fread(&tn, 4, 1, ft) != 1) return 1;
                ids.assign((size_t)tn, 0);
                teach.assign((size_t)tn * 64, 0);
                if (std::fread(ids.data(), 4, (size_t)tn, ft) != (size_t)tn || std::fread(teach.data(), 4, (size_t)tn * 64, ft) != (size_t)tn * 64) return 1;
                std::fclose(ft);
            }
            double t0 = now_s();
            const int n = (int)ids.size();
            e.dump_topk_prompt = (int)pi;
            const bool dump_tail = !e.dump_topk_path.empty() && e.dump_topk_tail > 0;
            e.dump_topk_from = dump_tail ? std::max(0, n - 1 - e.dump_topk_tail) : 0;
            e.dump_topk_to = dump_tail ? n - 1 : 0;
            const int tail_lo = full_tail > 0 ? std::max(0, n - 1 - full_tail) : 0;
            const int tail_hi = n - 1;
            e.reset();
            std::vector<int> tids((size_t)n * 64);
            std::vector<float> tvals((size_t)n * 64), tlse((size_t)n), tat((size_t)n * 64, 0.f);
            const int ppc = e.pp_begin(n, tmax);
            const bool diag_sync = full_tail > 0 || !e.dump_topk_path.empty();
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                for (int r0 = 0; r0 < T; r0 += e.logit_rows) {
                    const int m = std::min(e.logit_rows, T - r0);
                    if (o + r0 >= tail_hi || o + r0 + m <= tail_lo) continue;
                    e.logits(r0, m);
                    CK(cudaMemcpy(host.data(), e.d_logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
                    std::vector<std::thread> th;
                    const int nth = 16;
                    for (int t = 0; t < nth; ++t)
                        th.emplace_back([&, t]() {
                            for (int r = t; r < m; r += nth) {
                                const int gi = o + r0 + r;
                                top64(host.data() + (size_t)r * VOCAB, &tids[(size_t)gi * 64], &tvals[(size_t)gi * 64], &tlse[(size_t)gi]);
                                if (!teach.empty())
                                    for (int k = 0; k < 64; ++k) tat[(size_t)gi * 64 + k] = host[(size_t)r * VOCAB + teach[(size_t)gi * 64 + k]];
                            }
                        });
                    for (auto& x : th) x.join();
                    if (ffull) {
                        for (int r = 0; r < m; ++r) {
                            const int gi = o + r0 + r;
                            if (gi < tail_lo || gi >= tail_hi) continue;  // full corpus (0..n-2) or the configured tail window
                            if (std::fwrite(host.data() + (size_t)r * VOCAB, 4, VOCAB, ffull) != (size_t)VOCAB) {
                                std::fprintf(stderr, "write failed: %s\n", full_logits_out.c_str());
                                std::fclose(ffull);
                                return 1;
                            }
                            ++full_rows;
                        }
                    }
                }
                // Long diagnostic golden prompts exceed one super batch: drain the stream before the
                // next forward rewrites the pinned host embedding staging (does not affect normal runs).
                if (diag_sync) CK(cudaDeviceSynchronize());
            }
            std::string fn = out + "/" + id + ".bin";
            FILE* fo = std::fopen(fn.c_str(), "wb");
            std::fwrite(&n, 4, 1, fo);
            for (int p = 0; p < n; ++p) {
                std::fwrite(&tlse[(size_t)p], 4, 1, fo);
                std::fwrite(&tids[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tvals[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tat[(size_t)p * 64], 4, 64, fo);
            }
            std::fclose(fo);
            std::fprintf(stderr, "[golden] %s: %d positions in %.1fs -> %s\n", id.c_str(), n, now_s() - t0, fn.c_str());
            e.log_kv_offload_stats(id.c_str());
        }
        if (ffull) {
            if (std::fclose(ffull) != 0) { std::fprintf(stderr, "close failed: %s\n", full_logits_out.c_str()); return 1; }
            std::fprintf(stderr, "[golden] full logits: %llu rows -> %s\n", full_rows, full_logits_out.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
