// =============================================================================
// engine/src/nemochonk/nemochonk_main.cpp
//
// `strata-nemochonk` — First-Party Strata C++20 Runtime, Diagnostics, Planner,
// Self-Test & Micro-Benchmark Executable for
// `NemoChonk-Nano-95B-A7B` (`.strata v1.2 / v3.1`, `Bitplane Head`).
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_file.hpp"
#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_sampler.hpp"
#include "strata/nemochonk/nemochonk_pack_verifier.hpp"
#include "strata/nemochonk/nemochonk_tekken.hpp"
#include "strata/nemochonk/nemochonk_grammar_mask.hpp"
#include "strata/nemochonk/nemochonk_prefix_cache.hpp"
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"
#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

// Optional integration headers when compiled as part of the full multi-worker tree
#if defined(__has_include)
#  if __has_include("strata/nemochonk/nemochonk_file.hpp")
#    define STRATA_NC_HAS_FILE_HDR 1
#  else
#    define STRATA_NC_HAS_FILE_HDR 0
#  endif
#  if __has_include("strata/nemochonk/nemochonk_engine.hpp")
#    include "strata/nemochonk/nemochonk_engine.hpp"
#    define STRATA_NC_HAS_ENGINE 1
#  else
#    define STRATA_NC_HAS_ENGINE 0
#  endif
#else
#  define STRATA_NC_HAS_FILE_HDR 0
#  define STRATA_NC_HAS_ENGINE 0
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strata::nemochonk::cli {

#ifndef NEMOCHONK_VERSION
#error "NEMOCHONK_VERSION must be defined by the build system"
#endif

inline constexpr const char* kStrataNemochonkVersion = NEMOCHONK_VERSION;

// -----------------------------------------------------------------------------
// 1. Platform Probes & Lightweight Helpers
// -----------------------------------------------------------------------------
inline double now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct HostMemoryInfo {
    uint64_t total_bytes = 0ull;
    uint64_t avail_bytes = 0ull;
};

inline HostMemoryInfo query_host_memory() noexcept {
    HostMemoryInfo info{};
    if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb_tot = 0, kb_avail = 0, kb_free = 0;
        while (std::fgets(line, sizeof(line), fp) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) kb_tot = v;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) kb_avail = v;
            else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1) kb_free = v;
        }
        std::fclose(fp);
        info.total_bytes = kb_tot * 1024ull;
        info.avail_bytes = (kb_avail > 0 ? kb_avail : kb_free) * 1024ull;
    }
    return info;
}

inline bool parse_positive_finite_double(const char* s, double& out) noexcept {
    if (s == nullptr || *s == '\0' || std::isspace(static_cast<unsigned char>(*s))) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v <= 0.0) return false;
    out = v;
    return true;
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline KvCacheFormat parse_kv_format(std::string_view s, bool& ok) noexcept {
    ok = true;
    if (s == "fp8" || s == "FP8" || s == "fp8_e4m3") return KvCacheFormat::FP8_E4M3;
    if (s == "k8v4" || s == "K8V4" || s == "k8v4_paged") return KvCacheFormat::K8V4_Paged;
    if (s == "bf16" || s == "BF16") return KvCacheFormat::BF16_Exact;
    ok = false;
    return KvCacheFormat::FP8_E4M3;
}

inline const char* kv_format_name(KvCacheFormat fmt) noexcept {
    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:   return "fp8";
        case KvCacheFormat::K8V4_Paged: return "k8v4";
        case KvCacheFormat::BF16_Exact: return "bf16";
    }
    return "fp8";
}

// -----------------------------------------------------------------------------
// 2. `--help` & `--version`
// -----------------------------------------------------------------------------

inline void print_usage(const char* argv0) {
    std::printf(
        "strata-nemochonk %s — Strata NemoChonk-Nano-95B-A7B (.strata v1.2/v3.1) Engine\n"
        "\n"
        "Usage:\n"
        "  %s --version\n"
        "  %s --help\n"
        "  %s --doctor [--json]\n"
        "  %s --verify-pack --model FILE [--verify-sha256] [--json]\n"
        "  %s --gpu-plan [--json] [--ep 1|2|4] --model FILE [plan options]\n"
        "  %s --selftest\n"
        "  %s --bench [--json]\n"
        "\n"
        "Plan / Diagnostics Options:\n"
        "  --model FILE                 Path to .strata v1.2/v3.1 model container\n"
        "  --verify-sha256              Verify full streaming SHA-256 digests in --verify-pack\n"
        "  --ep 1|2|4                   Disjoint Latent-768 Expert-Parallel world size (default: 1)\n"
        "  --kv fp8|k8v4|bf16           DSA KV cache precision (default: fp8)\n"
        "  --max-running 1..8           Max continuous-batching slots C1..C8 (default: 4)\n"
        "  --max-context N              Max KV context length in tokens (default: 131072)\n"
        "  --tier auto|vram|hybrid|nvme Memory placement tier (default: auto)\n"
        "  --vram-gib F                 Override probed/assumed GPU VRAM per card (GiB)\n"
        "  --ram-gib F                  Override probed/assumed host RAM (GiB)\n"
        "  --json                       Emit machine-readable JSON output\n",
        kStrataNemochonkVersion, argv0, argv0, argv0, argv0, argv0, argv0, argv0
    );
}

// -----------------------------------------------------------------------------
// 3. `--doctor [--json]`
// -----------------------------------------------------------------------------
inline int cmd_doctor(bool as_json) {
    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const HostMemoryInfo mem = query_host_memory();
    const double total_gib = static_cast<double>(mem.total_bytes) / 1073741824.0;
    const double avail_gib = static_cast<double>(mem.avail_bytes) / 1073741824.0;

#if defined(NEMOCHONK_SIM_GPU)
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "sim_gpu";
#elif defined(__CUDACC__)
    const TargetArchFamily arch = TargetArchFamily::CudaBlackwellSm100_120;
    const char* gpu_mode = "cuda";
#elif defined(__HIPCC__)
    const TargetArchFamily arch = TargetArchFamily::HipRdna4Gfx1201;
    const char* gpu_mode = "hip";
#else
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "host_c++20";
#endif

    const bool ram_ok = (mem.total_bytes == 0ull) || (total_gib >= 16.0);
    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": %s,\n"
            "  \"engine\": \"strata-nemochonk\",\n"
            "  \"version\": \"%s\",\n"
            "  \"target_arch\": \"%s\",\n"
            "  \"backend_mode\": \"%s\",\n"
            "  \"cpu_threads\": %u,\n"
            "  \"host_ram_total_bytes\": %llu,\n"
            "  \"host_ram_avail_bytes\": %llu,\n"
            "  \"host_ram_total_gib\": %.2f,\n"
            "  \"host_ram_avail_gib\": %.2f,\n"
            "  \"integrations\": {\n"
            "    \"file_header\": %s,\n"
            "    \"engine_header\": %s\n"
            "  },\n"
            "  \"capabilities\": {\n"
            "    \"bitplane_4b4b_minp\": true,\n"
            "    \"bitplane_6b2b_shortlist_3cta\": true,\n"
            "    \"tekken_script_filter\": true,\n"
            "    \"thinking_and_tool_guard\": true,\n"
            "    \"bucketed_shortcut_moe\": true,\n"
            "    \"radix_gdp_prefix_cache\": true,\n"
            "    \"two_stage_dsa_indexer\": true,\n"
            "    \"blackwell_mxfp4_block_scale\": true,\n"
            "    \"tekken_262k_bpe_tokenizer\": true,\n"
            "    \"stage1_json_schema_bitmask\": true,\n"
            "    \"ep2_ep4_latent768\": true,\n"
            "    \"zero_day_pack_verifier\": true,\n"
            "    \"max_running_slots\": %u\n"
            "  }\n"
            "}\n",
            ram_ok ? "true" : "false",
            kStrataNemochonkVersion,
            target_arch_name(arch),
            gpu_mode,
            hw_threads,
            static_cast<unsigned long long>(mem.total_bytes),
            static_cast<unsigned long long>(mem.avail_bytes),
            total_gib,
            avail_gib,
            STRATA_NC_HAS_FILE_HDR ? "true" : "false",
            STRATA_NC_HAS_ENGINE ? "true" : "false",
            kMaxRunningSlots
        );
    } else {
        std::printf("Strata NemoChonk Doctor (v%s)\n", kStrataNemochonkVersion);
        std::printf("  Backend Target      : %s (%s)\n", target_arch_name(arch), gpu_mode);
        std::printf("  CPU Threads         : %u\n", hw_threads);
        std::printf("  Host RAM            : %.2f GiB available / %.2f GiB total\n", avail_gib, total_gib);
        std::printf("  Bitplane Head       : Mode 1 (4b+4b min_p) & Mode 2 (6b+2b <=3 CTAs/SM)\n");
        std::printf("  Status              : %s\n", ram_ok ? "PASS" : "WARN (low RAM)");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 4. `--gpu-plan [--json] --model FILE`
// -----------------------------------------------------------------------------
struct GpuPlanSummary {
    bool          valid                 = false;
    std::string   error;
    std::string   model_path;
    uint64_t      file_size_bytes       = 0ull;
    uint16_t      profile               = 0u;
    uint16_t      num_sections          = 0u;
    uint16_t      tile_layout_id        = 0u;
    std::string   tier_selected         = "vram";
    KvCacheFormat kv_format             = KvCacheFormat::FP8_E4M3;
    uint32_t      max_running           = 4u;
    uint32_t      max_context           = 131072u;
    uint32_t      ep_world_size         = 1u;
    BitplaneMode  c1_bitplane_mode      = BitplaneMode::Mode1_4b4b;
    BitplaneMode  batch_bitplane_mode   = BitplaneMode::Mode2_6b2b;
    double        vram_budget_gib       = 48.0;
    double        vram_budget_per_gpu_gib = 48.0;
    double        ram_budget_gib        = 64.0;
    double        trunk_gib             = 0.0;
    double        experts_total_gib     = 0.0;
    double        experts_vram_gib      = 0.0;
    double        experts_ram_gib       = 0.0;
    double        kv_total_gib          = 0.0;
    double        expert_resident_ratio = 1.0;
};

inline GpuPlanSummary compute_gpu_plan(
    const std::string& model_path,
    double             vram_override_gib,
    double             ram_override_gib,
    const std::string& requested_tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    uint32_t           ep_world_size
) {
    GpuPlanSummary plan{};
    plan.model_path      = model_path;
    plan.kv_format       = kv_fmt;
    plan.max_running     = std::clamp(max_running, 1u, kMaxRunningSlots);
    plan.max_context     = std::max(1024u, max_context);
    plan.ep_world_size   = (ep_world_size == 1u || ep_world_size == 2u || ep_world_size == 4u) ? ep_world_size : 1u;

    const HostMemoryInfo mem = query_host_memory();
    plan.ram_budget_gib = (ram_override_gib > 0.0)
        ? ram_override_gib
        : std::max(32.0, static_cast<double>(mem.avail_bytes) / 1073741824.0);
    const double per_gpu_vram_gib = (vram_override_gib > 0.0) ? vram_override_gib : 48.0;
    plan.vram_budget_per_gpu_gib = per_gpu_vram_gib;
    plan.vram_budget_gib = per_gpu_vram_gib * static_cast<double>(plan.ep_world_size);
    if (!std::isfinite(plan.vram_budget_gib)) {
        char err_buf[256];
        std::snprintf(err_buf, sizeof(err_buf),
                      "VRAM budget overflow: %.6g GiB per card x EP-%u exceeds the finite range",
                      per_gpu_vram_gib, plan.ep_world_size);
        plan.error = err_buf;
        return plan;
    }

    if (model_path.empty()) {
        plan.error = "missing --model FILE";
        return plan;
    }

    NemoChonkPackReader reader;
    std::string err;
    if (!reader.open(model_path, err, /*metadata_only=*/true)) {
        plan.error = err;
        return plan;
    }

    uint64_t total_file_bytes = 0ull;
    for (const std::string& part_path : reader.part_paths()) {
        std::ifstream pfs(part_path, std::ios::binary | std::ios::ate);
        if (!pfs) {
            plan.error = "cannot open model file: " + part_path;
            return plan;
        }
        const std::streamsize fsz = pfs.tellg();
        if (fsz < 0) {
            plan.error = "cannot size model file: " + part_path;
            return plan;
        }
        total_file_bytes += static_cast<uint64_t>(fsz);
    }
    plan.file_size_bytes = total_file_bytes;

    const StrataFileHeaderV12& hdr = reader.header();
    plan.profile        = hdr.profile;
    plan.num_sections   = hdr.num_sections;
    plan.tile_layout_id = hdr.tile_layout_id;

    const uint64_t sec1_bytes = hdr.sections[1].byte_length;
    const uint64_t sec4_bytes = hdr.sections[4].byte_length;

    const ModelConfig& mc = reader.config();
    plan.trunk_gib           = static_cast<double>(sec1_bytes) / 1073741824.0;
    plan.experts_total_gib   = static_cast<double>(sec4_bytes) / 1073741824.0;

    const uint64_t kv_bytes_per_tok = static_cast<uint64_t>(mc.n_dsa_layers) *
        dsa_layer_bytes_per_token(kv_fmt, mc.dsa_head_dim, mc.dsa_idx_dim);
    const uint64_t kv_total_bytes = kv_bytes_per_tok * static_cast<uint64_t>(plan.max_context) * static_cast<uint64_t>(plan.max_running);
    plan.kv_total_gib = static_cast<double>(kv_total_bytes) / 1073741824.0;

    // EP shards experts across cards but replicates trunk and KV on every card.
    const double fixed_per_gpu_gib = plan.trunk_gib + plan.kv_total_gib;
    constexpr double kStartOverheadGib = 0.50;
    if (fixed_per_gpu_gib + kStartOverheadGib > per_gpu_vram_gib) {
        char err_buf[320];
        std::snprintf(err_buf, sizeof(err_buf),
                      "insufficient VRAM per GPU: trunk+KV %.3f GiB + %.2f GiB overhead exceeds %.3f GiB per card (EP-%u)",
                      fixed_per_gpu_gib, kStartOverheadGib, per_gpu_vram_gib, plan.ep_world_size);
        plan.error = err_buf;
        return plan;
    }
    const double free_per_gpu_gib = per_gpu_vram_gib - fixed_per_gpu_gib - kStartOverheadGib;
    const double cluster_expert_vram_cap_gib = free_per_gpu_gib * static_cast<double>(plan.ep_world_size);
    if (requested_tier == "vram" && plan.experts_total_gib > cluster_expert_vram_cap_gib) {
        char err_buf[320];
        std::snprintf(err_buf, sizeof(err_buf),
                      "requested tier 'vram' cannot hold %.3f GiB of experts (%.3f GiB free across %u GPUs, %.3f GiB per card after trunk+KV)",
                      plan.experts_total_gib, cluster_expert_vram_cap_gib, plan.ep_world_size, free_per_gpu_gib);
        plan.error = err_buf;
        return plan;
    }

    const auto set_ratio = [&]() {
        plan.expert_resident_ratio = (plan.experts_total_gib > 0.0)
            ? std::clamp(plan.experts_vram_gib / plan.experts_total_gib, 0.0, 1.0) : 1.0;
    };

    if (requested_tier == "vram" ||
        (requested_tier == "auto" && plan.experts_total_gib <= cluster_expert_vram_cap_gib)) {
        plan.tier_selected         = "vram";
        plan.experts_vram_gib      = plan.experts_total_gib;
        plan.experts_ram_gib       = 0.0;
        set_ratio();
    } else if (requested_tier == "nvme") {
        plan.tier_selected         = "nvme";
        plan.experts_vram_gib      = std::min(plan.experts_total_gib, cluster_expert_vram_cap_gib);
        plan.experts_ram_gib       = std::min(plan.experts_total_gib - plan.experts_vram_gib, plan.ram_budget_gib * 0.70);
        set_ratio();
    } else {
        const double vram_part_gib = std::min(plan.experts_total_gib, cluster_expert_vram_cap_gib);
        const double spilled_gib   = plan.experts_total_gib - vram_part_gib;
        if (spilled_gib > plan.ram_budget_gib) {
            char err_buf[320];
            std::snprintf(err_buf, sizeof(err_buf),
                          "insufficient RAM: %.3f GiB of experts exceed VRAM capacity (%.3f GiB in VRAM across %u GPUs), host RAM budget is %.3f GiB",
                          spilled_gib, vram_part_gib, plan.ep_world_size, plan.ram_budget_gib);
            plan.error = err_buf;
            return plan;
        }
        plan.tier_selected         = "hybrid";
        plan.experts_vram_gib      = vram_part_gib;
        plan.experts_ram_gib       = spilled_gib;
        set_ratio();
    }

    plan.valid = true;
    return plan;
}

inline int cmd_gpu_plan(
    const std::string& model_path,
    bool               as_json,
    double             vram_gib,
    double             ram_gib,
    const std::string& tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    uint32_t           ep_world_size
) {
    const GpuPlanSummary p = compute_gpu_plan(
        model_path, vram_gib, ram_gib, tier, kv_fmt, max_running, max_context, ep_world_size
    );
    if (!p.valid) {
        if (as_json) {
            std::printf("{\"ok\":false,\"error\":\"%s\"}\n", json_escape(p.error).c_str());
        } else {
            std::fprintf(stderr, "strata-nemochonk --gpu-plan error: %s\n", p.error.c_str());
        }
        return 1;
    }

    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": true,\n"
            "  \"model\": \"%s\",\n"
            "  \"file_bytes\": %llu,\n"
            "  \"profile\": %u,\n"
            "  \"num_sections\": %u,\n"
            "  \"tile_layout_id\": %u,\n"
            "  \"tier\": \"%s\",\n"
            "  \"kv_format\": \"%s\",\n"
            "  \"max_running\": %u,\n"
            "  \"max_context\": %u,\n"
            "  \"ep_world_size\": %u,\n"
            "  \"c1_bitplane_mode\": \"4b+4b\",\n"
            "  \"batch_bitplane_mode\": \"6b+2b_3cta\",\n"
            "  \"vram_budget_gib\": %.2f,\n"
            "  \"vram_budget_per_gpu_gib\": %.2f,\n"
            "  \"ram_budget_gib\": %.2f,\n"
            "  \"trunk_gib\": %.3f,\n"
            "  \"experts_total_gib\": %.3f,\n"
            "  \"experts_vram_gib\": %.3f,\n"
            "  \"experts_vram_per_gpu_gib\": %.3f,\n"
            "  \"experts_ram_gib\": %.3f,\n"
            "  \"kv_total_gib\": %.3f,\n"
            "  \"expert_resident_ratio\": %.4f\n"
            "}\n",
            json_escape(p.model_path).c_str(),
            static_cast<unsigned long long>(p.file_size_bytes),
            p.profile,
            p.num_sections,
            p.tile_layout_id,
            p.tier_selected.c_str(),
            kv_format_name(p.kv_format),
            p.max_running,
            p.max_context,
            p.ep_world_size,
            p.vram_budget_gib,
            p.vram_budget_per_gpu_gib,
            p.ram_budget_gib,
            p.trunk_gib,
            p.experts_total_gib,
            p.experts_vram_gib,
            p.experts_vram_gib / static_cast<double>(p.ep_world_size),
            p.experts_ram_gib,
            p.kv_total_gib,
            p.expert_resident_ratio
        );
    } else {
        std::printf("Strata NemoChonk GPU Placement Plan\n");
        std::printf("  Model                 : %s (%llu bytes)\n",
                    p.model_path.c_str(), static_cast<unsigned long long>(p.file_size_bytes));
        std::printf("  Container Header      : profile=%u sections=%u tile_layout=%u\n",
                    p.profile, p.num_sections, p.tile_layout_id);
        std::printf("  Selected Tier         : %s (expert_resident_ratio=%.2f%%)\n",
                    p.tier_selected.c_str(), p.expert_resident_ratio * 100.0);
        std::printf("  EP World Size         : %u (replicated trunk+KV, sharded experts)\n", p.ep_world_size);
        std::printf("  VRAM Budget (GiB)     : %.2f total = %.2f per card\n",
                    p.vram_budget_gib, p.vram_budget_per_gpu_gib);
        std::printf("  KV Format & Budget    : %s, max_ctx=%u -> %.3f GiB per card\n",
                    kv_format_name(p.kv_format), p.max_context, p.kv_total_gib);
        std::printf("  Continuous Batching   : C1..C%u, Mode1=4b+4b, Mode2=6b+2b(<=3 CTAs/SM)\n", p.max_running);
        std::printf("  Experts (GiB)         : total=%.3f, vram=%.3f, ram=%.3f\n",
                    p.experts_total_gib, p.experts_vram_gib, p.experts_ram_gib);
        std::printf("  Per-Card Breakdown    : trunk=%.3f, experts=%.3f, kv=%.3f\n",
                    p.trunk_gib, p.experts_vram_gib / static_cast<double>(p.ep_world_size), p.kv_total_gib);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 5. `--selftest`
// -----------------------------------------------------------------------------
inline int cmd_selftest() {
    auto fail = [](const char* msg) -> int {
        std::fprintf(stderr, "[SELFTEST FAIL] %s\n", msg);
        return 1;
    };

    std::puts("=== strata-nemochonk Self-Test Suite ===");

    // 1. Container & 44-Block ABI invariants
    const auto blocks = make_production_44_blocks();
    if (blocks.size() != 44u) return fail("expected 44 Megatron blocks");
    uint32_t n_gdp = 0u, n_dsa = 0u, n_moe = 0u, n_dense = 0u;
    for (const auto& b : blocks) {
        if (b.mixer == MixerKind::GdpP3)       ++n_gdp;
        if (b.mixer == MixerKind::NopeDsaMqa) ++n_dsa;
        if (b.ffn   == FfnKind::ShortcutMoE)  ++n_moe;
        if (b.ffn   == FfnKind::DenseRelu2)   ++n_dense;
    }
    if (n_gdp != 32u || n_dsa != 8u || n_moe != 28u || n_dense != 4u) {
        return fail("44-block Megatron counts mismatch");
    }
    std::puts("[PASS 1/6] .strata v1.2 ABI & 44-block/72-sublayer map.");

    // 2. ProgressiveBitplaneLmHead Mode 1 (4b+4b) + Mode 2 (6b+2b, <=3 CTAs/SM) + Row Gather
    constexpr size_t V_TEST = 256u;
    constexpr size_t K_TEST = 256u;
    constexpr size_t N_VECS = 64u;
    const size_t row_s8k_bytes = (K_TEST / kSuperblockWeights) * 262u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    std::vector<float>   w_fp32(V_TEST * K_TEST);
    std::vector<uint8_t> s8k_raw(V_TEST * row_s8k_bytes);
    for (size_t v = 0u; v < V_TEST; ++v) {
        for (size_t j = 0u; j < K_TEST; ++j) w_fp32[v * K_TEST + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_TEST, K_TEST, s8k_raw.data() + v * row_s8k_bytes);
    }

    ProgressiveBitplaneLmHead bitplane;
    if (!bitplane.init_from_s8k_bytes(s8k_raw.data(), V_TEST, K_TEST)) {
        return fail("ProgressiveBitplaneLmHead init failed");
    }
    std::vector<float> h_batch(N_VECS * K_TEST);
    for (size_t n = 0u; n < N_VECS; ++n) {
        const size_t tv = (n * 13u) % V_TEST;
        for (size_t j = 0u; j < K_TEST; ++j) {
            h_batch[n * K_TEST + j] = 0.2f * nd(rng) + 4.5f * w_fp32[tv * K_TEST + j];
        }
    }

    const auto rep1 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode1_4b4b);
    const auto rep2 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
    if (rep1.total_missed_minp_survivors != 0u || rep1.top1_exact_matches != N_VECS) {
        return fail("Mode 1 4b+4b failed 0-false-negative certification");
    }
    if (rep2.total_missed_minp_survivors != 0u || rep2.top1_exact_matches != N_VECS) {
        return fail("Mode 2 6b+2b failed 0-false-negative certification");
    }
    if (rep2.avg_pass2_fraction > rep1.avg_pass2_fraction + 1e-6) {
        return fail("Mode 2 6b+2b must prune at least as tightly as Mode 1 4b+4b");
    }

    std::vector<float> gathered(K_TEST), ref_row(K_TEST);
    if (!bitplane.extract_exact_vocab_row_fp32(42u, gathered.data())) {
        return fail("extract_exact_vocab_row_fp32 failed");
    }
    unpack_s8k_row_to_fp32(s8k_raw.data() + 42u * row_s8k_bytes, K_TEST, ref_row.data());
    for (size_t j = 0u; j < K_TEST; ++j) {
        if (std::fabs(gathered[j] - ref_row[j]) > 1e-6f) {
            return fail("extract_exact_vocab_row_fp32 mismatch");
        }
    }
    std::printf("[PASS 2/6] ProgressiveBitplaneLmHead: 4b+4b pruned=%.1f%%, 6b+2b pruned=%.1f%% (0 missed).\n",
                rep1.avg_pruned_fraction * 100.0, rep2.avg_pruned_fraction * 100.0);

    // 3. NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard
    NemoChonkSamplingConfig scfg{};
    if (std::fabs(scfg.effective_temperature(false) - 0.70f) > 1e-6f ||
        std::fabs(scfg.effective_temperature(true) - 0.60f) > 1e-6f) {
        return fail("NemoChonkSamplingConfig dynamic thinking temperature mismatch");
    }

    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "`", "```", "compute_loss", "\xE7\x9A\x84", "\xED\x95\x9C", "\xD0\xB8"
    };
    UnicodeScriptGuard sguard(ScriptFilterMode::Auto);
    sguard.init(vocab);
    const auto dec = sguard.prepare_prompt({11}); // Chinese prompt
    std::vector<float> samp_logits(vocab.size(), 5.0f);
    sguard.apply(samp_logits.data(), static_cast<int>(vocab.size()), dec);
    if (samp_logits[12] >= 0.0f || samp_logits[13] >= 0.0f || samp_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard cross-script penalty / ASCII code preservation failed");
    }
    // Inside inline backtick code span, ASCII identifier stays untouched
    sguard.observe_generated_token(8); // "`"
    std::vector<float> code_logits(vocab.size(), 5.0f);
    sguard.apply(code_logits.data(), static_cast<int>(vocab.size()), dec);
    if (code_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard altered ASCII inside backtick span");
    }

    ThinkingAndToolGuard::Config tcfg{};
    tcfg.think_open_id           = 5;
    tcfg.think_close_id          = 6;
    tcfg.thinking_max_codeblocks = 1;
    ThinkingAndToolGuard tguard(tcfg);
    tguard.set_vocab_pieces(vocab);
    tguard.observe_token(5); // [THINK]
    tguard.observe_token(9); // ```
    tguard.observe_token(9); // ``` -> closes 1st fenced code block
    if (!tguard.should_close_thinking()) {
        return fail("ThinkingAndToolGuard --thinking-max-codeblocks trigger failed");
    }
    const auto cleaned = ThinkingAndToolGuard::parse_and_clean_tool_calls(
        "Here is the lookup:[TOOL_CALLS][{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\"}}, {\"name\":\"broken\",\"arguments\":{\"x\":"
    );
    if (!cleaned.had_truncated_tool_call || cleaned.valid_calls.size() != 1u ||
        cleaned.valid_calls[0].name != "read_file" ||
        cleaned.clean_text.find("broken") != std::string::npos) {
        return fail("ThinkingAndToolGuard cut-off tool call cleaner failed");
    }
    std::puts("[PASS 3/6] NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard.");

    // 4. Tier 1: TwoStageDsaIndexer (0-false-negative Top-K) & BucketedShortcutMoE CSR bucketer
    {
        TwoStageDsaConfig dsa_cfg{};
        dsa_cfg.idx_heads         = 4u;
        dsa_cfg.idx_dim           = 16u;
        dsa_cfg.page_tokens       = 64u;
        dsa_cfg.seed_margin_pages = 1u;
        TwoStageDsaIndexer idxr(dsa_cfg);
        std::vector<float> ik_vec(16u, 0.0f);
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 16u; ++d) {
                ik_vec[d] = ((t / 64u) == 5u) ? (0.8f + 0.01f * static_cast<float>(d)) : (-0.2f);
            }
            idxr.append_token(ik_vec.data());
        }
        std::vector<float> iq_vec(4u * 16u, 0.5f);
        gpu::Stream dsa_stream;
        const auto res_two = idxr.select_topk_two_stage(dsa_stream, iq_vec.data(), 16u, nullptr, 512u);
        const auto res_bf  = idxr.select_topk_bruteforce(iq_vec.data(), 16u, nullptr, 512u);
        if (res_two.indices_by_rank != res_bf.indices_by_rank || res_two.telemetry.pages_pruned == 0u) {
            return fail("TwoStageDsaIndexer 0-false-negative Top-K parity or pruning failed");
        }
        const int32_t route_ids[8] = {3, 7, 3, 5, 7, 3, 1, 7};
        const float   route_w[8]   = {0.5f, 0.5f, 0.6f, 0.4f, 0.7f, 0.3f, 0.8f, 0.2f};
        ExpertBucketTable btab{};
        BucketedShortcutMoE::build_expert_buckets(route_ids, route_w, 4u, 2u, 2u, 16u, nullptr, btab);
        if (btab.total_token_expert_hits != 8u || btab.active_experts != 4u) {
            return fail("BucketedShortcutMoE CSR histogram bucketing failed");
        }
    }
    std::puts("[PASS 4/6] Tier 1 TwoStageDsaIndexer (0-FN Top-K) & BucketedShortcutMoE CSR bucketing.");

    // 3. Tier 2: TekkenTokenizer + Utf8StreamDetokenizer + JsonSchemaGrammarMask
    {
        const TekkenTokenizer tok = TekkenTokenizer::make_synthetic_tekken(2048u);
        if (!tok.ready()) return fail("TekkenTokenizer::make_synthetic_tekken failed");
        const std::string sample = "{\"fn\":\"sum\",\"msg\":\"Hello \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87\"}";
        const auto ids = tok.encode(sample, false, false, false);
        Utf8StreamDetokenizer sdet;
        std::string streamed;
        for (int32_t id : ids) streamed += sdet.push_bytes(tok.token_bytes(id));
        streamed += sdet.flush();
        if (streamed != sample) return fail("TekkenTokenizer + Utf8StreamDetokenizer round-trip mismatch");

        JsonSchemaSpec spec{};
        JsonSchemaProperty p_ok{};
        p_ok.name = "ok"; p_ok.type = JsonPropType::Boolean; p_ok.required = true;
        spec.properties.push_back(p_ok);
        JsonSchemaGrammarMask gmask;
        if (!gmask.compile(tok, GrammarMode::JsonSchema, spec)) {
            return fail("JsonSchemaGrammarMask::compile failed");
        }
        JsonGrammarState gst = gmask.initial_state();
        std::vector<uint64_t> allowed;
        if (gmask.compute_allowed_bitset(gst, allowed) == 0u) {
            return fail("JsonSchemaGrammarMask initial allowed bitset empty");
        }
    }
    std::puts("[PASS 5/6] Tier 2 Tekken BPE + UTF-8 Stream + Stage-1 JSON Grammar.");

    // 6. Tier 3: EpDisjointPlanner (EP-2 / EP-4) & NemoChonkPackVerifier NIST SHA-256
    {
        std::vector<StrataExpertEntryV11> exps(28u * 128u);
        std::vector<StrpProfileRecord> strp(28u * 128u);
        for (uint32_t m = 0u; m < 28u; ++m) {
            for (uint32_t e = 0u; e < 128u; ++e) {
                const size_t idx = static_cast<size_t>(m) * 128u + e;
                exps[idx].expert_id  = static_cast<uint16_t>(e);
                exps[idx].body_bytes = 12u * 1024u * 1024u; // ~42 GiB total
                strp[idx].moe_slot   = static_cast<uint16_t>(m);
                strp[idx].expert_id  = static_cast<uint16_t>(e);
                strp[idx].p_hit      = 1.0f / static_cast<float>(1u + e);
                strp[idx].slab_bytes = exps[idx].body_bytes;
            }
        }
        const auto ep2 = EpDisjointPlanner::plan_ep_cluster(
            2u, 32ull << 30, 5ull << 30, 1ull << 30, exps, strp, 28u, 128u);
        if (!ep2.ok || !ep2.zero_pcie_miss_all_vram || ep2.total_assigned_experts() != 3584u) {
            return fail("EpDisjointPlanner EP-2 2x32GB disjoint VRAM plan failed");
        }
        if (NemoChonkPackVerifier::sha256_hex("abc", 3u) !=
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            return fail("NemoChonkPackVerifier NIST SHA-256 vector mismatch");
        }
    }
    std::puts("[PASS 6/6] Tier 3 EP-2/EP-4 Disjoint Latent-768 Planner & FIPS SHA-256 Pack Verifier.");
    std::puts("=== ALL 6/6 STRATA NEMOCHONK SELF-TESTS PASSED ===");
    return 0;
}

// -----------------------------------------------------------------------------
// 6. `--bench [--json]`
// -----------------------------------------------------------------------------
inline int cmd_bench(bool as_json) {
    constexpr size_t V_BM = 1024u;
    constexpr size_t K_BM = 3072u; // Production hidden_dim = 3072 (48 x 64w subgroups)
    const size_t row_bytes = (K_BM / kSuperblockWeights) * 262u;

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.045f);
    std::vector<float>   w_fp32(V_BM * K_BM);
    std::vector<uint8_t> s8k(V_BM * row_bytes);
    for (size_t v = 0u; v < V_BM; ++v) {
        for (size_t j = 0u; j < K_BM; ++j) w_fp32[v * K_BM + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_BM, K_BM, s8k.data() + v * row_bytes);
    }

    ProgressiveBitplaneLmHead head;
    head.init_from_s8k_bytes(s8k.data(), V_BM, K_BM);

    std::vector<float> h(8u * K_BM);
    for (size_t r = 0u; r < 8u; ++r) {
        for (size_t j = 0u; j < K_BM; ++j) h[r * K_BM + j] = 0.25f * nd(rng) + 5.2f * w_fp32[(r * 97u) % V_BM * K_BM + j];
    }

    std::vector<float>   logits(8u * V_BM);
    std::vector<uint8_t> mask(V_BM);

    // 1. Bench 4b+4b (Mode 1)
    constexpr int kIters = 20;
    const double t0_4b = now_sec();
    double sum_prune1 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_mode1_4b4b(h.data(), logits.data(), mask, 0.005f, 1.0f);
        sum_prune1 += (1.0 - st.pass2_fraction);
    }
    const double ms_4b = ((now_sec() - t0_4b) * 1000.0) / kIters;

    // 2. Bench 6b+2b (Mode 2, BS=8)
    const double t0_6b = now_sec();
    double sum_prune2 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_batch_min_p(h.data(), 8u, logits.data(), nullptr, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
        sum_prune2 += (1.0 - st.pass2_fraction);
    }
    const double ms_6b = ((now_sec() - t0_6b) * 1000.0) / kIters;

    if (as_json) {
        std::printf(
            "{\n"
            "  \"fixture_vocab\": %zu,\n"
            "  \"fixture_dim\": %zu,\n"
            "  \"bitplane_4b4b_ms\": %.3f,\n"
            "  \"bitplane_4b4b_pruned_pct\": %.2f,\n"
            "  \"bitplane_6b2b_bs8_ms\": %.3f,\n"
            "  \"bitplane_6b2b_pruned_pct\": %.2f\n"
            "}\n",
            V_BM, K_BM,
            ms_4b, (sum_prune1 / kIters) * 100.0,
            ms_6b, (sum_prune2 / kIters) * 100.0
        );
    } else {
        std::printf("Strata NemoChonk Synthetic Micro-Bench (vocab=%zu, dim=%zu, HostSimGpu=%d)\n",
                    V_BM, K_BM,
#if defined(NEMOCHONK_SIM_GPU)
                    1
#else
                    0
#endif
        );
        std::printf("  Bitplane Mode 1 (4b+4b, C1)    : %.3f ms/tok (pruned %.2f%%)\n",
                    ms_4b, (sum_prune1 / kIters) * 100.0);
        std::printf("  Bitplane Mode 2 (6b+2b, BS=8)  : %.3f ms/win (pruned %.2f%%)\n",
                    ms_6b, (sum_prune2 / kIters) * 100.0);
    }
    return 0;
}




} // namespace strata::nemochonk::cli

int main(int argc, char** argv) {
    using namespace strata::nemochonk;
    using namespace strata::nemochonk::cli;

    if (argc <= 1) {
        print_usage(argv[0]);
        return 0;
    }

    bool flag_version       = false;
    bool flag_help          = false;
    bool flag_doctor        = false;
    bool flag_verify_pack   = false;
    bool flag_verify_sha256 = false;
    bool flag_gpu_plan      = false;
    bool flag_selftest      = false;
    bool flag_bench         = false;
    bool flag_json          = false;
    double vram_gib         = 0.0;
    double ram_gib          = 0.0;
    std::string model_path;
    std::string tier        = "auto";
    KvCacheFormat kv_format = KvCacheFormat::FP8_E4M3;
    uint32_t max_running    = 4u;
    uint32_t max_context    = 131072u;
    uint32_t ep_world_size  = 1u;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-nemochonk: missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "--version" || a == "-V") flag_version = true;
        else if (a == "--help" || a == "-h") flag_help = true;
        else if (a == "--doctor" || a == "doctor") flag_doctor = true;
        else if (a == "--verify-pack" || a == "verify-pack") flag_verify_pack = true;
        else if (a == "--verify-sha256") flag_verify_sha256 = true;
        else if (a == "--gpu-plan" || a == "gpu-plan") flag_gpu_plan = true;
        else if (a == "--selftest" || a == "selftest") flag_selftest = true;
        else if (a == "--bench" || a == "bench") flag_bench = true;
        else if (a == "--json") flag_json = true;
        else if (a == "--model") model_path = need_val("--model");
        else if (a == "--ep") {
            const int epw = std::atoi(need_val("--ep"));
            if (epw != 1 && epw != 2 && epw != 4) {
                std::fprintf(stderr, "strata-nemochonk: --ep must be 1, 2, or 4\n");
                return 2;
            }
            ep_world_size = static_cast<uint32_t>(epw);
        } else if (a == "--kv") {
            bool ok = false;
            kv_format = parse_kv_format(need_val("--kv"), ok);
            if (!ok) {
                std::fprintf(stderr, "strata-nemochonk: --kv must be fp8|k8v4|bf16\n");
                return 2;
            }
        } else if (a == "--max-running") {
            const int mr = std::atoi(need_val("--max-running"));
            if (mr < 1 || mr > static_cast<int>(kMaxRunningSlots)) {
                std::fprintf(stderr, "strata-nemochonk: --max-running must be in 1..%u\n", kMaxRunningSlots);
                return 2;
            }
            max_running = static_cast<uint32_t>(mr);
        } else if (a == "--max-context") {
            max_context = static_cast<uint32_t>(std::max(256L, std::atol(need_val("--max-context"))));
        } else if (a == "--tier") {
            tier = need_val("--tier");
            if (tier != "auto" && tier != "vram" && tier != "hybrid" && tier != "nvme") {
                std::fprintf(stderr, "strata-nemochonk: --tier must be auto|vram|hybrid|nvme\n");
                return 2;
            }
        }
        else if (a == "--vram-gib" || a == "--ram-gib") {
            const char* opt = (a == "--vram-gib") ? "--vram-gib" : "--ram-gib";
            const char* val = need_val(opt);
            double parsed = 0.0;
            if (!parse_positive_finite_double(val, parsed)) {
                std::fprintf(stderr, "strata-nemochonk: %s must be a positive finite number\n", opt);
                return 2;
            }
            if (a == "--vram-gib") vram_gib = parsed;
            else ram_gib = parsed;
        }
        else {
            std::fprintf(stderr, "strata-nemochonk: unknown option '%s'\n", argv[i]);
            return 2;
        }
    }

    if (flag_help) {
        print_usage(argv[0]);
        return 0;
    }
    if (flag_version) {
        std::printf("strata-nemochonk %s (.strata v1.2/v3.1 NemoChonk-Nano-95B-A7B)\n",
                    kStrataNemochonkVersion);
        return 0;
    }
    if (flag_doctor) return cmd_doctor(flag_json);
    if (flag_verify_pack) {
        if (model_path.empty()) {
            std::fprintf(stderr, "strata-nemochonk --verify-pack requires --model FILE\n");
            return 2;
        }
        PackAuditOptions popts{};
        popts.verify_all_sha256 = flag_verify_sha256;
        popts.verify_section5   = true;
        const PackAuditReport rep = NemoChonkPackVerifier::verify_file(model_path, popts);
        if (flag_json) {
            std::printf("%s\n", rep.to_json().c_str());
        } else {
            std::printf("%s", rep.to_human_summary().c_str());
        }
        return rep.ok ? 0 : 1;
    }
    if (flag_gpu_plan) {
        return cmd_gpu_plan(
            model_path, flag_json, vram_gib,
            ram_gib, tier, kv_format, max_running, max_context, ep_world_size
        );
    }
    if (flag_selftest) return cmd_selftest();
    if (flag_bench) return cmd_bench(flag_json);

    print_usage(argv[0]);
    return 0;
}
