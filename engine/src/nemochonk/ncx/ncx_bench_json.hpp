// ncx_bench_json.hpp - dynamic formatting helpers for `ncx bench` JSON (CPU-only testable).
#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ncx {

// Append printf-formatted text to out, growing the destination as needed.
// Returns false when formatting fails; callers must fail loudly instead of emitting truncated JSON.
inline bool appendf(std::string& out, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int need = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return false;
    }
    const size_t old = out.size();
    out.resize(old + (size_t)need + 1);
    const int got = std::vsnprintf(out.data() + old, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    if (got != need) {
        out.resize(old);
        return false;
    }
    out.resize(old + (size_t)need);
    return true;
}

struct BenchTail {
    double decode_tok_s = 0.0;
    int decode_tokens = 0;
    double vram_used_gib = 0.0;
    double vram_free_mib = 0.0;
    double ram_used_gib = 0.0;
    bool ssd_reads = false;
    uint64_t ssd_read_count = 0;
    double expert_hit_rate = 0.0;
    double expert_pcie_share = 0.0;
    double expert_cpu_share = 0.0;
    uint64_t expert_vram_hits = 0;
    uint64_t expert_pcie_loads = 0;
    uint64_t expert_cpu_computes = 0;
    uint64_t expert_requests = 0;
    const char* expert_mode = "pool";
    double expert_bytes_fetched_decode_gib = 0.0;
    uint64_t expert_evictions = 0;
    uint64_t expert_promo_submitted = 0;
    uint64_t expert_promo_completed = 0;
    uint64_t expert_promo_pending = 0;
    uint64_t expert_promo_skipped = 0;
    uint64_t expert_promo_skip_heat = 0;
    uint64_t expert_promo_skip_margin = 0;
    uint64_t expert_promo_skip_noslot = 0;
    uint64_t expert_promo_skip_budget = 0;
    double expert_promo_bytes_mib = 0.0;
    uint64_t expert_promo_events = 0;
    uint64_t expert_promo_waits = 0;
    uint64_t expert_cpu_batches = 0;
    uint64_t expert_cpu_jobs = 0;
    double expert_cpu_pool_wait_ms = 0.0;
    double expert_cpu_pool_batch_ms = 0.0;
    uint64_t expert_cpu_overflow = 0;
    uint64_t expert_scratch_groups = 0;
    uint64_t expert_tmp_scratch = 0;
    uint64_t expert_gpu_loads_pinned = 0;
    uint64_t expert_gpu_loads_pageable = 0;
    uint64_t expert_gpu_loads_pack = 0;
    uint64_t expert_cpu_pinned = 0;
    uint64_t expert_cpu_pageable = 0;
    uint64_t expert_cpu_pack = 0;
    uint64_t expert_pack_accesses = 0;
    uint64_t expert_pack_access_bytes = 0;
    uint64_t expert_disk_read_bytes = 0;
    uint64_t expert_stage_copies = 0;
    uint64_t expert_stage_waits = 0;
    uint64_t expert_readahead_jobs = 0;
    uint64_t expert_readahead_bytes = 0;
    uint64_t expert_pinned_experts = 0;
    uint64_t expert_pageable_experts = 0;
    uint64_t expert_pack_experts = 0;
    double expert_pinned_gib = 0.0;
    double expert_pageable_gib = 0.0;
    double expert_pack_gib = 0.0;
    uint64_t expert_pin_failures = 0;
    uint64_t expert_pageable_failures = 0;
    double ram_available_gib = 0.0;
    double ram_reserve_gib = 0.0;
    double ram_budget_gib = 0.0;
    double ram_mandatory_gib = 0.0;
    double ram_allocated_gib = 0.0;
    int max_ctx = 0;
    int tmax = 0;
};

// Append the closing of the prefill_tok_s object and every decode/expert field of the bench JSON.
inline bool append_bench_tail_json(std::string& out, const BenchTail& b) {
    return appendf(out,
        "},\"decode_tok_s\":%.2f,\"decode_tokens\":%d,\"vram_used_gib\":%.2f,\"vram_free_mib\":%.0f,\"ram_used_gib\":%.2f,\"ssd_reads\":%s,\"ssd_read_count\":%llu,"
        "\"expert_hit_rate\":%.4f,\"expert_pcie_share\":%.4f,\"expert_cpu_share\":%.4f,\"expert_vram_hits\":%llu,\"expert_pcie_loads\":%llu,"
        "\"expert_cpu_computes\":%llu,\"expert_requests\":%llu,\"expert_mode\":\"%s\",\"expert_bytes_fetched_decode_gib\":%.3f,"
        "\"expert_evictions\":%llu,\"expert_promo_submitted\":%llu,\"expert_promo_completed\":%llu,\"expert_promo_pending\":%llu,"
        "\"expert_promo_skipped\":%llu,\"expert_promo_skip_heat\":%llu,\"expert_promo_skip_margin\":%llu,"
        "\"expert_promo_skip_noslot\":%llu,\"expert_promo_skip_budget\":%llu,\"expert_promo_bytes_mib\":%.3f,"
        "\"expert_promo_events\":%llu,\"expert_promo_waits\":%llu,\"expert_cpu_batches\":%llu,\"expert_cpu_jobs\":%llu,"
        "\"expert_cpu_pool_wait_ms\":%.3f,\"expert_cpu_pool_batch_ms\":%.3f,\"expert_cpu_overflow\":%llu,"
        "\"expert_scratch_groups\":%llu,\"expert_tmp_scratch\":%llu,"
        "\"expert_gpu_loads_pinned\":%llu,\"expert_gpu_loads_pageable\":%llu,\"expert_gpu_loads_pack\":%llu,"
        "\"expert_cpu_pinned\":%llu,\"expert_cpu_pageable\":%llu,\"expert_cpu_pack\":%llu,"
        "\"expert_pack_accesses\":%llu,\"expert_pack_access_bytes\":%llu,\"expert_disk_read_bytes\":%llu,"
        "\"expert_stage_copies\":%llu,\"expert_stage_waits\":%llu,\"expert_readahead_jobs\":%llu,\"expert_readahead_bytes\":%llu,"
        "\"expert_pinned_experts\":%llu,\"expert_pageable_experts\":%llu,\"expert_pack_experts\":%llu,"
        "\"expert_pinned_gib\":%.3f,\"expert_pageable_gib\":%.3f,\"expert_pack_gib\":%.3f,"
        "\"expert_pin_failures\":%llu,\"expert_pageable_failures\":%llu,"
        "\"ram_available_gib\":%.3f,\"ram_reserve_gib\":%.3f,\"ram_budget_gib\":%.3f,"
        "\"ram_mandatory_gib\":%.3f,\"ram_allocated_gib\":%.3f,\"max_ctx\":%d,\"tmax\":%d}",
        b.decode_tok_s, b.decode_tokens, b.vram_used_gib, b.vram_free_mib, b.ram_used_gib,
        b.ssd_reads ? "true" : "false", (unsigned long long)b.ssd_read_count,
        b.expert_hit_rate, b.expert_pcie_share, b.expert_cpu_share,
        (unsigned long long)b.expert_vram_hits, (unsigned long long)b.expert_pcie_loads,
        (unsigned long long)b.expert_cpu_computes, (unsigned long long)b.expert_requests,
        b.expert_mode, b.expert_bytes_fetched_decode_gib, (unsigned long long)b.expert_evictions,
        (unsigned long long)b.expert_promo_submitted, (unsigned long long)b.expert_promo_completed,
        (unsigned long long)b.expert_promo_pending, (unsigned long long)b.expert_promo_skipped,
        (unsigned long long)b.expert_promo_skip_heat, (unsigned long long)b.expert_promo_skip_margin,
        (unsigned long long)b.expert_promo_skip_noslot, (unsigned long long)b.expert_promo_skip_budget,
        b.expert_promo_bytes_mib, (unsigned long long)b.expert_promo_events,
        (unsigned long long)b.expert_promo_waits, (unsigned long long)b.expert_cpu_batches,
        (unsigned long long)b.expert_cpu_jobs, b.expert_cpu_pool_wait_ms, b.expert_cpu_pool_batch_ms,
        (unsigned long long)b.expert_cpu_overflow, (unsigned long long)b.expert_scratch_groups,
        (unsigned long long)b.expert_tmp_scratch,
        (unsigned long long)b.expert_gpu_loads_pinned, (unsigned long long)b.expert_gpu_loads_pageable,
        (unsigned long long)b.expert_gpu_loads_pack, (unsigned long long)b.expert_cpu_pinned,
        (unsigned long long)b.expert_cpu_pageable, (unsigned long long)b.expert_cpu_pack,
        (unsigned long long)b.expert_pack_accesses, (unsigned long long)b.expert_pack_access_bytes,
        (unsigned long long)b.expert_disk_read_bytes, (unsigned long long)b.expert_stage_copies,
        (unsigned long long)b.expert_stage_waits, (unsigned long long)b.expert_readahead_jobs,
        (unsigned long long)b.expert_readahead_bytes, (unsigned long long)b.expert_pinned_experts,
        (unsigned long long)b.expert_pageable_experts, (unsigned long long)b.expert_pack_experts,
        b.expert_pinned_gib, b.expert_pageable_gib, b.expert_pack_gib,
        (unsigned long long)b.expert_pin_failures, (unsigned long long)b.expert_pageable_failures,
        b.ram_available_gib, b.ram_reserve_gib, b.ram_budget_gib, b.ram_mandatory_gib, b.ram_allocated_gib,
        b.max_ctx, b.tmax);
}

}  // namespace ncx
