// ncx_bench_json_test.cpp - CPU-only regression test for the dynamic `ncx bench` JSON formatter.
#include "ncx_bench_json.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

}  // namespace

int main() {
    // >512-byte formatted string must be appended completely (the old fixed char buf[512] truncated here).
    {
        std::string out = "head:";
        const std::string big(900, 'x');
        const bool ok = ncx::appendf(out, "%.*s:tail", (int)big.size(), big.c_str());
        check(ok, "appendf long format succeeds");
        check(out == "head:" + big + ":tail", "appendf long format not truncated");
    }
    // The full bench tail with realistic counters exceeds the old 512-byte buffer and must end with the last fields.
    {
        ncx::BenchTail b;
        b.decode_tok_s = 12.34;
        b.decode_tokens = 128;
        b.vram_used_gib = 5.75;
        b.vram_free_mib = 64.0;
        b.ram_used_gib = 1.25;
        b.ssd_reads = true;
        b.ssd_read_count = 987654321ull;
        b.expert_hit_rate = 0.4321;
        b.expert_pcie_share = 0.2345;
        b.expert_cpu_share = 0.3334;
        b.expert_vram_hits = 111111ull;
        b.expert_pcie_loads = 222222ull;
        b.expert_cpu_computes = 333333ull;
        b.expert_requests = 666666ull;
        b.expert_mode = "pool";
        b.expert_bytes_fetched_decode_gib = 2.5;
        b.expert_evictions = 444444ull;
        b.expert_promo_submitted = 555555ull;
        b.expert_promo_completed = 444444ull;
        b.expert_promo_pending = 111111ull;
        b.expert_promo_skipped = 666666ull;
        b.expert_promo_skip_heat = 1111ull;
        b.expert_promo_skip_margin = 2222ull;
        b.expert_promo_skip_noslot = 3333ull;
        b.expert_promo_skip_budget = 4444ull;
        b.expert_promo_bytes_mib = 777.5;
        b.expert_promo_events = 8888ull;
        b.expert_promo_waits = 9999ull;
        b.expert_cpu_batches = 1234ull;
        b.expert_cpu_jobs = 5678ull;
        b.expert_cpu_pool_wait_ms = 12.345;
        b.expert_cpu_pool_batch_ms = 67.890;
        b.expert_cpu_overflow = 4321ull;
        b.expert_scratch_groups = 77ull;
        b.expert_tmp_scratch = 88ull;
        b.expert_gpu_loads_pinned = 101ull;
        b.expert_gpu_loads_pageable = 102ull;
        b.expert_gpu_loads_pack = 103ull;
        b.expert_cpu_pinned = 201ull;
        b.expert_cpu_pageable = 202ull;
        b.expert_cpu_pack = 203ull;
        b.expert_pack_accesses = 301ull;
        b.expert_pack_access_bytes = 302ull;
        b.expert_disk_read_bytes = 303ull;
        b.expert_stage_copies = 401ull;
        b.expert_stage_waits = 402ull;
        b.expert_readahead_jobs = 403ull;
        b.expert_readahead_bytes = 404ull;
        b.expert_pinned_experts = 501ull;
        b.expert_pageable_experts = 502ull;
        b.expert_pack_experts = 503ull;
        b.expert_pinned_gib = 1.25;
        b.expert_pageable_gib = 2.5;
        b.expert_pack_gib = 3.75;
        b.expert_pin_failures = 601ull;
        b.expert_pageable_failures = 602ull;
        b.ram_available_gib = 61.5;
        b.ram_reserve_gib = 2.0;
        b.ram_budget_gib = 59.5;
        b.ram_mandatory_gib = 8.25;
        b.ram_allocated_gib = 52.75;
        b.max_ctx = 8192;
        b.tmax = 4096;

        std::string json = "{\"prefill_tok_s\":{\"4096\":12.3";
        const bool ok = ncx::append_bench_tail_json(json, b);
        check(ok, "bench tail append succeeds");
        check(json.size() > 895, "bench tail full length exceeds old 512-byte buffer");
        check(json.find("\"expert_promo_skip_margin\":2222") != std::string::npos,
              "bench tail contains promo skip margin field");
        check(json.find("\"expert_promo_skip_noslot\":3333") != std::string::npos,
              "bench tail continues past the old truncation point");
        const std::string suffix =
            ",\"expert_cpu_overflow\":4321,\"expert_scratch_groups\":77,\"expert_tmp_scratch\":88,"
            "\"expert_gpu_loads_pinned\":101,\"expert_gpu_loads_pageable\":102,\"expert_gpu_loads_pack\":103,"
            "\"expert_cpu_pinned\":201,\"expert_cpu_pageable\":202,\"expert_cpu_pack\":203,"
            "\"expert_pack_accesses\":301,\"expert_pack_access_bytes\":302,\"expert_disk_read_bytes\":303,"
            "\"expert_stage_copies\":401,\"expert_stage_waits\":402,\"expert_readahead_jobs\":403,\"expert_readahead_bytes\":404,"
            "\"expert_pinned_experts\":501,\"expert_pageable_experts\":502,\"expert_pack_experts\":503,"
            "\"expert_pinned_gib\":1.250,\"expert_pageable_gib\":2.500,\"expert_pack_gib\":3.750,"
            "\"expert_pin_failures\":601,\"expert_pageable_failures\":602,"
            "\"ram_available_gib\":61.500,\"ram_reserve_gib\":2.000,\"ram_budget_gib\":59.500,"
            "\"ram_mandatory_gib\":8.250,\"ram_allocated_gib\":52.750,\"max_ctx\":8192,\"tmax\":4096}";
        check(json.size() >= suffix.size() &&
                  json.compare(json.size() - suffix.size(), suffix.size(), suffix) == 0,
              "bench tail ends with closing fields, no truncation");
    }
    if (g_fails) {
        std::fprintf(stderr, "FAIL: ncx_bench_json_test (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("PASS: ncx_bench_json_test\n");
    return 0;
}
