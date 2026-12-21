// ncx_ram_budget_test.cpp - CPU-only tests for host RAM budgeting, cgroup parsing,
// four-tier placement, backoff/fallback and staging/source-home decisions.
#include "ncx_ram_budget.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace ncx::rambudget;

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

void write_file(const std::filesystem::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f << s;
}

HostSample sample_bytes(uint64_t avail, uint64_t limit = 0, uint64_t usage = 0, uint64_t reclaim = 0) {
    HostSample s;
    s.mem_available = avail;
    if (limit) {
        s.cgroup = true;
        s.cgroup_v2 = true;
        s.cgroup_limit = limit;
        s.cgroup_usage = usage;
        s.cgroup_reclaimable = reclaim;
    }
    return s;
}

void test_meminfo_and_cgroup() {
    uint64_t v = 0;
    check(parse_meminfo_available("MemTotal: 65536 kB\nMemFree: 100 kB\nMemAvailable: 12345 kB\n", v) && v == 12345ull * 1024ull,
          "parse MemAvailable kB");
    check(!parse_meminfo_available("MemTotal: 100 kB\n", v), "missing MemAvailable rejected");
    check(!parse_u64_token("max", v), "cgroup max token rejected");
    check(parse_u64_token(" 4096\n", v) && v == 4096, "u64 token whitespace");

    check(parse_cgroup_reclaimable("file 100\ninactive_file 80\nanon 200\n", true) == 80,
          "cgroup v2 reclaimable is inactive_file only");
    check(parse_cgroup_reclaimable("file 40\ninactive_file 70\nanon 200\n", true) == 70,
          "cgroup v2 reclaimable ignores active file/cache");
    check(parse_cgroup_reclaimable("file 100\nshmem 80\nanon 200\n", true) == 0,
          "cgroup v2 file without inactive_file is not treated as reclaimable");
    check(parse_cgroup_reclaimable("cache 50\ntotal_cache 120\ntotal_inactive_file 90\n", false) == 90,
          "cgroup v1 reclaimable is inactive_file only");
    check(parse_cgroup_reclaimable("inactive_file 70\ntotal_inactive_file 90\n", false) == 70,
          "cgroup v1 conservatively takes min(local, total) inactive_file");
    check(parse_cgroup_reclaimable("cache 50\ntotal_cache 120\n", false) == 0,
          "cgroup v1 cache counts are not treated as reclaimable");

    // temp files emulate /proc/meminfo and cgroup v2
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ncx_ram_budget_test";
    std::filesystem::create_directories(dir);
    HostPaths paths;
    paths.meminfo = (dir / "meminfo").string();
    paths.self_cgroup = (dir / "self_cgroup");  // nonexistent: direct paths are used
    paths.cg_v2_max = (dir / "cg2.max").string();
    paths.cg_v2_current = (dir / "cg2.current").string();
    paths.cg_v2_stat = (dir / "cg2.stat").string();
    paths.cg_v1_limit = (dir / "cg1.limit").string();
    paths.cg_v1_usage = (dir / "cg1.usage").string();
    paths.cg_v1_stat = (dir / "cg1.stat").string();
    write_file(paths.meminfo, "MemTotal: 65536 kB\nMemAvailable: 8192 kB\n");
    write_file(paths.cg_v2_max, "10737418240\n");
    write_file(paths.cg_v2_current, "8589934592\n");
    write_file(paths.cg_v2_stat, "anon 4294967296\nfile 4294967296\ninactive_file 2147483648\n");
    HostSample s = load_host_sample(paths);
    check(s.mem_available == 8ull * 1024ull * 1024ull && s.probe_ok, "load meminfo temp file");
    check(s.cgroup && s.cgroup_v2, "load v2 temp files");
    check(s.cgroup_limit == 10ull * kGiB && s.cgroup_usage == 8ull * kGiB && s.cgroup_reclaimable == 2ull * kGiB,
          "load v2 values and conservative inactive_file reclaimable");
    // eff used = 8 GiB - 2 GiB = 6 GiB; limit 10 GiB -> cg avail 4 GiB; host MemAvailable is 8 MiB
    check(effective_available_bytes(s) == 8ull * 1024ull * 1024ull, "min(host, cgroup) keeps smaller host");
    s.mem_available = 64ull * kGiB;
    check(effective_available_bytes(s) == 4ull * kGiB, "cgroup limit with reclaimable inactive file cache");

    // A parsed MemAvailable of zero is a known value, not a missing probe: cgroup headroom must not replace it.
    write_file(paths.meminfo, "MemTotal: 65536 kB\nMemAvailable: 0 kB\n");
    HostSample z = load_host_sample(paths);
    check(z.mem_available == 0 && z.mem_available_known && z.probe_ok, "zero MemAvailable loads as known");
    check(host_available_known(z), "known zero MemAvailable still has a valid probe");
    check(effective_available_bytes(z) == 0, "known zero MemAvailable does not fall back to cgroup availability");
    write_file(paths.meminfo, "MemTotal: 65536 kB\nMemAvailable: 8192 kB\n");

    // Nested cgroup path from /proc/self/cgroup: tightest finite ancestor/leaf wins.
    {
        const std::filesystem::path cg = dir / "cg_hier";
        const std::filesystem::path leaf = cg / "user.slice" / "session.scope";
        std::filesystem::create_directories(leaf);
        write_file(cg / "memory.max", "32212254720\n");          // root: 30 GiB
        write_file(cg / "memory.current", "12884901888\n");      // 12 GiB
        write_file(cg / "memory.stat", "inactive_file 2147483648\n");  // 2 GiB
        write_file(cg / "user.slice" / "memory.max", "12884901888\n");  // 12 GiB
        write_file(cg / "user.slice" / "memory.current", "10737418240\n");  // 10 GiB
        write_file(cg / "user.slice" / "memory.stat", "inactive_file 2147483648\n");  // 2 GiB -> 4 GiB avail
        write_file(leaf / "memory.max", "max\n");
        write_file(leaf / "memory.current", "8589934592\n");
        write_file(leaf / "memory.stat", "inactive_file 1073741824\n");
        HostPaths hp;
        hp.meminfo = (dir / "missing_meminfo").string();
        hp.self_cgroup = (dir / "self_cgroup_nested").string();
        write_file(hp.self_cgroup, "0::/user.slice/session.scope\n");
        hp.cg_v2_max = (cg / "memory.max").string();
        hp.cg_v2_current = (cg / "memory.current").string();
        hp.cg_v2_stat = (cg / "memory.stat").string();
        hp.cg_v1_limit = (dir / "missing_v1.limit").string();
        hp.cg_v1_usage = (dir / "missing_v1.usage").string();
        hp.cg_v1_stat = (dir / "missing_v1.stat").string();
        HostSample hs = load_host_sample(hp);
        check(hs.probe_ok && hs.cgroup && hs.cgroup_v2, "nested cgroup path resolved from /proc/self/cgroup");
        check(hs.cgroup_limit == 12ull * kGiB && hs.cgroup_usage == 10ull * kGiB && hs.cgroup_reclaimable == 2ull * kGiB,
              "nested hierarchy keeps tightest finite level");
        check(effective_available_bytes(hs) == 4ull * kGiB, "nested cgroup available from tightest level");
        check(parse_self_cgroup("0::/user.slice/session.scope\n").v2_path == "/user.slice/session.scope",
              "parse v2 self cgroup path");
        check(parse_self_cgroup("5:memory,cpu:/nested\n").v1 && parse_self_cgroup("5:memory,cpu:/nested\n").v1_path == "/nested",
              "parse v1 memory controller path");
    }

    // v2 max= "max" must fall back to v1 (if present), not treat v2 as valid.
    write_file(paths.cg_v2_max, "max\n");
    write_file(paths.cg_v1_limit, "64424509440\n");
    write_file(paths.cg_v1_usage, "32212254720\n");
    write_file(paths.cg_v1_stat, "total_inactive_file 10737418240\n");
    s = load_host_sample(paths);
    check(s.cgroup && !s.cgroup_v2 && s.cgroup_limit == 60ull * kGiB && s.cgroup_reclaimable == 10ull * kGiB,
          "v1 fallback when v2 max is max");
    s.mem_available = 64ull * kGiB;
    // v1 eff_used = 30 - 10 = 20 GiB; avail = 40 GiB; min(host 64, 40) = 40
    check(effective_available_bytes(s) == 40ull * kGiB, "v1 effective available with cache");
    // v1 unlimited-style huge limit is ignored
    s.cgroup_limit = 9223372036854771712ull;
    check(effective_available_bytes(s) == 64ull * kGiB, "huge v1 limit ignored");
    // usage below reclaimable clamps to zero used -> limit available
    HostSample c = sample_bytes(0, 4ull * kGiB, 1ull * kGiB, 3ull * kGiB);
    check(effective_available_bytes(c) == 4ull * kGiB, "cgroup usage < reclaimable clamps");
    std::filesystem::remove_all(dir);
}

HostBudgetInputs base_inputs(uint64_t avail_gib) {
    HostBudgetInputs in;
    in.host = sample_bytes(avail_gib * kGiB);
    in.keep_gib = 2.0;
    in.kv_host = 4ull * kGiB;
    in.embeddings = 1ull * kGiB;
    in.checkpoints = kGiB / 4;
    in.parking = 2ull * kGiB;
    in.cpu_workers = 8ull * kMiB;
    in.cpu_staging = 1ull * kMiB;
    in.pinned_fixed = 32ull * kMiB;
    in.pageable_fixed = 2ull * kMiB;
    in.load_peak = 12ull * kGiB;
    return in;
}

void test_host_budget() {
    // 64 GiB host, 2 GiB reserve -> base 62 GiB; mandatory ~8.28 GiB; expert budget ~53.7 GiB
    HostBudgetInputs in = base_inputs(64);
    HostBudgetResult r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(r.ok, "64 GiB budget ok");
    check(r.available == 64ull * kGiB && r.reserve == 2ull * kGiB && r.base_budget == 62ull * kGiB, "auto base = avail - reserve");
    const uint64_t expected_mand = in.kv_host + in.embeddings + in.checkpoints + in.parking + in.cpu_workers +
                                   in.cpu_staging + in.pinned_fixed + in.pageable_fixed;
    check(r.mandatory_no_stage == expected_mand && r.mandatory == expected_mand, "no double count of mandatory fields");
    check(r.all_experts_fit_pinned && r.staging_bytes == 0 && !r.staging_budgeted,
          "full expert bank fits pinned -> no staging ring reserved");
    check(r.expert_tier_budget == r.base_budget - expected_mand, "expert tier budget exact");

    // Limited RAM: 32 GiB host, 44 GiB bank does not fit pinned; staging ring counted once.
    in = base_inputs(32);
    r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(r.ok && !r.all_experts_fit_pinned && r.staging_budgeted && r.staging_bytes == 64ull * kMiB,
          "partial RAM reserves expert staging ring");
    check(r.mandatory == expected_mand + 64ull * kMiB && r.expert_tier_budget == 30ull * kGiB - expected_mand - 64ull * kMiB,
          "staging counted once in mandatory");

    // Tight budget where the full ring cannot be reserved: fall back without staging reserve (synchronous copies).
    HostBudgetInputs tight;
    tight.host = sample_bytes(64ull * kGiB);
    tight.keep_gib = 2.0;
    tight.explicit_budget = true;
    tight.explicit_gib = 1.52;
    tight.kv_host = 1ull * kGiB;
    tight.embeddings = 512ull * kMiB;
    tight.load_peak = 1ull * kGiB;
    r = plan_host_budget(tight, 44ull * kGiB, 64ull * kMiB);
    check(r.ok && !r.staging_budgeted && r.staging_bytes == 0 && r.expert_tier_budget > 0 &&
              r.expert_tier_budget < 64ull * kMiB,
          "staging skipped when ring does not fit, leftover experts budget kept");

    // Explicit budget lower than available.
    in = base_inputs(64);
    in.explicit_budget = true;
    in.explicit_gib = 16.0;
    r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(r.ok && r.base_budget == 16ull * kGiB && !r.explicit_was_capped, "explicit RAM budget honored");
    // Explicit budget above available - reserve is capped to avoid swap.
    in.explicit_gib = 100.0;
    r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(r.ok && r.base_budget == 62ull * kGiB && r.explicit_was_capped, "explicit budget capped by available reserve");

    // Mandatory allocations exceed budget -> explicit error.
    in = base_inputs(8);
    r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(!r.ok && r.error.find("mandatory") != std::string::npos, "mandatory > budget is an explicit error");
    // Transient load peak exceeds budget -> explicit error.
    in = base_inputs(16);
    in.load_peak = 20ull * kGiB;
    r = plan_host_budget(in, 44ull * kGiB, 64ull * kMiB);
    check(!r.ok && r.error.find("load host peak") != std::string::npos, "load peak > budget is an explicit error");

    // Unavailable host probe: auto fails clearly, explicit --ram-gib remains authoritative.
    HostBudgetInputs unk;
    unk.host = HostSample{};  // no meminfo/cgroup data
    unk.keep_gib = 2.0;
    unk.kv_host = 1ull * kGiB;
    unk.embeddings = 1ull * kGiB;
    unk.load_peak = 4ull * kGiB;
    unk.explicit_budget = true;
    unk.explicit_gib = 20.0;
    r = plan_host_budget(unk, 10ull * kGiB, 64ull * kMiB);
    check(r.ok && r.base_budget == 20ull * kGiB && !r.explicit_was_capped,
          "explicit budget works when host probe is unavailable");
    check(!host_available_known(unk.host), "empty host sample is unknown");
    check(pageable_allowance(7ull * kGiB, unk.host, 2.0, 4.0) == 7ull * kGiB,
          "pageable allowance honors explicit leftover when host probe is unavailable");
    unk.explicit_budget = false;
    r = plan_host_budget(unk, 10ull * kGiB, 64ull * kMiB);
    check(!r.ok && r.error.find("probe unavailable") != std::string::npos,
          "auto budget without host probe fails with explicit diagnostic");
}

void test_pageable_allowance() {
    // fresh available 32 GiB, keep 2, pageable min free 4 -> by_avail 28 GiB.
    HostSample fresh = sample_bytes(32ull * kGiB);
    check(pageable_allowance(40ull * kGiB, fresh, 2.0, 4.0) == 28ull * kGiB,
          "pageable limited by available - 4 GiB reserve");
    check(pageable_allowance(10ull * kGiB, fresh, 2.0, 4.0) == 10ull * kGiB,
          "pageable limited by leftover budget");
    HostSample low = sample_bytes(3ull * kGiB);
    check(pageable_allowance(10ull * kGiB, low, 2.0, 4.0) == 0, "pageable refuses to eat system reserve");
    HostSample cg = sample_bytes(64ull * kGiB, 8ull * kGiB, 7ull * kGiB, 2ull * kGiB);
    // cg eff used 5 GiB -> avail 3 GiB < 4 GiB -> 0
    check(pageable_allowance(10ull * kGiB, cg, 2.0, 4.0) == 0, "pageable respects cgroup availability");
}

void test_pool_backoff_small_pool() {
    // 1M context on the 6 GB test card: pool ~309 MiB, minimum 24 max-size slots (~77 MiB).
    const uint64_t unit = 16384;
    const uint64_t min_pool = 76ull * 1024ull * 1024ull;
    uint64_t pool = 323682304ull;
    const uint64_t first = pool_backoff_bytes(pool, min_pool, unit);
    check(first > 0 && first < pool && first >= min_pool && first % unit == 0,
          "1M pool OOM backoff makes progress above minimum");
    int steps = 0;
    while (uint64_t next = pool_backoff_bytes(pool, min_pool, unit)) {
        check(next < pool && next >= min_pool && next % unit == 0, "pool backoff strictly decreases and stays aligned");
        pool = next;
        if (++steps > 64) { check(false, "pool backoff converges"); break; }
    }
    check(steps >= 1 && steps <= 32, "pool backoff reaches minimum pool in bounded steps");
    check(pool >= min_pool, "pool never steps below the minimum");
    check(pool_backoff_bytes(min_pool, min_pool, unit) == 0, "minimum pool has no further backoff");
    check(pool_backoff_bytes(min_pool + unit / 2, min_pool + unit, unit) == 0, "sub-unit pool cannot back off");
}

void test_placement_mixed_sizes() {
    // Mixed 1680/2208/3264 KiB slabs; order is host priority (density).
    const uint32_t K1 = 1680u << 10, K2 = 2208u << 10, K3 = 3264u << 10;
    std::vector<uint32_t> bytes = {K3, K2, K1, K2, K3};
    std::vector<int> order = {2, 1, 0, 3, 4};
    // Budget fits K1+K2+K1-like leftovers: place expert2 (K1), expert1 (K2), expert0 doesn't fit (K3), expert3 (K2) doesn't fit, expert4 doesn't fit.
    uint64_t budget = K1 + K2 + (K1 / 2);
    ExpertPlacement pl = place_experts(order, bytes, nullptr, budget);
    check(pl.chosen.size() == 2 && pl.chosen[0] == 2 && pl.chosen[1] == 1, "mixed-size greedy skips non-fitting slab");
    check(pl.bytes == K1 + K2 && pl.offsets[2] == 0 && pl.offsets[1] == (int64_t)K1 && pl.offsets[0] == -1,
          "offsets match exact mixed slab sizes");
    // Smaller slab later in order fills the leftover even after a large non-fitting slab.
    std::vector<uint32_t> bytes2 = {K3, K2, K1};
    std::vector<int> order2 = {0, 1, 2};
    uint64_t budget2 = K3 + K1;
    // order0 K3 fits, order1 K2 doesn't, order2 K1 fits -> tests continue after skip
    ExpertPlacement pl2 = place_experts(order2, bytes2, nullptr, budget2);
    check(pl2.chosen.size() == 2 && pl2.chosen[0] == 0 && pl2.chosen[1] == 2 && pl2.bytes == K3 + K1,
          "placement continues past a skipped large slab");
    // Already pinned mask prevents duplicate placement.
    std::vector<int64_t> already(bytes2.size(), -1);
    already[0] = 0;
    ExpertPlacement pg = place_experts(order2, bytes2, &already, 10ull * kGiB);
    check(pg.offsets[0] == -1 && pg.chosen.size() == 2 && pg.chosen[0] == 1 && pg.chosen[1] == 2,
          "pageable skips pinned experts (no duplicates)");
    uint64_t all = K3 + K2 + K1;
    ExpertPlacement pf = place_experts(order2, bytes2, nullptr, all);
    check(pf.chosen.size() == 3 && pf.bytes == all, "full bank fits when budget equals sum");
    ExpertPlacement pz = place_experts(order2, bytes2, nullptr, 0);
    check(pz.chosen.empty() && pz.bytes == 0, "zero budget places nothing");
}

void test_host_order() {
    std::vector<int> vram_order = {0, 1, 2, 3, 4};  // hot prefix 0,1; others 2,3,4
    std::vector<float> p_hit = {0.9f, 0.8f, 0.1f, 0.4f, 0.2f};
    std::vector<uint32_t> bytes = {100, 100, 100, 200, 100};
    // non-hot density: 2 = .1/100=.001; 4=.2/100=.002; 3=.4/200=.002 tie -> p_hit .4 > .2; so 3 then 4 then 2
    // hot appended coldest-to-hottest: 1 then 0
    std::vector<int> ho = host_order_from_vram_order(vram_order, 2, p_hit, bytes);
    const std::vector<int> expect = {3, 4, 2, 1, 0};
    check(ho == expect, "host order non-resident density first, hot reverse last");
    // With budget that fits only non-hot, hot experts are not duplicated in host tiers.
    ExpertPlacement pl = place_experts(ho, bytes, nullptr, 400);
    check(pl.chosen.size() == 3 && pl.chosen[0] == 3 && pl.chosen[1] == 4 && pl.chosen[2] == 2,
          "tight budget fills non-resident experts before hot set");
}

void test_pinned_backoff_mock() {
    const uint32_t S = 1000u;
    std::vector<uint32_t> bytes(8, S);
    std::vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
    // Always fails: no pointer/offsets published, progressive decreasing attempts, bounded count.
    {
        int calls = 0;
        auto fail = [&](uint64_t) -> uint8_t* { ++calls; return nullptr; };
        PinnedAllocResult r = allocate_pinned_with_backoff(order, bytes, 5 * S, fail);
        check(!r.ok && r.ptr == nullptr && r.allocated_bytes == 0 && r.placement.chosen.empty(),
              "full pinned allocation failure publishes nothing");
        check(r.attempts >= 4 && r.attempts <= kMaxBackoffAttempts && r.failures == r.attempts && calls == r.attempts,
              "full pinned failure bounded attempts");
        check(r.tried_bytes.size() >= 2 && r.tried_bytes[0] == 5 * S && r.tried_bytes[1] == 3 * S,
              "pinned backoff reduces request by 3/4");
        for (size_t i = 1; i < r.tried_bytes.size(); ++i) check(r.tried_bytes[i] < r.tried_bytes[i - 1], "strict backoff");
    }
    // Partial failure: accepts <= 2 slabs; first asks 5, backoff 3 fails, 2 succeeds.
    {
        std::vector<uint64_t> seen;
        auto partial = [&](uint64_t b) -> uint8_t* {
            seen.push_back(b);
            return b <= 2 * S ? reinterpret_cast<uint8_t*>(0x1) : nullptr;
        };
        PinnedAllocResult r = allocate_pinned_with_backoff(order, bytes, 5 * S, partial);
        check(r.ok && r.ptr == reinterpret_cast<uint8_t*>(0x1) && r.allocated_bytes == 2 * S &&
                  r.placement.chosen.size() == 2 && r.failures == 2,
              "pinned partial backoff publishes smaller tier only on success");
        check(seen.size() == 3 && seen[0] == 5 * S && seen[1] == 3 * S && seen[2] == 2 * S, "attempt sequence 5->3->2 slabs");
    }
}

void test_pageable_backoff_mock() {
    const uint32_t S = 1000u;
    std::vector<uint32_t> bytes = {S, 2 * S, S, 2 * S};
    std::vector<int> order = {0, 1, 2, 3};
    std::vector<int64_t> pinned(bytes.size(), -1);
    pinned[0] = 0;  // already pinned -> never pageable
    {
        auto fail = [&](uint64_t) -> uint8_t* { return nullptr; };
        PageableAllocResult r = allocate_pageable_with_backoff(order, bytes, pinned, 10 * S, fail);
        check(!r.ok && r.ptr == nullptr && r.placement.chosen.empty(), "full pageable failure publishes nothing");
        check(r.attempts >= 3 && r.attempts <= kMaxBackoffAttempts && r.failures == r.attempts, "pageable failure bounded");
        check(r.tried_bytes[0] == 5 * S && r.tried_bytes[1] == 2 * S, "pageable backoff halves request");
    }
    {
        std::vector<uint64_t> seen;
        auto second_ok = [&](uint64_t b) -> uint8_t* {
            seen.push_back(b);
            return seen.size() >= 2 ? reinterpret_cast<uint8_t*>(0x2) : nullptr;
        };
        PageableAllocResult r = allocate_pageable_with_backoff(order, bytes, pinned, 10 * S, second_ok);
        check(r.ok && r.ptr == reinterpret_cast<uint8_t*>(0x2), "pageable retry succeeds smaller");
        check(r.placement.offsets[0] == -1, "pinned expert not duplicated in pageable");
        check(r.allocated_bytes == (uint64_t)seen[1] && r.placement.chosen.size() <= 3,
              "pageable success placement matches budget");
    }
}

void test_staging_ring_lifecycle() {
    StagingRingState ring;
    bool wait = true;
    for (int i = 0; i < StagingRingState::kSlots; ++i) {
        const int s = ring.acquire(wait);
        check(s == i && !wait, "fresh staging slots need no wait");
        ring.mark_submitted(s);
    }
    // Wrap: the first reused slot must be waited on before overwrite, and stays marked.
    for (int i = 0; i < StagingRingState::kSlots; ++i) {
        const int s = ring.acquire(wait);
        check(s == i && wait, "wrapped staging slot requires H2D event wait");
        ring.mark_submitted(s);
    }
    // Out-of-range mark is ignored, index stays valid.
    ring.mark_submitted(-1);
    ring.mark_submitted(StagingRingState::kSlots);
    check(ring.cur == 0, "ring cursor wraps exactly");
}

void test_tier_fallback_pipeline() {
    // Mixed slabs; explicit budget only covers part of the bank and reserves a 2-slot staging ring.
    const uint32_t K1 = 1680u << 10, K2 = 2208u << 10, K3 = 3264u << 10;
    std::vector<uint32_t> bytes = {K3, K2, K1, K2, K3, K1};
    std::vector<int> order = {0, 1, 2, 3, 4, 5};
    const uint64_t total = K3 + K2 + K1 + K2 + K3 + K1;
    const uint64_t ring = 2ull * K3;
    HostBudgetInputs in;
    in.host = sample_bytes(64ull * kGiB);
    in.keep_gib = 2.0;
    in.kv_host = 1ull * kGiB;
    in.embeddings = 1ull * kGiB;
    in.parking = 1ull * kGiB;
    in.explicit_budget = true;
    // base - mandatory_no_stage = staging ring + 4 MiB expert budget (strictly below the full bank).
    in.explicit_gib = 3.0 + (double)(ring + 4ull * kMiB + 1024ull) / (double)kGiB;
    HostBudgetResult hb = plan_host_budget(in, total, ring);
    check(hb.ok && !hb.all_experts_fit_pinned && hb.staging_budgeted && hb.staging_bytes == ring,
          "fallback plan budgets staging ring");
    check(hb.mandatory == in.kv_host + in.embeddings + in.parking + ring,
          "staging ring is included once in mandatory, not in the expert budget");
    const uint64_t expert_budget = hb.expert_tier_budget;
    check(expert_budget > 0 && expert_budget < total, "expert budget leaves a PACK remainder");
    // Mock pinned host that rejects requests larger than one K2 slab (initial K3 placement fails, backoff succeeds).
    const uint64_t pin_cap = K2;
    auto pin_alloc = [&](uint64_t b) -> uint8_t* { return b <= pin_cap ? reinterpret_cast<uint8_t*>(0x10) : nullptr; };
    PinnedAllocResult pr = allocate_pinned_with_backoff(order, bytes, expert_budget, pin_alloc);
    check(pr.ok && pr.failures >= 1 && pr.allocated_bytes <= pin_cap, "pinned partial backoff");
    const uint64_t left = expert_budget > pr.allocated_bytes ? expert_budget - pr.allocated_bytes : 0;
    auto pg_alloc = [](uint64_t b) -> uint8_t* { return b > 0 ? reinterpret_cast<uint8_t*>(0x20) : nullptr; };
    PageableAllocResult gr = allocate_pageable_with_backoff(order, bytes, pr.placement.offsets, left, pg_alloc);
    check(gr.ok && gr.allocated_bytes > 0 && gr.allocated_bytes <= left,
          "pageable overflow uses the rest of the expert budget");
    const uint64_t covered = pr.allocated_bytes + gr.allocated_bytes;
    int uniq = 0;
    for (size_t i = 0; i < bytes.size(); ++i) {
        const bool p = i < pr.placement.offsets.size() && pr.placement.offsets[i] >= 0;
        const bool g = i < gr.placement.offsets.size() && gr.placement.offsets[i] >= 0;
        check(!(p && g), "pinned and pageable homes never overlap");
        if (p || g) ++uniq;
    }
    check((int)(pr.placement.chosen.size() + gr.placement.chosen.size()) == uniq, "placement chosen lists match offsets");
    check(covered <= expert_budget && covered < total, "budget never exceeded, rest is PACK");
}

void test_home_and_transfer_paths() {
    std::vector<int64_t> pin = {-1, 0, -1, 50};
    std::vector<int64_t> pg = {-1, -1, 10, 20};
    check(expert_home(1, pin, pg) == ExpertHome::Pinned, "source_home pinned precedence");
    check(expert_home(2, pin, pg) == ExpertHome::Pageable, "source_home pageable");
    check(expert_home(0, pin, pg) == ExpertHome::Pack, "source_home PACK fallback");
    check(transfer_path(ExpertHome::Pinned, false) == TransferPath::DirectAsync, "pinned always direct async");
    check(transfer_path(ExpertHome::Pageable, true) == TransferPath::StagedAsync, "pageable async via staged ring");
    check(transfer_path(ExpertHome::Pack, true) == TransferPath::StagedAsync, "PACK async via staged ring");
    check(transfer_path(ExpertHome::Pageable, false) == TransferPath::SyncFallback, "pageable staging failure fallback");
    check(transfer_path(ExpertHome::Pack, false) == TransferPath::SyncFallback, "PACK staging failure fallback");
}

void test_aux_models() {
    CpuHostModel none = cpu_host_model(0, 8, 80, true);
    check(none.workers == 0 && none.pinned_fixed == 0 && none.pageable_staging == 0, "CPU off has zero footprint");
    CpuHostModel m = cpu_host_model(8, 8, 80, true);
    const uint64_t rows = 8, pairs = 80;
    const uint64_t h_lat = rows * kCpuLat * 2;
    const uint64_t h_zf = rows * kCpuLat * 4;
    const uint64_t h_ycpu = pairs * kCpuLat * 4;
    check(m.pageable_staging == h_lat + h_zf + h_ycpu, "CPU pageable staging vector bytes");
    check(m.pinned_fixed == h_lat + h_ycpu + 6ull * kCpuTopK * kCpuLat * 4 + 6ull * kCpuTopK * 4,
          "CPU pinned + mapped staging bytes");
    check(m.workers > 8ull * kCpuThreadReserveBytes && m.workers < 16ull * kMiB, "CPU worker model is conservative and bounded");
    // prefill: token rows and pair staging grow with the chunk (no T<=8 clamp)
    CpuHostModel pf = cpu_host_model(1, 1024, 2048, false);
    CpuHostModel small = cpu_host_model(1, 8, 80, false);
    check(pf.pageable_staging > small.pageable_staging && pf.workers > small.workers, "prefill staging sized by Tmax and the pair cap");
    // checkpoint reserve: 32 layers capacity + token vector, 12 checkpoints
    const uint64_t l = 1000;
    const uint64_t r = checkpoint_reserve_bytes(l, 8, 12, 1024);
    check(r == 12ull * (32ull * l + 1024ull * sizeof(int)), "checkpoint reserve formula");
    check(checkpoint_reserve_bytes(l, 8, 0, 1024) == 0, "no checkpoints -> zero reserve");
    check(checkpoint_reserve_bytes(l, 44, 1, 0) == 44ull * l, "checkpoint capacity covers >32 GDP layers");
}

}  // namespace

int main() {
    test_meminfo_and_cgroup();
    test_host_budget();
    test_pageable_allowance();
    test_pool_backoff_small_pool();
    test_placement_mixed_sizes();
    test_host_order();
    test_pinned_backoff_mock();
    test_pageable_backoff_mock();
    test_staging_ring_lifecycle();
    test_tier_fallback_pipeline();
    test_home_and_transfer_paths();
    test_aux_models();
    if (g_fails) {
        std::fprintf(stderr, "FAIL: ncx_ram_budget_test (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("PASS: ncx_ram_budget_test\n");
    return 0;
}
