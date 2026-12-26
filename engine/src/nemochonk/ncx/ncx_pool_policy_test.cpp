// ncx_pool_policy_test.cpp - CPU-only unit tests for the expert-pool policy (no CUDA, no model).
#include "ncx_pool_policy.hpp"
#include "ncx_prefill_clamp.hpp"
#include "ncx_ram_budget.hpp"
#include "../nc_sampling.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ncx::poolpolicy;

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

bool near_eq(float a, float b) {
    return std::fabs(a - b) <= 1e-6f * std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
}

void test_prior_and_reset() {
    std::vector<float> heat = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> hits = {0.0f, 0.001f, 0.06f, 0.5f, 1.0f};
    seed_prior_heat(heat, [&](size_t i) { return hits[i]; });
    check(near_eq(heat[0], 0.05f), "prior floor 0.05");
    check(near_eq(heat[1], 0.05f), "prior small p_hit floor");
    check(near_eq(heat[2], 1.5f), "prior 0.06*25=1.5");
    check(near_eq(heat[3], 2.0f), "prior cap 2.0");
    check(near_eq(heat[4], 2.0f), "prior cap 2.0 at 1.0");
    for (float& h : heat) h += 3.0f;
    decay_heat(heat);
    check(near_eq(heat[2], (1.5f + 3.0f) * 0.75f), "decay factor 0.75");
    // reset() restores the exact prior seed
    seed_prior_heat(heat, [&](size_t i) { return hits[i]; });
    check(near_eq(heat[0], 0.05f) && near_eq(heat[2], 1.5f) && near_eq(heat[3], 2.0f), "reset restores prior");
}

void test_reset_admission_state() {
    std::vector<float> heat = {9.0f, 8.0f, 7.0f, 6.0f};
    std::vector<uint8_t> miss_heat = {7, 9, 2, 255};
    const std::vector<float> hits = {0.0f, 0.02f, 0.1f, 1.0f};
    reset_admission_state(heat, miss_heat, [&](size_t i) { return hits[i]; });
    check(near_eq(heat[0], 0.05f), "reset admission restores prior floor");
    check(near_eq(heat[1], 0.5f), "reset admission restores prior 0.02*25");
    check(near_eq(heat[2], 2.0f), "reset admission restores prior cap");
    check(near_eq(heat[3], 2.0f), "reset admission restores prior cap at 1.0");
    check(miss_heat[0] == 0 && miss_heat[1] == 0 && miss_heat[2] == 0 && miss_heat[3] == 0,
          "reset admission clears every miss_heat");
    // Admission of the next conversation starts from zero history, not from the previous dialogue.
    std::vector<int> res(8, -1);
    auto s = classify_misses({0}, 0, res, [](int) { return false; }, true, false, 0, 0, 2, heat, miss_heat);
    check(s.cpu.size() == 1 && s.missing.empty() && miss_heat[0] == 1,
          "reset admission first legacy miss stays on CPU");
}

void test_promo_pending_state() {
    PromoPendingState s;
    s.init(3);
    check(!s.pending(0) && s.pending_experts() == 0, "pending init empty");
    s.add(1, 2);
    check(s.pending(1) && !s.pending(0) && s.pending_experts() == 2, "pending add layer 1");
    s.add(1, 1);
    check(s.pending_experts() == 3, "pending accumulates same layer");
    check(s.take(0) == 0 && !s.pending(0), "take empty layer");
    check(s.take(1) == 3 && !s.pending(1) && s.pending_experts() == 0, "take clears layer");
    s.add(2, 4);
    s.add(0, 1);
    check(s.pending_experts() == 5, "pending multiple layers");
    check(s.retire_all() == 5 && s.pending_experts() == 0 && !s.pending(0) && !s.pending(2), "retire_all on sync");
    s.add(99, 5);  // out of range ignored
    check(s.pending_experts() == 0, "out-of-range add ignored");
}

void test_classify_legacy() {
    // present experts 0..3 -> global 10..13; expert 0 resident
    std::vector<int> present = {0, 1, 2, 3};
    std::vector<int> res(20, -1);
    res[10] = 0;
    std::vector<float> heat(20, 0.25f);
    std::vector<uint8_t> miss_heat(20, 0);
    auto pinned = [](int) { return false; };

    auto s1 = classify_misses(present, 10, res, pinned, true, false, 0, 0, 3, heat, miss_heat);
    check(s1.resident.size() == 1 && s1.resident[0] == 0, "legacy resident");
    check(s1.cpu.size() == 3 && s1.missing.empty(), "legacy misses 1-2 stay CPU");
    check(miss_heat[11] == 1 && miss_heat[12] == 1 && miss_heat[13] == 1, "legacy miss_heat increments");
    auto s2 = classify_misses(present, 10, res, pinned, true, false, 0, 0, 3, heat, miss_heat);
    check(s2.cpu.size() == 3 && miss_heat[11] == 2, "legacy second CPU miss");
    auto s3 = classify_misses(present, 10, res, pinned, true, false, 0, 0, 3, heat, miss_heat);
    check(s3.cpu.empty() && s3.missing.size() == 3, "legacy third miss promotes to GPU");
    check(miss_heat[11] == 0 && miss_heat[12] == 0 && miss_heat[13] == 0, "legacy promotion resets miss_heat");

    // CPU pool off: all nonresident entries are missing and miss_heat is untouched
    std::vector<uint8_t> mh_off(20, 7);
    auto soff = classify_misses(present, 10, res, pinned, false, false, 0, 0, 3, heat, mh_off);
    check(soff.resident.size() == 1 && soff.cpu.empty() && soff.missing.size() == 3, "CPU off classifies GPU missing");
    check(mh_off[11] == 7, "CPU off leaves miss_heat untouched");

    // uint8_t saturation: must not wrap to 0 and start computing on CPU forever
    std::vector<uint8_t> mh_sat(20, 254);
    bump_miss_heat(mh_sat[11]);
    check(mh_sat[11] == 255, "miss_heat reaches 255");
    bump_miss_heat(mh_sat[11]);
    check(mh_sat[11] == 255, "miss_heat saturates at 255");
    auto ssat = classify_misses({1}, 10, res, pinned, true, false, 0, 0, 500, heat, mh_sat);
    check(ssat.cpu.size() == 1 && mh_sat[11] == 255, "saturated miss_heat stays CPU");
}

void test_classify_async_split() {
    // present 0..7 -> global 100..107; expert 0 resident.
    // pinned: 1, 2, 3, 5; non-pinned (PACK/PAGEABLE): 4, 6, 7
    std::vector<int> present = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> res(120, -1);
    res[100] = 0;
    std::vector<float> heat(120, 0.5f);
    heat[101] = 0.9f;  // pinned 1
    heat[102] = 0.1f;  // pinned 2 (coldest)
    heat[103] = 0.7f;  // pinned 3
    heat[105] = 0.3f;  // pinned 5 (second coldest)
    std::vector<uint8_t> miss_heat(120, 0);
    auto is_pinned = [](int g) {
        return g == 101 || g == 102 || g == 103 || g == 105;
    };
    // limits: 1 non-pinned CPU, 2 pinned CPU (coldest first)
    auto s = classify_misses(present, 100, res, is_pinned, true, true, 2, 1, 3, heat, miss_heat);
    check(s.resident.size() == 1 && s.resident[0] == 0, "async split resident");
    // cpu = non-pinned first (4), then pinned coldest-first (2,5)
    check(s.cpu.size() == 3 && s.cpu[0] == 4 && s.cpu[1] == 2 && s.cpu[2] == 5, "async split CPU order/limits");
    // missing = remaining non-pinned (6,7), then overflow pinned (1,3) in heat order (1 before 3)
    check(s.missing.size() == 4 && s.missing[0] == 6 && s.missing[1] == 7 && s.missing[2] == 3 && s.missing[3] == 1,
          "async split missing overflow");
    check(s.cpu_overflow == 4, "async split overflow count");
    check(miss_heat[104] == 1 && miss_heat[102] == 1 && miss_heat[105] == 1, "CPU misses bump miss_heat");
    check(miss_heat[106] == 0 && miss_heat[101] == 0 && miss_heat[103] == 0, "GPU overflow does not bump miss_heat");

    // Mixed slab sizes and codecs do not affect admission; only source home and limits do.
    auto s_none = classify_misses(present, 100, res, is_pinned, true, true, 0, 0, 3, heat, miss_heat);
    check(s_none.cpu.empty() && s_none.missing.size() == 7 && s_none.cpu_overflow == 7, "zero CPU limits overflow all");
    auto s_all = classify_misses(present, 100, res, is_pinned, true, true, 8, 8, 3, heat, miss_heat);
    check(s_all.missing.empty() && s_all.cpu.size() == 7 && s_all.cpu_overflow == 0, "high CPU limits keep all on CPU");

    // Per-layer limits apply per call; miss_heat increments across CPU-served calls.
    std::vector<uint8_t> mh2(120, 0);
    auto t1 = classify_misses({1, 2}, 100, res, is_pinned, true, true, 1, 0, 3, heat, mh2);
    check(t1.cpu.size() == 1 && t1.cpu[0] == 2 && t1.missing.size() == 1 && t1.missing[0] == 1,
          "pinned limit keeps coldest on CPU");
    auto t2 = classify_misses({1, 2}, 100, res, is_pinned, true, true, 1, 0, 3, heat, mh2);
    check(t2.cpu.size() == 1 && t2.cpu[0] == 2 && t2.missing.size() == 1 && t2.missing[0] == 1,
          "deterministic pinned split");
    check(mh2[102] == 2 && mh2[101] == 0, "repeated CPU miss accumulates miss_heat only on CPU entry");

    // Four-tier source homes: pageable is a non-pinned home and shares the cpu_max_pageable bucket with PACK.
    std::vector<int64_t> pin_off(120, -1), pageable_off(120, -1);
    pin_off[102] = 0;       // pinned expert 2
    pageable_off[104] = 0;  // pageable expert 4
    auto is_pinned_home = [&](int g) {
        return ncx::rambudget::expert_home(g, pin_off, pageable_off) == ncx::rambudget::ExpertHome::Pinned;
    };
    std::vector<uint8_t> mh3(120, 0);
    auto sp = classify_misses({2, 4, 6}, 100, res, is_pinned_home, true, true, 0, 1, 3, heat, mh3);
    // non-pinned bucket order: 4 (pageable), 6 (PACK); limit 1 keeps 4 CPU, sends 6 GPU; pinned limit 0 sends 2 GPU.
    check(sp.cpu.size() == 1 && sp.cpu[0] == 4, "pageable miss shares non-pinned CPU bucket with PACK");
    check(sp.missing.size() == 2 && sp.missing[0] == 6 && sp.missing[1] == 2,
          "pageable consumption leaves PACK miss and pinned miss for GPU");
    check(mh3[104] == 1 && mh3[106] == 0 && mh3[102] == 0, "only the CPU-served pageable miss bumps miss_heat");
    check(ncx::rambudget::expert_home(104, pin_off, pageable_off) == ncx::rambudget::ExpertHome::Pageable &&
              ncx::rambudget::expert_home(105, pin_off, pageable_off) == ncx::rambudget::ExpertHome::Pack,
          "source_home precedence pinned > pageable > PACK");
}

void test_pick_victim_lru() {
    // mixed exact-size slots: 1680 KiB, 2208 KiB, 3264 KiB (mixed MXFP4/S3_K/E8P slabs follow the same rule)
    const uint32_t K1 = 1680u << 10, K2 = 2208u << 10, K3 = 3264u << 10;
    std::vector<uint32_t> cap = {K1, K2, K2, K3};
    std::vector<uint64_t> last = {5, 10, 2, 1};
    std::vector<char> protect(4, 0);
    std::vector<uint64_t> promo(4, 0);
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, K1) == 0, "LRU exact small");
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, K2) == 2, "LRU exact medium picks oldest");
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, K3) == 3, "LRU exact large");
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, 2500u << 10) == 3,
          "larger slot when no exact size");
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, K3 + 1) == -1, "no slot large enough");
    // exact class beats an older larger slot
    std::vector<uint32_t> cap2 = {K2, K3};
    std::vector<uint64_t> last2 = {1, 100};
    std::vector<char> prot2(2, 0);
    check(pick_victim_lru(0, 2, true, cap2, last2, prot2, promo, 1, K2) == 0, "exact class beats older larger");

    protect[2] = 1;
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 1, K2) == 1, "protected slot skipped");
    protect.assign(4, 0);
    promo[2] = 7;
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 7, K2) == 1, "same-generation promoted slot skipped");
    check(pick_victim_lru(0, 4, false, cap, last, protect, promo, 7, K2) == 2, "scratch range ignores promo generation");
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 8, K2) == 2, "next generation releases slot");
    protect.assign(4, 1);
    check(pick_victim_lru(0, 4, true, cap, last, protect, promo, 8, K2) == -1, "all protected returns -1");
}

void test_pick_victim_heat() {
    const uint32_t B = 1000u;
    std::vector<uint32_t> cap = {B, B, B};
    std::vector<int> slot_g = {0, 1, 2};
    std::vector<uint64_t> last = {1, 2, 3};
    std::vector<char> protect(3, 0);
    std::vector<uint64_t> promo(3, 0);
    std::vector<float> heat = {2.0f, 3.0f, 1.0f};
    std::vector<uint32_t> bytes = {1000u, 2000u, 3000u};
    auto bytes_of = [&](size_t g) { return bytes[g]; };
    // densities: slot0 2/1000=.002, slot1 3/2000=.0015, slot2 1/3000=.000333 -> slot2
    check(pick_victim_heat(3, cap, slot_g, last, protect, promo, 1, heat, bytes_of, B) == 2,
          "heat-density lowest wins");
    // free slot has score -1 and wins
    slot_g[1] = -1;
    check(pick_victim_heat(3, cap, slot_g, last, protect, promo, 1, heat, bytes_of, B) == 1,
          "free slot wins heat victim");
    slot_g[1] = 1;
    // exact size preference over larger with better density
    std::vector<uint32_t> cap_mix = {1000u, 2000u, 3000u};
    std::vector<int> g_mix = {0, 1, 2};
    std::vector<uint64_t> l_mix = {1, 2, 3};
    std::vector<char> p_mix(3, 0);
    std::vector<uint64_t> pr_mix(3, 0);
    std::vector<float> h_mix = {10.0f, 1.0f, 0.5f};
    std::vector<uint32_t> b_mix = {1000u, 2000u, 3000u};
    auto bm = [&](size_t g) { return b_mix[g]; };
    check(pick_victim_heat(3, cap_mix, g_mix, l_mix, p_mix, pr_mix, 1, h_mix, bm, 1000u) == 0,
          "exact-size class preferred over larger slots");
    check(pick_victim_heat(3, cap_mix, g_mix, l_mix, p_mix, pr_mix, 1, h_mix, bm, 2000u) == 1,
          "exact medium slot preferred over larger");
    // protect / same-generation skip
    p_mix[2] = 1;
    check(pick_victim_heat(3, cap_mix, g_mix, l_mix, p_mix, pr_mix, 1, h_mix, bm, 3000u) == -1,
          "only large slot protected returns -1");
    p_mix[2] = 0;
    pr_mix[2] = 9;
    check(pick_victim_heat(3, cap_mix, g_mix, l_mix, p_mix, pr_mix, 9, h_mix, bm, 3000u) == -1,
          "promoted slot skipped by heat victim");
    check(pick_victim_heat(3, cap_mix, g_mix, l_mix, p_mix, pr_mix, 10, h_mix, bm, 3000u) == 2,
          "promoted slot available next generation");
}

void test_plan_async_promos_exact() {
    const uint32_t B = 1000u;
    std::vector<uint32_t> slot_cap = {B, B};
    std::vector<int> slot_g = {0, 1};
    std::vector<uint64_t> last = {1, 2};
    std::vector<char> protect(2, 0);
    std::vector<uint64_t> promo_slots(2, 0);
    std::vector<int> res(20, -1);
    std::vector<float> heat(20, 0.25f);
    std::vector<uint8_t> miss_heat(20, 0);
    std::vector<uint32_t> bytes(20, B);
    auto bytes_of = [&](size_t g) { return bytes[g]; };
    heat[0] = heat[1] = 4.0f;  // victim densities 4/B

    // candidates for layer base 10: local experts 0..4 -> global 10..14
    heat[10] = 10.0f; miss_heat[10] = 0;  // density 10/B -> eligible, highest
    heat[11] = 5.0f;  miss_heat[11] = 0;  // density 5/B
    heat[12] = 3.0f;  miss_heat[12] = 0;  // density 3/B <= victim 4/B -> margin skip
    heat[13] = 1.0f;  miss_heat[13] = 0;  // heat < 1.5, miss_heat 0 -> threshold skip
    heat[14] = 8.0f;  miss_heat[14] = 0;  // density 8/B
    {
        std::vector<int> cand = {0, 1, 2, 3, 4};
        auto p = plan_async_promos(cand, 10, 2, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, protect, promo_slots, 1, kAdmitMargin);
        check(p.items.size() == 2, "budget 2 promotions");
        check(p.items[0].expert == 0 && p.items[1].expert == 4, "promotion ranks by density");
        check(p.items[0].slot == 0 && p.items[1].slot == 1, "victim slots chosen distinctly");
        check(protect[0] == 1 && protect[1] == 1, "chosen slots protected");
        check(p.skipped_budget == 3, "remaining candidates counted as budget skipped");
    }
    // margin skip: candidate density below cold victim density
    {
        std::vector<char> p2(2, 0);
        auto p = plan_async_promos({2}, 10, 2, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, p2, promo_slots, 1, kAdmitMargin);
        check(p.items.empty() && p.skipped_margin == 1, "margin skip counted");
    }
    // heat/miss_heat threshold skip
    {
        std::vector<char> p2(2, 0);
        auto p = plan_async_promos({3}, 10, 2, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, p2, promo_slots, 1, kAdmitMargin);
        check(p.items.empty() && p.skipped_heat == 1, "heat/miss threshold skip counted");
    }
    // miss_heat threshold path
    {
        std::vector<char> protect2(2, 0);
        std::vector<uint64_t> promo2(2, 0);
        std::vector<uint8_t> mh(20, 0);
        mh[13] = 2;
        heat[13] = 6.0f;
        std::vector<int> cand = {3};
        auto p = plan_async_promos(cand, 10, 2, 2, res, heat, mh, bytes_of,
                                   slot_cap, slot_g, last, protect2, promo2, 1, kAdmitMargin);
        check(p.items.size() == 1 && p.items[0].expert == 3, "miss_heat>=2 enables cold-heat promo");
    }
    // no slot large enough
    {
        std::vector<char> protect2(2, 0);
        std::vector<uint64_t> promo2(2, 0);
        bytes[10] = B + 1;
        heat[10] = 99.0f;
        std::vector<int> cand = {0};
        auto p = plan_async_promos(cand, 10, 2, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, protect2, promo2, 1, kAdmitMargin);
        check(p.items.empty() && p.skipped_no_slot == 1, "promotion no-slot skip counted");
        bytes[10] = B;
    }
    // zero budget counts candidates as budget-skipped
    {
        std::vector<char> protect2(2, 0);
        auto p = plan_async_promos({0, 1}, 10, 0, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, protect2, promo_slots, 1, kAdmitMargin);
        check(p.items.empty() && p.skipped_budget == 2, "zero promo budget skipped");
    }
    // resident candidate is ignored (not admitted, not skipped)
    {
        std::vector<char> protect2(2, 0);
        res[10] = 1;
        auto p = plan_async_promos({0}, 10, 2, 2, res, heat, miss_heat, bytes_of,
                                   slot_cap, slot_g, last, protect2, promo_slots, 1, kAdmitMargin);
        check(p.items.empty(), "resident candidate ignored");
        res[10] = -1;
    }
}

void test_promo_pending_lifecycle() {
    PromoPendingState pending;
    pending.init(2);
    uint64_t submitted = 0, completed = 0;
    // layer 1 promotes 2 experts this token
    pending.add(1, 2);
    submitted += 2;
    check(pending.pending(1) && pending.pending_experts() == 2, "submitted pending");
    // next token entry waits layer 1 event and retires both
    completed += (uint64_t)pending.take(1);
    check(!pending.pending(1) && submitted == completed + (uint64_t)pending.pending_experts(),
          "pending invariant after take");
    // reset / pp_end synchronizes and retires any pending layers
    pending.add(0, 1);
    pending.add(1, 3);
    submitted += 4;
    completed += (uint64_t)pending.retire_all();
    check(completed == submitted && pending.pending_experts() == 0, "pending invariant after retire_all");

    // Benchmark boundary (prefill tail -> decode measurement): retire previous promotions before counters reset.
    pending.init(1);
    pending.add(0, 3);
    submitted = 3;
    completed = (uint64_t)pending.retire_all();
    check(completed == submitted && pending.pending_experts() == 0 && !pending.pending(0),
          "measurement boundary retires prefill-tail promotions");
    submitted = completed = 0;
    pending.add(0, 1);
    ++submitted;
    check(pending.pending_experts() == 1 && submitted == 1 && completed == 0,
          "decode promotions start clean after measurement boundary");
    completed += (uint64_t)pending.take(0);
    check(completed == submitted && pending.pending_experts() == 0,
          "decode promotion completes without prefill pending");
}

void test_hot_fits_and_shortage() {
    const uint32_t B1 = 1680u << 10, B2 = 3264u << 10;
    std::vector<uint32_t> cap = {B1, B1, B2, B2};
    std::vector<int> slot_g = {0, 1, 2, 3};
    std::vector<uint64_t> last = {4, 3, 2, 1};
    std::vector<float> heat = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<uint32_t> bytes = {B1, B1, B2, B2, B1, B1, B2, B2, B1};
    auto bytes_of = [&](size_t g) { return bytes[g]; };
    std::vector<uint64_t> promo(4, 0);
    std::vector<char> protect(4, 0);
    // slots 0..3 hold evictable experts; missing experts 4..8 need exact-size slots.
    check(simulate_hot_fits({4, 5, 6}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                            protect, promo, 1, false), "hot fits exact-size mixed slabs");
    check(simulate_hot_fits({4, 5, 6, 7}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                            protect, promo, 1, false), "hot fits all four slots");
    check(!simulate_hot_fits({4, 5, 6, 7, 8}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                             protect, promo, 1, false), "hot shortage returns false");
    std::vector<char> prot_res(4, 0);
    prot_res[2] = 1;  // protect B2 slot 2, only slot 3 remains for B2
    check(simulate_hot_fits({6}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                            prot_res, promo, 1, false), "unprotected B2 slot fits");
    prot_res[3] = 1;
    check(!simulate_hot_fits({6}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                             prot_res, promo, 1, false), "all B2 slots protected returns false");
    // same-generation promoted slot is skipped
    std::vector<char> prot_none(4, 0);
    std::vector<uint64_t> promo_slot1(4, 0);
    promo_slot1[3] = 9;
    // slots for B2: slot2 free, slot3 promoted -> still fits with slot2
    check(simulate_hot_fits({6}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                            prot_none, promo_slot1, 9, false), "promo-protected slot skipped, other fits");
    // protect slot2 too, slot3 promo-protected -> no B2 slot
    prot_none[2] = 1;
    check(!simulate_hot_fits({6}, 0, 4, 0, cap, slot_g, last, 5, heat, bytes_of,
                             prot_none, promo_slot1, 9, false), "promo-protected + protected shortage");
    // pool_heat cold miss: candidate heat lower than victim -> uses scratch capacity
    std::vector<float> low_heat = {10.0f, 10.0f, 10.0f, 10.0f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    prot_none.assign(4, 0);
    promo_slot1.assign(4, 0);
    check(simulate_hot_fits({4, 5}, 0, 4, 2, cap, slot_g, last, 5, low_heat, bytes_of,
                            prot_none, promo_slot1, 1, true), "pool_heat cold misses fit tmp scratch");
    // 3 cold B1 misses, only 2 scratch slots: the third falls through and evicts a hot slot
    bytes[6] = B1;
    check(simulate_hot_fits({4, 5, 6}, 0, 4, 2, cap, slot_g, last, 5, low_heat, bytes_of,
                            prot_none, promo_slot1, 1, true), "pool_heat falls through when tmp full");
    // no victim at all (all protected) and tmp scratch exhausted -> false
    std::vector<char> all_prot(4, 1);
    check(!simulate_hot_fits({4, 5, 6}, 0, 4, 2, cap, slot_g, last, 5, low_heat, bytes_of,
                             all_prot, promo_slot1, 1, true), "pool_heat no victim + tmp full returns false");
}

void test_prefill_cpu_plan() {
    const CpuExpertCost mx = cpu_expert_cost(9, 9);  // 9 = MXFP4
    const CpuExpertCost s3 = cpu_expert_cost(3, 3);  // 3 = S3_K
    check(mx.of(1) < 255.0 && mx.of(2) < 255.0 && mx.of(3) > 255.0, "MX CPU cost crosses one slab copy between k=2 and 3");
    check(s3.of(2) < 255.0 && s3.of(4) > 255.0, "S3 CPU cost crosses one slab copy between k=2 and 4");
    // sorted by ascending pairs; copy 255 us per expert
    const int k[6] = {1, 1, 2, 5, 20, 100};
    const CpuExpertCost c[6] = {mx, mx, mx, mx, mx, mx};
    const PrefillCpuPlan p = plan_prefill_cpu(k, c, 6, 255.0, kCpuPrefillMaxPairs, kCpuPrefillMaxPairs);
    check(p.admitted == 3, "admits while max(copy, cpu) shrinks");
    check(p.copy_us == 255.0 * 3 && p.cpu_us == mx.of(1) + mx.of(1) + mx.of(2), "plan tracks both paths");
    check(std::max(p.copy_us, p.cpu_us) < std::max(255.0 * 3, mx.of(1) + mx.of(1) + mx.of(2) + mx.of(5)), "next expert would grow the maximum");
    const PrefillCpuPlan capped = plan_prefill_cpu(k, c, 6, 255.0, 2, kCpuPrefillMaxPairs);
    check(capped.admitted == 2, "pair cap bounds the admission");
    const PrefillCpuPlan none = plan_prefill_cpu(k, c, 6, 1.0, kCpuPrefillMaxPairs, kCpuPrefillMaxPairs);
    check(none.admitted == 0, "a cheap copy path admits nothing");
    const PrefillCpuPlan all = plan_prefill_cpu(k, c, 1, 1000.0, kCpuPrefillMaxPairs, kCpuPrefillMaxPairs);
    const PrefillCpuPlan paircap = plan_prefill_cpu(k, c, 6, 255.0, kCpuPrefillMaxPairs, 3);
    check(paircap.admitted == 2 && paircap.admitted_pairs == 2, "pair cap bounds the CPU jobs");
    // boundary: the last expert fits exactly, one more pair would overflow
    const int k2[3] = {1, 1, 1};
    const PrefillCpuPlan exact = plan_prefill_cpu(k2, c, 3, 255.0, kCpuPrefillMaxPairs, 2);
    check(exact.admitted == 2 && exact.admitted_pairs == 2, "exact pair fit is admitted");
    const PrefillCpuPlan over = plan_prefill_cpu(k2, c, 3, 255.0, kCpuPrefillMaxPairs, 1);
    check(over.admitted == 1 && over.admitted_pairs == 1, "the expert that would overflow is rejected");
    // a single expert larger than the whole staging cap is never admitted
    const int kbig[1] = {100000};
    const PrefillCpuPlan big = plan_prefill_cpu(kbig, c, 1, 255.0, kCpuPrefillMaxPairs, kCpuPrefillMaxPairs);
    check(big.admitted == 0 && big.admitted_pairs == 0, "an expert above the pair cap is rejected");
    check(all.admitted == 1 && all.cpu_us == mx.of(1), "one expert at a time never exceeds the copy path it replaces (1000 us each)");
}

void test_promo_constants() {
    check(kAdmitMargin == 1.0f, "fixed admission margin 1.0");
    check(promo_heat_ok(1.5f, 0), "heat threshold inclusive");
    check(!promo_heat_ok(1.49f, 1), "below both thresholds rejected");
    check(promo_heat_ok(0.0f, 2), "miss_heat threshold inclusive");
    check(near_eq((float)prior_heat(0.06f), 1.5f), "prior threshold crossing");
}

void test_keep_homeless() {
    // 1) pick_victim_lru with keep_homeless
    const uint32_t K1 = 1000u, K2 = 2000u;
    std::vector<uint32_t> cap = {K1, K1, K2, K1};
    std::vector<int> slot_g = {10, 11, 12, -1};  // 10=homeless, 11=RAM, 12=RAM(larger), -1=free
    auto is_homeless = [](int g) { return g == 10 || g == 13 || g == 20; };
    std::vector<uint64_t> last = {1, 5, 2, 10};
    std::vector<char> protect(4, 0);
    std::vector<uint64_t> promo(4, 0);

    // Without keep_homeless, oldest exact-size is slot 0 (homeless, last=1)
    check(pick_victim_lru(0, 4, true, cap, slot_g, last, protect, promo, 1, K1, false, is_homeless) == 0,
          "LRU keep_homeless=false picks oldest homeless");
    // With keep_homeless, skips slot 0 (homeless) and picks slot 1 (RAM, last=5)
    check(pick_victim_lru(0, 4, true, cap, slot_g, last, protect, promo, 1, K1, true, is_homeless) == 1,
          "LRU keep_homeless=true skips homeless and picks RAM");
    // Free slot with smaller last beats RAM even with keep_homeless=true
    last[3] = 0;
    check(pick_victim_lru(0, 4, true, cap, slot_g, last, protect, promo, 1, K1, true, is_homeless) == 3,
          "LRU keep_homeless=true picks free slot with oldest last");
    last[3] = 10;
    // If all RAM/free slots are protected or promo-blocked, falls back to homeless slot 0
    protect[1] = 1;
    promo[3] = 7;
    protect[2] = 1;
    check(pick_victim_lru(0, 4, true, cap, slot_g, last, protect, promo, 7, K1, true, is_homeless) == 0,
          "LRU keep_homeless=true falls back to homeless when no RAM/free victim");
    // RAM in larger class preferred over homeless in exact class when keep_homeless=true
    protect.assign(4, 0);
    promo.assign(4, 0);
    protect[1] = 1;
    protect[3] = 1;
    check(pick_victim_lru(0, 4, true, cap, slot_g, last, protect, promo, 1, K1, true, is_homeless) == 2,
          "LRU keep_homeless=true prefers larger RAM slot over exact homeless slot");

    // 2) pick_victim_heat with keep_homeless
    std::vector<uint32_t> hcap = {K1, K1, K1};
    std::vector<int> hslot_g = {10, 11, 14};  // 10=homeless, 11=RAM, 14=RAM
    std::vector<uint64_t> hlast = {1, 2, 3};
    std::vector<char> hprot(3, 0);
    std::vector<uint64_t> hpromo(3, 0);
    std::vector<float> heat(30, 1.0f);
    heat[10] = 0.1f;  // homeless coldest
    heat[11] = 2.0f;  // RAM colder
    heat[14] = 5.0f;  // RAM hotter
    std::vector<uint32_t> bytes(30, K1);
    auto bytes_of = [&](size_t g) { return bytes[g]; };

    check(pick_victim_heat(3, hcap, hslot_g, hlast, hprot, hpromo, 1, heat, bytes_of, K1, false, is_homeless) == 0,
          "heat keep_homeless=false picks coldest homeless");
    check(pick_victim_heat(3, hcap, hslot_g, hlast, hprot, hpromo, 1, heat, bytes_of, K1, true, is_homeless) == 1,
          "heat keep_homeless=true skips homeless and picks colder RAM");
    // Free slot always wins (-1.0 score)
    hslot_g[2] = -1;
    check(pick_victim_heat(3, hcap, hslot_g, hlast, hprot, hpromo, 1, heat, bytes_of, K1, true, is_homeless) == 2,
          "heat keep_homeless=true picks free slot");
    hslot_g[2] = 14;
    // Fallback when all RAM slots are protected
    hprot[1] = 1;
    hprot[2] = 1;
    check(pick_victim_heat(3, hcap, hslot_g, hlast, hprot, hpromo, 1, heat, bytes_of, K1, true, is_homeless) == 0,
          "heat keep_homeless=true falls back to homeless when RAM protected");

    // 3) plan_async_promos with keep_homeless
    std::vector<int> res(30, -1);
    res[10] = 0; res[11] = 1; res[14] = 2;
    std::vector<uint8_t> mh(30, 0);
    // Candidate local 0 -> global 20+0 = 20, heat = 3.0 (beats homeless 0.1 and RAM 2.0, loses to RAM 5.0)
    heat[20] = 3.0f;
    {
        std::vector<char> p(3, 0);
        auto pl = plan_async_promos({0}, 20, 1, 3, res, heat, mh, bytes_of,
                                    hcap, hslot_g, hlast, p, hpromo, 1, kAdmitMargin, false, is_homeless);
        check(pl.items.size() == 1 && pl.items[0].slot == 0, "promo keep_homeless=false evicts homeless");
    }
    {
        std::vector<char> p(3, 0);
        auto pl = plan_async_promos({0}, 20, 1, 3, res, heat, mh, bytes_of,
                                    hcap, hslot_g, hlast, p, hpromo, 1, kAdmitMargin, true, is_homeless);
        check(pl.items.size() == 1 && pl.items[0].slot == 1, "promo keep_homeless=true evicts RAM instead of homeless");
    }
    {
        // Candidate heat 1.5 beats homeless (0.1) but not RAM (2.0): keep_homeless=true skips via margin
        heat[20] = 1.5f;
        std::vector<char> p(3, 0);
        auto pl = plan_async_promos({0}, 20, 1, 3, res, heat, mh, bytes_of,
                                    hcap, hslot_g, hlast, p, hpromo, 1, kAdmitMargin, true, is_homeless);
        check(pl.items.empty() && pl.skipped_margin == 1,
              "promo keep_homeless=true protects homeless from colder-than-RAM candidate");
        // If all RAM slots are protected, falls back to homeless slot 0 and succeeds
        p[1] = 1; p[2] = 1;
        auto pl_fb = plan_async_promos({0}, 20, 1, 3, res, heat, mh, bytes_of,
                                       hcap, hslot_g, hlast, p, hpromo, 1, kAdmitMargin, true, is_homeless);
        check(pl_fb.items.size() == 1 && pl_fb.items[0].slot == 0,
              "promo keep_homeless=true falls back to homeless when RAM protected");
    }

    // 4) simulate_hot_fits with keep_homeless
    // Slots: 0=homeless(0.1), 1=RAM(2.0), 2=RAM(5.0). Miss local 0 -> global 21 (heat 1.5).
    heat[21] = 1.5f;
    {
        std::vector<char> p(3, 0);
        p[1] = 1; p[2] = 1;  // all RAM protected, only homeless left
        check(simulate_hot_fits({1}, 20, 3, 0, hcap, hslot_g, hlast, 10, heat, bytes_of,
                                p, hpromo, 1, true, true, is_homeless),
              "simulate_hot_fits pool_heat keep_homeless=true falls back to homeless");
        check(simulate_hot_fits({1}, 20, 3, 0, hcap, hslot_g, hlast, 10, heat, bytes_of,
                                p, hpromo, 1, false, true, is_homeless),
              "simulate_hot_fits LRU keep_homeless=true falls back to homeless");
        // With RAM unprotected and tmp_capacity=0, both RAM slots can absorb 2 misses without touching homeless
        p.assign(3, 0);
        check(simulate_hot_fits({1, 2}, 20, 3, 0, hcap, hslot_g, hlast, 10, heat, bytes_of,
                                p, hpromo, 1, true, true, is_homeless),
              "simulate_hot_fits keep_homeless=true fits in RAM/fallback");
    }
}

void test_victim_lru_differential() {
    auto is_homeless = [](int g) { return (g % 5) == 0; };

    // Edge cases: empty, single slot, ties on last, multiple size classes, protect, promo_gen, keep_homeless
    {
        VictimLru vlru;
        std::vector<uint32_t> empty_cap;
        std::vector<int> empty_g;
        std::vector<uint64_t> empty_last, empty_promo;
        std::vector<char> empty_prot;
        vlru.rebuild(0, empty_cap, empty_g, empty_last, is_homeless);
        check(!vlru.ready && vlru.pick_victim(empty_last, empty_prot, empty_promo, 1, 100, false) == -1,
              "VictimLru empty returns -1");
    }
    {
        const uint32_t K1 = 1000u, K2 = 2000u, K3 = 3000u;
        std::vector<uint32_t> cap = {K2, K1, K3, K1, K2, K3};
        std::vector<int> slot_g = {0, -1, 5, 1, 2, -1};  // 0,5 homeless; 1,2 RAM; -1 free
        std::vector<uint64_t> last = {5, 5, 5, 5, 5, 5};  // all tied at last=5
        std::vector<char> prot(6, 0);
        std::vector<uint64_t> promo(6, 0);
        VictimLru vlru;
        vlru.rebuild(6, cap, slot_g, last, is_homeless);
        for (uint32_t need : {500u, K1, 1500u, K2, 2500u, K3, K3 + 1}) {
            for (bool kh : {false, true}) {
                const int ref = pick_victim_lru(0, 6, true, cap, slot_g, last, prot, promo, 1, need, kh, is_homeless);
                const int fast = vlru.pick_victim(last, prot, promo, 1, need, kh);
                check(fast == ref, "VictimLru tie-breaking matches linear pick_victim_lru");
            }
        }
        // Protect slot 1 (free K1) and slot 3 (RAM K1): need=K1 has no K1 left, falls back to K2/K3
        prot[1] = 1;
        prot[3] = 1;
        for (bool kh : {false, true}) {
            const int ref = pick_victim_lru(0, 6, true, cap, slot_g, last, prot, promo, 1, K1, kh, is_homeless);
            const int fast = vlru.pick_victim(last, prot, promo, 1, K1, kh);
            check(fast == ref, "VictimLru protected exact class fallback matches linear");
        }
    }

    // Randomized differential test across 800 mixed operations (hits, evictions, free slots,
    // multiple size classes, protect, promo_gen, keep_homeless=true/false, shrink/restore rebuilds).
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL);
    const uint32_t classes[4] = {1680u, 2208u, 2720u, 3264u};
    const int N_SLOTS = 48;
    std::vector<uint32_t> slot_cap(N_SLOTS);
    std::vector<int> slot_g(N_SLOTS, -1);
    std::vector<uint64_t> last(N_SLOTS, 0);
    std::vector<uint64_t> promo(N_SLOTS, 0);
    std::vector<char> protect(N_SLOTS, 0);
    uint64_t clk = 1;
    uint64_t cur_promo_gen = 1;
    int nhot_active = N_SLOTS;

    for (int s = 0; s < N_SLOTS; ++s) {
        slot_cap[(size_t)s] = classes[rng() % 4];
        slot_g[(size_t)s] = (rng() % 6 == 0) ? -1 : (int)(rng() % 60);
        last[(size_t)s] = (rng() % 5 == 0) ? 0 : (clk++);
    }

    VictimLru vlru;
    vlru.rebuild(nhot_active, slot_cap, slot_g, last, is_homeless);

    for (int step = 0; step < 800; ++step) {
        const int op = (int)(rng() % 100);
        if (op < 35) {
            // Hit an active slot
            const int s = (int)(rng() % (uint64_t)nhot_active);
            if (slot_g[(size_t)s] < 0) slot_g[(size_t)s] = (int)(rng() % 60);
            last[(size_t)s] = clk++;
            vlru.touch(s, slot_g[(size_t)s], is_homeless);
        } else if (op < 80) {
            // Evict & replace
            const uint32_t need = (rng() % 5 == 0) ? (classes[rng() % 4] - 100u) : classes[rng() % 4];
            const bool kh = (rng() & 1) != 0;
            const int ref = pick_victim_lru(0, nhot_active, true, slot_cap, slot_g, last,
                                            protect, promo, cur_promo_gen, need, kh, is_homeless);
            const int fast = vlru.pick_victim(last, protect, promo, cur_promo_gen, need, kh);
            check(fast == ref, "VictimLru differential evict match");
            if (fast >= 0) {
                const int new_g = (rng() % 8 == 0) ? -1 : (int)(rng() % 60);
                slot_g[(size_t)fast] = new_g;
                last[(size_t)fast] = clk++;
                vlru.touch(fast, new_g, is_homeless);
                if (rng() % 3 == 0) promo[(size_t)fast] = cur_promo_gen;
                if (rng() % 4 == 0) protect[(size_t)fast] = 1;
            }
        } else if (op < 90) {
            // Toggle protections / advance generation
            ++cur_promo_gen;
            for (int s = 0; s < N_SLOTS; ++s) {
                protect[(size_t)s] = (rng() % 6 == 0) ? 1 : 0;
            }
        } else {
            // Elastic shrink / restore + rebuild (also tests shared-last ties)
            nhot_active = 12 + (int)(rng() % (uint64_t)(N_SLOTS - 11));
            if (rng() % 3 == 0) {
                for (int s = 0; s < nhot_active; ++s) {
                    if (rng() % 4 == 0) last[(size_t)s] = clk;
                }
                ++clk;
            }
            vlru.rebuild(nhot_active, slot_cap, slot_g, last, is_homeless);
        }
        // Periodic full matrix check across all size classes and keep_homeless values
        if ((step & 15) == 0) {
            for (uint32_t c : classes) {
                for (bool kh : {false, true}) {
                    const int ref = pick_victim_lru(0, nhot_active, true, slot_cap, slot_g, last,
                                                    protect, promo, cur_promo_gen, c, kh, is_homeless);
                    const int fast = vlru.pick_victim(last, protect, promo, cur_promo_gen, c, kh);
                    check(fast == ref, "VictimLru periodic matrix check");
                }
            }
            // Oversized request must return -1
            check(vlru.pick_victim(last, protect, promo, cur_promo_gen, 99999u, false) == -1,
                  "VictimLru oversized returns -1");
            check(vlru.pick_victim(last, protect, promo, cur_promo_gen, 99999u, true) == -1,
                  "VictimLru oversized keep_homeless returns -1");
        }
    }
}

void test_ncx_prefill_clamp_11238() {
    check(ncx::clamp_prefill_tmax(512, 256) == 256, "clamp_prefill_tmax 512->256");
    check(ncx::clamp_prefill_tmax(1024, 256) == 256, "clamp_prefill_tmax 1024->256");
    check(ncx::clamp_prefill_tmax(128, 256) == 128, "clamp_prefill_tmax 128 stays 128");
    check(ncx::clamp_prefill_tmax(0, 256) == 256, "clamp_prefill_tmax 0->256");
    check(ncx::clamp_prefill_tmax(-1, 256) == 256, "clamp_prefill_tmax -1->256");
    check(ncx::clamp_prefill_tmax(5, 0) == 1, "clamp_prefill_tmax floors engine_tmax at 1");

    const int lens[] = {19, 62, 256, 282, 371, 512, 720, 4096, 4099, 35022};
    for (int n : lens) {
        int o = 0;
        const int pre_tail = (n >= 20) ? (n - 2) : -1;
        while (o < n) {
            const int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, 512, 256, false, 0, 256);
            check(T >= 1 && T <= 256 && o + T <= n, "cold clamped chunk within [1, 256]");
            o += T;
        }
        check(o == n, "cold clamped prefill reaches exact end");
    }

    // Borrowed pool active (pp_on=true, pp_cap=1024): allows chunks up to 1024 and avoids T <= 8 mid-prefill
    {
        int o = 0;
        const int n = 4100;
        while (o < n) {
            const int T = ncx::next_serve_prefill_chunk(o, n, -1, 1024, 256, true, 1024, 256);
            check(T >= 1 && T <= 1024 && o + T <= n, "borrowed pool chunk within [1, 1024]");
            o += T;
        }
        check(o == n, "borrowed pool prefill reaches exact end");
    }
    // Mid-prefill 4096 boundary with remaining <= 8 before 4096 bumps to 9 when pp_on && eff_ppc > base_tmax
    check(ncx::next_serve_prefill_chunk(4090, 5000, -1, 1024, 256, true, 1024, 256) == 9,
          "borrowed pool avoids <=8 mid-prefill chunk");
    // Does not bump past pre_tail
    check(ncx::next_serve_prefill_chunk(4090, 5000, 4096, 1024, 256, true, 1024, 256) == 6,
          "borrowed pool respects pre_tail boundary");
    // Empty remainder returns 0
    check(ncx::next_serve_prefill_chunk(100, 100, -1, 256, 256, false, 0, 256) == 0,
          "empty remainder returns 0");
}

void test_random_default_seed() {
    std::vector<uint64_t> seeds(64);
    for (uint64_t& s : seeds) s = strata::nemochonk::nc_random_seed();
    std::sort(seeds.begin(), seeds.end());
    const size_t uniq = (size_t)(std::unique(seeds.begin(), seeds.end()) - seeds.begin());
    check(uniq == seeds.size(), "nc_random_seed draws 64 distinct seeds");
}

}  // namespace

int main() {
    test_prior_and_reset();
    test_reset_admission_state();
    test_promo_pending_state();
    test_classify_legacy();
    test_classify_async_split();
    test_pick_victim_lru();
    test_pick_victim_heat();
    test_plan_async_promos_exact();
    test_promo_pending_lifecycle();
    test_hot_fits_and_shortage();
    test_promo_constants();
    test_prefill_cpu_plan();
    test_keep_homeless();
    test_victim_lru_differential();
    test_ncx_prefill_clamp_11238();
    test_random_default_seed();
    if (g_fails) {
        std::fprintf(stderr, "FAIL: ncx_pool_policy_test (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("PASS: ncx_pool_policy_test\n");
    return 0;
}
