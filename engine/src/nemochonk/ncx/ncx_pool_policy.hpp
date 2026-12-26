// ncx_pool_policy.hpp - CPU-testable expert-pool admission/eviction policy for the ncx POOL tier.
// Pure C++ (no CUDA): gentle heat prior/decay, split pinned/non-pinned CPU miss limits, exact-size
// LRU / heat-density victim selection, async-promotion planning and hot-fit simulation.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ncx::poolpolicy {

constexpr float kAdmitMargin = 1.0f;
constexpr float kPromoHeatThreshold = 1.5f;
constexpr int kPromoMissThreshold = 2;
constexpr float kHeatDecayFactor = 0.75f;

// Gentle prior [0.05..2.0] so active prompt locality adapts within 2-3 hits (upstream 284a85a82).
inline float prior_heat(float p_hit) {
    return std::min(2.0f, std::max(0.05f, p_hit * 25.0f));
}

template <class PHitFn>
inline void seed_prior_heat(std::vector<float>& heat, PHitFn p_hit) {
    for (size_t i = 0; i < heat.size(); ++i) heat[i] = prior_heat(p_hit(i));
}

// Conversation reset policy: restore the pack heat prior and clear every admission history counter
// (miss_heat), so the previous dialogue cannot influence admission or legacy promotion of the next one.
template <class PHitFn>
inline void reset_admission_state(std::vector<float>& heat, std::vector<uint8_t>& miss_heat, PHitFn p_hit) {
    seed_prior_heat(heat, p_hit);
    std::fill(miss_heat.begin(), miss_heat.end(), (uint8_t)0);
}

inline void decay_heat(std::vector<float>& heat) {
    for (float& h : heat) h *= kHeatDecayFactor;
}

inline void bump_miss_heat(uint8_t& v) {
    if (v < 255) ++v;
}

inline double density(float heat, uint32_t bytes) {
    return (double)heat / (double)std::max<uint32_t>(1u, bytes);
}

inline bool promo_heat_ok(float heat, uint8_t miss_heat) {
    return heat >= kPromoHeatThreshold || (int)miss_heat >= kPromoMissThreshold;
}

// ---- CPU-assisted prefill admission (strategy B: the least-loaded non-resident experts go to the CPU) ----
// Upper bound of CPU-served pairs per layer: the admission is CPU-time bound (~1k pairs), the bound only
// sizes the staging buffers (h_ycpu / d_ycpu / d_cpidx and the pool's per-job scratch).
inline constexpr int kCpuPrefillMaxPairs = 2048;

// CPU cost of one expert's whole chain (W1 -> relu^2/clamp -> [FWHT] -> W2) for k routed tokens,
// measured on the i5-12450H (2.5.3 microbench, 8 threads, grouped by expert, batched submission),
// with 1.15x for concurrent H2D contention and 8/7 because the host thread does not join the pool
// during a prefill layer.
struct CpuExpertCost {
    double fixed_us = 0;
    double per_pair_us = 0;
    double of(int k) const { return fixed_us + per_pair_us * (double)k; }
};
inline CpuExpertCost cpu_expert_cost(int c1, int c2) {
    if (c1 == 9 || c2 == 9 || c1 == 10 || c2 == 11) return {20.0, 96.0};  // MXFP4 side: 85.5 us at k=1, 1480 at k=20
    return {100.0, 62.0};                         // S3_K / E8P: 120.6 us at k=1, 1011 at k=20
}

struct PrefillCpuPlan {
    int admitted = 0;        // experts
    int admitted_pairs = 0;  // CPU jobs (bounds the staging buffers)
    double copy_us = 0;      // copies left on the GPU path
    double cpu_us = 0;       // predicted CPU chain time
};

// pair_counts / costs are sorted by ascending pair count. The CPU chain runs beside the copy
// engine, so a layer ends when the longer of the two paths does: admit while
// max(copies, CPU) does not grow (each admitted expert removes one slab copy).
inline PrefillCpuPlan plan_prefill_cpu(const int* pair_counts, const CpuExpertCost* costs, int n,
                                       double copy_us_per_expert, int max_admitted, int max_pairs) {
    PrefillCpuPlan p;
    p.copy_us = copy_us_per_expert * (double)n;
    const int lim = std::min(n, max_admitted);
    for (int i = 0; i < lim; ++i) {
        if (p.admitted_pairs + pair_counts[i] > max_pairs) break;
        const double nc = p.copy_us - copy_us_per_expert;
        const double nu = p.cpu_us + costs[i].of(pair_counts[i]);
        if (std::max(nc, nu) > std::max(p.copy_us, p.cpu_us)) break;
        p.copy_us = nc;
        p.cpu_us = nu;
        p.admitted = i + 1;
        p.admitted_pairs += pair_counts[i];
    }
    return p;
}

// Pending background-promotion bookkeeping, one entry per MoE layer.
// A layer's promotion event is waited once before its table is rebuilt/used again; retiring after a
// stream/device synchronization counts those promotions as completed too.
struct PromoPendingState {
    std::vector<uint8_t> active;
    std::vector<int> experts;

    void init(size_t n) {
        active.assign(n, 0);
        experts.assign(n, 0);
    }
    bool pending(size_t layer) const {
        return layer < active.size() && active[layer] != 0;
    }
    void add(size_t layer, int count) {
        if (layer >= active.size()) return;
        active[layer] = 1;
        experts[layer] += count;
    }
    int take(size_t layer) {
        if (layer >= active.size() || !active[layer]) return 0;
        const int n = experts[layer];
        active[layer] = 0;
        experts[layer] = 0;
        return n;
    }
    int retire_all() {
        int n = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (!active[i]) continue;
            n += experts[i];
            active[i] = 0;
            experts[i] = 0;
        }
        return n;
    }
    int pending_experts() const {
        int n = 0;
        for (size_t i = 0; i < active.size(); ++i) if (active[i]) n += experts[i];
        return n;
    }
};

struct MissSplit {
    std::vector<int> resident;
    std::vector<int> cpu;
    std::vector<int> missing;
    uint64_t cpu_overflow = 0;  // misses sent to the GPU because the CPU miss limits were reached
};

// Classify the touched experts of one MoE layer (present: unique local expert ids in ascending order).
// async_promo splits misses by source home: non-pinned misses (PAGEABLE RAM and PACK) are capped by
// cpu_max_pageable, pinned misses are sorted coldest-first and capped by cpu_max_pinned. Without
// async_promo (or with the CPU pool off) the legacy consecutive-miss threshold (cpu_admit) is kept.
template <class IsPinnedFn>
inline MissSplit classify_misses(const std::vector<int>& present, int base_g,
                                 const std::vector<int>& res, IsPinnedFn is_pinned,
                                 bool use_cpu, bool async_promo,
                                 int cpu_max_pinned, int cpu_max_pageable, int cpu_admit,
                                 const std::vector<float>& heat,
                                 std::vector<uint8_t>& miss_heat) {
    MissSplit out;
    if (!use_cpu) {
        for (int e : present) {
            const int g = base_g + e;
            if (res[(size_t)g] >= 0) out.resident.push_back(e);
            else out.missing.push_back(e);
        }
        return out;
    }
    if (!async_promo) {
        for (int e : present) {
            const int g = base_g + e;
            if (res[(size_t)g] >= 0) { out.resident.push_back(e); continue; }
            uint8_t& mh = miss_heat[(size_t)g];
            bump_miss_heat(mh);
            if ((int)mh < cpu_admit) out.cpu.push_back(e);
            else { out.missing.push_back(e); mh = 0; }
        }
        return out;
    }
    std::vector<int> non_pinned, pinned_miss;
    for (int e : present) {
        const int g = base_g + e;
        if (res[(size_t)g] >= 0) { out.resident.push_back(e); continue; }
        if (is_pinned(g)) pinned_miss.push_back(e);
        else non_pinned.push_back(e);
    }
    std::stable_sort(pinned_miss.begin(), pinned_miss.end(), [&](int a, int b) {
        const float ha = heat[(size_t)(base_g + a)];
        const float hb = heat[(size_t)(base_g + b)];
        if (ha != hb) return ha < hb;
        return a < b;
    });
    int nonpin_cpu = 0;
    for (int e : non_pinned) {
        const int g = base_g + e;
        if (nonpin_cpu < cpu_max_pageable) {
            out.cpu.push_back(e);
            bump_miss_heat(miss_heat[(size_t)g]);
            ++nonpin_cpu;
        } else {
            out.missing.push_back(e);
            ++out.cpu_overflow;
        }
    }
    int pin_cpu = 0;
    for (int e : pinned_miss) {
        const int g = base_g + e;
        if (pin_cpu < cpu_max_pinned) {
            out.cpu.push_back(e);
            bump_miss_heat(miss_heat[(size_t)g]);
            ++pin_cpu;
        } else {
            out.missing.push_back(e);
            ++out.cpu_overflow;
        }
    }
    return out;
}

struct NoHomeless {
    constexpr bool operator()(int) const noexcept { return false; }
};

// Least-recently-used slot in [lo, hi): exact-size slots first, else the LRU slot that is large enough.
// Protected slots and slots promoted in the current token generation (skip_promo_gen, hot region only)
// are skipped. When keep_homeless is true, first scans skipping occupied homeless slots
// (g >= 0 && is_homeless(g)), falling back to all slots if no victim is found.
template <class IsHomelessFn>
inline int pick_victim_lru(int lo, int hi, bool skip_promo_gen,
                           const std::vector<uint32_t>& slot_cap,
                           const std::vector<int>& slot_g,
                           const std::vector<uint64_t>& last,
                           const std::vector<char>& protect,
                           const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                           uint32_t need,
                           bool keep_homeless,
                           IsHomelessFn is_homeless) {
    const int n = (int)slot_cap.size();
    if (lo < 0) lo = 0;
    if (hi > n) hi = n;
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        uint64_t bl = ~0ull, bl_any = ~0ull;
        for (int s = lo; s < hi; ++s) {
            if ((size_t)s < protect.size() && protect[(size_t)s]) continue;
            if (skip_promo_gen && (size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = slot_cap[(size_t)s];
            if (cap < need) continue;
            if (skip_homeless) {
                const int g = (size_t)s < slot_g.size() ? slot_g[(size_t)s] : -1;
                if (g >= 0 && is_homeless(g)) continue;
            }
            const uint64_t lu = (size_t)s < last.size() ? last[(size_t)s] : 0;
            if (cap == need) {
                if (best < 0 || lu < bl) { bl = lu; best = s; }
            } else if (best_any < 0 || lu < bl_any) {
                bl_any = lu;
                best_any = s;
            }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

inline int pick_victim_lru(int lo, int hi, bool skip_promo_gen,
                           const std::vector<uint32_t>& slot_cap,
                           const std::vector<uint64_t>& last,
                           const std::vector<char>& protect,
                           const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                           uint32_t need) {
    static const std::vector<int> kNoSlotG;
    return pick_victim_lru(lo, hi, skip_promo_gen, slot_cap, kNoSlotG, last, protect,
                           slot_promo_gen, promo_gen, need, false, NoHomeless{});
}

// O(1) bucketed LRU victim structure over hot slots (adapted from 0cf920432 P22).
// Per distinct sorted slot_cap, maintains 3 intrusive doubly-linked list buckets ordered by (last[s], s):
// FREE_BUCKET (0), RAM_BUCKET (1), and HOMELESS_BUCKET (2), matching pick_victim_lru bit-for-bit.
struct VictimLru {
    static constexpr int FREE_BUCKET = 0;
    static constexpr int RAM_BUCKET = 1;
    static constexpr int HOMELESS_BUCKET = 2;
    static constexpr int STRIDE = 3;

    bool ready = false;
    int nhot_cap = 0;
    std::vector<uint32_t> caps;
    std::vector<int> slot_ci;
    std::vector<int> slot_bkt;
    std::vector<int> prev, next;
    std::vector<int> head, tail;

    void clear() {
        ready = false;
        nhot_cap = 0;
        caps.clear();
        slot_ci.clear();
        slot_bkt.clear();
        prev.clear();
        next.clear();
        head.clear();
        tail.clear();
    }

    void unlink(int s) {
        if (s < 0 || s >= (int)slot_bkt.size()) return;
        const int b = slot_bkt[(size_t)s];
        if (b < 0) return;
        const int p = prev[(size_t)s], n = next[(size_t)s];
        if (p >= 0) next[(size_t)p] = n; else head[(size_t)b] = n;
        if (n >= 0) prev[(size_t)n] = p; else tail[(size_t)b] = p;
        prev[(size_t)s] = next[(size_t)s] = -1;
        slot_bkt[(size_t)s] = -1;
    }

    void push_back(int s, int b) {
        const int t = tail[(size_t)b];
        prev[(size_t)s] = t;
        next[(size_t)s] = -1;
        if (t >= 0) next[(size_t)t] = s; else head[(size_t)b] = s;
        tail[(size_t)b] = s;
        slot_bkt[(size_t)s] = b;
    }

    template <class IsHomelessFn>
    int bucket_for(int s, int g, IsHomelessFn is_homeless) const {
        const int ci = slot_ci[(size_t)s];
        const int lb = (g < 0) ? FREE_BUCKET : (is_homeless(g) ? HOMELESS_BUCKET : RAM_BUCKET);
        return ci * STRIDE + lb;
    }

    template <class IsHomelessFn>
    void touch(int s, int g, IsHomelessFn is_homeless) {
        if (!ready || s < 0 || s >= nhot_cap) return;
        const int b = bucket_for(s, g, is_homeless);
        if (slot_bkt[(size_t)s] == b && tail[(size_t)b] == s) return;
        unlink(s);
        push_back(s, b);
    }

    template <class IsHomelessFn>
    void rebuild(int nhot_active, const std::vector<uint32_t>& slot_cap,
                 const std::vector<int>& slot_g, const std::vector<uint64_t>& last,
                 IsHomelessFn is_homeless) {
        clear();
        const int n = std::min<int>(nhot_active, (int)slot_cap.size());
        if (n <= 0) return;
        nhot_cap = n;
        for (int s = 0; s < n; ++s) {
            const uint32_t c = slot_cap[(size_t)s];
            if (std::find(caps.begin(), caps.end(), c) == caps.end()) caps.push_back(c);
        }
        std::sort(caps.begin(), caps.end());
        slot_ci.resize((size_t)n, 0);
        for (int s = 0; s < n; ++s) {
            const uint32_t c = slot_cap[(size_t)s];
            slot_ci[(size_t)s] = (int)(std::lower_bound(caps.begin(), caps.end(), c) - caps.begin());
        }
        slot_bkt.assign((size_t)n, -1);
        prev.assign((size_t)n, -1);
        next.assign((size_t)n, -1);
        head.assign(caps.size() * STRIDE, -1);
        tail.assign(caps.size() * STRIDE, -1);
        std::vector<int> ord((size_t)n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            const uint64_t la = (size_t)a < last.size() ? last[(size_t)a] : 0;
            const uint64_t lb = (size_t)b < last.size() ? last[(size_t)b] : 0;
            if (la != lb) return la < lb;
            return a < b;
        });
        for (int s : ord) {
            const int g = (size_t)s < slot_g.size() ? slot_g[(size_t)s] : -1;
            push_back(s, bucket_for(s, g, is_homeless));
        }
        ready = true;
    }

    int pick_victim(const std::vector<uint64_t>& last,
                    const std::vector<char>& protect,
                    const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                    uint32_t need, bool keep_homeless) const {
        if (!ready) return -1;
        auto first_eligible = [&](int b) -> int {
            for (int s = head[(size_t)b]; s >= 0; s = next[(size_t)s]) {
                if ((size_t)s < protect.size() && protect[(size_t)s]) continue;
                if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
                return s;
            }
            return -1;
        };
        auto scan = [&](bool skip_homeless) -> int {
            int best = -1, best_any = -1;
            uint64_t bl = ~0ull, bl_any = ~0ull;
            for (size_t ci = 0; ci < caps.size(); ++ci) {
                const uint32_t cap = caps[ci];
                if (cap < need) continue;
                const bool exact = (cap == need);
                if (!exact && best >= 0) break;
                const int base_b = (int)ci * STRIDE;
                const int n_bkts = skip_homeless ? 2 : 3;
                for (int lb = 0; lb < n_bkts; ++lb) {
                    const int s = first_eligible(base_b + lb);
                    if (s < 0) continue;
                    const uint64_t lu = (size_t)s < last.size() ? last[(size_t)s] : 0;
                    if (exact) {
                        if (best < 0 || lu < bl || (lu == bl && s < best)) { bl = lu; best = s; }
                    } else {
                        if (best_any < 0 || lu < bl_any || (lu == bl_any && s < best_any)) { bl_any = lu; best_any = s; }
                    }
                }
            }
            return best >= 0 ? best : best_any;
        };
        if (keep_homeless) {
            const int v = scan(true);
            if (v >= 0) return v;
        }
        return scan(false);
    }
};

// Heat-density victim selection: lowest heat/bytes among unprotected hot slots, exact-size first,
// free slots first (-1 score), ties broken by LRU. Slots promoted in the current token generation
// are skipped. When keep_homeless is true, prefers RAM-backed/free slots before homeless slots.
template <class BytesFn, class IsHomelessFn = NoHomeless>
inline int pick_victim_heat(int nhot,
                            const std::vector<uint32_t>& slot_cap,
                            const std::vector<int>& slot_g,
                            const std::vector<uint64_t>& last,
                            const std::vector<char>& protect,
                            const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                            const std::vector<float>& heat, BytesFn bytes_of,
                            uint32_t need,
                            bool keep_homeless = false,
                            IsHomelessFn is_homeless = {}) {
    const int n = std::min<int>(nhot, (int)slot_cap.size());
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        double bs = 1e30, bs_any = 1e30;
        uint64_t bl = ~0ull, bl_any = ~0ull;
        for (int s = 0; s < n; ++s) {
            if ((size_t)s < protect.size() && protect[(size_t)s]) continue;
            if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = slot_cap[(size_t)s];
            if (cap < need) continue;
            const int gv = (size_t)s < slot_g.size() ? slot_g[(size_t)s] : -1;
            if (skip_homeless && gv >= 0 && is_homeless(gv)) continue;
            const double sc = gv < 0 ? -1.0
                                     : density(heat[(size_t)gv], bytes_of((size_t)gv));
            const uint64_t lu = (size_t)s < last.size() ? last[(size_t)s] : 0;
            if (cap == need) {
                if (sc < bs || (sc == bs && lu < bl)) { bs = sc; bl = lu; best = s; }
            } else {
                if (sc < bs_any || (sc == bs_any && lu < bl_any)) { bs_any = sc; bl_any = lu; best_any = s; }
            }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

struct PromoPlanItem {
    int expert;
    int slot;
};

struct PromoPlan {
    std::vector<PromoPlanItem> items;
    int skipped_heat = 0;
    int skipped_margin = 0;
    int skipped_no_slot = 0;
    int skipped_budget = 0;
};

// Plan async background promotions for CPU-computed misses: rank by heat-density, keep at most
// promo_budget, require heat/miss_heat threshold and heat-density better than the victim by margin.
// Chosen slots are marked in `protect`; the caller applies the slot/table/fetch side effects.
template <class BytesFn, class IsHomelessFn = NoHomeless>
inline PromoPlan plan_async_promos(const std::vector<int>& candidates, int base_g,
                                   int promo_budget, int nhot,
                                   const std::vector<int>& res,
                                   const std::vector<float>& heat,
                                   const std::vector<uint8_t>& miss_heat,
                                   BytesFn bytes_of,
                                   const std::vector<uint32_t>& slot_cap,
                                   const std::vector<int>& slot_g,
                                   const std::vector<uint64_t>& last,
                                   std::vector<char>& protect,
                                   const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                                   float margin,
                                   bool keep_homeless = false,
                                   IsHomelessFn is_homeless = {}) {
    PromoPlan plan;
    if (candidates.empty() || promo_budget <= 0 || nhot <= 0) {
        plan.skipped_budget = (int)candidates.size();
        return plan;
    }
    std::vector<int> ranked = candidates;
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        const int ga = base_g + a, gb = base_g + b;
        const double da = density(heat[(size_t)ga], bytes_of((size_t)ga));
        const double db = density(heat[(size_t)gb], bytes_of((size_t)gb));
        if (da != db) return da > db;
        return a < b;
    });
    int admitted = 0;
    for (size_t idx = 0; idx < ranked.size(); ++idx) {
        if (admitted >= promo_budget) {
            plan.skipped_budget += (int)(ranked.size() - idx);
            break;
        }
        const int e = ranked[idx];
        const int g = base_g + e;
        if (res[(size_t)g] >= 0) continue;
        if (!promo_heat_ok(heat[(size_t)g], miss_heat[(size_t)g])) {
            ++plan.skipped_heat;
            continue;
        }
        const uint32_t bytes_g = bytes_of((size_t)g);
        const int s = pick_victim_heat(nhot, slot_cap, slot_g, last, protect, slot_promo_gen,
                                       promo_gen, heat, bytes_of, bytes_g,
                                       keep_homeless, is_homeless);
        if (s < 0) {
            ++plan.skipped_no_slot;
            continue;
        }
        const int gv = (size_t)s < slot_g.size() ? slot_g[(size_t)s] : -1;
        if (gv >= 0) {
            const double dg = density(heat[(size_t)g], bytes_g);
            const double dv = density(heat[(size_t)gv], bytes_of((size_t)gv));
            if (dg <= dv * margin) {
                ++plan.skipped_margin;
                continue;
            }
        }
        protect[(size_t)s] = 1;
        plan.items.push_back({e, s});
        ++admitted;
    }
    return plan;
}

// Dry run of the decode admission loop: can all missing experts be admitted into the hot region,
// plus up to tmp_capacity scratch slots for cold (pool_heat) misses, with the same victim selection
// and same-token promotion guard as the real path?
template <class BytesFn, class IsHomelessFn = NoHomeless>
inline bool simulate_hot_fits(const std::vector<int>& miss, int base_g,
                              int nhot, int tmp_capacity,
                              const std::vector<uint32_t>& slot_cap,
                              const std::vector<int>& slot_g,
                              const std::vector<uint64_t>& last_in, uint64_t clock,
                              const std::vector<float>& heat, BytesFn bytes_of,
                              const std::vector<char>& protect_in,
                              const std::vector<uint64_t>& slot_promo_gen, uint64_t promo_gen,
                              bool pool_heat,
                              bool keep_homeless = false,
                              IsHomelessFn is_homeless = {}) {
    if (miss.empty()) return true;
    std::vector<char> protect = protect_in;
    std::vector<uint64_t> last = last_in;
    uint64_t clk = clock;
    int tmp_used = 0;
    for (int e : miss) {
        const int g = base_g + e;
        const uint32_t need = bytes_of((size_t)g);
        if (pool_heat) {
            const int s = pick_victim_heat(nhot, slot_cap, slot_g, last, protect,
                                           slot_promo_gen, promo_gen, heat, bytes_of, need,
                                           keep_homeless, is_homeless);
            if (s >= 0) {
                const int gv = (size_t)s < slot_g.size() ? slot_g[(size_t)s] : -1;
                if (gv >= 0) {
                    const double dg = density(heat[(size_t)g], need);
                    const double dv = density(heat[(size_t)gv], bytes_of((size_t)gv));
                    if (dg <= dv * kAdmitMargin && tmp_used < tmp_capacity) {
                        ++tmp_used;
                        continue;
                    }
                }
                if ((size_t)s < protect.size()) protect[(size_t)s] = 1;
                if ((size_t)s < last.size()) last[(size_t)s] = clk++;
                continue;
            }
            if (tmp_used < tmp_capacity) { ++tmp_used; continue; }
            return false;
        }
        const int s = pick_victim_lru(0, nhot, true, slot_cap, slot_g, last, protect,
                                      slot_promo_gen, promo_gen, need,
                                      keep_homeless, is_homeless);
        if (s < 0) return false;
        if ((size_t)s < protect.size()) protect[(size_t)s] = 1;
        if ((size_t)s < last.size()) last[(size_t)s] = clk++;
    }
    return true;
}

}  // namespace ncx::poolpolicy
