// ncx_ram_budget.hpp - CPU-testable host RAM budget, cgroup/reclaimable-cache detection,
// four-tier expert placement planning and allocation backoff helpers for ncx.
// Pure C++ (no CUDA): the runtime supplies allocation callbacks; tests inject mock allocators
// and temporary /proc- or cgroup-like files.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace ncx::rambudget {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr int kMaxBackoffAttempts = 6;

// ---- Host memory probe (Linux: MemAvailable + cgroup v2/v1 limits with reclaimable file cache) ----

struct HostPaths {
    std::string meminfo = "/proc/meminfo";
    std::string cg_v2_max = "/sys/fs/cgroup/memory.max";
    std::string cg_v2_current = "/sys/fs/cgroup/memory.current";
    std::string cg_v2_stat = "/sys/fs/cgroup/memory.stat";
    std::string cg_v1_limit = "/sys/fs/cgroup/memory/memory.limit_in_bytes";
    std::string cg_v1_usage = "/sys/fs/cgroup/memory/memory.usage_in_bytes";
    std::string cg_v1_stat = "/sys/fs/cgroup/memory/memory.stat";
    std::string self_cgroup = "/proc/self/cgroup";  // appended to keep positional aggregate init compatible
};

struct HostSample {
    uint64_t mem_available = 0;
    bool cgroup = false;
    bool cgroup_v2 = false;
    uint64_t cgroup_limit = 0;
    uint64_t cgroup_usage = 0;
    uint64_t cgroup_reclaimable = 0;
    bool probe_ok = false;   // MemAvailable or a finite cgroup limit was readable (appended for compatibility)
    bool mem_available_known = false;  // /proc/meminfo parsed, including a legitimate zero MemAvailable
};

inline bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f.good() && !f.eof()) return false;
    out.swap(s);
    return true;
}

inline bool parse_u64_token(const std::string& s, uint64_t& out) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        const unsigned d = (unsigned)(s[i] - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
        ++i;
    }
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    if (i != s.size()) return false;
    out = v;
    return true;
}

inline bool parse_meminfo_available(const std::string& text, uint64_t& bytes) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        if (line.rfind("MemAvailable:", 0) == 0) {
            size_t p = 14;
            while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
            size_t e = p;
            while (e < line.size() && line[e] >= '0' && line[e] <= '9') ++e;
            if (e == p) return false;
            uint64_t kb = 0;
            if (!parse_u64_token(line.substr(p, e - p), kb)) return false;
            if (kb > std::numeric_limits<uint64_t>::max() / 1024ull) return false;
            bytes = kb * 1024ull;
            return true;
        }
        pos = nl + 1;
    }
    return false;
}

inline uint64_t parse_cgroup_reclaimable(const std::string& text, bool v2) {
    uint64_t v2_inactive = 0, v1_inactive = 0, v1_total_inactive = 0;
    bool has_v1_inactive = false, has_v1_total = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        const size_t sp = line.find(' ');
        if (sp != std::string::npos) {
            const std::string key = line.substr(0, sp);
            uint64_t v = 0;
            if (parse_u64_token(line.substr(sp + 1), v)) {
                // Only the inactive file LRU is a conservative reclaimable estimate: `file`/`cache`
                // also include shmem, active cache and dirty pages that cannot be evicted on demand.
                if (v2) {
                    if (key == "inactive_file" && v > v2_inactive) v2_inactive = v;
                } else if (key == "inactive_file") {
                    v1_inactive = v;
                    has_v1_inactive = true;
                } else if (key == "total_inactive_file") {
                    v1_total_inactive = v;
                    has_v1_total = true;
                }
            }
        }
        pos = nl + 1;
    }
    if (v2) return v2_inactive;
    if (has_v1_inactive && has_v1_total) return std::min(v1_inactive, v1_total_inactive);
    if (has_v1_inactive) return v1_inactive;
    if (has_v1_total) return v1_total_inactive;
    return 0;
}

struct SelfCgroupPaths {
    bool v2 = false;
    std::string v2_path;
    bool v1 = false;
    std::string v1_path;
};

inline bool cgroup_controller_has_memory(const std::string& controllers) {
    size_t pos = 0;
    while (pos <= controllers.size()) {
        const size_t comma = controllers.find(',', pos);
        const std::string tok = controllers.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (tok == "memory") return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

inline SelfCgroupPaths parse_self_cgroup(const std::string& text) {
    SelfCgroupPaths out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) {
            const size_t c1 = line.find(':');
            const size_t c2 = c1 == std::string::npos ? std::string::npos : line.find(':', c1 + 1);
            if (c2 != std::string::npos) {
                const std::string id = line.substr(0, c1);
                const std::string controllers = line.substr(c1 + 1, c2 - c1 - 1);
                const std::string path = line.substr(c2 + 1);
                if (!path.empty()) {
                    if (id == "0" && controllers.empty()) { out.v2 = true; out.v2_path = path; }
                    else if (cgroup_controller_has_memory(controllers)) { out.v1 = true; out.v1_path = path; }
                }
            }
        }
        pos = nl + 1;
    }
    return out;
}

inline std::string path_dirname(const std::string& p) {
    const size_t pos = p.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

inline std::string path_join(const std::string& dir, const std::string& rel) {
    if (rel.empty()) return dir;
    const size_t first = rel.find_first_not_of('/');
    if (first == std::string::npos) return dir;
    const std::string tail = rel.substr(first);
    if (dir.empty()) return tail;
    if (dir.back() == '/') return dir + tail;
    return dir + "/" + tail;
}

inline void cgroup_dir_chain(const std::string& base, const std::string& rel_path, std::vector<std::string>& out) {
    out.push_back(base);
    size_t pos = 0;
    std::string cur = base;
    while (pos < rel_path.size()) {
        while (pos < rel_path.size() && rel_path[pos] == '/') ++pos;
        if (pos >= rel_path.size()) break;
        size_t next = pos;
        while (next < rel_path.size() && rel_path[next] != '/') ++next;
        const std::string comp = rel_path.substr(pos, next - pos);
        if (comp.empty() || comp == "." || comp == "..") { pos = next; continue; }
        cur = path_join(cur, comp);
        out.push_back(cur);
        pos = next;
    }
}

inline bool read_u64_file(const std::string& path, uint64_t& out) {
    std::string t;
    if (!read_text_file(path, t)) return false;
    return parse_u64_token(t, out);
}

inline uint64_t cgroup_level_available(uint64_t limit, uint64_t usage, uint64_t reclaimable) {
    const uint64_t eff_used = usage > reclaimable ? usage - reclaimable : 0;
    return limit > eff_used ? limit - eff_used : 0;
}

inline bool read_cgroup_level(const std::string& dir, bool v2, uint64_t& limit, uint64_t& usage, uint64_t& reclaimable) {
    const char* max_name = v2 ? "memory.max" : "memory.limit_in_bytes";
    const char* cur_name = v2 ? "memory.current" : "memory.usage_in_bytes";
    const char* stat_name = v2 ? "memory.stat" : "memory.stat";
    uint64_t lim = 0, cur = 0;
    if (!read_u64_file(path_join(dir, max_name), lim)) return false;
    if (!read_u64_file(path_join(dir, cur_name), cur)) return false;
    if (lim == 0 || lim >= (1ull << 60)) return false;  // "max" / unlimited
    uint64_t reclaim = 0;
    std::string st;
    if (read_text_file(path_join(dir, stat_name), st)) reclaim = parse_cgroup_reclaimable(st, v2);
    limit = lim;
    usage = cur;
    reclaimable = reclaim;
    return true;
}

inline bool find_cgroup_constraint(const HostPaths& paths, bool v2, const std::string& rel_path,
                                   uint64_t& out_limit, uint64_t& out_usage, uint64_t& out_reclaimable) {
    bool found = false;
    uint64_t best_avail = 0, best_limit = 0, best_usage = 0, best_reclaimable = 0;
    auto consider_level = [&](uint64_t lim, uint64_t usage, uint64_t reclaim) {
        const uint64_t avail = cgroup_level_available(lim, usage, reclaim);
        if (!found || avail < best_avail) {
            found = true;
            best_avail = avail;
            best_limit = lim;
            best_usage = usage;
            best_reclaimable = reclaim;
        }
    };
    auto consider_dir = [&](const std::string& dir) {
        uint64_t lim = 0, usage = 0, reclaim = 0;
        if (read_cgroup_level(dir, v2, lim, usage, reclaim)) consider_level(lim, usage, reclaim);
    };
    std::vector<std::string> dirs;
    const std::string base = path_dirname(v2 ? paths.cg_v2_max : paths.cg_v1_limit);
    cgroup_dir_chain(base, rel_path, dirs);
    if (!rel_path.empty() && dirs.size() > 0) {
        // Walk the hierarchy root -> current cgroup and keep the tightest finite limit.
        for (const auto& d : dirs) consider_dir(d);
    }
    if (!found) {
        // Direct paths (also used by tests with custom file names and as a fallback when the
        // /proc/self/cgroup path is not mounted under the configured root).
        const std::string& max_p = v2 ? paths.cg_v2_max : paths.cg_v1_limit;
        const std::string& cur_p = v2 ? paths.cg_v2_current : paths.cg_v1_usage;
        const std::string& stat_p = v2 ? paths.cg_v2_stat : paths.cg_v1_stat;
        uint64_t lim = 0, cur = 0;
        if (read_u64_file(max_p, lim) && read_u64_file(cur_p, cur) && lim > 0 && lim < (1ull << 60)) {
            uint64_t reclaim = 0;
            std::string st;
            if (read_text_file(stat_p, st)) reclaim = parse_cgroup_reclaimable(st, v2);
            found = true;
            best_limit = lim;
            best_usage = cur;
            best_reclaimable = reclaim;
        }
    }
    if (!found) return false;
    out_limit = best_limit;
    out_usage = best_usage;
    out_reclaimable = best_reclaimable;
    return true;
}

inline HostSample load_host_sample(const HostPaths& paths = HostPaths{}) {
    HostSample s;
    std::string text;
    bool meminfo_ok = false;
    if (read_text_file(paths.meminfo, text)) {
        uint64_t avail = 0;
        if (parse_meminfo_available(text, avail)) {
            s.mem_available = avail;
            meminfo_ok = true;
        }
    }
    SelfCgroupPaths self;
    if (read_text_file(paths.self_cgroup, text)) self = parse_self_cgroup(text);
    uint64_t v2_lim = 0, v2_cur = 0, v2_reclaim = 0;
    uint64_t v1_lim = 0, v1_cur = 0, v1_reclaim = 0;
    const bool has_v2 = find_cgroup_constraint(paths, true, self.v2 ? self.v2_path : "", v2_lim, v2_cur, v2_reclaim);
    const bool has_v1 = find_cgroup_constraint(paths, false, self.v1 ? self.v1_path : "", v1_lim, v1_cur, v1_reclaim);
    bool use_v2 = has_v2;
    if (has_v2 && has_v1) {
        const uint64_t a2 = cgroup_level_available(v2_lim, v2_cur, v2_reclaim);
        const uint64_t a1 = cgroup_level_available(v1_lim, v1_cur, v1_reclaim);
        use_v2 = a2 <= a1;
    }
    if (has_v2 || has_v1) {
        s.cgroup = true;
        s.cgroup_v2 = use_v2;
        if (use_v2) { s.cgroup_limit = v2_lim; s.cgroup_usage = v2_cur; s.cgroup_reclaimable = v2_reclaim; }
        else { s.cgroup_limit = v1_lim; s.cgroup_usage = v1_cur; s.cgroup_reclaimable = v1_reclaim; }
    }
    s.probe_ok = meminfo_ok || has_v2 || has_v1;
    s.mem_available_known = meminfo_ok;
    return s;
}

inline bool host_available_known(const HostSample& s) {
    return s.probe_ok || s.mem_available_known || s.mem_available > 0 ||
           (s.cgroup && s.cgroup_limit > 0 && s.cgroup_limit < (1ull << 60));
}

// Effective available host RAM: host MemAvailable capped by the tightest container limit,
// where reclaimable file cache inside the cgroup is treated as evictable.
inline uint64_t effective_available_bytes(const HostSample& s) {
    bool known = s.mem_available_known || s.mem_available > 0;
    double avail = known ? (double)s.mem_available : 0.0;
    if (s.cgroup && s.cgroup_limit > 0 && s.cgroup_limit < (1ull << 60)) {
        const uint64_t eff_used = s.cgroup_usage > s.cgroup_reclaimable ? s.cgroup_usage - s.cgroup_reclaimable : 0;
        const uint64_t cg_avail = s.cgroup_limit > eff_used ? s.cgroup_limit - eff_used : 0;
        // A known zero MemAvailable is a real value, not a missing probe: do not fall back to cgroup headroom.
        if (!known || (double)cg_avail < avail) avail = (double)cg_avail;
        known = true;
    }
    if (!known || !(avail > 0.0)) return 0;
    if (avail >= (double)std::numeric_limits<uint64_t>::max()) return std::numeric_limits<uint64_t>::max();
    return (uint64_t)avail;
}

inline uint64_t gib_bytes(double gib) {
    if (!(gib > 0.0)) return 0;
    if (gib >= (double)std::numeric_limits<uint64_t>::max() / (double)kGiB) return std::numeric_limits<uint64_t>::max();
    return (uint64_t)(gib * (double)kGiB);
}

// ---- Unified host budget ----

// All mandatory byte fields are disjoint; `pinned_fixed` excludes KV pinned buffers (`kv_host` already includes them).
struct HostBudgetInputs {
    HostSample host;
    bool explicit_budget = false;
    double explicit_gib = 0.0;
    double keep_gib = 2.0;
    uint64_t kv_host = 0;
    uint64_t embeddings = 0;
    uint64_t checkpoints = 0;
    uint64_t parking = 0;
    uint64_t cpu_workers = 0;
    uint64_t cpu_staging = 0;
    uint64_t pinned_fixed = 0;
    uint64_t pageable_fixed = 0;
    uint64_t load_peak = 0;  // transient peak during load (Section 1 buffer + embeddings + KV history, ...)
};

struct HostBudgetResult {
    uint64_t available = 0;
    uint64_t reserve = 0;
    uint64_t base_budget = 0;
    uint64_t mandatory_no_stage = 0;
    uint64_t mandatory = 0;
    uint64_t expert_tier_budget = 0;
    uint64_t staging_ring_request = 0;
    uint64_t staging_bytes = 0;
    uint64_t load_peak_bytes = 0;
    bool all_experts_fit_pinned = false;
    bool staging_budgeted = false;
    bool explicit_was_capped = false;
    bool ok = true;
    std::string error;
};

inline HostBudgetResult plan_host_budget(const HostBudgetInputs& in, uint64_t expert_bank_bytes, uint64_t staging_ring_bytes) {
    HostBudgetResult r;
    r.available = effective_available_bytes(in.host);
    const bool host_known = host_available_known(in.host);
    r.reserve = gib_bytes(in.keep_gib);
    const uint64_t safe = host_known && r.available > r.reserve ? r.available - r.reserve : 0;
    if (in.explicit_budget) {
        const uint64_t ex = gib_bytes(std::max(0.0, in.explicit_gib));
        if (!host_known) {
            // Explicit --ram-gib is authoritative on platforms without /proc/meminfo or cgroupfs.
            r.base_budget = ex;
            r.explicit_was_capped = false;
        } else {
            r.base_budget = std::min(ex, safe);
            r.explicit_was_capped = ex > safe;
        }
    } else {
        if (!host_known) {
            r.error = "host memory availability probe unavailable; pass --ram-gib";
            r.ok = false;
            return r;
        }
        r.base_budget = safe;
    }
    auto checked_add = [&](uint64_t& sum, uint64_t add) {
        if (add > std::numeric_limits<uint64_t>::max() - sum) sum = std::numeric_limits<uint64_t>::max();
        else sum += add;
    };
    uint64_t mandatory = 0;
    checked_add(mandatory, in.kv_host);
    checked_add(mandatory, in.embeddings);
    checked_add(mandatory, in.checkpoints);
    checked_add(mandatory, in.parking);
    checked_add(mandatory, in.cpu_workers);
    checked_add(mandatory, in.cpu_staging);
    checked_add(mandatory, in.pinned_fixed);
    checked_add(mandatory, in.pageable_fixed);
    r.mandatory_no_stage = mandatory;
    r.staging_ring_request = staging_ring_bytes;
    r.load_peak_bytes = in.load_peak;
    if (r.base_budget < mandatory) {
        char eb[320];
        std::snprintf(eb, sizeof eb,
                      "host RAM budget %.3f GiB is smaller than mandatory allocations %.3f GiB "
                      "(KV %.3f + embeddings %.3f + checkpoints %.3f + parking %.3f + CPU %.3f + pinned %.3f + pageable %.3f)",
                      (double)r.base_budget / (double)kGiB, (double)mandatory / (double)kGiB,
                      (double)in.kv_host / (double)kGiB, (double)in.embeddings / (double)kGiB,
                      (double)in.checkpoints / (double)kGiB, (double)in.parking / (double)kGiB,
                      (double)(in.cpu_workers + in.cpu_staging) / (double)kGiB,
                      (double)in.pinned_fixed / (double)kGiB, (double)in.pageable_fixed / (double)kGiB);
        r.error = eb;
        r.ok = false;
        r.mandatory = mandatory;
        return r;
    }
    if (in.load_peak > r.base_budget) {
        char eb[256];
        std::snprintf(eb, sizeof eb, "load host peak %.3f GiB exceeds the host RAM budget %.3f GiB",
                      (double)in.load_peak / (double)kGiB, (double)r.base_budget / (double)kGiB);
        r.error = eb;
        r.ok = false;
        r.mandatory = mandatory;
        return r;
    }
    const uint64_t after_mandatory = r.base_budget - mandatory;
    r.all_experts_fit_pinned = after_mandatory >= expert_bank_bytes;
    uint64_t stage = 0;
    if (!r.all_experts_fit_pinned && staging_ring_bytes > 0 && staging_ring_bytes <= after_mandatory) {
        stage = staging_ring_bytes;
        r.staging_budgeted = true;
    }
    r.staging_bytes = stage;
    checked_add(mandatory, stage);
    r.mandatory = mandatory;
    r.expert_tier_budget = r.base_budget > r.mandatory ? r.base_budget - r.mandatory : 0;
    return r;
}

// Pageable overflow may use only the leftover expert budget and must leave the system reserve intact.
// If the host availability probe is unavailable, the explicit/expert budget remains the only cap.
inline uint64_t pageable_allowance(uint64_t budget_left, const HostSample& fresh_host, double keep_gib, double pageable_min_free_gib) {
    if (!host_available_known(fresh_host)) return budget_left;
    const double min_free = std::max(keep_gib, pageable_min_free_gib);
    const uint64_t free_target = gib_bytes(min_free);
    const uint64_t avail = effective_available_bytes(fresh_host);
    const uint64_t by_avail = avail > free_target ? avail - free_target : 0;
    return std::min(budget_left, by_avail);
}

// Retry step after a failed VRAM pool cudaMalloc: shrink by at most 256 MiB, but never step
// past half of the remaining headroom above the minimum pool (so even a ~300 MiB pool at 1M
// context retries instead of exiting on the first failure). Returns 0 when no smaller valid
// pool size remains.
inline uint64_t pool_backoff_bytes(uint64_t pool_bytes, uint64_t min_pool_bytes, uint64_t unit,
                                   uint64_t max_step = 256ull * kMiB) {
    if (unit == 0) unit = 1;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const uint64_t min_aligned = min_pool_bytes > max_u64 - (unit - 1)
        ? max_u64 : ((min_pool_bytes + unit - 1) / unit) * unit;
    if (pool_bytes <= min_aligned || pool_bytes < unit) return 0;
    const uint64_t span = pool_bytes - min_aligned;
    uint64_t step = span / 2;
    if (step > max_step) step = max_step;
    if (step < unit) step = unit;
    if (step > span) step = span;
    uint64_t next = pool_bytes > step ? pool_bytes - step : 0;
    next -= next % unit;
    if (next < min_aligned) next = min_aligned;
    if (next >= pool_bytes) {
        if (pool_bytes <= unit) return 0;
        next = ((pool_bytes - unit) / unit) * unit;
        if (next < min_aligned) return 0;
    }
    return next;
}

// ---- Four-tier expert placement ----

enum class ExpertHome { Pinned, Pageable, Pack };
enum class TransferPath { DirectAsync, StagedAsync, SyncFallback };

inline ExpertHome expert_home(int g, const std::vector<int64_t>& pin_off, const std::vector<int64_t>& pageable_off) {
    if (g >= 0 && (size_t)g < pin_off.size() && pin_off[(size_t)g] >= 0) return ExpertHome::Pinned;
    if (g >= 0 && (size_t)g < pageable_off.size() && pageable_off[(size_t)g] >= 0) return ExpertHome::Pageable;
    return ExpertHome::Pack;
}

inline TransferPath transfer_path(ExpertHome home, bool stage_ready) {
    if (home == ExpertHome::Pinned) return TransferPath::DirectAsync;
    return stage_ready ? TransferPath::StagedAsync : TransferPath::SyncFallback;
}

// Pinned staging ring slot lifecycle: slots are handed out round-robin; `acquire` reports when the
// chosen slot was submitted earlier (the caller must wait for its H2D event before overwriting it).
struct StagingRingState {
    static constexpr int kSlots = 16;
    int cur = 0;
    bool used[kSlots] = {};
    int acquire(bool& need_wait) {
        const int s = cur;
        cur = (cur + 1) % kSlots;
        need_wait = used[s];
        return s;
    }
    void mark_submitted(int slot) {
        if (slot >= 0 && slot < kSlots) used[slot] = true;
    }
};

struct ExpertPlacement {
    std::vector<int64_t> offsets;  // size total experts, -1 if not placed by this call
    std::vector<int> chosen;
    uint64_t bytes = 0;
};

// Greedy priority-order placement. Mixed slab sizes are supported: an expert that does not fit
// in the remaining budget is skipped rather than stopping the scan, so smaller lower-priority slabs
// can still use the leftover tail. Experts already present in `already` are never duplicated.
inline ExpertPlacement place_experts(const std::vector<int>& order,
                                     const std::vector<uint32_t>& bytes,
                                     const std::vector<int64_t>* already,
                                     uint64_t budget_bytes) {
    ExpertPlacement p;
    p.offsets.assign(bytes.size(), -1);
    uint64_t off = 0;
    for (int g : order) {
        if (g < 0 || (size_t)g >= bytes.size()) continue;
        if (already && (size_t)g < already->size() && (*already)[(size_t)g] >= 0) continue;
        const uint64_t b = bytes[(size_t)g];
        if (b > budget_bytes - off) continue;
        p.offsets[(size_t)g] = (int64_t)off;
        off += b;
        p.bytes = off;
        p.chosen.push_back(g);
    }
    return p;
}

// Priority order for host RAM tiers: non-VRAM-resident experts first (hottest expected hits per byte),
// then the VRAM hot set from coldest to hottest so tight RAM budgets are not wasted on always-hot experts.
inline std::vector<int> host_order_from_vram_order(const std::vector<int>& vram_order,
                                                   int nhot,
                                                   const std::vector<float>& p_hit,
                                                   const std::vector<uint32_t>& bytes) {
    const int n = (int)vram_order.size();
    const int hot_n = std::max(0, std::min(nhot, n));
    std::vector<int> cold(vram_order.begin() + hot_n, vram_order.end());
    auto val = [](const auto& v, int g, double def) -> double {
        return (g >= 0 && (size_t)g < v.size()) ? (double)v[(size_t)g] : def;
    };
    std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) {
        const double da = val(p_hit, a, 0.0) / (double)std::max<uint32_t>(1u, (a >= 0 && (size_t)a < bytes.size()) ? bytes[(size_t)a] : 1u);
        const double db = val(p_hit, b, 0.0) / (double)std::max<uint32_t>(1u, (b >= 0 && (size_t)b < bytes.size()) ? bytes[(size_t)b] : 1u);
        if (da != db) return da > db;
        const double ha = val(p_hit, a, 0.0), hb = val(p_hit, b, 0.0);
        if (ha != hb) return ha > hb;
        return a < b;
    });
    std::vector<int> out;
    out.reserve(vram_order.size());
    for (int g : cold) out.push_back(g);
    for (int i = hot_n - 1; i >= 0; --i) out.push_back(vram_order[(size_t)i]);
    return out;
}

struct PinnedAllocResult {
    bool ok = false;
    uint8_t* ptr = nullptr;
    ExpertPlacement placement;
    uint64_t allocated_bytes = 0;
    int attempts = 0;
    int failures = 0;
    std::vector<uint64_t> tried_bytes;
};

// Progressive backoff for pinned hosts: each allocation failure reduces the requested placement
// to 3/4 of the last feasible slab total (until no slab fits or attempts run out). Offsets/pointer
// are returned only for a successful allocation.
template <class AllocFn>
PinnedAllocResult allocate_pinned_with_backoff(const std::vector<int>& order,
                                               const std::vector<uint32_t>& bytes,
                                               uint64_t budget_bytes,
                                               AllocFn&& alloc) {
    PinnedAllocResult r;
    uint64_t budget = budget_bytes;
    for (int attempt = 0; attempt < kMaxBackoffAttempts; ++attempt) {
        ExpertPlacement pl = place_experts(order, bytes, nullptr, budget);
        if (pl.bytes == 0) break;
        r.tried_bytes.push_back(pl.bytes);
        ++r.attempts;
        uint8_t* ptr = alloc(pl.bytes);
        if (ptr) {
            r.ok = true;
            r.ptr = ptr;
            r.allocated_bytes = pl.bytes;
            r.placement = std::move(pl);
            return r;
        }
        ++r.failures;
        uint64_t next = (pl.bytes * 3ull) / 4ull;
        if (next >= pl.bytes) next = pl.bytes > 1 ? pl.bytes - 1 : 0;
        budget = next;
    }
    return r;
}

struct PageableAllocResult {
    bool ok = false;
    uint8_t* ptr = nullptr;
    ExpertPlacement placement;
    uint64_t allocated_bytes = 0;
    int attempts = 0;
    int failures = 0;
    std::vector<uint64_t> tried_bytes;
};

// Pageable overflow backoff: on allocation failure halve the feasible placement size and retry;
// published offsets/pointer exist only after a full allocation succeeds.
template <class AllocFn>
PageableAllocResult allocate_pageable_with_backoff(const std::vector<int>& order,
                                                   const std::vector<uint32_t>& bytes,
                                                   const std::vector<int64_t>& already_pinned,
                                                   uint64_t budget_bytes,
                                                   AllocFn&& alloc) {
    PageableAllocResult r;
    uint64_t budget = budget_bytes;
    for (int attempt = 0; attempt < kMaxBackoffAttempts; ++attempt) {
        ExpertPlacement pl = place_experts(order, bytes, &already_pinned, budget);
        if (pl.bytes == 0) break;
        r.tried_bytes.push_back(pl.bytes);
        ++r.attempts;
        uint8_t* ptr = alloc(pl.bytes);
        if (ptr) {
            r.ok = true;
            r.ptr = ptr;
            r.allocated_bytes = pl.bytes;
            r.placement = std::move(pl);
            return r;
        }
        ++r.failures;
        budget = pl.bytes / 2ull;
    }
    return r;
}

// ---- Host footprints of auxiliary CPU/checkpoint structures ----

// Must match the decode CPU expert pool in ncx_main.cu / ncx_cpu_expert.cpp.
constexpr uint64_t kCpuLat = 768, kCpuTopK = 10, kCpuW1Rows = 4096, kCpuW1Cols = 768;
constexpr uint64_t kCpuThreadReserveBytes = 256ull << 10;  // stack + per-thread working reserve

struct CpuHostModel {
    uint64_t workers = 0;          // worker stacks/scratch + worst-case batch buffers
    uint64_t pageable_staging = 0; // h_lat / h_zf / h_ycpu vectors
    uint64_t pinned_fixed = 0;     // h_lat_pin / h_ycpu_pin and mapped output staging
};

inline CpuHostModel cpu_host_model(int threads, int token_rows, int pair_rows, bool mapped_pinned) {
    CpuHostModel m;
    if (threads <= 0) return m;
    const uint64_t rows = (uint64_t)std::max(1, token_rows);       // latent rows: Tmax (decode and prefill)
    const uint64_t pairs = (uint64_t)std::max(1, pair_rows);       // CPU-served pair staging: decode 8 x top-k, prefill capped
    const uint64_t t = (uint64_t)threads;
    const uint64_t h_lat = rows * kCpuLat * 2ull;
    const uint64_t h_zf = rows * kCpuLat * 4ull;
    const uint64_t h_ycpu = pairs * kCpuLat * 4ull;
    m.pageable_staging = h_lat + h_zf + h_ycpu;
    m.pinned_fixed = h_lat + h_ycpu;  // dedicated pinned copies
    if (mapped_pinned) {
        m.pinned_fixed += 6ull * kCpuTopK * kCpuLat * 4ull + 6ull * kCpuTopK * 4ull;
    }
    const uint64_t n = pairs;  // max jobs per batch
    // x1 pointers, a_buf floats, zh_buf floats, int8 activation buffers, item/sort indices.
    const uint64_t per_job = 8ull + kCpuW1Rows * 4ull + kCpuW1Cols * 4ull +
                             3ull * (kCpuW1Cols + kCpuW1Rows) + 2ull * ((kCpuW1Cols + kCpuW1Rows) / 64ull) * 4ull + 128ull;
    m.workers = t * kCpuThreadReserveBytes + n * per_job;
    return m;
}

inline uint64_t checkpoint_reserve_bytes(uint64_t layer_bytes, int gdp_layers, int max_ckpts, int max_ctx) {
    if (max_ckpts <= 0 || layer_bytes == 0) return 0;
    // ncx_ckpt_save reserves capacity for max(32, GDP layer count) layers once and keeps it after shrinking to
    // the actual GDP layer count.
    const uint64_t capacity_layers = std::max<uint64_t>(32ull, (uint64_t)std::max(0, gdp_layers));
    const uint64_t per_ckpt = capacity_layers * layer_bytes + (uint64_t)std::max(0, max_ctx) * sizeof(int);
    if ((uint64_t)max_ckpts > std::numeric_limits<uint64_t>::max() / per_ckpt) return std::numeric_limits<uint64_t>::max();
    return (uint64_t)max_ckpts * per_ckpt;
}

}  // namespace ncx::rambudget
