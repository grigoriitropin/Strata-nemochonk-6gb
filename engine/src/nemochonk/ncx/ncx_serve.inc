// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every ckpt-every prompt tokens, turn boundaries, the end of each prompt, and the end of each
// generation. A request resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1
// token to forward, to get logits). Every checkpoint is also validated against the tokens that currently occupy the live KV,
// because a later request that diverged overwrote the KV beyond its common prefix. When KV offload is on, complete conversations
// can also be parked in host RAM (tokens, running-state checkpoints, DSA K/V and indexer keys) and restored on a later request;
// the oldest parked conversation is evicted to stay within the --park-mib budget.

// Tekken v15 control token ids used for turn boundaries and the system-prompt root checkpoint.
static constexpr int kNcxTokEos = 2;       // </s>
static constexpr int kNcxTokInst = 3;      // [INST]
static constexpr int kNcxTokInstEnd = 4;   // [/INST]
static constexpr int kNcxTokThink = 34;    // [THINK]
static constexpr int kNcxTokThinkEnd = 35; // [/THINK]

struct NcxServeOpts {
    bool prefix_cache = true;
    int max_ckpts = 12;
    int ckpt_every = 4096;      // periodic prompt checkpoint interval (0 = off)
    int ckpt_root_min = 2048;   // save a pinned root checkpoint after the system/tools prefix (0 = off)
    int park_mib = 2048;        // host RAM budget for parked conversations (0 = off; requires KV offload)
    int park_min_tokens = 1024; // park only conversations of at least this many tokens
};

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    uint64_t used = 0;
    bool pinned = false;
};

static size_t ncx_ckpt_layer_bytes() { return gdp_running_state_layer_bytes(); }

static uint64_t ncx_ckpt_bytes(const NcxCkpt& c) {
    return (uint64_t)c.blob.capacity() + (uint64_t)c.toks.capacity() * sizeof(int);
}

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    const double t0 = e.prof ? now_s() : 0.0;
    const size_t layer_b = ncx_ckpt_layer_bytes();
    size_t layers = 0;
    for (auto& l : e.L) if (l.mixer == 1) ++layers;
    // Reserve the full capacity once so the live checkpoint footprint matches checkpoint_reserve_bytes().
    c.blob.resize(std::max<size_t>(32, layers) * layer_b);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += layer_b;
    }
    c.blob.resize(off);
    CK(cudaStreamSynchronize(e.st));
    if (e.prof) {
        const double ms = (now_s() - t0) * 1000.0;
        std::fprintf(stderr, "[prof] {\"kind\":\"ckpt_save\",\"pos\":%d,\"ms\":%.3f}\n", (int)c.toks.size(), ms);
    }
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    const double t0 = e.prof ? now_s() : 0.0;
    const bool rewind = (e.pos != (int)c.toks.size());
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer == 2) {
            if (rewind) l.dsa.idx_cache_low = l.dsa.idx_cache_high = 0;
            continue;
        }
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
    if (e.prof) {
        const double ms = (now_s() - t0) * 1000.0;
        std::fprintf(stderr, "[prof] {\"kind\":\"ckpt_restore\",\"pos\":%d,\"ms\":%.3f}\n", e.pos, ms);
    }
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

struct NcxParked {
    std::vector<int> toks;       // live tokens (size L; KV and indexer keys cover [0, L))
    std::vector<NcxCkpt> cks;    // running-state checkpoints valid for this parked KV image
    std::vector<uint8_t> kv;     // per DSA layer in e.L order: K[0,L) then V[0,L) (kv row bytes each)
    std::vector<uint8_t> ik;     // per DSA layer in e.L order: indexer keys[0,L)
    int prompt_len = 0;          // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    uint64_t used = 0;
    uint64_t bytes = 0;
};

static int ncx_prefix_split_pos(const int* ids, int prompt_len, int reused) {
    if (!ids || prompt_len < 3) return -1;
    for (int i = prompt_len - 2; i > reused; --i)
        if (ids[i] == kNcxTokEos || ids[i] == kNcxTokInstEnd) return i + 1;
    return -1;
}

// If the prompt ends with trailing [THINK] (34) / [/THINK] (35) tokens (e.g. reasoning_effort=none),
// split right before them so we save a checkpoint at [/INST] for multi-turn follow-ups that strip thinking (#10551).
static int ncx_think_tail_pos(const int* ids, int prompt_len, int reused) {
    if (!ids || prompt_len < 18) return -1;
    int pt = prompt_len;
    if (pt > 0 && ids[pt - 1] == kNcxTokThinkEnd) --pt;
    if (pt > 0 && ids[pt - 1] == kNcxTokThink) --pt;
    return (pt < prompt_len && pt > reused && pt >= 16) ? pt : -1;
}

static int ncx_root_pos(const std::vector<int>& ids, int root_min) {
    if (root_min <= 0) return -1;
    for (size_t i = 1; i < ids.size(); ++i)
        if (ids[i] == kNcxTokInst) return (int)i >= root_min ? (int)i : -1;
    return -1;
}

// host sampler over one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    if (lg.empty()) return -1;
    auto safe_lg = [&](int id) -> float {
        const float v = lg[(size_t)id];
        return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
    };
    if (top_k > 0) {
        const int n = std::min<int>(top_k, (int)lg.size());
        std::vector<int> idx(lg.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
        std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) {
            const float va = safe_lg(a), vb = safe_lg(b);
            if (va != vb) return va > vb;
            return a < b;
        });
        // -1 is the caller's "no finite distribution" signal: the request is ended with a
        // diagnostic instead of emitting <unk> or sampling uniformly over control tokens.
        const float mx = safe_lg(idx[0]);
        if (!std::isfinite(mx)) return -1;
        if (!(temp > 0.f) || !std::isfinite(temp)) return -1;
        std::vector<double> p((size_t)n);
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            const float v = safe_lg(idx[(size_t)i]);
            p[(size_t)i] = std::isfinite(v) ? std::exp((v - mx) / temp) : 0.0;
            sum += p[(size_t)i];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return -1;
        for (auto& v : p) v /= sum;
        int keep = n;
        if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
        if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
        double tot = 0;
        for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
        if (!(tot > 0.0) || !std::isfinite(tot)) return -1;
        double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
        for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return idx[(size_t)i]; }
        return idx[0];
    }

    // Unlimited top_k (<= 0): consider the full vocabulary without truncating at 512.
    float mx = -std::numeric_limits<float>::infinity();
    int best_id = 0;
    for (size_t i = 0; i < lg.size(); ++i) {
        const float v = safe_lg((int)i);
        if (v > mx) { mx = v; best_id = (int)i; }
    }
    if (!std::isfinite(mx)) return -1;
    if (!(temp > 0.f) || !std::isfinite(temp)) return -1;

    struct Cand { int id; double w; };
    std::vector<Cand> kept;
    const bool use_min_p = min_p > 0.0f;
    const bool use_top_p = top_p < 1.0f;
    const double dtemp = (double)temp;
    const double dmx = (double)mx;
    const double min_w = use_min_p ? (double)min_p : 0.0;
    double total_sum = 0.0;
    for (size_t i = 0; i < lg.size(); ++i) {
        const float v = safe_lg((int)i);
        if (!std::isfinite(v)) continue;
        const double w = std::exp(((double)v - dmx) / dtemp);
        if (use_top_p) total_sum += w;
        if (!use_min_p || w >= min_w) kept.push_back({(int)i, w});
    }
    if (kept.empty()) return -1;
    size_t keep = kept.size();
    if (use_top_p) {
        if (!(total_sum > 0.0) || !std::isfinite(total_sum)) return -1;
        std::sort(kept.begin(), kept.end(), [](const Cand& a, const Cand& b) {
            if (a.w != b.w) return a.w > b.w;
            return a.id < b.id;
        });
        const double target = (double)top_p * total_sum;
        double c = 0.0;
        for (size_t i = 0; i < kept.size(); ++i) {
            c += kept[i].w;
            if (c >= target) { keep = i + 1; break; }
        }
    }
    double tot = 0.0;
    for (size_t i = 0; i < keep; ++i) tot += kept[i].w;
    if (!(tot > 0.0) || !std::isfinite(tot)) return -1;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0.0;
    for (size_t i = 0; i < keep; ++i) { c += kept[i].w; if (r <= c) return kept[i].id; }
    return use_top_p ? kept[0].id : best_id;
}

// Host sampler over GPU-filtered candidate pairs (preserves unlimited top_k and non-finite guards).
static int ncx_sample_cands(ncx::LogitCand* cands, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    if (cnt <= 0 || !(temp > 0.f) || !std::isfinite(temp)) return -1;
    if (top_k > 0) {
        const int n = std::min(cnt, top_k);
        if (cnt > n) {
            std::partial_sort(cands, cands + n, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
                return a.val > b.val || (a.val == b.val && a.id < b.id);
            });
        } else {
            std::sort(cands, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
                return a.val > b.val || (a.val == b.val && a.id < b.id);
            });
        }
        const double mx = (double)cands[0].val;
        if (!std::isfinite(mx)) return -1;
        std::vector<double> p((size_t)n);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            p[(size_t)i] = std::isfinite(cands[i].val) ? std::exp(((double)cands[i].val - mx) / (double)temp) : 0.0;
            sum += p[(size_t)i];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) return -1;
        for (double& v : p) v /= sum;
        int keep = n;
        if (min_p > 0.f) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < (double)min_p * p[0]) { keep = i; break; } }
        if (keep < 1) keep = 1;
        if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= (double)top_p) { keep = i + 1; break; } } }
        double tot = 0.0;
        for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
        if (!(tot > 0.0) || !std::isfinite(tot)) return -1;
        double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0.0;
        for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return cands[i].id; }
        return cands[0].id;
    }

    float mx = -std::numeric_limits<float>::infinity();
    int best_id = cands[0].id;
    for (int i = 0; i < cnt; ++i) {
        if (std::isfinite(cands[i].val) && cands[i].val > mx) { mx = cands[i].val; best_id = cands[i].id; }
    }
    if (!std::isfinite(mx)) return -1;

    struct Cand { int id; double w; };
    std::vector<Cand> kept;
    kept.reserve((size_t)cnt);
    const bool use_min_p = min_p > 0.0f;
    const bool use_top_p = top_p < 1.0f;
    const double dtemp = (double)temp;
    const double dmx = (double)mx;
    const double min_w = use_min_p ? (double)min_p : 0.0;
    double total_sum = 0.0;
    for (int i = 0; i < cnt; ++i) {
        const float v = cands[i].val;
        if (!std::isfinite(v)) continue;
        const double w = std::exp(((double)v - dmx) / dtemp);
        if (use_top_p) total_sum += w;
        if (!use_min_p || w >= min_w) kept.push_back({cands[i].id, w});
    }
    if (kept.empty()) return -1;
    size_t keep = kept.size();
    if (use_top_p) {
        if (!(total_sum > 0.0) || !std::isfinite(total_sum)) return -1;
        std::sort(kept.begin(), kept.end(), [](const Cand& a, const Cand& b) {
            if (a.w != b.w) return a.w > b.w;
            return a.id < b.id;
        });
        const double target = (double)top_p * total_sum;
        double c = 0.0;
        for (size_t i = 0; i < kept.size(); ++i) {
            c += kept[i].w;
            if (c >= target) { keep = i + 1; break; }
        }
    }
    double tot = 0.0;
    for (size_t i = 0; i < keep; ++i) tot += kept[i].w;
    if (!(tot > 0.0) || !std::isfinite(tot)) return -1;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0.0;
    for (size_t i = 0; i < keep; ++i) { c += kept[i].w; if (r <= c) return kept[i].id; }
    return use_top_p ? kept[0].id : best_id;
}

// GPU-side logit filter (#10659): runs atomics strictly in device VRAM (portable across CUDA & HIP) and
// transfers only the surviving candidates instead of 1 MiB + 262k host scan. Falls back losslessly to host on overflow or non-finite logits.
static int ncx_sample_gpu(Engine& e, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    static const bool gpu_sample_on = !std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0;
    static constexpr int MAX_CAND = 2048;
    static int32_t* h_cnt = nullptr;
    static int32_t* d_cnt = nullptr;
    static ncx::LogitCand* h_cands = nullptr;
    static ncx::LogitCand* d_cands = nullptr;
    static uint32_t* d_hist = nullptr;
    static float* d_cut = nullptr;
    static bool init_ok = false, init_done = false;
    if (gpu_sample_on && !init_done) {
        init_done = true;
        if (cudaMallocHost((void**)&h_cnt, 64) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hist, 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cut, sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
            if (h_cnt) { (void)cudaFreeHost(h_cnt); h_cnt = nullptr; }
            if (d_cnt) { (void)cudaFree(d_cnt); d_cnt = nullptr; }
            if (h_cands) { (void)cudaFreeHost(h_cands); h_cands = nullptr; }
            if (d_cands) { (void)cudaFree(d_cands); d_cands = nullptr; }
            if (d_hist) { (void)cudaFree(d_hist); d_hist = nullptr; }
            if (d_cut) { (void)cudaFree(d_cut); d_cut = nullptr; }
        }
    }
    if (gpu_sample_on && init_ok && temp > 0.f && std::isfinite(temp)) {
        nc_argmax_f32(e.d_logits, VOCAB, e.d_amax_id, e.d_amax_val, e.st);
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        CK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), e.st));
        ncx::launch_filter_logits(e.d_logits, VOCAB, e.d_amax_val, offset, d_cnt, d_cands, MAX_CAND, e.st,
                                  top_k, d_hist, d_cut);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        const int cnt = (int)*h_cnt;
        if (cnt > 0 && cnt <= MAX_CAND) {
            CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)cnt * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            return ncx_sample_cands(h_cands, cnt, temp, top_p, min_p, top_k, rng);
        }
    }
    CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    return ncx_sample(row, temp, top_p, min_p, top_k, rng);
}

static int run_serve_ncx(Engine& e, int tmax, const NcxServeOpts& opt) {
    tmax = ncx::clamp_prefill_tmax(tmax, e.Tmax);
    const bool prefix_cache = opt.prefix_cache;
    const int max_ckpts = std::max(1, opt.max_ckpts);
    const int ckpt_every = std::max(0, opt.ckpt_every);
    const int ckpt_root_min = std::max(0, opt.ckpt_root_min);
    const int park_min_tokens = std::max(0, opt.park_min_tokens);
    const bool parking = prefix_cache && e.kvoff.on && opt.park_mib > 0;
    const uint64_t park_budget = parking ? ((uint64_t)opt.park_mib << 20) : 0;
    if (opt.park_mib > 0 && !parking) {
        if (!prefix_cache) std::fprintf(stderr, "[ncx] conversation park disabled: --prefix-cache 0\n");
        else if (!e.kvoff.on) std::fprintf(stderr, "[ncx] conversation park disabled: requires NCX_KV_OFFLOAD=1\n");
    }
    if (parking)
        std::fprintf(stderr, "[ncx] conversation park: budget %d MiB, min tokens %d, checkpoints %d every %d, root >= %d\n",
                     opt.park_mib, park_min_tokens, max_ckpts, ckpt_every, ckpt_root_min);
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    e.super_cancel_source = &q.stop_for;
    e.super_cancel_gen = 0;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
#if defined(STRATA_USE_HIP)
    const char* backend_name = "hip";
#else
    const char* backend_name = "cuda";
#endif
    const int gpu_count = e.peer_dev >= 0 ? 2 : 1;
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=%s gpus=%d blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d prefix_cache=%d\n",
                backend_name, gpu_count, VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), (int)(e.bytes_experts >> 20), prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;       // active tokens [0, e.pos)
    std::vector<int> kv_tokens;  // physical KV/indexer token per position (-1 unknown)
    int live_prompt_len = 0;     // prompt length of the live conversation's most recent turn (#10551)
    uint64_t clock = 0;
    std::list<NcxParked> parked;
    uint64_t parked_bytes = 0;
    std::vector<Dsa*> dsa_layers;
    const size_t park_kv_row = (size_t)nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t park_idx_row = (size_t)idx_key_row_bytes(e.idx_type);
    if (parking) {
        for (auto& l : e.L) if (l.mixer == 2) dsa_layers.push_back(&l.dsa);
        if (dsa_layers.empty()) {
            std::fprintf(stderr, "[ncx] conversation park disabled: no DSA layers\n");
        }
    }
    e.reset();
    std::vector<float> row(VOCAB);

    auto sync_device = [&]() { CK(cudaDeviceSynchronize()); };

    auto ckpt_valid = [&](const NcxCkpt& c) -> bool {
        const size_t n = c.toks.size();
        return n > 0 && kv_tokens.size() >= n && ncx_lcp(c.toks, kv_tokens, n) == n;
    };
    auto live_valid = [&]() -> bool {
        return !live.empty() && live.size() == (size_t)e.pos &&
               kv_tokens.size() >= live.size() && ncx_lcp(live, kv_tokens, live.size()) == live.size();
    };
    auto prune_ckpts = [&]() {
        cks.erase(std::remove_if(cks.begin(), cks.end(), [&](const NcxCkpt& c) {
            const size_t n = c.toks.size();
            if (n == 0 || n > live.size() || ncx_lcp(c.toks, live, n) != n) return true;
            return !ckpt_valid(c);
        }), cks.end());
    };
    // Update the physical KV token map after a forward wrote positions [w0, w0+T).
    auto kv_write = [&](int w0, const int* toks, int T) {
        if (T <= 0 || w0 < 0) return;
        const size_t w1 = (size_t)w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();
        bool diverged = false;
        if ((size_t)w0 > old_sz) {
            kv_tokens.resize((size_t)w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = (size_t)w0; i < overlap_end; ++i) {
            const int nt = toks[i - (size_t)w0];
            if (nt < 0 || kv_tokens[i] != nt) { diverged = true; break; }
        }
        if (!cks.empty()) {
            cks.erase(std::remove_if(cks.begin(), cks.end(), [&](const NcxCkpt& c) {
                if (c.toks.size() <= (size_t)w0) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, c.toks.size());
                for (size_t i = (size_t)w0; i < chk_end; ++i) {
                    const int nt = toks[i - (size_t)w0];
                    if (nt < 0 || c.toks[i] != nt) return true;
                }
                return false;
            }), cks.end());
        }
        if (diverged || kv_tokens.size() < w1) kv_tokens.resize(w1, -1);
        for (int j = 0; j < T; ++j) kv_tokens[(size_t)w0 + (size_t)j] = toks[j];
    };
    auto add_ckpt = [&](bool pin, int protect_len) {
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos) return;
        const int pos = e.pos;
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)pos && ncx_lcp(c.toks, live, (size_t)pos) == (size_t)pos) {
                c.used = ++clock;
                if (pin) c.pinned = true;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t victim = cks.size();
            for (size_t i = 0; i < cks.size(); ++i) {
                if (cks[i].pinned) continue;
                if (protect_len >= 0 && (int)cks[i].toks.size() == protect_len) continue;
                if (victim == cks.size() || cks[i].used < cks[victim].used) victim = i;
            }
            if (victim == cks.size()) {
                if (e.prof) std::fprintf(stderr, "[ncx] checkpoint at %d skipped: all %d checkpoints are pinned or protected\n", pos, max_ckpts);
                return;
            }
            cks.erase(cks.begin() + (long)victim);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + pos);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        c.pinned = pin;
        cks.push_back(std::move(c));
    };

    // Copy the active conversation (running-state checkpoints, DSA K/V host history, indexer keys) into the RAM park cache.
    // `protect` is a parked entry that must not be evicted while the caller is about to restore it.
    auto park_active = [&](const NcxParked* protect, int protect_ck_len) -> bool {
        if (!parking || dsa_layers.empty()) return false;
        if (e.pos < 16 || live.empty() || live.size() != (size_t)e.pos) return false;
        if ((int)live.size() < park_min_tokens) return false;
        if (!live_valid()) return false;
        for (Dsa* d : dsa_layers) {
            const bool idx_ok = e.idx_offload ? (d->h_ik != nullptr) : (d->ikc != nullptr);
            if (!d->h_k || !d->h_v || !idx_ok) {
                std::fprintf(stderr, "[ncx] conversation park: KV offload buffers are missing; skipped\n");
                return false;
            }
        }
        sync_device();
        add_ckpt(false, protect_ck_len);  // make sure the live state has a checkpoint
        std::vector<NcxCkpt> keep;
        keep.reserve(cks.size());
        for (auto& c : cks) {
            const size_t n = c.toks.size();
            if (n == 0 || n > live.size() || ncx_lcp(c.toks, live, n) != n) continue;
            if (!ckpt_valid(c)) continue;
            keep.push_back(std::move(c));
        }
        cks.clear();
        const size_t L = live.size();
        bool has_end = false;
        for (const auto& c : keep) if (c.toks.size() == L) { has_end = true; break; }
        if (!has_end) {
            cks = std::move(keep);
            return false;
        }
        const size_t nd = dsa_layers.size();
        const uint64_t kv_bytes = (uint64_t)nd * 2ull * (uint64_t)L * (uint64_t)park_kv_row;
        const uint64_t ik_bytes = (uint64_t)nd * (uint64_t)L * (uint64_t)park_idx_row;
        const uint64_t base_bytes = kv_bytes + ik_bytes + (uint64_t)L * sizeof(int);
        auto total_bytes = [&](const std::vector<NcxCkpt>& v, uint64_t base) {
            for (const auto& c : v) base += ncx_ckpt_bytes(c);
            return base;
        };
        std::vector<NcxCkpt> dropped;
        auto restore_cks = [&]() {
            for (auto& c : dropped) keep.push_back(std::move(c));
            cks = std::move(keep);
        };
        uint64_t end_bytes = 0;
        for (const auto& c : keep) if (c.toks.size() == L) { end_bytes = ncx_ckpt_bytes(c); break; }
        if (base_bytes + end_bytes > park_budget) {
            std::fprintf(stderr, "[ncx] conversation park: skip %zu tokens (%.1f MiB > budget %d MiB)\n",
                         L, (double)total_bytes(keep, base_bytes) / 1048576.0, opt.park_mib);
            restore_cks();
            return false;
        }
        // Drop the least-recently-used non-end, non-protected checkpoints (unpinned first) until the image fits the budget.
        auto is_protected = [&](const NcxCkpt& c) {
            return protect_ck_len >= 0 && (int)c.toks.size() == protect_ck_len;
        };
        while (total_bytes(keep, base_bytes) > park_budget) {
            size_t victim = keep.size();
            for (size_t i = 0; i < keep.size(); ++i) {
                if (keep[i].toks.size() == L || keep[i].pinned || is_protected(keep[i])) continue;
                if (victim == keep.size() || keep[i].used < keep[victim].used) victim = i;
            }
            if (victim == keep.size()) {
                for (size_t i = 0; i < keep.size(); ++i) {
                    if (keep[i].toks.size() == L || is_protected(keep[i])) continue;
                    if (victim == keep.size() || keep[i].used < keep[victim].used) victim = i;
                }
            }
            if (victim == keep.size()) break;
            NcxCkpt victim_cp = std::move(keep[victim]);
            keep.erase(keep.begin() + (long)victim);
            dropped.push_back(std::move(victim_cp));
        }
        const uint64_t need = total_bytes(keep, base_bytes);
        if (need > park_budget) {
            std::fprintf(stderr, "[ncx] conversation park: skip %zu tokens (%.1f MiB > budget %d MiB)\n",
                         L, (double)need / 1048576.0, opt.park_mib);
            restore_cks();
            return false;
        }
        // Preflight budget admission before erasing any parked entry so a rejected park leaves `parked` intact.
        if (parked_bytes + need > park_budget) {
            const uint64_t need_free = parked_bytes + need - park_budget;
            uint64_t can_free = 0;
            for (auto& p : parked)
                if (!protect || &p != protect) can_free += p.bytes;
            if (need_free > can_free) {
                std::fprintf(stderr, "[ncx] conversation park: skip %zu tokens (no room in budget %d MiB)\n", L, opt.park_mib);
                restore_cks();
                return false;
            }
        }
        // Drop any strictly superseded snapshot of the same conversation (full toks is a strict prefix of live; never
        // evict `protect`). Snapshots matching only `prompt_len` (e.g. a prior turn with stripped thinking, #10551, OR
        // a sibling branch sharing the same prompt) are kept while everything fits and evicted first under pressure.
        auto is_prompt_superseded = [&](const NcxParked& p) {
            const size_t plen = (p.prompt_len > 0) ? (size_t)p.prompt_len : 0;
            return plen > 0 && plen < L && plen <= p.toks.size() &&
                   ncx_lcp(p.toks, live, plen) == plen;
        };
        for (auto it = parked.begin(); it != parked.end();) {
            const bool strict_full = it->toks.size() < L &&
                                     ncx_lcp(it->toks, live, it->toks.size()) == it->toks.size();
            if ((!protect || &*it != protect) && strict_full) {
                parked_bytes -= it->bytes;
                it = parked.erase(it);
            } else {
                ++it;
            }
        }
        while (parked_bytes + need > park_budget) {
            auto victim = parked.end();
            bool victim_superseded = false;
            for (auto it = parked.begin(); it != parked.end(); ++it) {
                if (protect && &*it == protect) continue;
                const bool superseded = is_prompt_superseded(*it);
                if (victim == parked.end() ||
                    (superseded && !victim_superseded) ||
                    (superseded == victim_superseded && it->used < victim->used)) {
                    victim = it;
                    victim_superseded = superseded;
                }
            }
            if (victim == parked.end()) {
                std::fprintf(stderr, "[ncx] conversation park: skip %zu tokens (no room in budget %d MiB)\n", L, opt.park_mib);
                restore_cks();
                return false;
            }
            parked_bytes -= victim->bytes;
            std::fprintf(stderr, "[ncx] conversation park: evicted %zu tokens (%.1f MiB)\n",
                         victim->toks.size(), (double)victim->bytes / 1048576.0);
            parked.erase(victim);
        }
        sync_device();
        NcxParked entry;
        entry.toks.assign(live.begin(), live.end());
        entry.cks = std::move(keep);
        entry.kv.resize((size_t)kv_bytes);
        entry.ik.resize((size_t)ik_bytes);
        const size_t kv_L = L * park_kv_row;
        const size_t ik_L = L * park_idx_row;
        for (size_t j = 0; j < nd; ++j) {
            Dsa& d = *dsa_layers[j];
            uint8_t* dst_kv = entry.kv.data() + j * 2 * kv_L;
            std::memcpy(dst_kv, d.h_k, kv_L);
            std::memcpy(dst_kv + kv_L, d.h_v, kv_L);
            if (e.idx_offload) {
                std::memcpy(entry.ik.data() + j * ik_L, d.h_ik, ik_L);
            } else {
                CK(cudaMemcpy(entry.ik.data() + j * ik_L, d.ikc, ik_L, cudaMemcpyDeviceToHost));
            }
        }
        entry.prompt_len = (live_prompt_len > 0 && (size_t)live_prompt_len <= L) ? live_prompt_len : (int)L;
        entry.used = ++clock;
        entry.bytes = (uint64_t)entry.toks.capacity() * sizeof(int) +
                      (uint64_t)entry.kv.capacity() + (uint64_t)entry.ik.capacity();
        for (const auto& c : entry.cks) entry.bytes += ncx_ckpt_bytes(c);
        parked.push_back(std::move(entry));
        parked_bytes += parked.back().bytes;
        cks.clear();
        std::fprintf(stderr, "[ncx] conversation park: parked %zu tokens (%.1f MiB, %zu checkpoints, %zu parked, %.1f of %.1f MiB)\n",
                     L, (double)parked.back().bytes / 1048576.0, parked.back().cks.size(),
                     parked.size(), (double)parked_bytes / 1048576.0, (double)park_budget / 1048576.0);
        return true;
    };

    // Restore the parked conversation's checkpoint `chosen` (prefix R of its live state L) into the engine.
    // `take`: the match is the complete live state, so the parked entry is consumed; otherwise it stays parked and the
    // prefix's checkpoint is copied out (a borrowed branch). Returns false if elastic KV cannot grow for R tokens (P08).
    auto restore_parked = [&](std::list<NcxParked>::iterator it, const NcxCkpt& chosen, bool take) -> bool {
        const size_t L = it->toks.size();
        const size_t R = chosen.toks.size();
        const size_t nd = dsa_layers.size();
        const size_t kv_L = L * park_kv_row;
        const size_t ik_L = L * park_idx_row;
        sync_device();
        e.reset();
        if (e.kv_elastic && !e.ensure_elastic_kv_for((int)R)) {
            std::fprintf(stderr, "[ncx] conversation park: elastic KV out of memory restoring %zu tokens\n", R);
            return false;
        }
        e.kv_ensure((int)R);
        for (size_t j = 0; j < nd; ++j) {
            Dsa& d = *dsa_layers[j];
            const uint8_t* src = it->kv.data() + j * 2 * kv_L;
            std::memcpy(d.h_k, src, R * park_kv_row);
            std::memcpy(d.h_v, src + kv_L, R * park_kv_row);
            if (e.idx_offload) {
                std::memcpy(d.h_ik, it->ik.data() + j * ik_L, R * park_idx_row);
            } else {
                CK(cudaMemcpy(d.ikc, it->ik.data() + j * ik_L, R * park_idx_row, cudaMemcpyHostToDevice));
            }
        }
        kv_tokens.assign(chosen.toks.begin(), chosen.toks.end());
        ncx_ckpt_restore(e, chosen);
        live.assign(chosen.toks.begin(), chosen.toks.end());
        cks.clear();
        if (take) {
            parked_bytes -= it->bytes;
            live_prompt_len = it->prompt_len;
            cks = std::move(it->cks);
            parked.erase(it);
            for (auto& c : cks) if (c.toks.size() == R) { c.used = ++clock; break; }
        } else {
            live_prompt_len = (int)R;
            NcxCkpt cp = chosen;
            cp.used = ++clock;
            cks.push_back(std::move(cp));
            it->used = ++clock;
        }
        const double mib = (double)R * (2.0 * (double)nd * (double)park_kv_row +
                                         (double)nd * (double)park_idx_row) / 1048576.0;
        std::fprintf(stderr, "[ncx] conversation park: restored %zu tokens (%.1f MiB, %s)\n",
                     R, mib, take ? "taken" : "borrowed");
        return true;
    };

    auto find_active_ck = [&](const std::vector<int>& prompt) -> NcxCkpt* {
        NcxCkpt* best = nullptr;
        if (!prefix_cache) return best;
        for (auto& c : cks) {
            const size_t n = c.toks.size();
            if (n == 0 || n >= prompt.size() || !ckpt_valid(c)) continue;
            if (ncx_lcp(c.toks, prompt, n) < n) continue;
            if (!best || n > best->toks.size()) best = &c;
        }
        return best;
    };
    struct NcxParkHit {
        std::list<NcxParked>::iterator it;
        const NcxCkpt* ck;
        int len;
        uint64_t used;
    };
    auto find_parked = [&](const std::vector<int>& prompt) -> NcxParkHit {
        NcxParkHit hit{parked.end(), nullptr, 0, 0};
        if (!parking) return hit;
        for (auto it = parked.begin(); it != parked.end(); ++it) {
            for (const auto& c : it->cks) {
                const size_t n = c.toks.size();
                if (n == 0 || n >= prompt.size()) continue;
                if ((int)n < hit.len || ((int)n == hit.len && it->used <= hit.used)) continue;
                if (ncx_lcp(c.toks, prompt, n) < n) continue;
                hit.it = it; hit.ck = &c; hit.len = (int)n; hit.used = it->used;
            }
        }
        return hit;
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        e.super_cancel_gen = gen_no;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 0;
        bool has_seed = false;
        bool prefill_only = false;
        bool has_img = false;
        std::string tok, csv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed" && !v.empty()) {
                char* endp = nullptr;
                const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                if (endp != v.c_str() && *endp == '\0') { seed = (uint64_t)uv; has_seed = true; }
            }
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") has_img = true;
        }
        if (prefill_only) max_new = 0;
        bool bad_token = false;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                const long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); bad_token = false; break; }
                if (v < 0 || v >= VOCAB) { bad_token = true; break; }
                ids.push_back(static_cast<int>(v));
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (bad_token) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        if (has_img) { std::printf("ERR images_not_enabled\n"); std::fflush(stdout); continue; }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(has_seed ? seed : strata::nemochonk::nc_random_seed());
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses, c0 = e.tier.cpu_expert_calls;

        // ---- choose the resume source: live state, an active checkpoint, or a parked conversation ----
        const bool act_valid = live_valid();
        int active_live_len = 0;
        if (prefix_cache && act_valid && live.size() < ids.size() && ncx_lcp(live, ids, live.size()) == live.size())
            active_live_len = (int)live.size();
        NcxCkpt* active_ck = find_active_ck(ids);
        NcxParkHit ph = find_parked(ids);
        enum class Src { None, Live, Ckpt, Park };
        Src pre = Src::None;
        int pre_len = 0;
        if (active_live_len > 0) { pre = Src::Live; pre_len = active_live_len; }
        if (active_ck && (int)active_ck->toks.size() > pre_len) { pre = Src::Ckpt; pre_len = (int)active_ck->toks.size(); }
        if (ph.len > pre_len) { pre = Src::Park; pre_len = ph.len; }
        int reused = 0;
        auto fresh_start = [&]() {
            e.reset();
            live.clear();
            cks.clear();
            kv_tokens.clear();
            live_prompt_len = 0;
            reused = 0;
        };
        if (pre == Src::Live) {
            reused = pre_len;
            std::printf("RESUME %d\n", reused);
        } else if (pre == Src::Ckpt || pre == Src::Park) {
            const bool active_prefix_of_target =
                pre == Src::Park && act_valid && live.size() <= ph.it->toks.size() &&
                ncx_lcp(live, ph.it->toks, live.size()) == live.size();
            const bool ck_fits_live = pre != Src::Ckpt || live.size() >= (size_t)pre_len;
            const bool try_park_active = parking && act_valid && !live.empty() && !active_prefix_of_target && ck_fits_live;
            if (try_park_active && active_ck) active_ck->used = ++clock;  // keep the chosen checkpoint out of the LRU victim choice
            const bool parked_ok = try_park_active &&
                park_active(pre == Src::Park ? &*ph.it : nullptr, pre == Src::Ckpt ? pre_len : -1);
            if (parked_ok) {
                NcxParkHit hit = find_parked(ids);
                if (hit.len > 0) {
                    const bool take = hit.ck->toks.size() == hit.it->toks.size();
                    if (!restore_parked(hit.it, *hit.ck, take)) {
                        fresh_start();
                        std::printf("ERR context_memory\n");
                        std::fflush(stdout);
                        continue;
                    }
                    reused = hit.len;
                    std::printf("RESUME %d\n", reused);
                } else {
                    fresh_start();
                }
            } else if (pre == Src::Park) {
                // park_active never evicts the protected entry; the match is still valid.
                const bool take = ph.ck->toks.size() == ph.it->toks.size();
                if (!restore_parked(ph.it, *ph.ck, take)) {
                    fresh_start();
                    std::printf("ERR context_memory\n");
                    std::fflush(stdout);
                    continue;
                }
                reused = pre_len;
                std::printf("RESUME %d\n", reused);
            } else {
                NcxCkpt* ck = find_active_ck(ids);
                if (ck) {
                    const int len = (int)ck->toks.size();
                    ncx_ckpt_restore(e, *ck);
                    ck->used = ++clock;
                    live.assign(ck->toks.begin(), ck->toks.end());
                    prune_ckpts();
                    reused = len;
                    std::printf("RESUME %d\n", reused);
                } else {
                    fresh_start();
                }
            }
        } else {
            if (parking && act_valid && !live.empty()) park_active(nullptr, -1);
            fresh_start();
        }

        // ---- prefill ----
        const int n = (int)ids.size();
        // P08: check elastic KV capacity upfront and return ERR context_memory instead of exiting the engine process.
        if (e.kv_elastic && !e.ensure_elastic_kv_for(n)) {
            fresh_start();
            std::printf("ERR context_memory\n");
            std::fflush(stdout);
            continue;
        }
        live_prompt_len = n;
        const int split_pos = prefix_cache ? ncx_prefix_split_pos(ids.data(), n, reused) : -1;
        const int pre_tail = prefix_cache ? ncx_think_tail_pos(ids.data(), n, reused) : -1;
        const int root_at = prefix_cache && reused == 0 ? ncx_root_pos(ids, ckpt_root_min) : -1;
        int o = reused;
        bool stopped = false;
        const double t0 = now_s();
        double last_pp = t0;
        // Adaptive super-batch: the forward call size is bounded by the next checkpoint cut, so the borrowed
        // chunk-state arena never needs slots for chunks that cannot run in one call.
        const int serve_span = ckpt_every > 0 ? std::min(n - o, ckpt_every) : (n - o);
        int ppc = e.pp_begin(n - o, tmax, serve_span);  // big prefill chunk on the row scratch/scalar state borrowed from the cold hot slots (restored by decode/pp_end)
        while (o < n) {
            if (stop_req()) { stopped = true; break; }
            int next_cut = n;
            if (ckpt_every > 0) {
                const int grid = (o / ckpt_every + 1) * ckpt_every;
                if (grid < next_cut) next_cut = grid;
            }
            if (root_at > o && root_at < next_cut) next_cut = root_at;
            if (split_pos > o && split_pos < next_cut) next_cut = split_pos;
            if (pre_tail > o && pre_tail < next_cut) next_cut = pre_tail;
            const int hard_cap = std::max(1, (e.pp_on || e.super_S) ? e.Tcap : e.Tmax);
            int T = std::min(std::min(ppc, hard_cap), n - o);
            if (o + T > next_cut) T = next_cut - o;
            if (ppc > tmax && T <= 8 && o + T < n) {
                // A decode-sized chunk in the middle of a borrowed prefill would release the row arena; never cross a
                // checkpoint cut to avoid it. If no valid non-cut 9-token chunk fits, give the borrow back and continue at tmax.
                if (next_cut >= o + 9 && ppc >= 9 && hard_cap >= 9) {
                    T = std::min(n - o, 9);
                } else {
                    e.pp_end();
                    ppc = tmax;
                    if (T > tmax) T = tmax;
                }
            }
            e.forward(ids.data() + o, T);
            if (e.last_forward_cancelled) { stopped = true; break; }  // rolled back to o; do not commit the partial batch
            kv_write(o, ids.data() + o, T);
            live.insert(live.end(), ids.begin() + o, ids.begin() + o + T);
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && ((ckpt_every > 0 && o % ckpt_every == 0) || o == root_at || o == split_pos || o == pre_tail))
                add_ckpt(root_at > 0 && o == root_at, -1);
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (stopped) {
            if (e.pp_on || e.super_S) e.pp_end();  // restore borrowed hot slots before the next request (STOP mid-prefill)
            std::printf("DONE 0 %d %.2f 0.00 stopped %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0 + e.tier.cpu_expert_calls - c0));
            std::fflush(stdout);
            continue;
        }
        add_ckpt(false, -1);  // end of prompt
        if (max_new == 0) {
            if (e.pp_on || e.super_S) e.pp_end();  // prefill-only request: restore borrowed hot slots before the next request
            std::printf("DONE 0 %d %.2f 0.00 length %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0 + e.tier.cpu_expert_calls - c0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        auto pick = [&]() -> int {
            if (temp <= 0.f) {
                bool valid = false;
                const int id = e.argmax_row0(&valid);
                return valid ? id : -1;
            }
            return ncx_sample_gpu(e, row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        bool nonfinite_logits = next < 0;
        const double tg0 = now_s();
        while (!nonfinite_logits && next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == kNcxTokEos) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            if (e.kv_elastic && !e.ensure_elastic_kv_for(e.pos + 1)) { finish = "length"; break; }
            const int wp = e.pos;
            e.forward(&next, 1);
            kv_write(wp, &next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
            if (next < 0) nonfinite_logits = true;
        }
        if (e.pp_on || e.super_S) e.pp_end();  // requests that end before the first decode forward (max_new=1, EOS, STOP)
        if (nonfinite_logits) {
            std::fprintf(stderr, "[ncx] serve: non-finite logits (no finite value; request ended at pos=%d, generated=%d)\n",
                         e.pos, gen_cnt);
            fresh_start();
            std::printf("ERR nonfinite_logits logits contain no finite values (NaN/Inf); request ended\n");
            std::fflush(stdout);
            continue;
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt(false, -1);  // end of generation (covers the prompt and every token fed back)
        std::printf("DONE %d %d %.2f %.2f %s %d %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, reused, (unsigned long long)(e.tier.hits - h0),
                    (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0 + e.tier.cpu_expert_calls - c0));
        std::fflush(stdout);
        e.log_kv_offload_stats("serve");
    }
    e.super_cancel_source = nullptr;
    rd.detach();
    return 0;
}
