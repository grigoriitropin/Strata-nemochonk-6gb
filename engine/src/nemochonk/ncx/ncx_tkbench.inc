// ncx_tkbench.inc - `ncx tkbench`: cold-cache (L2 flushed) timing of the single-token trunk kernels, one at a time (sp-trunk lane).
// Included by ncx_main.cu after the Engine is complete. Weights come from the real pack; activations are whatever the scratch holds.
// streaming read of n16 uint4 words by `blocks` x 256 threads, UNROLL independent loads per thread per step (what a pure bandwidth-bound GEMV could reach)
#if defined(STRATA_USE_HIP)
__device__ __forceinline__ uint4 tk_ldcs(const uint4* p) {  // no __ldcs(uint4) on HIP: non-temporal 16-byte load
    typedef unsigned int tk_u32x4 __attribute__((ext_vector_type(4)));
    const tk_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const tk_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
#else
__device__ __forceinline__ uint4 tk_ldcs(const uint4* p) { return __ldcs(p); }
#endif
template <int UNROLL>
__global__ void k_readonly(const uint4* __restrict__ p, size_t n16, unsigned* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (UNROLL - 1) * stride < n16; i += UNROLL * stride) {
        uint4 v[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) v[u] = tk_ldcs(p + i + (size_t)u * stride);
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += stride) { const uint4 v = tk_ldcs(p + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) sink[0] = acc;
}
static int cmd_tkbench(Engine& e) {
    cudaStream_t st = e.st;
    const size_t FL = (size_t)512 << 20;
    void* flush = e.d_tkflush;
    if (!flush) { std::fprintf(stderr, "tkbench: L2 flush buffer was not allocated at load\n"); return 1; }
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    // sane activations: a pseudo-random bf16 pattern in every scratch the kernels read
    {
        std::vector<uint16_t> h((size_t)12288 * 8);
        for (size_t i = 0; i < h.size(); ++i) h[i] = f2bf(0.5f * std::sin(0.37f * (float)i));
        CK(cudaMemcpy(e.d_normed, h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_shortcut, h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_ffn_in, h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_final_h, h.data(), (size_t)H * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_shared_inter, h.data(), (size_t)IDIM * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_gdp_onorm, h.data(), (size_t)DG * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_zroute, h.data(), (size_t)LAT * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_gdp_fused, h.data(), (size_t)GDP_FUSED * 2 > h.size() * 2 ? h.size() * 2 : (size_t)GDP_FUSED * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_gdp_decay, h.data(), (size_t)DD * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.d_gdp_beta, h.data(), (size_t)DB * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(e.d_streams, 0, (size_t)R * H * 4));
    }
    auto tm = [&](const char* name, const std::function<void()>& f, int count = 1) {
        std::vector<float> v;
        for (int r = 0; r < 33; ++r) {
            CK(cudaMemsetAsync(flush, r, FL, st));
            CK(cudaEventRecord(ea, st));
            f();
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            if (r >= 3) v.push_back(ms * 1000.f);
        }
        std::sort(v.begin(), v.end());
        std::printf("tk %-34s cold min %7.2f us  median %7.2f us   x%d per token = %6.3f ms\n", name, v[0], v[v.size() / 2], count, v[v.size() / 2] * count / 1000.0);
        std::fflush(stdout);
    };
    Layer* gm = nullptr;
    Layer* ds = nullptr;
    Layer* dn = nullptr;
    int n_gm = 0, n_ds = 0, n_dn = 0, n_moe = 0;
    for (auto& l : e.L) {
        if (l.ffn == 2 && l.mixer == 1 && !gm) gm = &l;
        if (l.ffn == 2) ++n_moe;
        if (l.mixer == 1) ++n_gm;
        if (l.mixer == 2) { ++n_ds; if (!ds) ds = &l; }
        if (l.ffn == 1) { ++n_dn; if (!dn) dn = &l; }
    }
    if (!gm) { std::fprintf(stderr, "tkbench: no layer with a GDP mixer and a MoE\n"); return 1; }
    Layer& l = *gm;
    const int moe_slot = l.moe_slot;
    std::printf("layers: %d GDP mixers, %d DSA mixers, %d MoE, %d dense\n", n_gm, n_ds, n_moe, n_dn);
    auto wbytes = [](const QLin& w) -> size_t {
        if (w.kind == QLin::Q_INT8) return (size_t)w.N * w.K;
        if (w.kind == QLin::Q_PACKED) return w.raw_bytes;
        return (size_t)w.N * w.K * 2;
    };
    auto wdata = [](const QLin& w) -> const uint8_t* {
        if (w.kind == QLin::Q_INT8) return reinterpret_cast<const uint8_t*>(w.q);
        if (w.kind == QLin::Q_PACKED) return w.raw;
        return reinterpret_cast<const uint8_t*>(w.bf);
    };
    const QLin& wi = l.gdp.w_in;
    tm("wide_read_rmsnorm (T=1)", [&] { nc_wide_read_rmsnorm(e.d_streams, l.a_read, l.attn_norm, e.d_normed, 1, H, R, EPS, st, false, nullptr); }, 44 + n_moe + 44);
    tm("wide_write (T=1)", [&] { nc_wide_write(e.d_streams, e.d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, 1, H, R, st, false); }, 44 + 44);
    {
        char lab[96];
        std::snprintf(lab, sizeof lab, "gdp w_in GEMV %dx%d", wi.N, wi.K);
        tm(lab, [&] { e.qlin(wi, e.d_normed, 1, e.d_gdp_fused); }, n_gm);
    }
    auto split_gemv = [&](const QLin& w, const bf16* x, bf16* y) {
        if (w.kind == QLin::Q_INT8) {
            ncx::launch_xprep(x, 1, w.K, w.fwht, e.d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, e.d_xh, 1, w.N, w.K, y, st);
        } else if (w.kind == QLin::Q_PACKED) {
            ncx::launch_xprep(x, 1, w.K, w.fwht, e.d_xh, st);
            ncx::launch_gemv_packed_bf16(w.code, w.raw, e.d_xh, 1, w.N, w.K, y, st);
        } else {
            nc_bf16_linear(e.cb, x, w.bf, y, 1, w.N, w.K, st);
        }
    };
    tm("gdp w_in xprep + gemv (split)", [&] { split_gemv(wi, e.d_normed, e.d_gdp_fused); }, n_gm);
    tm("gdp w_in gemv only (x prepared)", [&] {
        if (wi.kind == QLin::Q_INT8) ncx::launch_gemv_q8_bf16(wi.q, wi.sc, e.d_xh, 1, wi.N, wi.K, e.d_gdp_fused, st);
        else if (wi.kind == QLin::Q_PACKED) ncx::launch_gemv_packed_bf16(wi.code, wi.raw, e.d_xh, 1, wi.N, wi.K, e.d_gdp_fused, st);
        else e.qlin(wi, e.d_normed, 1, e.d_gdp_fused);
    }, n_gm);
    {
        unsigned* sink = nullptr;
        CK(cudaMalloc(&sink, 16));
        auto readonly = [&](const char* name, const QLin& w, int count) {
            const uint8_t* p = wdata(w);
            const size_t nb = wbytes(w);
            const uint4* wp = reinterpret_cast<const uint4*>(p);
            const size_t n16 = nb / 16;
            char lab[160];
            std::snprintf(lab, sizeof lab, "read-only %s %.1f MB blocks=752 u4", name, nb / 1e6);
            tm(lab, [&] { k_readonly<4><<<752, 256, 0, st>>>(wp, n16, sink); }, count);
            std::snprintf(lab, sizeof lab, "read-only %s %.1f MB blocks=1504 u4", name, nb / 1e6);
            tm(lab, [&] { k_readonly<4><<<1504, 256, 0, st>>>(wp, n16, sink); }, count);
            std::snprintf(lab, sizeof lab, "read-only %s %.1f MB blocks=376 u8", name, nb / 1e6);
            tm(lab, [&] { k_readonly<8><<<376, 256, 0, st>>>(wp, n16, sink); }, count);
        };
        readonly("gdp w_in", l.gdp.w_in, n_gm);
        readonly("LM head", e.lm_head, 1);
        readonly("shared w1", l.sh_w1, n_moe);
    }
    tm("gdp w_in stream-read only (ideal)", [&] { CK(cudaMemcpyAsync((char*)flush + ((size_t)256 << 20), wdata(wi), wbytes(wi), cudaMemcpyDeviceToDevice, st)); }, n_gm);
    tm("gdp wo GEMV 3072x1536",[&] { e.qlin(l.gdp.wo, e.d_gdp_onorm, 1, e.d_mixer); }, n_gm);
    tm("gdp conv1d+silu", [&] {
        nc_gdp_conv1d_silu_qkv(e.d_gdp_fused, e.d_gdp_qc, l.gdp.q_conv, l.gdp.conv_w, DQ, e.d_gdp_fused + DQ, e.d_gdp_kc, l.gdp.k_conv, l.gdp.conv_w + (size_t)DQ * 4, DK,
                               e.d_gdp_fused + DQ + DK, e.d_gdp_vc, l.gdp.v_conv, l.gdp.conv_w + (size_t)(DQ + DK) * 4, DV, 1, st);
    }, n_gm);
    const bf16* dec_p = l.gdp.split_decay ? e.d_gdp_decay : e.d_gdp_fused + DQ + DK + DV + DG;
    const bf16* beta_p = l.gdp.split_decay ? e.d_gdp_beta : e.d_gdp_fused + DQ + DK + DV + DG + DD;
    tm("gdp recurrence", [&] {
        nc_gdp_recurrence(e.d_gdp_qc, e.d_gdp_kc, e.d_gdp_vc, dec_p, beta_p, l.gdp.A_log, l.gdp.dt_bias, l.gdp.ssm,
                          e.d_gdp_o, 1, GDP_HEADS, GDP_QK, GDP_V, GDP_HH, -1e30f, st, false, false);
    }, n_gm);
    tm("gdp o_norm_gated", [&] { nc_gdp_o_norm_gated(e.d_gdp_o, e.d_gdp_fused + DQ + DK + DV, l.gdp.o_norm, e.d_gdp_onorm, 1, GDP_HEADS, GDP_V, EPS, st); }, n_gm);
    tm("router gate GEMV bf16 512x3072 f32", [&] { nc_bf16_linear_f32(e.cb, e.d_shortcut, l.gate, e.d_router, 1, NEXP, H, st); }, n_moe);
    tm("router topk", [&] { nc_moe_router_topk(e.d_router, l.router_bias, e.d_topk_ids, e.d_topk_wts, 1, NEXP, TOPK, ROUTED_SCALE, true, st); }, n_moe);
    tm("down GEMV bf16 768x3072", [&] { nc_bf16_linear(e.cb, e.d_shortcut, l.down, e.d_latent, 1, LAT, H, st); }, n_moe);
    tm("route_down_fused (norm+gate+down)", [&] { nc_route_down_fused(e.d_streams, l.sc_read, l.sc_norm, l.gate, l.down, e.d_router, e.d_latent, NEXP, LAT, EPS, st); }, n_moe);
    {  // valid expert ids so the kernels do real work
        std::vector<int32_t> ids(TOPK);
        for (int i = 0; i < TOPK; ++i) ids[(size_t)i] = 7 + 41 * i;
        CK(cudaMemcpy(e.d_topk_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> w(TOPK, 0.3f);
        CK(cudaMemcpy(e.d_topk_wts, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        if (e.tier.full)
            tm("routed experts (10, launch_routed)", [&] { ncx::launch_routed_experts(e.d_exp + (size_t)moe_slot * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, 1, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, st); }, n_moe);
    }
    tm("rmsnorm(768)", [&] { nc_rmsnorm_bf16(e.d_zroute, e.ones768, e.d_znorm, 1, LAT, EPS, st); }, n_moe);
    tm("up GEMV bf16 3072x768", [&] { nc_bf16_linear(e.cb, e.d_znorm, l.up, e.d_routed_out, 1, H, LAT, st); }, n_moe);
    tm("rmsnorm_up_fused", [&] { nc_rmsnorm_up_fused(e.d_zroute, e.ones768, l.up, e.d_routed_out, H, EPS, st); }, n_moe);
    tm("shared w1 GEMV 4096x3072", [&] { e.qlin(l.sh_w1, e.d_ffn_in, 1, e.d_shared_inter); }, n_moe);
    tm("shared w2 GEMV 3072x4096 (relu2)", [&] { e.qlin_act(l.sh_w2, e.d_shared_inter, 1, e.d_shared_out); }, n_moe);
    if (ds) {
        tm("dsa wq GEMV 4096x3072", [&] { e.qlin(ds->dsa.wq, e.d_normed, 1, e.d_dsa_q); }, n_ds);
        tm("dsa wo GEMV 3072x4096", [&] { e.qlin(ds->dsa.wo, e.d_dsa_o, 1, e.d_mixer); }, n_ds);
        tm("dsa wk/wv/idx_wk bf16 (3 launches)", [&] {
            nc_bf16_linear(e.cb, e.d_normed, ds->dsa.wk, e.d_dsa_k, 1, ATT_HD, H, st);
            nc_bf16_linear(e.cb, e.d_normed, ds->dsa.wv, e.d_dsa_v, 1, ATT_HD, H, st);
            nc_bf16_linear(e.cb, e.d_normed, ds->dsa.idx_wk, e.d_idx_k, 1, IDX_HD, H, st);
        }, n_ds);
    }
    if (dn) {
        tm("dense w1 GEMV 12288x3072", [&] { e.qlin(dn->d_w1, e.d_ffn_in, 1, e.d_dense_inter); }, n_dn);
        tm("dense w2 GEMV 3072x12288", [&] { e.qlin(dn->d_w2, e.d_dense_inter, 1, e.d_ffn_out); }, n_dn);
    }
    tm("LM head GEMV 262144x3072 (qlin_f32)", [&] { e.qlin_f32(e.lm_head, e.d_final_h, 1, e.d_logits); });
    tm("argmax 262144", [&] { nc_argmax_f32(e.d_logits, VOCAB, e.d_amax_id, e.d_amax_val, st); });
    tm("flush-only baseline (empty)", [&] {});
    return 0;
}
