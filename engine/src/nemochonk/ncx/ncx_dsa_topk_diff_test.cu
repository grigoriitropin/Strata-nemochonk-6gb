// ncx_dsa_topk_diff_test.cu - differential correctness/determinism test for the production DSA top-2048
// selection kernels (nc_dsa_topk_select in nc_kernels.cu). No model or pack load is needed: the test feeds
// score matrices directly to the real production launcher and compares row-by-row with an exact CPU reference.
//
// Reference semantics: causal positions [0 .. pos_start + t]; best 2048 scores; equal scores prefer the lower
// index; final indices strictly ascending; positions after kv_len are -1 when kv_len < topk.
// Canonical key matches the GPU: -0.0 normalizes to +0.0 and all NaN bit patterns collapse to one quiet NaN.
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace strata::nemochonk;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static int g_failures = 0;
static int g_checks = 0;

static uint32_t ref_key(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (u == 0x80000000u) u = 0u;
    else if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) u = 0x7fc00000u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static std::vector<int32_t> cpu_ref_row(const float* row, int kv_len, int topk) {
    std::vector<int32_t> out((size_t)topk, -1);
    if (kv_len <= topk) {
        for (int i = 0; i < kv_len; ++i) out[(size_t)i] = i;
        return out;
    }
    std::vector<int32_t> idx((size_t)kv_len);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + topk, idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = ref_key(row[a]), kb = ref_key(row[b]);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    idx.resize((size_t)topk);
    std::sort(idx.begin(), idx.end());
    return idx;
}

static uint32_t hash_u32(uint32_t x, uint32_t seed) {
    x ^= seed * 0x9e3779b9u + 0x85ebca6bu;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

enum Dist {
    D_RANDOM = 0, D_ALL_EQUAL, D_ALL_ZERO, D_50_ZERO, D_90_ZERO, D_99_ZERO,
    D_DISCRETE, D_TIE_BOUNDARY, D_INCREASING, D_DECREASING, D_ULP_CLOSE,
    D_ALL_NEGATIVE, D_MIXED_ZERO_SIGN, D_SPECIAL_MIXED, D_COUNT
};
static const char* const kDistNames[D_COUNT] = {
    "random", "all-equal", "all-zero", "50pct-zero", "90pct-zero", "99pct-zero",
    "discrete", "tie-boundary", "increasing", "decreasing", "ulp-close",
    "all-negative", "mixed-zero-sign", "special-mixed"
};

static void fill_row(float* row, int kv_len, Dist dist, uint32_t seed) {
    for (int j = 0; j < kv_len; ++j) {
        const uint32_t h = hash_u32((uint32_t)j, seed);
        const float rnd = (float)((int32_t)h) * (1.0f / 2147483648.0f);  // [-1, 1)
        switch (dist) {
            case D_RANDOM: row[j] = rnd; break;
            case D_ALL_EQUAL: row[j] = 1.25f; break;
            case D_ALL_ZERO: row[j] = 0.0f; break;
            case D_50_ZERO: row[j] = (j & 1) ? 0.0f : rnd; break;
            case D_90_ZERO: row[j] = (j % 10) ? 0.0f : rnd; break;
            case D_99_ZERO: row[j] = (j % 100) ? 0.0f : rnd; break;
            case D_DISCRETE: row[j] = (float)((int)((uint64_t)(uint32_t)j * 31u % 17u) - 8) * 0.25f; break;
            case D_TIE_BOUNDARY: {
                row[j] = 1.0f;
                if (j < 750) row[j] = 2.0f;
                if (j >= kv_len - 750) row[j] = 2.0f;
                break;
            }
            case D_INCREASING: row[j] = (float)j * 1e-6f - 0.5f; break;
            case D_DECREASING: row[j] = 0.5f - (float)j * 1e-6f; break;
            case D_ULP_CLOSE: {
                const uint32_t bits = 0x3f800000u + (uint32_t)((int)(j % 17) - 8);
                std::memcpy(&row[j], &bits, 4);
                break;
            }
            case D_ALL_NEGATIVE: row[j] = -1.0f - (float)(j % 13) * 0.125f; break;
            case D_MIXED_ZERO_SIGN:
                if (j < 100) row[j] = 2.0f;
                else row[j] = (j & 1) ? 0.0f : -0.0f;
                break;
            case D_SPECIAL_MIXED: {
                float v = rnd;
                switch (j % 16) {
                    case 0: v = -0.0f; break;
                    case 1: v = 0.0f; break;
                    case 2: v = std::numeric_limits<float>::infinity(); break;
                    case 3: v = -std::numeric_limits<float>::infinity(); break;
                    case 4: { uint32_t b = 0x7fc00001u; std::memcpy(&v, &b, 4); break; }  // +qNaN payload
                    case 5: { uint32_t b = 0x7f800001u; std::memcpy(&v, &b, 4); break; }  // signaling NaN
                    case 6: v = 1e-42f; break;                                               // subnormal
                    case 7: v = std::numeric_limits<float>::max(); break;
                    case 8: v = -std::numeric_limits<float>::max(); break;
                    case 9: { uint32_t b = 0xffc00000u; std::memcpy(&v, &b, 4); break; }  // -qNaN
                    case 10: { uint32_t b = 0xffffffffu; std::memcpy(&v, &b, 4); break; }  // payload all ones
                    default: break;
                }
                row[j] = v;
                break;
            }
            default: row[j] = 0.0f; break;
        }
    }
}

static void report_fail(const std::string& label, int t, int kv_len, int pos, int got, int want) {
    if (g_failures < 20) {
        std::printf("FAIL %s row=%d kv_len=%d first_diff=%d got=%d want=%d\n", label.c_str(), t, kv_len, pos, got, want);
    }
}

static bool check_row(const std::string& label, const float* host_row, int t, int kv_len, int topk,
                      const int32_t* got, int got_stride) {
    ++g_checks;
    std::vector<int32_t> ref = cpu_ref_row(host_row, kv_len, topk);
    bool ok = true;
    int first = -1;
    for (int i = 0; i < topk; ++i) {
        if (got[(size_t)i] != ref[(size_t)i]) { first = i; ok = false; break; }
    }
    if (!ok) {
        report_fail(label, t, kv_len, first, got[first], ref[first]);
        ++g_failures;
        return false;
    }
    // Explicit invariants independent of the reference: causal bound, no duplicates, ascending, -1 only in padding.
    std::vector<uint8_t> seen((size_t)std::max(kv_len, 1), 0);
    const int valid = std::min(kv_len, topk);
    int prev = -1;
    for (int i = 0; i < topk; ++i) {
        const int32_t v = got[(size_t)i];
        if (i >= valid) {
            if (v != -1) { report_fail(label + " padding", t, kv_len, i, v, -1); ok = false; }
        } else {
            if (v < 0 || v >= kv_len) { report_fail(label + " range", t, kv_len, i, v, -1); ok = false; }
            else if ((int)v <= prev) { report_fail(label + " order", t, kv_len, i, v, prev); ok = false; }
            else if (seen[(size_t)v]) { report_fail(label + " duplicate", t, kv_len, i, v, -1); ok = false; }
            else seen[(size_t)v] = 1;
            prev = v;
        }
    }
    (void)got_stride;
    if (!ok) ++g_failures;
    return ok;
}

static std::vector<int32_t> run_select(const std::vector<float>& host, int T, int stride, int pos_start, int topk,
                                       uint32_t* scratch, cudaStream_t st) {
    float* d_scores = nullptr;
    int32_t* d_out = nullptr;
    const size_t n_scores = host.size();
    CK(cudaMalloc(&d_scores, n_scores * sizeof(float)));
    CK(cudaMalloc(&d_out, (size_t)T * (size_t)topk * sizeof(int32_t)));
    CK(cudaMemcpyAsync(d_scores, host.data(), n_scores * sizeof(float), cudaMemcpyHostToDevice, st));
    nc_dsa_topk_select(d_scores, stride, d_out, pos_start, T, topk, st, scratch);
    CK(cudaStreamSynchronize(st));
    std::vector<int32_t> out((size_t)T * (size_t)topk);
    CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_scores));
    CK(cudaFree(d_out));
    return out;
}

static void check_matrix(const std::string& label, const std::vector<float>& host, int T, int stride,
                         int pos_start, int topk, const std::vector<int32_t>& got) {
    for (int t = 0; t < T; ++t) {
        const int kv_len = pos_start + t + 1;
        const float* row = host.data() + (size_t)t * (size_t)stride;
        check_row(label, row, t, kv_len, topk, got.data() + (size_t)t * topk, topk);
    }
}

int main() {
    const int topk = 2048;
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    const size_t max_ctx = 1048576ull;
    uint32_t* d_scratch = nullptr;
    CK(cudaMalloc(&d_scratch, (2052ull + max_ctx) * sizeof(uint32_t)));

    // ---- 1) All required lengths x all score distributions, T = 1 ----
    std::vector<int> lengths = {
        1, 511, 512, 2047, 2048, 2049, 4096, 8191, 8192, 8193,
        16384, 32767, 32768, 32769, 65536, 131072, 262144, 524288, 1048575, 1048576
    };
    int main_cases = 0;
    for (int kv_len : lengths) {
        const int stride = kv_len;
        std::vector<float> host((size_t)kv_len);
        for (int di = 0; di < D_COUNT; ++di) {
            fill_row(host.data(), kv_len, (Dist)di, 0x12345678u + (uint32_t)kv_len * 97u + (uint32_t)di);
            const std::string label = std::string("T=1 len=") + std::to_string(kv_len) + " " + kDistNames[di];
            std::vector<int32_t> out = run_select(host, 1, stride, kv_len - 1, topk, d_scratch, st);
            check_matrix(label, host, 1, stride, kv_len - 1, topk, out);
            ++main_cases;
        }
        std::printf("  lengths: kv_len=%d passed (%d dists)\n", kv_len, D_COUNT);
        std::fflush(stdout);
    }

    // Null scratch fallback on a long single row (single-block kernel, same canonical semantics).
    {
        const int kv_len = 65536;
        std::vector<float> host((size_t)kv_len);
        for (int di : {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY}) {
            fill_row(host.data(), kv_len, (Dist)di, 0xabcdef01u + (uint32_t)di);
            std::vector<int32_t> out = run_select(host, 1, kv_len, kv_len - 1, topk, nullptr, st);
            check_matrix("null-scratch", host, 1, kv_len, kv_len - 1, topk, out);
        }
    }

    // ---- 2) Batch size, row-alone vs in-batch, tiling and the 8192 / 32768 boundaries ----
    auto test_matrix = [&](const std::string& tag, int pos_start, int T, std::initializer_list<Dist> dists,
                           bool compare_alone, bool compare_tiled) {
        const int stride = pos_start + T;
        for (Dist di : dists) {
            std::vector<float> host((size_t)T * (size_t)stride, 0.0f);
            for (int t = 0; t < T; ++t) {
                fill_row(host.data() + (size_t)t * (size_t)stride, pos_start + t + 1, di,
                         0x55aa0000u + (uint32_t)pos_start * 13u + (uint32_t)t * 7u + (uint32_t)di);
            }
            const std::string label = tag + " T=" + std::to_string(T) + " " + kDistNames[di];
            std::vector<int32_t> out = run_select(host, T, stride, pos_start, topk, d_scratch, st);
            check_matrix(label, host, T, stride, pos_start, topk, out);

            if (compare_tiled && T > 32) {
                std::vector<int32_t> tiled((size_t)T * (size_t)topk, -1);
                for (int t0 = 0; t0 < T; t0 += 32) {  // IDX_TILE = 32 in ncx_main.cu
                    const int tc = std::min(32, T - t0);
                    // Reuse a compact score tile with the production-style stride (p0+t0+tc).
                    const int tile_pos = pos_start + t0;
                    const int tile_stride = tile_pos + tc;
                    std::vector<float> tile_host((size_t)tc * (size_t)tile_stride, 0.0f);
                    for (int t = 0; t < tc; ++t) {
                        std::memcpy(tile_host.data() + (size_t)t * (size_t)tile_stride,
                                    host.data() + (size_t)(t0 + t) * (size_t)stride,
                                    (size_t)(pos_start + t0 + t + 1) * sizeof(float));
                    }
                    std::vector<int32_t> tr = run_select(tile_host, tc, tile_stride, tile_pos, topk, d_scratch, st);
                    for (int t = 0; t < tc; ++t) {
                        std::memcpy(tiled.data() + (size_t)(t0 + t) * (size_t)topk,
                                    tr.data() + (size_t)t * (size_t)topk, (size_t)topk * sizeof(int32_t));
                    }
                }
                check_matrix(label + " tiled", host, T, stride, pos_start, topk, tiled);
                for (size_t i = 0; i < out.size(); ++i) {
                    if (out[i] != tiled[i]) {
                        std::printf("FAIL %s tiled mismatch at flat %zu got=%d tiled=%d\n", label.c_str(), i, out[i], tiled[i]);
                        ++g_failures;
                        break;
                    }
                }
            }
            if (compare_alone) {
                for (int t = 0; t < T; ++t) {
                    const int kv_len = pos_start + t + 1;
                    std::vector<float> single(host.begin() + (size_t)t * (size_t)stride,
                                              host.begin() + (size_t)t * (size_t)stride + (size_t)kv_len);
                    std::vector<int32_t> one = run_select(single, 1, kv_len, kv_len - 1, topk, d_scratch, st);
                    const std::string sl = label + " alone t=" + std::to_string(t);
                    check_matrix(sl, single, 1, kv_len, kv_len - 1, topk, one);
                    for (int i = 0; i < topk; ++i) {
                        if (one[(size_t)i] != out[(size_t)t * (size_t)topk + (size_t)i]) {
                            std::printf("FAIL %s alone-vs-batch t=%d idx=%d alone=%d batch=%d\n",
                                        label.c_str(), t, i, one[(size_t)i], out[(size_t)t * (size_t)topk + (size_t)i]);
                            ++g_failures;
                            break;
                        }
                    }
                }
            }
        }
    };

    // Batch sizes and partial tails near / across the old 8192 boundary.
    for (int T : {1, 7, 17, 32, 33, 64}) {
        test_matrix("batch", 8180, T, {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY, D_99_ZERO}, T <= 33, true);
    }
    // Batch rows crossing the top-k limit itself (kv_len <= topk and > topk in one batch).
    test_matrix("cross2048", 2000, 64, {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY}, true, true);
    // Explicit crossing cases required by the plan.
    test_matrix("cross8192", 8176, 32,
                {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY, D_99_ZERO, D_MIXED_ZERO_SIGN, D_SPECIAL_MIXED}, true, false);
    test_matrix("cross8192", 8190, 35,
                {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY, D_99_ZERO, D_MIXED_ZERO_SIGN, D_SPECIAL_MIXED}, true, true);
    // Dispatch boundary between the single-block kernel and the multi-block long path for T = 1 rows in a batch.
    test_matrix("cross32768", 32760, 35, {D_RANDOM, D_ALL_ZERO, D_TIE_BOUNDARY}, true, true);

    // Large-context batches limited to T <= 4 to bound VRAM/time.
    for (int kv_max : {65536, 131072}) {
        for (int T : {1, 2, 3, 4}) {
            test_matrix("large-batch", kv_max - T, T, {D_RANDOM, D_ALL_ZERO}, T <= 2, false);
        }
    }

    // ---- 3) Repeatability: 100 runs on the problematic tied cases ----
    auto repeat_case = [&](const std::string& tag, int pos_start, int T, Dist di, int runs) {
        const int stride = pos_start + T;
        std::vector<float> host((size_t)T * (size_t)stride, 0.0f);
        for (int t = 0; t < T; ++t) {
            fill_row(host.data() + (size_t)t * (size_t)stride, pos_start + t + 1, di,
                     0x13579bdfu + (uint32_t)pos_start * 17u + (uint32_t)t * 5u + (uint32_t)di);
        }
        const std::string label = tag + " repeat " + kDistNames[di];
        std::vector<int32_t> out = run_select(host, T, stride, pos_start, topk, d_scratch, st);
        check_matrix(label, host, T, stride, pos_start, topk, out);
        const std::vector<int32_t> first = out;

        float* d_scores = nullptr;
        int32_t* d_out = nullptr;
        CK(cudaMalloc(&d_scores, host.size() * sizeof(float)));
        CK(cudaMalloc(&d_out, (size_t)T * (size_t)topk * sizeof(int32_t)));
        CK(cudaMemcpyAsync(d_scores, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        int unstable = 0;
        for (int it = 1; it < runs; ++it) {
            nc_dsa_topk_select(d_scores, stride, d_out, pos_start, T, topk, st, d_scratch);
            CK(cudaStreamSynchronize(st));
            std::vector<int32_t> cur((size_t)T * (size_t)topk);
            CK(cudaMemcpy(cur.data(), d_out, cur.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (cur != first) ++unstable;
        }
        CK(cudaFree(d_scores));
        CK(cudaFree(d_out));
        if (unstable != 0) {
            std::printf("FAIL %s unstable=%d/%d\n", label.c_str(), unstable, runs - 1);
            g_failures += unstable;
        }
    };
    for (Dist di : {D_ALL_EQUAL, D_ALL_ZERO, D_TIE_BOUNDARY, D_99_ZERO, D_MIXED_ZERO_SIGN, D_SPECIAL_MIXED}) {
        repeat_case("single-long", 65535, 1, di, 100);   // multi-block path
        repeat_case("single-short", 8192, 1, di, 100);   // single-block long row
    }
    repeat_case("batch-long", 65529, 7, D_ALL_ZERO, 100);
    repeat_case("batch-long", 65529, 7, D_TIE_BOUNDARY, 100);

    CK(cudaStreamSynchronize(st));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_scratch));
    std::printf("ncx_dsa_topk_diff_test: %s (%d row checks, %d failures, %d main length/dist cases)\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures, main_cases);
    return g_failures == 0 ? 0 : 1;
}
