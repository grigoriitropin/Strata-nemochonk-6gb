// ncx_cpu_expert_diff_test.cpp - CPU-only differential tests + microbenchmarks for the ncx CPU expert kernels.
// Compares the production AVX2/AVX-512 kernels (ncx_cpu_expert_avx2.cpp / ncx_cpu_expert_avx512.cpp) bitwise against
// the previous dense implementation for all mathematically equivalent optimizations (sparse MXFP4 quarters/blocks,
// S3_K two-row, ReLU^2 zero-skip), and prints short old-vs-new timings on representative W1/W2 shapes.
#include "ncx_cpu_expert.hpp"
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ncx::cpux::Tables;
using ncx::cpux::DC_E8P;
using ncx::cpux::DC_MX;
using ncx::cpux::DC_S3;

#if !defined(__GNUC__) && !defined(__clang__)
int main() {
    std::printf("PASS: ncx_cpu_expert_diff_test skipped (needs GCC/Clang target attributes)\n");
    return 0;
}
#else

namespace {

#define NCX_TEST_AVX2 __attribute__((target("avx2,fma,f16c")))
#define NCX_TEST_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c,bmi2")))

bool have_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

bool have_avx512() {
    __builtin_cpu_init();
    return have_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("bmi2");
}

// ---------------------------------------------------------------------------------------------------------------
// Previous dense implementation (verbatim logic from the base revision), compiled for the same target ISAs.
// ---------------------------------------------------------------------------------------------------------------
namespace oldref {

NCX_TEST_AVX2 inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

NCX_TEST_AVX2 inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

NCX_TEST_AVX2 inline float row_s3(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m256 b[4];
            for (int u = 0; u < 8; ++u) {
                const int g = 8 * j + u;
                const __m256 ql = _mm256_set_m128(_mm_load_ps(T.s3_lo[lo[2 * g + 1]]), _mm_load_ps(T.s3_lo[lo[2 * g]]));
                const __m256 w = _mm256_add_ps(ql, _mm256_load_ps(T.s3_hi[hi[g]]));
                if (u < 4) b[u] = _mm256_mul_ps(w, _mm256_loadu_ps(xs + 8 * g));
                else b[u - 4] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs + 8 * g), b[u - 4]);
            }
            const __m256 blk = _mm256_add_ps(_mm256_add_ps(b[0], b[1]), _mm256_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm256_fmadd_ps(blk, _mm256_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

NCX_TEST_AVX2 inline __m256 mx_blk(const uint8_t* wp, const float* xs, __m128i lut, __m128i m0f) {
    const __m128i raw = _mm_loadu_si128((const __m128i*)wp);
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    const __m128i e0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i e1 = _mm_unpackhi_epi8(lo, hi);
    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0));
    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8)));
    const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e1));
    const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e1, 8)));
    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(xs));
    __m256 b = _mm256_mul_ps(f1, _mm256_loadu_ps(xs + 8));
    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xs + 16), a);
    b = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xs + 24), b);
    return _mm256_add_ps(a, b);
}

NCX_TEST_AVX2 inline float row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* x) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm256_fmadd_ps(mx_blk(w + 16 * b, x + 32 * b, lut, m0f), _mm256_set1_ps(T.mx_half[sc[b]]), acc0);
        acc1 = _mm256_fmadd_ps(mx_blk(w + 16 * (b + 1), x + 32 * (b + 1), lut, m0f), _mm256_set1_ps(T.mx_half[sc[b + 1]]), acc1);
    }
    return hsum8(_mm256_add_ps(acc0, acc1));
}

NCX_TEST_AVX2 void rows_dot_dense(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                                  const float* x, float* out) {
    if (code == DC_MX) {
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, x);
        }
        return;
    }
    const int nsb = K >> 8;
    const size_t rowb = (size_t)nsb * (size_t)ncx::cpux::sb_bytes(code);
    for (int i = 0; i < nrows; ++i) out[i] = row_s3(T, base + (size_t)(r0 + i) * rowb, nsb, x);
}

NCX_TEST_AVX2 inline __m256 tanh8(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(7.90531110763549805f)), _mm256_set1_ps(-7.90531110763549805f));
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f), _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(p, x);
    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f), _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, x2, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 tiny = _mm256_cmp_ps(ax, _mm256_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(p, q), x, tiny);
}

NCX_TEST_AVX2 void post128(float* h, int mode) {
    __m256 v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(h + 8 * i);
    if (mode & 1) {
        const __m256 inv = _mm256_set1_ps(1.0f / 16.0f), c = _mm256_set1_ps(16.0f), z = _mm256_setzero_ps();
        for (int i = 0; i < 16; ++i) {
            const __m256 r = _mm256_max_ps(_mm256_mul_ps(c, tanh8(_mm256_mul_ps(v[i], inv))), z);
            v[i] = _mm256_mul_ps(r, r);
        }
    }
    if (mode & 2) {
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        for (int len = 1; len < 8; len <<= 1) {
            const __m256i idx = _mm256_xor_si256(iota, _mm256_set1_epi32(len));
            const __m256 hi = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(iota, _mm256_set1_epi32(len)), _mm256_set1_epi32(len)));
            for (int i = 0; i < 16; ++i) {
                const __m256 p = _mm256_permutevar8x32_ps(v[i], idx);
                v[i] = _mm256_blendv_ps(_mm256_add_ps(v[i], p), _mm256_sub_ps(p, v[i]), hi);
            }
        }
        for (int d = 1; d < 16; d <<= 1)
            for (int i = 0; i < 16; ++i)
                if (!(i & d)) {
                    const __m256 a = v[i], b = v[i + d];
                    v[i] = _mm256_add_ps(a, b);
                    v[i + d] = _mm256_sub_ps(a, b);
                }
        const __m256 s = _mm256_set1_ps(0.08838834764831845f);
        for (int i = 0; i < 16; ++i) v[i] = _mm256_mul_ps(v[i], s);
    }
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(h + 8 * i, v[i]);
}

NCX_TEST_AVX512 inline __m512 mx_blk512(const uint8_t* wp, const float* xp, __m512 lut) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)wp));
    const __m512 wl = _mm512_permutexvar_ps(v, lut);
    const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
    return _mm512_fmadd_ps(wl, _mm512_load_ps(xp), _mm512_mul_ps(wh, _mm512_load_ps(xp + 16)));
}

NCX_TEST_AVX512 inline float row_mx512(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* xp) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm512_fmadd_ps(mx_blk512(w + 16 * b, xp + 32 * b, lut), _mm512_set1_ps(T.mx_one[sc[b]]), acc0);
        acc1 = _mm512_fmadd_ps(mx_blk512(w + 16 * (b + 1), xp + 32 * (b + 1), lut), _mm512_set1_ps(T.mx_one[sc[b + 1]]), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

NCX_TEST_AVX512 void rows_dot_dense512(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows,
                                       const float* x, float* out) {
    alignas(64) float xp[8192];
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int b = 0; b < K; b += 32) {
        const __m512 a = _mm512_loadu_ps(x + b), c = _mm512_loadu_ps(x + b + 16);
        _mm512_store_ps(xp + b, _mm512_permutex2var_ps(a, ie, c));
        _mm512_store_ps(xp + b + 16, _mm512_permutex2var_ps(a, io, c));
    }
    const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
    const uint8_t* scb = base + (size_t)rows * rb;
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        out[i] = row_mx512(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, xp);
    }
}

}  // namespace oldref

// ---------------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------------
bool same_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

uint32_t bits_of(float a) {
    uint32_t u = 0;
    std::memcpy(&u, &a, 4);
    return u;
}

void make_e8p(uint8_t* e8p, std::mt19937& rng) {
    for (int i = 0; i < 2048; ++i) e8p[i] = (uint8_t)(rng() % 5u);
}

std::vector<uint8_t> make_mx(int rows, int K, std::mt19937& rng) {
    const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
    std::vector<uint8_t> base((size_t)rows * (rb + sb));
    for (size_t i = 0; i < (size_t)rows * rb; ++i) base[i] = (uint8_t)(rng() & 0xFFu);
    static const uint8_t edge[] = {0, 118, 120, 123, 126, 127, 128, 129, 132, 136, 255};
    for (int r = 0; r < rows; ++r)
        for (size_t b = 0; b < sb; ++b) {
            const uint8_t e = ((r + (int)b) % 5 == 0) ? edge[(r * 7 + (int)b) % (int)(sizeof(edge))] : (uint8_t)(115 + rng() % 26u);
            base[(size_t)rows * rb + (size_t)r * sb + b] = e;
        }
    return base;
}

std::vector<uint8_t> make_s3(int rows, int K, std::mt19937& rng) {
    const int nsb = K >> 8;
    const size_t rb = (size_t)nsb * 102u;
    std::vector<uint8_t> base((size_t)rows * rb);
    static const uint16_t halves[] = {0x3C00u, 0x3800u, 0x4000u, 0x3400u, 0x0000u, 0xBC00u, 0xB800u};
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* sb = base.data() + (size_t)r * rb + (size_t)s * 102u;
            const uint16_t h = halves[(r + s) % (int)(sizeof(halves) / sizeof(halves[0]))];
            sb[0] = (uint8_t)(h & 0xFFu);
            sb[1] = (uint8_t)(h >> 8);
            for (int i = 2; i < 102; ++i) sb[i] = (uint8_t)(rng() & 0xFFu);
        }
    }
    return base;
}

std::vector<std::vector<float>> make_xs(int K, std::mt19937& rng) {
    std::uniform_real_distribution<float> dense(-2.0f, 2.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<std::vector<float>> all;
    {
        std::vector<float> x((size_t)K);
        for (float& v : x) v = dense(rng);
        all.push_back(x);
    }
    {
        // ~85.6% ReLU^2-style zeros, nonnegative values, plus some forced zero blocks/quarters
        std::vector<float> x((size_t)K);
        for (float& v : x) v = uni(rng) < 0.856f ? 0.0f : (0.01f + uni(rng) * 4.0f);
        for (int i = 0; i < K && i < 32; ++i) x[(size_t)i] = 0.0f;
        if (K >= 1024) {
            for (int i = 256; i < 512; i += 32) x[(size_t)i] = 1.25f;  // one lane per quarter: sparse quarter masks stay partial
            for (int i = 512; i < 800; ++i) x[(size_t)i] = 0.0f;
        }
        all.push_back(x);
    }
    {
        std::vector<float> x((size_t)K);
        for (float& v : x) v = uni(rng) < 0.7f ? 0.0f : dense(rng);
        all.push_back(x);
    }
    all.push_back(std::vector<float>((size_t)K, 0.0f));
    all.push_back(std::vector<float>((size_t)K, -0.0f));
    {
        // ~40% whole zero 32-blocks plus partial zero quarters inside the rest (AVX-512 sparse threshold is >= 25%).
        std::vector<float> x((size_t)K);
        for (int b = 0; b < K; b += 32) {
            const int bi = b >> 5;
            if ((bi % 5) < 2) {
                for (int i = 0; i < 32; ++i) x[(size_t)(b + i)] = 0.0f;
            } else {
                for (int i = 0; i < 32; ++i)
                    x[(size_t)(b + i)] = uni(rng) < 0.5f ? 0.0f : (0.01f + uni(rng) * 4.0f);
            }
        }
        all.push_back(x);
    }
    return all;
}

int g_fails = 0;

void report_mismatch(const char* what, int code, int K, int r0, int row, int xi, float got, float ref) {
    std::fprintf(stderr, "FAIL %s code=%d K=%d x=%d r0=%d row=%d: got %.9g (0x%08x) ref %.9g (0x%08x)\n", what, code, K, xi, r0, row,
                 got, bits_of(got), ref, bits_of(ref));
    ++g_fails;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

void check_rows_avx2(const Tables& T, int code, int K, int rows, const uint8_t* base, const std::vector<std::vector<float>>& xs,
                     const std::vector<int>& r0s, const std::vector<int>& nr) {
    for (int xi = 0; xi < (int)xs.size(); ++xi) {
        for (size_t ri = 0; ri < r0s.size(); ++ri) {
            const int r0 = r0s[ri], nrows = nr[ri];
            std::vector<float> got((size_t)nrows), ref((size_t)nrows), sc((size_t)nrows);
            ncx::cpux::rows_dot_avx2(T, code, base, rows, K, r0, nrows, xs[(size_t)xi].data(), got.data());
            oldref::rows_dot_dense(T, code, base, rows, K, r0, nrows, xs[(size_t)xi].data(), ref.data());
            ncx::cpux::rows_dot_scalar(T, code, base, rows, K, r0, nrows, xs[(size_t)xi].data(), sc.data());
            for (int i = 0; i < nrows; ++i)
                if (!same_bits(got[(size_t)i], ref[(size_t)i]))
                    report_mismatch("avx2-vs-old-dense", code, K, r0, i, xi, got[(size_t)i], ref[(size_t)i]);
            const double err = rel_l2(got, sc);
            if (!(err < 2e-4)) {
                std::fprintf(stderr, "FAIL avx2-vs-scalar code=%d K=%d x=%d r0=%d rel_l2=%.3e\n", code, K, xi, r0, err);
                ++g_fails;
            }
            for (float v : got) if (!std::isfinite(v)) { std::fprintf(stderr, "FAIL non-finite output code=%d K=%d\n", code, K); ++g_fails; break; }
        }
    }
    // grouped path sanity (unchanged, different summation order): close to scalar
    if (rows >= 4) {
        for (int M : {2, 3, 4}) {
            const int nrows = 3;
            std::vector<const float*> xp((size_t)M);
            std::vector<std::vector<float>> xb((size_t)M, xs[0]);
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < K; ++i) xb[(size_t)m][(size_t)i] += 0.01f * (float)(m + 1);
                xp[(size_t)m] = xb[(size_t)m].data();
            }
            std::vector<std::vector<float>> outs((size_t)M, std::vector<float>((size_t)nrows));
            std::vector<float*> op((size_t)M);
            for (int m = 0; m < M; ++m) op[(size_t)m] = outs[(size_t)m].data();
            ncx::cpux::rows_dot_m_avx2(T, code, base, rows, K, 0, nrows, xp.data(), M, op.data());
            for (int m = 0; m < M; ++m) {
                std::vector<float> sc((size_t)nrows);
                ncx::cpux::rows_dot_scalar(T, code, base, rows, K, 0, nrows, xb[(size_t)m].data(), sc.data());
                const double err = rel_l2(outs[(size_t)m], sc);
                if (!(err < 2e-4)) { std::fprintf(stderr, "FAIL grouped code=%d K=%d M=%d rel_l2=%.3e\n", code, K, M, err); ++g_fails; }
            }
        }
    }
}

void check_rows_avx512(const Tables& T, int K, int rows, const uint8_t* base, const std::vector<std::vector<float>>& xs,
                       const std::vector<int>& r0s, const std::vector<int>& nr) {
    for (int xi = 0; xi < (int)xs.size(); ++xi) {
        for (size_t ri = 0; ri < r0s.size(); ++ri) {
            const int r0 = r0s[ri], nrows = nr[ri];
            std::vector<float> got((size_t)nrows), ref((size_t)nrows);
            ncx::cpux::rows_dot_avx512(T, DC_MX, base, rows, K, r0, nrows, xs[(size_t)xi].data(), got.data());
            oldref::rows_dot_dense512(T, base, rows, K, r0, nrows, xs[(size_t)xi].data(), ref.data());
            for (int i = 0; i < nrows; ++i)
                if (!same_bits(got[(size_t)i], ref[(size_t)i]))
                    report_mismatch("avx512-vs-old-dense", DC_MX, K, r0, i, xi, got[(size_t)i], ref[(size_t)i]);
        }
    }
}

// End-to-end CPU expert check: mixed W1/W2 codec pairs, effective FWHT flags, scale blocks, zero blocks after
// ReLU^2. Every output float must match the previous dense-kernel composition bitwise.
void check_full_experts(const Tables& T, const uint8_t* e8p) {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dz(-1.5f, 1.5f);
    std::vector<float> z(768), y(768), x1, h(4096), yref(768);
    for (float& v : z) v = dz(rng);
    const int pairs[4][2] = {{DC_MX, DC_MX}, {DC_MX, DC_S3}, {DC_S3, DC_MX}, {DC_S3, DC_S3}};
    for (const auto& pr : pairs) {
        const int c1 = pr[0], c2 = pr[1];
        const std::vector<uint8_t> w1 = c1 == DC_MX ? make_mx(4096, 768, rng) : make_s3(4096, 768, rng);
        const std::vector<uint8_t> w2 = c2 == DC_MX ? make_mx(768, 4096, rng) : make_s3(768, 4096, rng);
        const size_t w2off = (w1.size() + 63u) & ~(size_t)63u;
        std::vector<uint8_t> slab(w2off + w2.size(), 0);
        std::memcpy(slab.data(), w1.data(), w1.size());
        std::memcpy(slab.data() + w2off, w2.data(), w2.size());
        for (int b = 0; b < 4; ++b) {
            // Effective flags: the engine clears the FWHT bit of every MXFP4 side.
            const uint16_t flags = (uint16_t)((c1 == DC_MX ? 0 : (b & 1)) | (c2 == DC_MX ? 0 : (b & 2)));
            x1 = z;
            if (flags & 1) for (int i = 0; i < 768; i += 128) oldref::post128(x1.data() + i, 2);
            oldref::rows_dot_dense(T, c1, slab.data(), 4096, 768, 0, 4096, x1.data(), h.data());
            const int pmode = 1 | ((flags & 2) ? 2 : 0);
            for (int i = 0; i < 4096; i += 128) oldref::post128(h.data() + i, pmode);
            oldref::rows_dot_dense(T, c2, slab.data() + w2off, 768, 4096, 0, 768, h.data(), yref.data());
            std::fill(y.begin(), y.end(), 0.0f);
            ncx::NcxCpuExpertPool pool(1, e8p);
            if (!pool.force_isa("avx2")) {
                std::fprintf(stderr, "FAIL test pool avx2 not selectable\n");
                ++g_fails;
                break;
            }
            ncx::NcxCpuExpertJob job;
            job.slab = slab.data();
            job.w2off = (uint32_t)w2off;
            job.c1 = (uint8_t)c1;
            job.c2 = (uint8_t)c2;
            job.flags = flags;
            job.z = z.data();
            job.zh = nullptr;
            job.y = y.data();
            pool.run(&job, 1);
            for (int i = 0; i < 768; ++i)
                if (!same_bits(y[(size_t)i], yref[(size_t)i])) {
                    std::fprintf(stderr, "FAIL full-expert c1=%d c2=%d flags=%d row=%d got=0x%08x ref=0x%08x\n", c1, c2, flags, i,
                                 bits_of(y[(size_t)i]), bits_of(yref[(size_t)i]));
                    ++g_fails;
                    break;
                }
        }
    }
    // Permanent regression test: DC_MX_R1D2 (headerless uint64_t 2-bit row-delta scales)
    // must match raw DC_MX bitwise on the full CPU expert path.
    {
        const std::vector<uint8_t> w1_raw = make_mx(4096, 768, rng);
        const std::vector<uint8_t> w2 = make_s3(768, 4096, rng);
        std::vector<uint8_t> w1_mx = w1_raw;
        const size_t data_b = 4096u * 384u;
        const size_t r1d2_b = 4096u * 8u;
        std::vector<uint8_t> w1_r1d2(data_b + r1d2_b, 0);
        std::memcpy(w1_r1d2.data(), w1_mx.data(), data_b);
        for (int r = 0; r < 4096; ++r) {
            const uint8_t base = (uint8_t)(122 + (r & 7));
            uint64_t w = base;
            for (int c = 0; c < 24; ++c) {
                const uint8_t d = (uint8_t)((r * 5 + c * 3) & 3);
                w1_mx[data_b + (size_t)r * 24 + c] = (uint8_t)(base + d);
                w |= ((uint64_t)d) << (8 + c * 2);
            }
            std::memcpy(w1_r1d2.data() + data_b + (size_t)r * 8, &w, 8);
        }
        const size_t w2off_mx = w1_mx.size();
        const size_t w2off_r1 = w1_r1d2.size();
        std::vector<uint8_t> slab_mx(w2off_mx + w2.size(), 0);
        std::vector<uint8_t> slab_r1(w2off_r1 + w2.size(), 0);
        std::memcpy(slab_mx.data(), w1_mx.data(), w1_mx.size());
        std::memcpy(slab_mx.data() + w2off_mx, w2.data(), w2.size());
        std::memcpy(slab_r1.data(), w1_r1d2.data(), w1_r1d2.size());
        std::memcpy(slab_r1.data() + w2off_r1, w2.data(), w2.size());
        std::vector<float> y_mx(768, 0.0f), y_r1(768, 0.0f);
        ncx::NcxCpuExpertPool pool(1, e8p);
        if (!pool.force_isa("avx2")) {
            std::fprintf(stderr, "FAIL r1d2 test pool avx2 not selectable\n");
            ++g_fails;
        } else {
            ncx::NcxCpuExpertJob jm{slab_mx.data(), (uint32_t)w2off_mx, (uint8_t)DC_MX, (uint8_t)DC_S3, 2, z.data(), nullptr, y_mx.data()};
            ncx::NcxCpuExpertJob jr{slab_r1.data(), (uint32_t)w2off_r1, (uint8_t)ncx::cpux::DC_MX_R1D2, (uint8_t)DC_S3, 2, z.data(), nullptr, y_r1.data()};
            pool.run(&jm, 1);
            pool.run(&jr, 1);
            for (int i = 0; i < 768; ++i)
                if (!same_bits(y_r1[(size_t)i], y_mx[(size_t)i])) {
                    std::fprintf(stderr, "FAIL full-expert DC_MX_R1D2 row=%d got=0x%08x ref=0x%08x\n", i,
                                 bits_of(y_r1[(size_t)i]), bits_of(y_mx[(size_t)i]));
                    ++g_fails;
                    break;
                }
        }
    }
    // Permanent regression test: {DC_MX_R1D2, DC_MX_W2_R1D2} vs {DC_MX, DC_MX} bitwise on the full CPU path,
    // including W2 R1D2 exceptions (n_exc > 0) and a preserved 255 scale byte.
    {
        const std::vector<uint8_t> w1_raw = make_mx(4096, 768, rng);
        const std::vector<uint8_t> w2_raw = make_mx(768, 4096, rng);
        std::vector<uint8_t> w1_mx = w1_raw;
        const size_t w1_data_b = 4096u * 384u, w1_sc_b = 4096u * 24u;
        std::vector<uint8_t> w1_r1d2(w1_data_b + 4096u * 8u, 0);
        std::memcpy(w1_r1d2.data(), w1_mx.data(), w1_data_b);
        for (int r = 0; r < 4096; ++r) {
            const uint8_t base = (uint8_t)(122 + (r & 7));
            uint64_t w = base;
            for (int c = 0; c < 24; ++c) {
                const uint8_t d = (uint8_t)((r * 5 + c * 3) & 3);
                w1_mx[w1_data_b + (size_t)r * 24 + c] = (uint8_t)(base + d);
                w |= ((uint64_t)d) << (8 + c * 2);
            }
            std::memcpy(w1_r1d2.data() + w1_data_b + (size_t)r * 8, &w, 8);
        }
        std::vector<uint8_t> w2_mx = w2_raw;
        const size_t w2_data_b = 768u * 2048u, w2_sc_b = 768u * 128u;
        std::vector<uint8_t> s2(w2_sc_b), bases(768), deltas(768u * 32u, 0);
        std::vector<uint32_t> exc;
        for (int r = 0; r < 768; ++r)
            for (int c = 0; c < 128; ++c) {
                int v = 120 + (r % 7) + ((r * 3 + c * 5) % 3);
                if ((r % 32) == 0 && (c % 16) == 0) v = 245;
                if (r == 767 && c == 127) v = 255;
                s2[(size_t)r * 128 + c] = (uint8_t)v;
            }
        std::memcpy(w2_mx.data() + w2_data_b, s2.data(), w2_sc_b);
        for (int r = 0; r < 768; ++r) {
            uint8_t lo = 255;
            for (int c = 0; c < 128; ++c) lo = std::min(lo, s2[(size_t)r * 128 + c]);
            bases[(size_t)r] = lo;
            uint8_t codes[128];
            for (int c = 0; c < 128; ++c) {
                const uint8_t s = s2[(size_t)r * 128 + c];
                const int d = (int)s - (int)lo;
                if (d > 2) {
                    codes[c] = 3;
                    exc.push_back((((uint32_t)r * 128u + (uint32_t)c) << 8) | s);
                } else codes[c] = (uint8_t)d;
            }
            for (int b = 0; b < 32; ++b) {
                const uint8_t* q = codes + 4 * b;
                deltas[(size_t)r * 32 + b] = (uint8_t)(q[0] | (q[1] << 2) | (q[2] << 4) | (q[3] << 6));
            }
        }
        const uint32_t n_exc = (uint32_t)exc.size();
        const size_t fixed = 4u + 768u + 768u * 32u;
        std::vector<uint8_t> blob(fixed + 4u * n_exc);
        std::memcpy(blob.data(), &n_exc, 4);
        std::memcpy(blob.data() + 4, bases.data(), 768);
        std::memcpy(blob.data() + 4 + 768, deltas.data(), deltas.size());
        std::memcpy(blob.data() + fixed, exc.data(), (size_t)n_exc * 4);
        const size_t w2off_mx = w1_mx.size();
        const size_t w2off_r1 = w1_r1d2.size();
        std::vector<uint8_t> slab_mx(w2off_mx + w2_mx.size(), 0);
        std::vector<uint8_t> slab_r1(w2off_r1 + w2_data_b + blob.size(), 0);
        std::memcpy(slab_mx.data(), w1_mx.data(), w1_mx.size());
        std::memcpy(slab_mx.data() + w2off_mx, w2_mx.data(), w2_mx.size());
        std::memcpy(slab_r1.data(), w1_r1d2.data(), w1_r1d2.size());
        std::memcpy(slab_r1.data() + w2off_r1, w2_mx.data(), w2_data_b);
        std::memcpy(slab_r1.data() + w2off_r1 + w2_data_b, blob.data(), blob.size());
        std::vector<float> y_mx(768, 0.0f), y_r1(768, 0.0f);
        ncx::NcxCpuExpertPool pool(1, e8p);
        if (!pool.force_isa("avx2")) {
            std::fprintf(stderr, "FAIL w2 r1d2 test pool avx2 not selectable\n");
            ++g_fails;
        } else {
            ncx::NcxCpuExpertJob jm{slab_mx.data(), (uint32_t)w2off_mx, (uint8_t)DC_MX, (uint8_t)DC_MX, 0, z.data(), nullptr, y_mx.data()};
            ncx::NcxCpuExpertJob jr{slab_r1.data(), (uint32_t)w2off_r1, (uint8_t)ncx::cpux::DC_MX_R1D2,
                                    (uint8_t)ncx::cpux::DC_MX_W2_R1D2, 0, z.data(), nullptr, y_r1.data()};
            pool.run(&jm, 1);
            pool.run(&jr, 1);
            for (int i = 0; i < 768; ++i)
                if (!same_bits(y_r1[(size_t)i], y_mx[(size_t)i])) {
                    std::fprintf(stderr, "FAIL full-expert DC_MX_W2_R1D2 n_exc=%u row=%d got=0x%08x ref=0x%08x\n", n_exc, i,
                                 bits_of(y_r1[(size_t)i]), bits_of(y_mx[(size_t)i]));
                    ++g_fails;
                    break;
                }
        }
    }
}

void check_post128() {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> d(-30.0f, 30.0f);
    std::vector<std::vector<float>> hs;
    for (int k = 0; k < 4; ++k) {
        std::vector<float> h(128);
        for (float& v : h) v = d(rng);
        hs.push_back(h);
    }
    hs.push_back(std::vector<float>(128, 0.0f));
    hs.push_back(std::vector<float>(128, -0.0f));
    hs.push_back(std::vector<float>(128, -3.5f));
    {
        std::vector<float> h(128);
        for (int i = 0; i < 128; ++i) h[(size_t)i] = (i % 3 == 0) ? 0.0f : ((i % 3 == 1) ? -1.0f : 0.25f * (float)i);
        hs.push_back(h);
    }
    for (int mode : {1, 2, 3}) {
        for (int hi = 0; hi < (int)hs.size(); ++hi) {
            std::vector<float> got = hs[(size_t)hi], ref = hs[(size_t)hi];
            ncx::cpux::post128_avx2(got.data(), mode);
            oldref::post128(ref.data(), mode);
            for (int i = 0; i < 128; ++i)
                if (!same_bits(got[(size_t)i], ref[(size_t)i])) {
                    std::fprintf(stderr, "FAIL post128 mode=%d vec=%d i=%d got=0x%08x ref=0x%08x\n", mode, hi, i,
                                 bits_of(got[(size_t)i]), bits_of(ref[(size_t)i]));
                    ++g_fails;
                }
        }
    }
}

double median_ms(std::vector<double>& ts) {
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

void bench_avx2(const Tables& T) {
    if (!have_avx2()) return;
    auto bench = [&](const char* label, int code, int rows, int K, const uint8_t* baseX, const float* x) {
        std::vector<float> out((size_t)rows);
        const int iters = 80;
        for (int w = 0; w < 5; ++w) {
            oldref::rows_dot_dense(T, code, baseX, rows, K, 0, rows, x, out.data());
            ncx::cpux::rows_dot_avx2(T, code, baseX, rows, K, 0, rows, x, out.data());
        }
        std::vector<double> to, tn;
        volatile double sink = 0;
        for (int rep = 0; rep < iters; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            oldref::rows_dot_dense(T, code, baseX, rows, K, 0, rows, x, out.data());
            auto t1 = std::chrono::steady_clock::now();
            ncx::cpux::rows_dot_avx2(T, code, baseX, rows, K, 0, rows, x, out.data());
            auto t2 = std::chrono::steady_clock::now();
            to.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            tn.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            sink += (double)out[0] + (double)out[(size_t)rows - 1];
        }
        (void)sink;
        const double mo = median_ms(to), mn = median_ms(tn);
        std::printf("[bench] %-26s old %7.3f ms  new %7.3f ms  x%.2f\n", label, mo, mn, mo / std::max(1e-9, mn));
    };

    std::mt19937 rng(99);
    const int K2 = 4096, K1 = 768;
    auto mxW2 = make_mx(768, K2, rng), mxW1 = make_mx(4096, K1, rng);
    auto s3W2 = make_s3(768, K2, rng), s3W1 = make_s3(4096, K1, rng);
    auto xs2 = make_xs(K2, rng), xs1 = make_xs(K1, rng);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<float> sparse85(K2), sparse91(K2);
    for (int i = 0; i < K2; ++i) {
        sparse85[(size_t)i] = uni(rng) < 0.856f ? 0.0f : (0.01f + uni(rng) * 4.0f);
        sparse91[(size_t)i] = uni(rng) < 0.91f ? 0.0f : (0.01f + uni(rng) * 4.0f);
    }
    const std::vector<float>& dense2 = xs2[0];
    const std::vector<float>& dense1 = xs1[0];

    bench("MX  W2 768x4096 sp85.6%", DC_MX, 768, K2, mxW2.data(), sparse85.data());
    bench("MX  W2 768x4096 sp91%", DC_MX, 768, K2, mxW2.data(), sparse91.data());
    bench("MX  W2 768x4096 dense", DC_MX, 768, K2, mxW2.data(), dense2.data());
    bench("MX  W1 4096x768 dense", DC_MX, 4096, K1, mxW1.data(), dense1.data());
    bench("S3  W2 768x4096 dense", DC_S3, 768, K2, s3W2.data(), dense2.data());
    bench("S3  W2 768x4096 sp85.6%", DC_S3, 768, K2, s3W2.data(), sparse85.data());
    bench("S3  W1 4096x768 dense", DC_S3, 4096, K1, s3W1.data(), dense1.data());
}

// S3_K activation sparsity diagnostics: direct ReLU^2 output vs the same vector after normalised FWHT128.
void report_s3_sparsity() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const int K = 4096;
    std::vector<float> a((size_t)K);
    for (float& v : a) v = uni(rng) < 0.856f ? 0.0f : (0.01f + uni(rng) * 4.0f);
    auto count_zero = [&](const std::vector<float>& x, int group) {
        int zero_groups = 0, groups = 0;
        for (int i = 0; i < K; i += group) {
            bool z = true;
            for (int j = 0; j < group && i + j < K; ++j)
                if (x[(size_t)(i + j)] != 0.0f) { z = false; break; }
            zero_groups += z ? 1 : 0;
            ++groups;
        }
        return 100.0 * (double)zero_groups / (double)groups;
    };
    const double direct32 = count_zero(a, 32), direct8 = count_zero(a, 8);
    std::vector<float> h = a;
    for (int b = 0; b < K; b += 128) {
        float* s = h.data() + b;
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += 2 * len)
                for (int j = i; j < i + len; ++j) {
                    const float u = s[j], v = s[j + len];
                    s[j] = u + v;
                    s[j + len] = u - v;
                }
        for (int i = 0; i < 128; ++i) s[i] *= 0.08838834764831845f;
    }
    const double fwht32 = count_zero(h, 32), fwht8 = count_zero(h, 8);
    std::printf("[s3-sparsity] direct a: zero 32-blocks %.1f%%, zero 8-groups %.1f%%; after FWHT128: zero 32-blocks %.1f%%, zero 8-groups %.1f%%\n",
                direct32, direct8, fwht32, fwht8);
}

}  // namespace

int main() {
    std::mt19937 rng(1234567u);
    uint8_t e8p[2048];
    make_e8p(e8p, rng);
    Tables T;
    T.build(e8p);

    const std::vector<int> r0s = {0, 0, 1, 0, 2};
    const std::vector<int> nrs = {1, 2, 2, 5, 3};
    const int rows = 5;

    if (have_avx2()) {
        for (int K : {768, 4096}) {
            const auto xs = make_xs(K, rng);
            for (int code : {DC_MX, DC_S3}) {
                const auto base = code == DC_MX ? make_mx(rows, K, rng) : make_s3(rows, K, rng);
                check_rows_avx2(T, code, K, rows, base.data(), xs, r0s, nrs);
            }
        }
        // K > 8192: MX keeps the previous dense AVX2 row kernel (bit-exact with old dense).
        {
            const int K = 8256, r = 3;
            const auto base = make_mx(r, K, rng);
            const auto xs = make_xs(K, rng);
            std::vector<float> got((size_t)r), ref((size_t)r);
            for (int xi = 0; xi < (int)xs.size(); ++xi) {
                for (int r0 = 0; r0 < r; ++r0) {
                    const int nr = r - r0;
                    ncx::cpux::rows_dot_avx2(T, DC_MX, base.data(), r, K, r0, nr, xs[(size_t)xi].data(), got.data());
                    oldref::rows_dot_dense(T, DC_MX, base.data(), r, K, r0, nr, xs[(size_t)xi].data(), ref.data());
                    for (int i = 0; i < nr; ++i)
                        if (!same_bits(got[(size_t)i], ref[(size_t)i])) {
                            std::fprintf(stderr, "FAIL MX K>8192 dense fallback x=%d r0=%d row=%d\n", xi, r0, i);
                            ++g_fails;
                        }
                }
            }
        }
        check_post128();
        check_full_experts(T, e8p);
    } else {
        std::printf("[skip] AVX2 not available\n");
    }

    if (have_avx512()) {
        for (int K : {768, 4096}) {
            const auto base = make_mx(rows, K, rng);
            const auto xs = make_xs(K, rng);
            check_rows_avx512(T, K, rows, base.data(), xs, r0s, nrs);
        }
    } else {
        std::printf("[skip] AVX-512 not available on this CPU; AVX-512 kernel compiled, runtime diff pending on AVX-512 host\n");
    }

    report_s3_sparsity();
    if (have_avx2()) bench_avx2(T);

    if (g_fails) {
        std::printf("FAIL: ncx_cpu_expert_diff_test (%d mismatches)\n", g_fails);
        return 1;
    }
    std::printf("PASS: ncx_cpu_expert_diff_test (bit-exact vs previous dense kernels)\n");
    return 0;
}
#endif
