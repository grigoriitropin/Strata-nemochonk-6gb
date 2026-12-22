// Stage 3.3 original-safetensors runner kernels:
//  - exact FP8 E4M3 block-32 fake-quant weight transform matching nc_engine.cu
//    (apply_qscale_if_present: e4m3fn_roundtrip(w / scale) * scale, then BF16 round)
//  - exact MXFP4 U8 + UE8M0 decode matching original expert tensors / s3_codecs.py
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// Exact copy of nc_engine.cu::host_e4m3fn_roundtrip
static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

// Applies block-32 E4M3 fake quant to BF16 weights, rounds result to BF16 (as the
// engine stores into bf16 weights) and emits the exact float32 values of those bits.
void apply_qscale_bf16_f32(const uint16_t* w, const float* scales, int rows, int cols, float* out) {
    const int nblk = cols >> 5;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t)r * (size_t)cols;
        const float* sr = scales + (size_t)r * (size_t)nblk;
        float* orow = out + (size_t)r * (size_t)cols;
        for (int b = 0; b < nblk; ++b) {
            const float s = sr[b];
            float* od = orow + (size_t)b * 32u;
            if (s <= 0.0f) {
                for (int j = 0; j < 32; ++j) od[j] = 0.0f;
                continue;
            }
            const float inv_s = 1.0f / s;
            const uint16_t* ws = wr + (size_t)b * 32u;
            for (int j = 0; j < 32; ++j) {
                float wf = bf16_u16_to_f32(ws[j]);
                float q = host_e4m3fn_roundtrip(wf * inv_s) * s;
                uint16_t bf = f32_to_bf16_rne(q);
                od[j] = bf16_u16_to_f32(bf);
            }
        }
    }
}

// Decodes packed MXFP4 [rows, cols] (U8 E2M1 nibbles, low nibble even col) with
// UE8M0 scales per 32 columns, byte 255 -> scale 0.0 (matches s3_codecs.py).
void decode_mxfp4_f32(const uint8_t* wbytes, const uint8_t* sbytes, int rows, int cols, float* out) {
    const int nb = cols >> 5;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* w = wbytes + (size_t)r * (size_t)(cols >> 1);
        const uint8_t* s = sbytes + (size_t)r * (size_t)nb;
        float* o = out + (size_t)r * (size_t)cols;
        for (int b = 0; b < nb; ++b) {
            const uint8_t sb = s[b];
            const float sc = (sb == 255u) ? 0.0f : ldexpf(1.0f, (int)sb - 127);
            const uint8_t* wb = w + (size_t)b * 16u;
            float* ob = o + (size_t)b * 32u;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = wb[j];
                ob[2 * j + 0] = kE2M1[byte & 15u] * sc;
                ob[2 * j + 1] = kE2M1[byte >> 4] * sc;
            }
        }
    }
}

// GDP causal conv1d (k=4) + SiLU + BF16 output round, state starts zero at t=0.
// x: [T, C] BF16-valued f32; conv_w: [C, 4] BF16-valued f32; out: [T, C] BF16-valued f32.
void gdp_conv_silu_block(const float* x, const float* conv_w, int T, int C, float* out) {
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < C; ++c) {
        const float w0 = conv_w[(size_t)c * 4u + 0u];
        const float w1 = conv_w[(size_t)c * 4u + 1u];
        const float w2 = conv_w[(size_t)c * 4u + 2u];
        const float w3 = conv_w[(size_t)c * 4u + 3u];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float xv = x[(size_t)t * (size_t)C + (size_t)c];
            const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xv * w3)));
            const float sil = y / (1.0f + expf(-y));
            out[(size_t)t * (size_t)C + (size_t)c] = bf16_u16_to_f32(f32_to_bf16_rne(sil));
            s0 = s1;
            s1 = s2;
            s2 = xv;
        }
    }
}

// GDP Householder-3 gated delta-product recurrence for one independent block.
// q: [T, H, dk] BF16-valued f32; k: [T, H, n_hh, dk]; v: [T, H, n_hh, dv]
// decay: [T, H]; beta: [T, H, n_hh]; A_log/dt_bias: [H]
// out: [T, H, dv] BF16-valued f32. State starts zero.
void gdp_recurrence_block(const float* q, const float* k, const float* v,
                          const float* decay, const float* beta,
                          const float* A_log, const float* dt_bias,
                          int T, int H, int n_hh, int dk, int dv,
                          float decay_lower_bound, float* out) {
    const float q_scale = 1.0f / sqrtf((float)dk);
    #pragma omp parallel for schedule(static, 1)
    for (int h = 0; h < H; ++h) {
        float* S = (float*)calloc((size_t)dv * (size_t)dk, sizeof(float));
        if (!S) continue;
        float* khat = (float*)malloc((size_t)dk * sizeof(float));
        float* qhat = (float*)malloc((size_t)dk * sizeof(float));
        if (!khat || !qhat) {
            free(S); free(khat); free(qhat);
            continue;
        }
        const float neg_exp_a = -expf(A_log[h]);
        const float bias_h = dt_bias[h];
        for (int t = 0; t < T; ++t) {
            const float d_in = decay[(size_t)t * (size_t)H + (size_t)h] + bias_h;
            const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
            const float g_log = fmaxf(neg_exp_a * sp, decay_lower_bound);
            const float df = expf(g_log);
            #pragma omp simd
            for (int i = 0; i < dv * dk; ++i) S[i] *= df;

            for (int hh = 0; hh < n_hh; ++hh) {
                const size_t kh_base = (((size_t)t * (size_t)H + (size_t)h) * (size_t)n_hh + (size_t)hh);
                const float* kp = k + kh_base * (size_t)dk;
                const float* vp = v + kh_base * (size_t)dv;
                float ksq = 0.0f;
                #pragma omp simd reduction(+:ksq)
                for (int i = 0; i < dk; ++i) ksq += kp[i] * kp[i];
                const float kinv = 1.0f / sqrtf(ksq + 1e-6f);
                #pragma omp simd
                for (int i = 0; i < dk; ++i) khat[i] = kp[i] * kinv;
                const float braw = beta[kh_base];
                const float bf = 1.0f / (1.0f + expf(-braw));
                for (int r = 0; r < dv; ++r) {
                    float* sr = S + (size_t)r * (size_t)dk;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int i = 0; i < dk; ++i) dot += sr[i] * khat[i];
                    const float delta = (vp[r] - dot) * bf;
                    #pragma omp simd
                    for (int i = 0; i < dk; ++i) sr[i] += delta * khat[i];
                }
            }

            const float* qp = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)dk;
            float qsq = 0.0f;
            #pragma omp simd reduction(+:qsq)
            for (int i = 0; i < dk; ++i) qsq += qp[i] * qp[i];
            const float qinv = (1.0f / sqrtf(qsq + 1e-6f)) * q_scale;
            #pragma omp simd
            for (int i = 0; i < dk; ++i) qhat[i] = qp[i] * qinv;
            float* op = out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)dv;
            for (int r = 0; r < dv; ++r) {
                const float* sr = S + (size_t)r * (size_t)dk;
                float o = 0.0f;
                #pragma omp simd reduction(+:o)
                for (int i = 0; i < dk; ++i) o += sr[i] * qhat[i];
                op[r] = bf16_u16_to_f32(f32_to_bf16_rne(o));
            }
        }
        free(S);
        free(khat);
        free(qhat);
    }
}
