// speedplus_quant.c — Fast OpenMP C quantization accelerator for Stage 3.2 Speed+ converter.
// Exact bit-for-bit parity with ncx_codec.cuh and tools/quant/s3_codecs.py.
// Compile: cc -O3 -fopenmp -mavx2 -march=native -shared -fPIC speedplus_quant.c -lm -o speedplus_quant.so
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(127 - 14 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t s = (bits >> 16) & 0x8000u;
    uint32_t au = bits & 0x7FFFFFFFu;
    if (au >= 0x477FE000u) return (uint16_t)(s | 0x7BFFu);  // clamp to max finite half
    if (au < 0x38800000u) {
        // subnormal / underflow
        if (au < 0x33000000u) return (uint16_t)s;
        int e = (int)(au >> 23) - 127;
        uint32_t mant = (au & 0x7FFFFFu) | 0x800000u;
        int shift = -14 - e + 13;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1u)) != 0;
        uint32_t hm = mant >> shift;
        if ((mant & round_bit) && (sticky || (hm & 1u))) ++hm;
        return (uint16_t)(s | hm);
    }
    uint32_t e = ((au >> 23) - 112u) << 10;
    uint32_t mant = au & 0x7FFFFFu;
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) { hm = 0; e += 0x400u; }
    }
    if (e >= 0x7C00u) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | e | hm);
}

static inline int bits_sb_bytes(int bits) {
    switch (bits) {
        case 3: return 102;
        case 4: return 134;
        case 5: return 166;
        case 6: return 198;
        case 8: return 262;
        default: return 0;
    }
}

static inline void bits_cfg(int bits, int* qmax, float* half, int* is_signed) {
    if (bits == 3) { *qmax = 7; *half = 3.5f; *is_signed = 0; }
    else if (bits == 4) { *qmax = 15; *half = 7.5f; *is_signed = 0; }
    else if (bits == 5) { *qmax = 31; *half = 15.5f; *is_signed = 0; }
    else if (bits == 6) { *qmax = 63; *half = 31.5f; *is_signed = 0; }
    else { *qmax = 127; *half = 127.0f; *is_signed = 1; }
}

// Strict lossless r1_d2_u64 packer for W1 MXFP4 scales [rows, 24].
// Returns 0 on success, -1 if any scale == 255 or any row span > 3 (ZERO silent clipping!).
int pack_mxfp4_r1d2_u64(const uint8_t* scales, int rows, uint64_t* out) {
    for (int r = 0; r < rows; ++r) {
        const uint8_t* s = scales + (size_t)r * 24;
        uint8_t lo = 255, hi = 0;
        for (int c = 0; c < 24; ++c) {
            uint8_t v = s[c];
            if (v == 255) return -1;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if ((int)hi - (int)lo > 3) return -1;
        uint64_t w = (uint64_t)lo;
        for (int c = 0; c < 24; ++c) {
            w |= ((uint64_t)(s[c] - lo)) << (8 + c * 2);
        }
        out[r] = w;
    }
    return 0;
}

void decode_mxfp4_f32(const uint8_t* wbytes, const uint8_t* sbytes, int rows, int cols, float* out) {
    const int nb = cols >> 5;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint8_t* w = wbytes + (size_t)r * (size_t)(cols >> 1);
        const uint8_t* s = sbytes + (size_t)r * (size_t)nb;
        float* o = out + (size_t)r * (size_t)cols;
        for (int b = 0; b < nb; ++b) {
            const uint8_t sb = s[b];
            const float sc = (sb == 255) ? 0.0f : ldexpf(1.0f, (int)sb - 127);
            const uint8_t* wb = w + (size_t)b * 16;
            float* ob = o + (size_t)b * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = wb[j];
                ob[2 * j + 0] = kE2M1[byte & 15u] * sc;
                ob[2 * j + 1] = kE2M1[byte >> 4] * sc;
            }
        }
    }
}

void fwht128_rows_inplace(float* W, int rows, int cols) {
    const int nb = cols >> 7;
    const float inv = 0.08838834764831845f;  // 1 / sqrt(128)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float* rp = W + (size_t)r * (size_t)cols;
        for (int b = 0; b < nb; ++b) {
            float* s = rp + (size_t)b * 128;
            for (int h = 1; h < 128; h <<= 1) {
                for (int i = 0; i < 128; i += 2 * h) {
                    for (int j = i; j < i + h; ++j) {
                        float a = s[j], c = s[j + h];
                        s[j] = a + c;
                        s[j + h] = a - c;
                    }
                }
            }
            for (int j = 0; j < 128; ++j) s[j] *= inv;
        }
    }
}

static inline int quant_one(float v, float inv, float half, int qmax, int is_signed) {
    if (is_signed) {
        int q = (int)nearbyintf(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        return q;
    }
    int q = (int)floorf(v * inv + half + 0.5f);
    if (q < 0) q = 0;
    if (q > qmax) q = qmax;
    return q;
}

static inline float deq_one(int q, float eff, float half, int is_signed) {
    return is_signed ? ((float)q * eff) : (((float)q - half) * eff);
}

static inline void pack_sb(uint8_t* sb, int bits, uint16_t d16, const uint8_t u[4], const int q[256]) {
    sb[0] = (uint8_t)(d16 & 0xFFu);
    sb[1] = (uint8_t)(d16 >> 8);
    sb[2] = u[0]; sb[3] = u[1]; sb[4] = u[2]; sb[5] = u[3];
    if (bits == 3) {
        memset(sb + 6, 0, 96);
        for (int t = 0; t < 256; ++t) {
            int v = q[t];
            sb[6 + (t >> 2)] |= (uint8_t)((v & 3) << (2 * (t & 3)));
            if (v & 4) sb[70 + (t >> 3)] |= (uint8_t)(1u << (t & 7));
        }
    } else if (bits == 4) {
        memset(sb + 6, 0, 128);
        for (int t = 0; t < 256; ++t) {
            sb[6 + (t >> 1)] |= (uint8_t)((q[t] & 15) << (4 * (t & 1)));
        }
    } else if (bits == 5) {
        memset(sb + 6, 0, 160);
        for (int t = 0; t < 256; ++t) {
            int v = q[t];
            sb[6 + (t >> 1)] |= (uint8_t)((v & 15) << (4 * (t & 1)));
            if (v & 16) sb[134 + (t >> 3)] |= (uint8_t)(1u << (t & 7));
        }
    } else if (bits == 6) {
        memset(sb + 6, 0, 192);
        for (int t = 0; t < 256; ++t) {
            int v = q[t];
            sb[6 + (t >> 1)] |= (uint8_t)((v & 15) << (4 * (t & 1)));
            sb[134 + (t >> 2)] |= (uint8_t)(((v >> 4) & 3) << (2 * (t & 3)));
        }
    } else if (bits == 8) {
        for (int t = 0; t < 256; ++t) sb[6 + t] = (uint8_t)(int8_t)q[t];
    }
}

// Quantize & pack [rows, cols] row-major float32 matrix W (already FWHT128-rotated if desired)
// into exact .strata S*_K wire bytes.
// mode: 0 = clip (unweighted), 1 = iw (weighted by ex2), 2 = iw_clip_rank1 (ex2 + mu + sweeps + damping)
// Returns 0 on success, -1 on invalid params.
int quantize_pack_sk(const float* W, int rows, int cols, int bits, int mode,
                     const float* ex2, const float* mu,
                     int rank1_sweeps, float damping,
                     uint8_t* out_bytes) {
    const int sbb = bits_sb_bytes(bits);
    if (!sbb || (cols % 256) != 0) return -1;
    if ((mode == 1 || mode == 2) && !ex2) return -1;
    if (mode == 2 && !mu) return -1;

    int qmax = 0, is_signed = 0;
    float half = 0.0f;
    bits_cfg(bits, &qmax, &half, &is_signed);

    const int nsb_row = cols >> 8;
    const int n_ratios = (bits <= 4) ? 27 : 21;
    const float r_lo = (bits <= 4) ? 0.56f : 0.76f;
    const float r_hi = (bits <= 4) ? 1.08f : 1.16f;
    float ratios[32];
    for (int i = 0; i < n_ratios; ++i) {
        ratios[i] = r_lo + (r_hi - r_lo) * ((float)i / (float)(n_ratios - 1));
    }

    // Precompute diagonal variance for rank-1 mode: d_j = max(ex2 - mu^2, 0) + damping * ex2
    float* diag = NULL;
    if (mode == 2) {
        diag = (float*)malloc((size_t)cols * sizeof(float));
        if (!diag) return -1;
        for (int c = 0; c < cols; ++c) {
            float e = ex2[c] > 0.0f ? ex2[c] : 0.0f;
            float m = mu[c];
            float v = e - m * m;
            if (v < 0.0f) v = 0.0f;
            diag[c] = v + damping * e;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* wr = W + (size_t)r * (size_t)cols;
        uint8_t* ro = out_bytes + (size_t)r * (size_t)nsb_row * (size_t)sbb;

        // Per-row buffers for rank-1 polish
        int* row_q = (mode == 2) ? (int*)malloc((size_t)cols * sizeof(int)) : NULL;
        float* row_eff = (mode == 2) ? (float*)malloc((size_t)nsb_row * 4 * sizeof(float)) : NULL;
        uint16_t* row_d16 = (mode == 2) ? (uint16_t*)malloc((size_t)nsb_row * sizeof(uint16_t)) : NULL;
        uint8_t* row_u = (mode == 2) ? (uint8_t*)malloc((size_t)nsb_row * 4) : NULL;

        for (int sbi = 0; sbi < nsb_row; ++sbi) {
            const float* wsb = wr + (size_t)sbi * 256;
            float sstar[4];
            for (int g = 0; g < 4; ++g) {
                const float* wg = wsb + g * 64;
                const float* wt = (mode == 1 || mode == 2) ? (ex2 + (size_t)sbi * 256 + g * 64) : NULL;
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    float a = fabsf(wg[i]);
                    if (a > amax) amax = a;
                }
                if (amax <= 0.0f) { sstar[g] = 0.0f; continue; }

                float errs[32];
                int bestk = 0;
                float best_err = 1e38f;
                for (int ki = 0; ki < n_ratios; ++ki) {
                    float eff = amax * ratios[ki] / half;
                    float inv = 1.0f / eff;
                    float err = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        int q = quant_one(wg[i], inv, half, qmax, is_signed);
                        float d = wg[i] - deq_one(q, eff, half, is_signed);
                        float wv = wt ? (wt[i] > 0.0f ? wt[i] : 0.0f) : 1.0f;
                        err += d * d * wv;
                    }
                    errs[ki] = err;
                    if (err < best_err) { best_err = err; bestk = ki; }
                }
                int kb = bestk;
                if (kb < 1) kb = 1;
                if (kb > n_ratios - 2) kb = n_ratios - 2;
                float e0 = errs[kb - 1], e1 = errs[kb], e2 = errs[kb + 1];
                float denom = e0 - 2.0f * e1 + e2;
                float delta = (denom > 1e-20f) ? 0.5f * (e0 - e2) / denom : 0.0f;
                if (delta < -1.0f) delta = -1.0f;
                if (delta > 1.0f) delta = 1.0f;
                float step = (r_hi - r_lo) / (float)(n_ratios - 1);
                float rstar = ratios[kb] + delta * step;
                if (rstar < r_lo) rstar = r_lo;
                if (rstar > r_hi) rstar = r_hi;
                sstar[g] = amax * rstar / half;
            }

            // FP16/u8 header refinement: D off in {-1, 0, +1}, u off in {-1, 0, +1}
            float smax = sstar[0];
            for (int g = 1; g < 4; ++g) if (sstar[g] > smax) smax = sstar[g];
            uint16_t d16_base = (smax > 0.0f) ? f32_to_f16(smax) : 0;

            float best_tot = 1e38f;
            uint16_t best_d16 = 0;
            uint8_t best_u[4] = {0, 0, 0, 0};
            float best_eff[4] = {0, 0, 0, 0};
            int best_q[256];
            memset(best_q, 0, sizeof(best_q));

            for (int off = -1; off <= 1; ++off) {
                int db = (smax > 0.0f) ? ((int)d16_base + off) : 0;
                if (db < 0) db = 0;
                if (db > 0x7BFF) db = 0x7BFF;
                float deff = f16_to_f32((uint16_t)db);
                float tot = 0.0f;
                uint8_t cur_u[4] = {0, 0, 0, 0};
                float cur_eff[4] = {0, 0, 0, 0};
                int cur_q[256];
                for (int g = 0; g < 4; ++g) {
                    const float* wg = wsb + g * 64;
                    const float* wt = (mode == 1 || mode == 2) ? (ex2 + (size_t)sbi * 256 + g * 64) : NULL;
                    if (sstar[g] <= 0.0f || deff <= 0.0f) {
                        cur_u[g] = 0; cur_eff[g] = 0.0f;
                        memset(cur_q + g * 64, 0, 64 * sizeof(int));
                        continue;
                    }
                    int u0 = (int)nearbyintf(sstar[g] / deff * 255.0f);
                    if (u0 < 1) u0 = 1;
                    if (u0 > 255) u0 = 255;
                    float g_best = 1e38f;
                    uint8_t gb_u = (uint8_t)u0;
                    float gb_eff = 0.0f;
                    int gb_q[64];
                    for (int du = -1; du <= 1; ++du) {
                        int uc = u0 + du;
                        if (uc < 0) uc = 0;
                        if (uc > 255) uc = 255;
                        float eff = deff * ((float)uc / 255.0f);
                        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                        float err = 0.0f;
                        int tq[64];
                        for (int i = 0; i < 64; ++i) {
                            int q = (eff > 0.0f) ? quant_one(wg[i], inv, half, qmax, is_signed) : 0;
                            tq[i] = q;
                            float d = wg[i] - deq_one(q, eff, half, is_signed);
                            float wv = wt ? (wt[i] > 0.0f ? wt[i] : 0.0f) : 1.0f;
                            err += d * d * wv;
                        }
                        if (err < g_best) {
                            g_best = err; gb_u = (uint8_t)uc; gb_eff = eff;
                            memcpy(gb_q, tq, sizeof(tq));
                        }
                    }
                    tot += g_best;
                    cur_u[g] = gb_u; cur_eff[g] = gb_eff;
                    memcpy(cur_q + g * 64, gb_q, sizeof(gb_q));
                }
                if (tot < best_tot) {
                    best_tot = tot; best_d16 = (uint16_t)db;
                    memcpy(best_u, cur_u, 4);
                    memcpy(best_eff, cur_eff, sizeof(best_eff));
                    memcpy(best_q, cur_q, sizeof(best_q));
                }
            }

            if (mode == 2) {
                row_d16[sbi] = best_d16;
                memcpy(row_u + sbi * 4, best_u, 4);
                memcpy(row_eff + sbi * 4, best_eff, 4 * sizeof(float));
                memcpy(row_q + (size_t)sbi * 256, best_q, 256 * sizeof(int));
            } else {
                pack_sb(ro + (size_t)sbi * (size_t)sbb, bits, best_d16, best_u, best_q);
            }
        }

        if (mode == 2) {
            // Exact rank-1 Hessian coordinate descent polish
            double b = 0.0;
            for (int j = 0; j < cols; ++j) {
                float eff = row_eff[j >> 6];
                double wq = (double)deq_one(row_q[j], eff, half, is_signed);
                b += (double)mu[j] * (wq - (double)wr[j]);
            }
            for (int sw = 0; sw < rank1_sweeps; ++sw) {
                for (int j = 0; j < cols; ++j) {
                    float eff = row_eff[j >> 6];
                    if (eff <= 0.0f) continue;
                    double dj = (double)diag[j];
                    double mj = (double)mu[j];
                    double denom = dj + mj * mj;
                    if (denom <= 1e-24) continue;
                    double w_old = (double)deq_one(row_q[j], eff, half, is_signed);
                    double b_wo = b - mj * (w_old - (double)wr[j]);
                    double w_tgt = (double)wr[j] - (mj * b_wo) / denom;
                    int q_new = quant_one((float)w_tgt, 1.0f / eff, half, qmax, is_signed);
                    if (q_new != row_q[j]) {
                        double w_new = (double)deq_one(q_new, eff, half, is_signed);
                        b = b_wo + mj * (w_new - (double)wr[j]);
                        row_q[j] = q_new;
                    }
                }
            }
            for (int sbi = 0; sbi < nsb_row; ++sbi) {
                pack_sb(ro + (size_t)sbi * (size_t)sbb, bits, row_d16[sbi], row_u + sbi * 4, row_q + (size_t)sbi * 256);
            }
            free(row_q); free(row_eff); free(row_d16); free(row_u);
        }
    }
    if (diag) free(diag);
    return 0;
}
