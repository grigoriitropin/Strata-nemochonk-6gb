// ncx_expert_gpu_diff_test.cu - differential test of the optimised grouped INT8 expert kernels
// (fused W1 epilogue + zero-I2F) against the original implementation, frozen below from
// ncx_expert_grouped_i8.inc at 049239afc. Runs both chains on the same inputs and requires
// bit-identical aq / as / y.
//   ncx_expert_gpu_diff_test <pack.strata>
// Real MXFP4 slabs of the pack; synthetic S3_K / E8P / mixed slabs; X16 on and off; FWHT on and off;
// zero, negative, extreme and NaN/Inf latents; per-expert token counts 0..65 (full and partial groups).
// The reference records the largest |hi| / |lo| mma accumulator it converts, which is the range
// that zero-I2F must represent exactly.
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace refimpl {

using ncx::ExpDesc;
using ncx::SbRaw;

// ---- frozen copy of the pre-optimisation helpers (ncx_kernels.cu, ncx_sm86_experts.cuh) ----
__device__ __forceinline__ void mma_s8_m16n8k32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}
__device__ __forceinline__ int mx4_i8(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        " prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        " or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d)
        : "r"(x));
    return (int)d;
}
template <bool X16>
__device__ __forceinline__ void quant128(const float (&v)[4], float& scale, uint32_t& wh, uint32_t& wl) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    constexpr float QMAX = X16 ? 32512.0f : 127.0f;
    scale = m > 0.f ? m * (1.0f / QMAX) : 1.0f;
    const float inv = m > 0.f ? QMAX / m : 0.f;
    wh = 0;
    wl = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-(int)QMAX, min((int)QMAX, q));
        if constexpr (X16) {
            const int hi = (q + 128) >> 8;
            const int lo = q - hi * 256;
            wh |= (uint32_t)(hi & 255) << (8 * i);
            wl |= (uint32_t)(lo & 255) << (8 * i);
        } else {
            wh |= (uint32_t)(q & 255) << (8 * i);
        }
    }
}
__device__ __forceinline__ void init_s3_lut(uint32_t* lut) {
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        uint32_t w = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = ((i >> (2 * k)) & 3) + 4 * ((i >> (8 + k)) & 1);
            w |= (uint32_t)((2 * q - 7) & 255) << (8 * k);
        }
        lut[i] = w;
    }
}
template <int C>
__device__ __forceinline__ void i8_dec(const SbRaw& r, const uint32_t* lut, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == ncx::DC_MX) {
        w0 = (uint32_t)mx4_i8(r.a);
        w1 = (uint32_t)mx4_i8(r.a >> 16);
    } else if constexpr (C == ncx::DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = ncx::neg_bytes(r.b, ncx::sign_mask4(sg & 0xFu));
        w1 = ncx::neg_bytes(r.c, ncx::sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = lut[(r.a & 0xFFu) | ((r.b & 0xFu) << 8)];
        w1 = lut[((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8)];
    }
}
template <int C>
__device__ __forceinline__ float i8_wscale(const SbRaw& r) {
    return C == ncx::DC_E8P ? r.eff : 0.5f * r.eff;
}

__device__ int g_max_ch = 0;  // largest accumulator the reference hands to the int->float conversion
__device__ int g_max_cl = 0;

template <int C, bool X16, int NT, bool REC>
__device__ __forceinline__ void i8_sb(const uint8_t* __restrict__ base, int rows, int K, int row0, int sbi, int g, int t, const uint32_t* lut,
                                      const uint8_t* e8p, const int8_t* xh, const int8_t* xl, int xs, int kloc, const float* xsc, int sblk, int ntl,
                                      float (&acc)[NT][4]) {
    SbRaw ra[8], rb[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        ncx::sb_load1(C, base, rows, K, row0, sbi, t + 4 * r, ra[r]);
        ncx::sb_load1(C, base, rows, K, row0 + 8, sbi, t + 4 * r, rb[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        ncx::sb_load2(C, ra[r], e8p);
        ncx::sb_load2(C, rb[r], e8p);
    }
    float blk[NT][4];
    int ch[NT][4], cl[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { blk[n][j] = 0.f; ch[n][j] = 0; cl[n][j] = 0; }
    constexpr bool GRP2 = C != ncx::DC_MX;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint32_t wa0, wa1, wb0, wb1;
        i8_dec<C>(ra[r], lut, wa0, wa1);
        i8_dec<C>(rb[r], lut, wb0, wb1);
        const bool first = !GRP2 || (r & 1) == 0;
        const bool last = !GRP2 || (r & 1) == 1;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n < ntl) {
                const int off = (n * 8 + g) * xs + kloc + 32 * r + 8 * t;
                if (first) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { ch[n][j] = 0; cl[n][j] = 0; }
                }
                const int2 bh = *reinterpret_cast<const int2*>(xh + off);
                mma_s8_m16n8k32(ch[n], wa0, wb0, wa1, wb1, (uint32_t)bh.x, (uint32_t)bh.y);
                if constexpr (X16) {
                    const int2 bl = *reinterpret_cast<const int2*>(xl + off);
                    mma_s8_m16n8k32(cl[n], wa0, wb0, wa1, wb1, (uint32_t)bl.x, (uint32_t)bl.y);
                }
                if (last) {
                    const float fa = i8_wscale<C>(ra[r]), fb = i8_wscale<C>(rb[r]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (REC) {
                            atomicMax(&g_max_ch, abs(ch[n][j]));
                            if constexpr (X16) atomicMax(&g_max_cl, abs(cl[n][j]));
                        }
                        const int iv = X16 ? ch[n][j] * 256 + cl[n][j] : ch[n][j];
                        blk[n][j] = fmaf((float)iv, j < 2 ? fa : fb, blk[n][j]);
                    }
                }
            }
        }
        if ((r & 3) == 3) {
            const int b = sblk + (r >> 2);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const float s0 = xsc[(n * 8 + 2 * t) * 8 + b], s1 = xsc[(n * 8 + 2 * t + 1) * 8 + b];
                    acc[n][0] = fmaf(blk[n][0], s0, acc[n][0]);
                    acc[n][1] = fmaf(blk[n][1], s1, acc[n][1]);
                    acc[n][2] = fmaf(blk[n][2], s0, acc[n][2]);
                    acc[n][3] = fmaf(blk[n][3], s1, acc[n][3]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) blk[n][j] = 0.f;
            }
        }
    }
}

constexpr int NCX_I8_XS1 = 768 + 32;
constexpr int NCX_I8_XS2 = 1024 + 32;

template <bool X16>
__global__ void __launch_bounds__(192) k_zq(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v0[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v0[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int var = 0; var < 2; ++var) {
        float v[4] = {v0[0], v0[1], v0[2], v0[3]};
        if (var) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        quant128<X16>(v, sc, wh, wl);
        int8_t* o = zq + ((size_t)tok * 2 + var) * 1536;
        *reinterpret_cast<uint32_t*>(o + warp * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(o + 768 + warp * 128 + lane * 4) = wl;
        if (lane == 0) zs[((size_t)tok * 2 + var) * 8 + warp] = sc;
    }
}

template <bool X16, int NT, bool REC>
__global__ void __launch_bounds__(256) k_i8_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                               const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ zq, const float* __restrict__ zs,
                                               const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768, PLANE = (8 * NT) * NCX_I8_XS1;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm1[];
    __shared__ __align__(16) uint32_t lut[4096];
    int8_t* xh = sm1;
    int8_t* xl = sm1 + (X16 ? PLANE : 0);
    float* xsc = reinterpret_cast<float*>(sm1 + (X16 ? 2 : 1) * PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (d.c1 == ncx::DC_S3) init_s3_lut(lut);
    {
        const int var = d.flags & 1;
        for (int i = threadIdx.x; i < (8 * NT) * 48; i += 256) {
            const int q = i / 48, c16 = i - q * 48;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* zp = zq + ((size_t)(order[s0 + q] / K10) * 2 + var) * 1536 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(zp);
                if constexpr (X16) vl = *reinterpret_cast<const uint4*>(zp + 768);
            }
            *reinterpret_cast<uint4*>(xh + q * NCX_I8_XS1 + c16 * 16) = vh;
            if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * NCX_I8_XS1 + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[q * 8 + j] = q < cnt ? zs[((size_t)(order[s0 + q] / K10) * 2 + var) * 8 + j] : 1.0f;
        }
    }
    __syncthreads();
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.f;
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        if (d.c1 == ncx::DC_MX) i8_sb<ncx::DC_MX, X16, NT, REC>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else if (d.c1 == ncx::DC_E8P) i8_sb<ncx::DC_E8P, X16, NT, REC>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
        else i8_sb<ncx::DC_S3, X16, NT, REC>(d.base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS1, sbi * 256, xsc, sbi * 2, ntl, acc);
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * t + (j & 1);
            if (q < cnt) h[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
}

template <bool X16>
__global__ void __launch_bounds__(128) k_expert_act_q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const float* __restrict__ h,
                                                     float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 4 + warp;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + chunk * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (d.flags & 2) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    quant128<X16>(v, sc, wh, wl);
    int8_t* ap = aq + (size_t)p * 8192;
    *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
    if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
    if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
}

template <bool X16, int NT, bool REC>
__global__ void __launch_bounds__(256) k_i8_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                               const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                               const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, PLANE = (8 * NT) * NCX_I8_XS2;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm2[];
    __shared__ __align__(16) uint32_t lut[4096];
    int8_t* xh = sm2;
    int8_t* xl = sm2 + (X16 ? PLANE : 0);
    float* xsc = reinterpret_cast<float*>(sm2 + (X16 ? 2 : 1) * PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (d.c2 == ncx::DC_S3) init_s3_lut(lut);
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < (8 * NT) * 64; i += 256) {
            const int q = i >> 6, c16 = i & 63;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* ap = aq + (size_t)order[s0 + q] * 8192 + kt * 1024 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(ap);
                if constexpr (X16) vl = *reinterpret_cast<const uint4*>(ap + 4096);
            }
            *reinterpret_cast<uint4*>(xh + q * NCX_I8_XS2 + c16 * 16) = vh;
            if constexpr (X16) *reinterpret_cast<uint4*>(xl + q * NCX_I8_XS2 + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[q * 8 + j] = q < cnt ? asc[(size_t)order[s0 + q] * 32 + kt * 8 + j] : 1.0f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int sbi = kt * 4 + s;
            if (d.c2 == ncx::DC_MX) i8_sb<ncx::DC_MX, X16, NT, REC>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
            else if (d.c2 == ncx::DC_E8P) i8_sb<ncx::DC_E8P, X16, NT, REC>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
            else i8_sb<ncx::DC_S3, X16, NT, REC>(base, ROWS, COLS, row0, sbi, g, t, lut, e8p, xh, xl, NCX_I8_XS2, s * 256, xsc, s * 2, ntl, acc);
        }
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * t + (j & 1);
            if (q < cnt) y[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
}

// zero-I2F primitive: 0x4B400000 + v reinterpreted minus 1.5 * 2^23 must equal (float)v over the whole
// documented domain [-2^22+1, 2^22-1] (checked exhaustively by k_i2f_exhaustive below)
__global__ void k_i2f_exhaustive(long long* bad, int* checked) {
    if (blockIdx.x || threadIdx.x) return;
    long long b = 0;
    int n = 0;
    for (int v = -(1 << 22) + 1; v <= (1 << 22) - 1; ++v) {
        const float f = __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.0f;
        if (f != (float)v) ++b;
        ++n;
    }
    *bad = b;
    *checked = n;
}

}  // namespace refimpl

namespace {

using ncx::ExpDesc;

constexpr int NE = 8;       // experts in a scenario
constexpr int LAT = 768;    // latent width
constexpr int IDIM = 4096;  // expert output width

ncx::Pack g_pack;
uint8_t* g_d_e8p = nullptr;

struct Err { long long aq_bad = 0, as_bad = 0, y_bad = 0, nan_bad = 0; };

size_t mat_bytes(int code, int rows, int cols) {
    if (code == ncx::DC_MX) return (size_t)rows * (cols / 2) + (size_t)rows * (cols / 32);
    return (size_t)rows * (cols / 256) * (size_t)ncx::sb_bytes(code);
}

struct ExpertSpec {
    int c1 = ncx::DC_MX, c2 = ncx::DC_MX;
    uint16_t flags = 0;
    int count = 8;        // pairs fed to this expert
    int real_mx = -1;     // >= 0: real pack expert index (MXFP4 slab), else a synthetic slab
    uint8_t pattern = 0;  // 0 random, 1 all 0xFF, 2 all 0x00, 3 alternating
};

struct Slab {
    uint8_t* d = nullptr;
    uint32_t w2off = 0;
};

Slab make_slab(const ExpertSpec& s, std::mt19937_64& rng) {
    std::vector<uint8_t> host;
    Slab r;
    if (s.real_mx >= 0) {
        const ncx::Expert& x = g_pack.experts[(size_t)s.real_mx];
        if (s.c1 != ncx::DC_MX || s.c2 != ncx::DC_MX || x.c1 != ncx::DC_MX || x.c2 != ncx::DC_MX) {
            std::fprintf(stderr, "real-slab expert %d is not MXFP4/MXFP4 (tab %d/%d, pack %d/%d)\n", s.real_mx, s.c1, s.c2, x.c1, x.c2);
            std::exit(1);
        }
        // the slab must actually hold w1 and w2 of the MXFP4 layout at the offsets the kernels derive
        const size_t w1b = mat_bytes(ncx::DC_MX, IDIM, LAT), w2b = mat_bytes(ncx::DC_MX, LAT, IDIM);
        if ((size_t)x.w2off < w1b || (size_t)x.w2off + w2b > x.bytes) {
            std::fprintf(stderr, "expert %d slab too small: bytes %llu, w2off %u (need %llu + %llu)\n", s.real_mx,
                         (unsigned long long)x.bytes, x.w2off, (unsigned long long)w1b, (unsigned long long)w2b);
            std::exit(1);
        }
        host.resize(x.bytes);
        if (!g_pack.pread_all(host.data(), x.off, x.bytes)) { std::fprintf(stderr, "pack pread failed\n"); std::exit(1); }
        r.w2off = x.w2off;
    } else {
        const size_t n1 = mat_bytes(s.c1, IDIM, LAT), n2 = mat_bytes(s.c2, LAT, IDIM);
        host.resize(n1 + n2);
        for (size_t i = 0; i < host.size(); ++i) {
            uint8_t b = (uint8_t)(rng() & 0xFFu);
            if (s.pattern == 1) b = 0xFF;
            else if (s.pattern == 2) b = 0x00;
            else if (s.pattern == 3) b = (uint8_t)(i & 1 ? 0xAA : 0x55);
            host[i] = b;
        }
        r.w2off = (uint32_t)n1;
    }
    CK(cudaMalloc(&r.d, host.size()));
    CK(cudaMemcpy(r.d, host.data(), host.size(), cudaMemcpyHostToDevice));
    return r;
}

__nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }

// host-side grouping identical to k_group_pairs_t (order inside one expert may differ on device; the
// per-pair outputs do not depend on it)
void group(const std::vector<int>& ids, int np, int gpcv, std::vector<int>& order, std::vector<int>& wl_e, std::vector<int>& wl_s, std::vector<int>& wl_c, int& ng) {
    std::vector<int> cnt(NE, 0), start(NE), gstart(NE), fill(NE, 0);
    for (int p = 0; p < np; ++p) ++cnt[(size_t)ids[(size_t)p]];
    int s = 0, g = 0;
    for (int e = 0; e < NE; ++e) { start[e] = s; s += cnt[e]; gstart[e] = g; g += (cnt[e] + gpcv - 1) / gpcv; }
    ng = g;
    order.assign((size_t)np, 0);
    wl_e.assign((size_t)g, 0); wl_s.assign((size_t)g, 0); wl_c.assign((size_t)g, 0);
    for (int p = 0; p < np; ++p) { const int e = ids[(size_t)p]; order[(size_t)start[e] + (size_t)fill[e]++] = p; }
    for (int e = 0; e < NE; ++e)
        for (int k = 0; k * gpcv < cnt[e]; ++k) {
            const int j = gstart[e] + k;
            wl_e[(size_t)j] = e;
            wl_s[(size_t)j] = start[e] + k * gpcv;
            wl_c[(size_t)j] = std::min(gpcv, cnt[e] - k * gpcv);
        }
}

template <bool X16, int NT, bool REC = true>
void run_ref(const ExpDesc* d_tab, const int* d_ids, int K10, float clamp_scale, const uint8_t* d_e8p, int T, const int* d_order, const int* d_wl_e,
             const int* d_wl_s, const int* d_wl_c, const int* d_ng, int need2, int8_t* d_zq, float* d_zs, const __nv_bfloat16* d_z, float* d_h,
             int8_t* d_aq, float* d_as, float* d_y, int np) {
    const size_t smem1 = (size_t)(X16 ? 2 : 1) * (8 * NT) * refimpl::NCX_I8_XS1 + (8 * NT) * 8 * sizeof(float);
    const size_t smem2 = (size_t)(X16 ? 2 : 1) * (8 * NT) * refimpl::NCX_I8_XS2 + (8 * NT) * 8 * sizeof(float);
    static bool attr = false;
    if (!attr) {
        attr = true;
        CK(cudaFuncSetAttribute(refimpl::k_i8_w1<X16, NT, REC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1));
        CK(cudaFuncSetAttribute(refimpl::k_i8_w2<X16, NT, REC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2));
    }
    refimpl::k_zq<X16><<<T, 192>>>(d_z, d_zq, d_zs);
    refimpl::k_i8_w1<X16, NT, REC><<<dim3(32, need2), 256, smem1>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, d_zq, d_zs, d_e8p, K10, d_h);
    refimpl::k_expert_act_q<X16><<<dim3(4096 / 512, np), 128>>>(d_tab, d_ids, nullptr, d_h, clamp_scale, d_aq, d_as);
    refimpl::k_i8_w2<X16, NT, REC><<<dim3(6, need2), 256, smem2>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, d_aq, d_as, d_e8p, d_y);
}

template <int NT>
void run_ref_dispatch(bool x16, const ExpDesc* d_tab, const int* d_ids, const uint8_t* d_e8p, int T, const int* d_order, const int* d_wl_e,
                      const int* d_wl_s, const int* d_wl_c, const int* d_ng, int need2, int8_t* d_zq, float* d_zs, const __nv_bfloat16* d_z,
                      float* d_h, int8_t* d_aq, float* d_as, float* d_y, int np) {
    if (x16) run_ref<true, NT>(d_tab, d_ids, 1, 16.0f, d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, d_zq, d_zs, d_z, d_h, d_aq, d_as, d_y, np);
    else run_ref<false, NT>(d_tab, d_ids, 1, 16.0f, d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, d_zq, d_zs, d_z, d_h, d_aq, d_as, d_y, np);
}

struct Totals { Err err; int max_ch = 0, max_cl = 0; int runs = 0; bool ok = true; };

void run_case(const char* name, const std::vector<ExpertSpec>& specs, bool x16, int T, int z_mode, Totals& tot) {
    const int NT = T < 768 ? 2 : 4, gpcv = 8 * NT;
    std::mt19937_64 rng(0x5eed + (x16 ? 1 : 0) * 131 + (uint64_t)T * 7 + (uint64_t)z_mode);
    std::vector<Slab> slabs;
    std::vector<ExpDesc> tab((size_t)NE);
    std::vector<int> ids;
    for (int e = 0; e < NE; ++e) {
        const ExpertSpec& s = specs[(size_t)e];
        slabs.push_back(make_slab(s, rng));
        tab[(size_t)e] = {slabs.back().d, slabs.back().w2off, (uint8_t)s.c1, (uint8_t)s.c2, s.flags};
        for (int k = 0; k < s.count; ++k) ids.push_back(e);
    }
    const int np = (int)ids.size();
    std::vector<int> order, wl_e, wl_s, wl_c;
    int ng = 0;
    group(ids, np, gpcv, order, wl_e, wl_s, wl_c, ng);
    const int need2 = std::max(512 + (np + 15) / 16, ng);  // same bound as the caller of k_group_pairs_t
    // ---- latent ----
    std::vector<__nv_bfloat16> zh((size_t)T * LAT);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < LAT; ++i) {
            float v;
            switch (z_mode) {
                case 0: v = std::uniform_real_distribution<float>(-8.f, 8.f)(rng); break;
                case 1: v = (i % 3 == 0) ? 0.f : (i % 3 == 1 ? -0.0f : -std::uniform_real_distribution<float>(0.f, 100.f)(rng)); break;
                case 2: v = (i % 5 == 0) ? INFINITY : (i % 5 == 1 ? -INFINITY : (i % 5 == 2 ? NAN : std::uniform_real_distribution<float>(-1e6f, 1e6f)(rng))); break;
                default: v = std::ldexp(std::uniform_real_distribution<float>(-1.f, 1.f)(rng), (int)(rng() % 40) - 20); break;
            }
            zh[(size_t)t * LAT + i] = to_bf16(v);
        }
    // ---- device buffers ----
    __nv_bfloat16* d_z; int* d_ids; int* d_order; int* d_wl_e; int* d_wl_s; int* d_wl_c; int* d_ng;
    ExpDesc* d_tab;
    CK(cudaMalloc(&d_z, zh.size() * 2));
    CK(cudaMalloc(&d_ids, (size_t)np * 4));
    CK(cudaMalloc(&d_order, (size_t)np * 4));
    CK(cudaMalloc(&d_wl_e, (size_t)ng * 4));
    CK(cudaMalloc(&d_wl_s, (size_t)ng * 4));
    CK(cudaMalloc(&d_wl_c, (size_t)ng * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_tab, tab.size() * sizeof(ExpDesc)));
    CK(cudaMemcpy(d_z, zh.data(), zh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, ids.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_order, order.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_e, wl_e.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_s, wl_s.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_c, wl_c.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    int8_t* r_zq; float* r_zs; float* r_h; int8_t* r_aq; float* r_as; float* r_y;
    CK(cudaMalloc(&r_zq, (size_t)T * 3072));
    CK(cudaMalloc(&r_zs, (size_t)T * 64));
    CK(cudaMalloc(&r_h, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&r_aq, (size_t)np * 8192));
    CK(cudaMalloc(&r_as, (size_t)np * 32 * 4));
    CK(cudaMalloc(&r_y, (size_t)np * LAT * 4));
    ncx::ExpertScratch sc;
    CK(cudaMalloc(&sc.h, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&sc.a, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&sc.aq, (size_t)np * 8192));
    CK(cudaMalloc(&sc.as, (size_t)np * 32 * 4));
    CK(cudaMalloc(&sc.y, (size_t)np * LAT * 4));
    sc.z = d_z;
    // ---- run ----
    if (NT == 2) run_ref_dispatch<2>(x16, d_tab, d_ids, g_d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, r_zq, r_zs, d_z, r_h, r_aq, r_as, r_y, np);
    else run_ref_dispatch<4>(x16, d_tab, d_ids, g_d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, r_zq, r_zs, d_z, r_h, r_aq, r_as, r_y, np);
    CK(cudaDeviceSynchronize());
    ncx::set_grouped_prefill(true);
    ncx::set_grouped_i8(x16 ? 2 : 1);
    ncx::set_expert_rows(T);
    ncx::launch_expert_pairs(d_tab, d_ids, nullptr, np, 1, 16.0f, g_d_e8p, sc, 0);
    CK(cudaDeviceSynchronize());
    // ---- compare ----
    std::vector<int8_t> h_aq((size_t)np * 8192), h_raq((size_t)np * 8192);
    std::vector<float> h_as((size_t)np * 32), h_ras((size_t)np * 32), h_y((size_t)np * LAT), h_ry((size_t)np * LAT);
    CK(cudaMemcpy(h_aq.data(), sc.aq, h_aq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_raq.data(), r_aq, h_raq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_as.data(), sc.as, h_as.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ras.data(), r_as, h_ras.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y.data(), sc.y, h_y.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ry.data(), r_y, h_ry.size() * 4, cudaMemcpyDeviceToHost));
    Err e;
    // X8: the hi plane of a pair sits at p*4096 (current layout) or p*8192 (pre-optimisation layout); one
    // build must be consistent for EVERY pair, not per pair.
    bool all4096 = true, all8192 = true;
    for (int p = 0; p < np; ++p) {
        if (!x16) {
            for (int i = 0; i < 4096; ++i) {
                if (h_aq[(size_t)p * 4096 + i] != h_raq[(size_t)p * 8192 + i]) all4096 = false;
                if (h_aq[(size_t)p * 8192 + i] != h_raq[(size_t)p * 8192 + i]) all8192 = false;
            }
        } else {
            for (int i = 0; i < 8192; ++i)
                if (h_aq[(size_t)p * 8192 + i] != h_raq[(size_t)p * 8192 + i]) { ++e.aq_bad; break; }
        }
        for (int i = 0; i < 32; ++i) {
            const uint32_t a = *reinterpret_cast<uint32_t*>(&h_as[(size_t)p * 32 + i]);
            const uint32_t b = *reinterpret_cast<uint32_t*>(&h_ras[(size_t)p * 32 + i]);
            if (a != b) { ++e.as_bad; break; }
        }
        for (int i = 0; i < LAT; ++i) {
            const uint32_t a = *reinterpret_cast<uint32_t*>(&h_y[(size_t)p * LAT + i]);
            const uint32_t b = *reinterpret_cast<uint32_t*>(&h_ry[(size_t)p * LAT + i]);
            if ((!std::isfinite(h_y[(size_t)p * LAT + i])) != (!std::isfinite(h_ry[(size_t)p * LAT + i]))) { ++e.nan_bad; break; }
            if (a != b) { ++e.y_bad; break; }
        }
    }
    if (!x16 && !all4096 && !all8192) e.aq_bad += np;
    int mc = 0, mcl = 0;
    CK(cudaMemcpyFromSymbol(&mc, refimpl::g_max_ch, 4));
    CK(cudaMemcpyFromSymbol(&mcl, refimpl::g_max_cl, 4));
    tot.max_ch = std::max(tot.max_ch, mc);
    tot.max_cl = std::max(tot.max_cl, mcl);
    tot.err.aq_bad += e.aq_bad; tot.err.as_bad += e.as_bad; tot.err.y_bad += e.y_bad; tot.err.nan_bad += e.nan_bad;
    ++tot.runs;
    std::printf("%-34s T=%-4d %s NT=%d np=%-3d ng=%-2d  aq_bad=%lld as_bad=%lld y_bad=%lld nan_bad=%lld  max|hi|=%d max|lo|=%d\n",
                name, T, x16 ? "X16" : "X8 ", NT, np, ng, e.aq_bad, e.as_bad, e.y_bad, e.nan_bad, mc, mcl);
    // ---- free ----
    for (Slab& s : slabs) CK(cudaFree(s.d));
    CK(cudaFree(d_z)); CK(cudaFree(d_ids)); CK(cudaFree(d_order)); CK(cudaFree(d_wl_e)); CK(cudaFree(d_wl_s)); CK(cudaFree(d_wl_c));
    CK(cudaFree(d_ng)); CK(cudaFree(d_tab));
    CK(cudaFree(r_zq)); CK(cudaFree(r_zs)); CK(cudaFree(r_h)); CK(cudaFree(r_aq)); CK(cudaFree(r_as)); CK(cudaFree(r_y));
    CK(cudaFree(sc.h)); CK(cudaFree(sc.a)); CK(cudaFree(sc.aq)); CK(cudaFree(sc.as)); CK(cudaFree(sc.y));
}


// ---- timing: the old pipeline (k_zq -> k_i8_w1 -> k_expert_act_q -> k_i8_w2) against the current production chain, same inputs ----
template <int NT>
void time_case(bool x16, int T, int per_expert, int iters) {
    const int K10 = 10, gpcv = 8 * NT;
    std::mt19937_64 rng(0x7133);
    std::vector<Slab> slabs;
    std::vector<ExpDesc> tab((size_t)NE);
    std::vector<int> ids;
    const int c1[NE] = {ncx::DC_MX, ncx::DC_S3, ncx::DC_MX, ncx::DC_S3, ncx::DC_E8P, ncx::DC_S3, ncx::DC_E8P, ncx::DC_MX};
    const int c2[NE] = {ncx::DC_MX, ncx::DC_MX, ncx::DC_S3, ncx::DC_S3, ncx::DC_S3, ncx::DC_E8P, ncx::DC_MX, ncx::DC_E8P};
    for (int e = 0; e < NE; ++e) {
        ExpertSpec sp;
        sp.c1 = c1[e]; sp.c2 = c2[e]; sp.flags = 2; sp.count = per_expert;
        slabs.push_back(make_slab(sp, rng));
        tab[(size_t)e] = {slabs.back().d, slabs.back().w2off, (uint8_t)sp.c1, (uint8_t)sp.c2, sp.flags};
    }
    for (int e = 0; e < NE; ++e)
        for (int k = 0; k < per_expert; ++k) ids.push_back(e);
    for (size_t i = 0; i < ids.size(); ++i) std::swap(ids[i], ids[(i * 2654435761u) % ids.size()]);  // mix experts across tokens
    const int np = (int)ids.size();
    std::vector<int> order, wl_e, wl_s, wl_c;
    int ng = 0;
    group(ids, np, gpcv, order, wl_e, wl_s, wl_c, ng);
    const int need2 = 512 + (np + 15) / 16;
    std::vector<__nv_bfloat16> zh((size_t)T * LAT);
    for (size_t i = 0; i < zh.size(); ++i) zh[i] = to_bf16(std::uniform_real_distribution<float>(-8.f, 8.f)(rng));
    __nv_bfloat16* d_z; int* d_ids; int* d_order; int* d_wl_e; int* d_wl_s; int* d_wl_c; int* d_ng; ExpDesc* d_tab;
    CK(cudaMalloc(&d_z, zh.size() * 2));
    CK(cudaMalloc(&d_ids, (size_t)np * 4));
    CK(cudaMalloc(&d_order, (size_t)np * 4));
    CK(cudaMalloc(&d_wl_e, (size_t)ng * 4));
    CK(cudaMalloc(&d_wl_s, (size_t)ng * 4));
    CK(cudaMalloc(&d_wl_c, (size_t)ng * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_tab, tab.size() * sizeof(ExpDesc)));
    CK(cudaMemcpy(d_z, zh.data(), zh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, ids.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_order, order.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_e, wl_e.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_s, wl_s.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wl_c, wl_c.data(), (size_t)ng * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    int8_t* r_zq; float* r_zs; float* r_h; int8_t* r_aq; float* r_as; float* r_y;
    CK(cudaMalloc(&r_zq, (size_t)T * 3072));
    CK(cudaMalloc(&r_zs, (size_t)T * 64));
    CK(cudaMalloc(&r_h, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&r_aq, (size_t)np * 8192));
    CK(cudaMalloc(&r_as, (size_t)np * 32 * 4));
    CK(cudaMalloc(&r_y, (size_t)np * LAT * 4));
    ncx::ExpertScratch sc;
    CK(cudaMalloc(&sc.h, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&sc.a, (size_t)np * IDIM * 4));
    CK(cudaMalloc(&sc.aq, (size_t)np * 8192));
    CK(cudaMalloc(&sc.as, (size_t)np * 32 * 4));
    CK(cudaMalloc(&sc.y, (size_t)np * LAT * 4));
    sc.z = d_z;
    auto ref_launch = [&]() {
        if (x16) run_ref<true, NT, false>(d_tab, d_ids, K10, 16.0f, g_d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, r_zq, r_zs, d_z, r_h, r_aq, r_as, r_y, np);
        else run_ref<false, NT, false>(d_tab, d_ids, K10, 16.0f, g_d_e8p, T, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, need2, r_zq, r_zs, d_z, r_h, r_aq, r_as, r_y, np);
    };
    ncx::set_grouped_prefill(true);
    ncx::set_grouped_i8(x16 ? 2 : 1);
    ncx::set_expert_rows(T);
    auto run_prod = [&]() { ncx::launch_expert_pairs(d_tab, d_ids, nullptr, np, K10, 16.0f, g_d_e8p, sc, 0); };
    {   // stage split of the old pipeline (why the fused chain wins or loses)
        const size_t sm1 = (size_t)(x16 ? 2 : 1) * (8 * NT) * refimpl::NCX_I8_XS1 + (8 * NT) * 8 * sizeof(float);
        const size_t sm2 = (size_t)(x16 ? 2 : 1) * (8 * NT) * refimpl::NCX_I8_XS2 + (8 * NT) * 8 * sizeof(float);
        if (x16) {
            CK(cudaFuncSetAttribute(refimpl::k_i8_w1<true, NT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1));
            CK(cudaFuncSetAttribute(refimpl::k_i8_w2<true, NT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2));
        } else {
            CK(cudaFuncSetAttribute(refimpl::k_i8_w1<false, NT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1));
            CK(cudaFuncSetAttribute(refimpl::k_i8_w2<false, NT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2));
        }
        auto time_once = [&](auto&& fn) {
            for (int w = 0; w < 5; ++w) fn();
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a, 0));
            for (int w = 0; w < iters; ++w) fn();
            CK(cudaEventRecord(b, 0));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
            return 1000.0 * ms / iters;
        };
        const double t_zq = time_once([&]() { if (x16) refimpl::k_zq<true><<<T, 192>>>(d_z, r_zq, r_zs); else refimpl::k_zq<false><<<T, 192>>>(d_z, r_zq, r_zs); });
        const double t_w1 = time_once([&]() {
            if (x16) refimpl::k_i8_w1<true, NT, false><<<dim3(32, need2), 256, sm1>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, r_zq, r_zs, g_d_e8p, K10, r_h);
            else refimpl::k_i8_w1<false, NT, false><<<dim3(32, need2), 256, sm1>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, r_zq, r_zs, g_d_e8p, K10, r_h);
        });
        const double t_act = time_once([&]() {
            if (x16) refimpl::k_expert_act_q<true><<<dim3(4096 / 512, np), 128>>>(d_tab, d_ids, nullptr, r_h, 16.0f, r_aq, r_as);
            else refimpl::k_expert_act_q<false><<<dim3(4096 / 512, np), 128>>>(d_tab, d_ids, nullptr, r_h, 16.0f, r_aq, r_as);
        });
        const double t_w2 = time_once([&]() {
            if (x16) refimpl::k_i8_w2<true, NT, false><<<dim3(6, need2), 256, sm2>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, r_aq, r_as, g_d_e8p, r_y);
            else refimpl::k_i8_w2<false, NT, false><<<dim3(6, need2), 256, sm2>>>(d_tab, d_order, d_wl_e, d_wl_s, d_wl_c, d_ng, r_aq, r_as, g_d_e8p, r_y);
        });
        std::printf("   old stage split: zq %.1f + w1 %.1f + act %.1f + w2 %.1f = %.1f us\n", t_zq, t_w1, t_act, t_w2, t_zq + t_w1 + t_act + t_w2);
    }
    auto time_it = [&](auto&& fn) {
        for (int w = 0; w < 5; ++w) fn();
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, 0));
        for (int w = 0; w < iters; ++w) fn();
        CK(cudaEventRecord(b, 0));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        return 1000.0 * ms / iters;
    };
    double us_ref = 1e30, us_prod = 1e30;
    for (int round = 0; round < 3; ++round) {  // alternate the two chains so clock drift does not favour either
        us_ref = std::min(us_ref, time_it(ref_launch));
        us_prod = std::min(us_prod, time_it(run_prod));
    }
    std::printf("kernel time T=%d np=%d %s NT=%d: old pipeline %.1f us, production %.1f us (%.3fx)\n", T, np, x16 ? "X16" : "X8 ", NT, us_ref, us_prod, us_ref / us_prod);
    for (Slab& s : slabs) CK(cudaFree(s.d));
    CK(cudaFree(d_z)); CK(cudaFree(d_ids)); CK(cudaFree(d_order)); CK(cudaFree(d_wl_e)); CK(cudaFree(d_wl_s)); CK(cudaFree(d_wl_c));
    CK(cudaFree(d_ng)); CK(cudaFree(d_tab));
    CK(cudaFree(r_zq)); CK(cudaFree(r_zs)); CK(cudaFree(r_h)); CK(cudaFree(r_aq)); CK(cudaFree(r_as)); CK(cudaFree(r_y));
    CK(cudaFree(sc.h)); CK(cudaFree(sc.a)); CK(cudaFree(sc.aq)); CK(cudaFree(sc.as)); CK(cudaFree(sc.y));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <pack.strata>\n", argv[0]); return 1; }
    std::string err;
    if (!g_pack.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (!g_pack.have_e8p) { std::fprintf(stderr, "pack has no e8p table\n"); return 1; }
    CK(cudaMalloc(&g_d_e8p, 2048));
    CK(cudaMemcpy(g_d_e8p, g_pack.e8p, 2048, cudaMemcpyHostToDevice));
    std::vector<int> mx;  // only experts whose two matrices really are MXFP4: the real-slab case interprets them as such
    for (size_t i = 0; i < g_pack.experts.size(); ++i)
        if (g_pack.experts[i].c1 == ncx::DC_MX && g_pack.experts[i].c2 == ncx::DC_MX) mx.push_back((int)i);
    if (mx.size() < (size_t)NE) { std::fprintf(stderr, "need %d MXFP4/MXFP4 experts, pack has %zu\n", NE, mx.size()); return 1; }
    {
        std::vector<int> spread;
        for (int k = 0; k < 16; ++k) spread.push_back(mx[(size_t)((uint64_t)k * mx.size() / 16)]);
        mx.swap(spread);
    }
    Totals tot;
    {
        long long* d_bad; int* d_n;
        long long bad = 0; int n = 0;
        CK(cudaMalloc(&d_bad, 8)); CK(cudaMalloc(&d_n, 4));
        refimpl::k_i2f_exhaustive<<<1, 1>>>(d_bad, d_n);
        CK(cudaMemcpy(&bad, d_bad, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&n, d_n, 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(d_bad)); CK(cudaFree(d_n));
        std::printf("zero-I2F primitive: %d values in [-2^22+1, 2^22-1], %lld differ from (float)v\n", n, bad);
        if (bad != 0) return 1;
    }
    std::printf("pack: %zu experts, e8p present; reference = frozen 049239afc implementation\n", g_pack.experts.size());
    for (int x16 = 1; x16 >= 0; --x16) {
        {
            std::vector<ExpertSpec> s(NE);
            const int c1[NE] = {ncx::DC_MX, ncx::DC_S3, ncx::DC_MX, ncx::DC_S3, ncx::DC_E8P, ncx::DC_S3, ncx::DC_E8P, ncx::DC_MX};
            const int c2[NE] = {ncx::DC_MX, ncx::DC_MX, ncx::DC_S3, ncx::DC_S3, ncx::DC_S3, ncx::DC_E8P, ncx::DC_MX, ncx::DC_E8P};
            const int cnt[NE] = {0, 1, 7, 8, 9, 16, 17, 33};
            for (int e = 0; e < NE; ++e) { s[(size_t)e].c1 = c1[e]; s[(size_t)e].c2 = c2[e]; s[(size_t)e].flags = (uint16_t)(e & 3); s[(size_t)e].count = cnt[e]; }
            run_case("mixed codecs, flags 0..3", s, x16 != 0, 256, 0, tot);
            run_case("mixed codecs, edge latents", s, x16 != 0, 256, 1, tot);
            run_case("mixed codecs, NaN/Inf latents", s, x16 != 0, 256, 2, tot);
            run_case("mixed codecs, extreme latents", s, x16 != 0, 256, 3, tot);
            run_case("mixed codecs, T=1024", s, x16 != 0, 1024, 0, tot);
        }
        {
            std::vector<ExpertSpec> s(NE);
            const int cnt[NE] = {0, 1, 8, 9, 16, 17, 33, 65};
            for (int e = 0; e < NE; ++e) { s[(size_t)e].real_mx = mx[(size_t)e]; s[(size_t)e].flags = 2; s[(size_t)e].count = cnt[e]; }
            run_case("real MXFP4 slabs, FWHT128", s, x16 != 0, 256, 0, tot);
            run_case("real MXFP4 slabs, FWHT128 T=1024", s, x16 != 0, 1024, 0, tot);
            for (int e = 0; e < NE; ++e) s[(size_t)e].flags = 0;
            run_case("real MXFP4 slabs, no FWHT", s, x16 != 0, 256, 0, tot);
        }
        for (int pat = 1; pat <= 3; ++pat) {
            std::vector<ExpertSpec> s(NE);
            const int c[NE] = {ncx::DC_MX, ncx::DC_MX, ncx::DC_S3, ncx::DC_S3, ncx::DC_E8P, ncx::DC_E8P, ncx::DC_S3, ncx::DC_E8P};
            for (int e = 0; e < NE; ++e) { s[(size_t)e].c1 = c[e]; s[(size_t)e].c2 = c[(e + 1) % NE]; s[(size_t)e].flags = (uint16_t)(e & 3); s[(size_t)e].count = 8; s[(size_t)e].pattern = (uint8_t)pat; }
            char nm[64];
            std::snprintf(nm, sizeof nm, "stress pattern %d", pat);
            run_case(nm, s, x16 != 0, 256, 0, tot);
        }
    }
    time_case<4>(true, 1024, 1280, 20);
    time_case<4>(false, 1024, 1280, 20);
    time_case<2>(true, 640, 800, 20);
    std::printf("\ntotal: %d runs, aq_bad=%lld as_bad=%lld y_bad=%lld nan_bad=%lld, max|hi|=%d max|lo|=%d (i2f_fast exact up to %d)\n",
                tot.runs, tot.err.aq_bad, tot.err.as_bad, tot.err.y_bad, tot.err.nan_bad, tot.max_ch, tot.max_cl, (1 << 22) - 1);
    const bool ok = tot.err.aq_bad == 0 && tot.err.as_bad == 0 && tot.err.y_bad == 0 && tot.err.nan_bad == 0 &&
                    tot.max_ch <= (1 << 22) - 1 && tot.max_cl <= (1 << 22) - 1;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
