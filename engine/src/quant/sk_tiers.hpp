// src/quant/sk_tiers.hpp - the per-ISA-tier copies of the S_K codecs (internal; never included by a public header).
// On x86 sk_codecs.cpp is compiled once per tier (sk_codecs_base.cpp, x86/sk_codecs_avx2.cpp), each into its own namespace;
// sk_dispatch.cpp defines the public strata::quant::sk functions and forwards to the tier the CPU can run.
#pragma once

#include "strata/quant/sk_codecs.hpp"

#define STRATA_SK_TIER_API                                                                                                          \
    void quantize_q8_1_g64(const float* x, BlockQ8_1_G64* out, size_t n) noexcept;                                                  \
    void fwht64_f32(const float* in, float* out, size_t n) noexcept;                                                                \
    float dot_sk_q8_1_row(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept;                              \
    void gemm_sk_q8_1(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out, size_t nrows, size_t ncols,        \
                      size_t m) noexcept;                                                                                            \

namespace strata::quant::sk {

namespace base   { STRATA_SK_TIER_API }   // plain C++ (aarch64 builds do not use the tiers: NEON is the one compile-time tier there)
namespace avx2   { STRATA_SK_TIER_API }   // -mavx2 -mfma -mf16c
namespace avx512 { STRATA_SK_TIER_API }   // -mavx512f/bw/vl/dq/vnni + avx2: needs caps().avx512 && caps().avx512_vnni

}  // namespace strata::quant::sk
