// engine/src/nemochonk/nc_sk_dispatch.cpp - Baseline-ISA x86 runtime dispatcher for Strata S_K codecs.
// Compiled with baseline x86-64 flags (no AVX/AVX2/FMA/F16C) so pre-Haswell CPUs never hit SIGILL,
// while AVX2+FMA+F16C CPUs dispatch directly into the isolated x86/sk_codecs_avx2.cpp tier.
#include "nc_cpu_mxfp4.hpp"
#include "sk_tiers.hpp"

namespace strata::quant::sk {
namespace {

struct NcSkTable {
    void (*quantize_q8_1_g64)(const float*, BlockQ8_1_G64*, size_t) noexcept;
    void (*fwht64_f32)(const float*, float*, size_t) noexcept;
    float (*dot_sk_q8_1_row)(const uint8_t*, SkCode, const BlockQ8_1_G64*, size_t) noexcept;
    void (*gemm_sk_q8_1)(const uint8_t*, SkCode, const BlockQ8_1_G64*, float*, size_t, size_t, size_t) noexcept;
    const char* isa;
};

#define NC_SK_TABLE(ns, name)                                                                                               \
    NcSkTable {                                                                                                             \
        &ns::quantize_q8_1_g64, &ns::fwht64_f32, &ns::dot_sk_q8_1_row, &ns::gemm_sk_q8_1, name                              \
    }

const NcSkTable& active_table() noexcept {
    static const NcSkTable t = []() {
        if (strata::nemochonk::nc_cpu_has_avx2()) return NC_SK_TABLE(avx2, "avx2");
        return NC_SK_TABLE(base, "scalar");
    }();
    return t;
}

}  // namespace

void quantize_q8_1_g64(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    active_table().quantize_q8_1_g64(x, out, n);
}
void fwht64_f32(const float* in, float* out, size_t n) noexcept {
    active_table().fwht64_f32(in, out, n);
}
float dot_sk_q8_1_row(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
    return active_table().dot_sk_q8_1_row(raw, code, x, n);
}
void gemm_sk_q8_1(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out,
                  size_t nrows, size_t ncols, size_t m) noexcept {
    active_table().gemm_sk_q8_1(weights, code, xs, out, nrows, ncols, m);
}
const char* active_sk_isa() noexcept {
    return active_table().isa;
}

}  // namespace strata::quant::sk
