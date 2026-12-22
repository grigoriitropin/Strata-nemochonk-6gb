# Quantization Helpers

C/Python quantization kernels and codec parity tests used by `tools/nemochonk_convert.py`
for both the `speed` and `quality` pack profiles.
Large artifacts (corpora, activation dumps, original weights, `.so` binaries) stay outside Git.

## Files

- `speedplus_quant.c` — OpenMP C accelerator for MXFP4 decode, `FWHT128`, `MXFP4_R1D2` u64 packing,
  and `S3_K/S4_K/S5_K/S6_K/S8_K` quantization (`clip` / `iw` / `rank1`).
- `Makefile` — builds `speedplus_quant.so`.
- `s3_codecs.py` — Python reference `S3_K/S4_K/S5_K/S6_K/S8_K` quantizers matching
  `engine/src/nemochonk/ncx/ncx_codec.cuh`, `fwht128_rows`, `fp8_round_f32`, and MXFP4 reader.
- `test_codecs_parity.py` — bit-exact parity tests against `ncx_codec.cuh` wire layout,
  `FWHT128` involution, codec monotonicity, and rank-1 objective improvement.

## Build & Test

```sh
# 1. Build C quantization library (keep .so out of Git)
make -C tools/quant

# 2. Run codec parity tests
python3 tools/quant/test_codecs_parity.py
```

## Attribution

The centered rank-1 Hessian coordinate descent polish (`rank1`) is inspired by the method
described in [`ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF`](https://huggingface.co/ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF).
The C/Python implementations here are written independently for `S*_K` codecs.
