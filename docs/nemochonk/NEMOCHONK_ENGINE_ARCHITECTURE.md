# NemoChonk engine architecture and file map

Version source: `engine/CMakeLists.txt` (`0.1.85`).

## Components

| Path | Role |
| --- | --- |
| `engine/CMakeLists.txt` | Shared version and optional parent entry (`STRATA_BUILD_NEMOCHONK`, `STRATA_ENABLE_CUDA`). |
| `engine/include/strata/nemochonk/` | Public headers for the pack engine, codecs, hardware policy, tier store, sampler, tokenizer, prefix cache, grammar mask, and verifier. |
| `engine/include/strata/quant/` | Shared quantization headers (`sk_codecs`, `sk_tiers`). |
| `engine/include/strata/artifact/` | Shared `.strata` layout and reader declarations. |
| `engine/include/strata/hip_compat/`, `sycl_compat/`, `kernels/` | HIP/SYCL compatibility shims and common kernel helpers. |
| `engine/src/nemochonk/nc_*` | Native engine sources; built by `engine/src/nemochonk/CMakeLists.txt` into `strata-nemochonk`, `nc_unit_test`, and `ncx`. |
| `engine/src/nemochonk/ncx/` | `.strata` runtime `ncx` sources. |
| `engine/src/nemochonk/pack/` | Separate pack-engine CMake build: `ncpack_core`, `ncpack_gpu`, `strata-nemochonk-pack`, and the pack test suite. |
| `engine/src/nemochonk/hip/` | HIP CMake entry and probe binaries. |
| `engine/src/nemochonk/sycl/ncsy/` | Standalone Intel SYCL runtime (`ncsy` target, output name `strata-nemochonk`). |
| `engine/tests/nemochonk/` | C++ tests, Python fixture/reference generator, CLI and CUDA configuration checks. |
| `engine/third_party/zstd-dec/` | Bundled zstd decoder used by `ncx` and the pack engine. |

## Native engine (`strata-nemochonk`)

Main files:

- `nc_main.cpp` — CLI, benchmark mode, `--serve` line protocol, `--port` OpenAI-compatible HTTP+SSE server.
- `nc_engine.hpp` / `nc_engine.cu` — model loading, weight layout, runtime state, forward pass, sampling, HTTP integration.
- `nc_kernels.cu` / `nc_kernels.cuh`, `nc_kquant_kernels.cu` — CUDA kernels for linear layers, attention/DSA, GDP recurrence, MoE routing/experts, and quantization.
- `nc_cpu_mxfp4.*`, `nc_cpu_mxfp4_avx2.cpp`, `nc_sk_dispatch.cpp` — CPU expert/fallback kernels with runtime ISA dispatch.
- `nc_gguf.hpp`, `nc_safetensors.hpp`, `nc_config.hpp` — model file readers and shape/configuration helpers.
- `nc_tekken.hpp`, `nc_tekken_unicode.hpp`, `nc_sampling.hpp` — Tekken tokenizer/UTF-8 handling and sampling.
- `nc_elastic.hpp`, `nc_http_server.hpp`, `nc_pdl.cuh`, `nc_trunk_fused.inc` — elastic memory helper, HTTP server, PDL helpers, fused trunk kernels.

`strata-nemochonk --help` lists the CLI options. `--model PATH` auto-detects a Hugging Face safetensors directory or a GGUF file/directory. `--port N` serves `/v1/chat/completions`, `/v1/models`, `/props`, and `/health`; `--serve` uses the line protocol on stdin/stdout.

## `.strata` runtime (`ncx`)

| File(s) | Responsibility |
| --- | --- |
| `ncx/ncx_main.cu` | `ncx` entry point: command parsing, planner, model load, prefill/decode entry points, `run`, `golden`, `serve`, `tkbench`, `dumptaps`, `plan`, `s5check`, `codeccheck`. |
| `ncx/ncx_pack.cpp` / `ncx_pack.hpp` | Opens `.strata v3.1` packs, validates sections, reads the Section 0 ZSTD manifest, sections 1–5, expert directory/slabs, and Section 5 golden records. |
| `ncx/ncx_codec.cuh` | Codec definitions and decode/encode helpers (`S2_E8P`, `S3_K`, `S4_K`, `S5_K`, `S6_K`, `S8_K`, `MXFP4`, FWHT128). |
| `ncx/ncx_kernels.cu` / `ncx_kernels.hpp` | Trunk and expert kernels: packed `S5_K`/`S6_K` GEMV, S8 relayout/dequant, expert routing and grouped kernels. |
| `ncx/ncx_expert_*.inc`, `ncx_expert_bw*.inc` | Specialized expert kernel variants (grouped, bandwidth-oriented, int8 paths). |
| `ncx/ncx_cpu_expert*` | Host CPU expert pool: baseline scalar plus AVX2/AVX-512 VNNI TUs selected at runtime; computes pool misses in place. |
| `ncx/ncx_arch.hpp` | Architecture detection and architecture-dependent tuning table. |
| `ncx/ncx_peer.*`, `ncx_peer_engine.inc` | Two-GPU expert peer mode, planning and transport. |
| `ncx/ncx_pp_trunk.cuh`, `ncx_pptest.inc` | Chunked/parallel trunk prefill helpers and test. |
| `ncx/ncx_kvarena.hpp`, `ncx_elastic_hip.hpp` | KV arena and elastic buffer helpers. |
| `ncx/ncx_serve.inc` | `ncx serve` stdin/stdout protocol implementation. |
| `ncx/ncx_tkbench.inc` | Cold-cache single-token kernel benchmark (`ncx tkbench`). |
| `ncx/ncx_sm86_*`, `ncx_oldtc*`, `ncx_hip_trunk.cuh`, `ncx_hip_gemm.cuh` | Architecture-specific and HIP-compatible kernel paths. |

### Pack format assumptions

- File and sections are 16 KiB page-aligned.
- Sections: 0 manifest (ZSTD), 1 trunk tensors, 2 priors/metadata, 3 expert directory, 4 expert slabs, 5 golden vectors.
- Trunk handling:
  - `S5_K` / `S6_K`: stored as packed superblocks (166 / 198 bytes per 256 weights), decoded into packed GEMV paths;
  - `S8_K`: re-laid out on device into int8 values plus per-64 float scales and used through the int8/relayout paths;
  - other codecs: BF16 fallback;
  - embedding table stays in host RAM.
- Routed experts remain packed in VRAM and are decoded by the expert kernels (`S2_E8P`, `S3_K`, `MXFP4`); pool misses use the CPU expert pool.
- Section 5 records hold reference vectors for codec decode/dot checks; `ncx s5check` verifies them (current packs include an `S5_K` record).

### Memory planning

`ncx plan` computes fixed components (`context_gib`, `trunk_gib`, `state_gib`, `scratch_gib`) and the remaining expert budget after the configured reserve. If all experts fit, `expert_mode` is `full`; otherwise a uniform-slot `pool` is used with `pool_slots` reported.

Scratch accounting includes the sliced LM-head buffers for `golden` (`--taps golden`: BF16 dequant chunk of `32768` rows plus `logit_rows = min(Tmax, 128)` float tile) and the 512 MiB L2-flush buffer for `tkbench` (`--taps tkbench`). Both are allocated before the expert pool is formed.

## Separate CMake builds

- `engine/src/nemochonk/pack/CMakeLists.txt` builds `ncpack_core`, `ncpack_gpu`, `strata-nemochonk-pack`, and registers `nc_make_fixtures` plus `test_*.cpp` tests from `engine/tests/nemochonk/`. Options include `NEMOCHONK_CUDA`, `NEMOCHONK_HIP`, `NEMOCHONK_SYCL`, `STRATA_EXPERIMENTAL_SM60`, `NEMOCHONK_VENDORED_ZSTD`, and `STRATA_KEEP_SYMBOLS`.
- `engine/src/nemochonk/hip/CMakeLists.txt` builds the HIP variant of the native CLI/runtime (`strata-nemochonk`, `ncx`, tests/probes).
- `engine/src/nemochonk/sycl/ncsy/CMakeLists.txt` builds the SYCL runtime from `ncsy_*.cpp` and `ncx_pack.cpp`; the executable target is `ncsy` with output name `strata-nemochonk`.

## Tests

- Main CMake: `nc_unit_test`, `ncx_codeccheck`, `ncx_cli`, `nc_cuda_config`.
- Pack CMake: `nc_make_fixtures` plus `test_backend_shaders_and_targets`, `test_codecs_and_cpu_simd`, `test_hw_policy_and_adaptive_tiers`, `test_mixers_gdp_and_dsa_mqa`, `test_bitplane_head_and_sampler`, `test_engine_c1_c8_parity`, `test_tier1_accelerators`, `test_tier2_tekken_sam_grammar`, `test_tier3_ep_multigpu`, `test_tier3_pack_audit_and_guards`.
- `tools/nemochonk_pack_audit.py` audits packs and release directories; `tools/nemochonk_serve_fixes_test.py` exercises the `ncx serve` protocol.
