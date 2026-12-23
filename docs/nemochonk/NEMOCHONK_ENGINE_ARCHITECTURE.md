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
  - `BF16`: decoded directly by the `BF16` matrix path (embedding rows and dense trunk matrices stored as BF16);
  - other codecs: BF16 fallback;
  - embedding table stays in host RAM.
- GDP packs accept either the fused `attention.w_gdp_in.weight` block or the split core matrix plus BF16 `attention.w_decay.weight` and `attention.w_beta.weight`.
- Routed experts remain packed in VRAM and are decoded by the expert kernels (`S2_E8P`, `S3_K`, `MXFP4`); pool misses use the CPU expert pool.
- Section 5 records hold reference vectors for codec decode/dot checks; `ncx s5check` verifies them (the Native-S6 records cover `S6_K` and `MXFP4`).

### Memory planning

`Engine::build_mem_estimate()` is the single allocation accountant shared by runtime load, `ncx plan --gpu-actual` and offline `ncx plan`. `Engine::effective_vram_budget()` unifies `--vram-gib` and `--vram-reserve-mib` across `plan` and runtime load (an explicit `--vram-reserve-mib` applies on top of `min(phys_total, cap)`). Row scratch is consolidated into a single 256-byte-aligned `RowScratchLayout` arena that aliases sequential mixer/FFN/router/embedding phases (and reuses `d_normed` for `d_mixer`/`d_ffn_in`/`d_ffn_out`). With opt-in `NCX_IDX_OFFLOAD=1` (BF16-only), full indexer-key history lives in pinned mapped host RAM with an optional VRAM ring (`NCX_IDX_CACHE_TOKENS`). It walks the exact load order of trunk, state and scratch allocations (including the decode-only CPU expert buffers for `T <= 8`, `min(Tmax, 8)` logit rows for `golden`, the 512 MiB L2-flush buffer for `tkbench`, conditional PP workspace and expert tables), estimates pinned-host device page tables and predicts the pool shape.

Runtime load initializes CUDA, streams/events, cuBLAS and its workspace before the plan check; `make_plan()` uses the actual `ncx_mem_info` free/total memory and models the CUDA allocator footprint from the queried allocation granularity. Offline `ncx plan` uses the same accountant with `--gpu-total-gib` and `service_gib = 0` (no GPU required); `--gpu-actual` initializes the runtime and reports the measured service footprint. The predicted pool is within a few MiB of the final pool, while `setup_experts()` still measures the actual free VRAM after the pinned RAM tier is allocated before fixing the final pool bytes. A 16 MiB runtime headroom beyond the configured reserve (default 64 MiB) covers lazy CUDA module loading after `READY`; `reserve_gib`, `headroom_gib` and `free_after_gib` are reported in the plan. In POOL mode the 256 MiB pinned-H2D probe runs before the pool is sized and frees its transient host/device buffers before pool sizing, so the pool never has to fit inside the probe's footprint; a failed probe clears the CUDA error state and leaves CPU experts enabled. Elastic KV (`NCX_ELASTIC_KV=1`) is accounted from the shared `KvArena` growth rule: the initial mapping (8 MiB step per K/V/indexer-key region, clamped to the context reservation) is reserved from the pool budget and included in `state_gib`. With VMM available the POOL itself is a VMM range: when the context grows, tail pool granules are unmapped and the slot layout is trimmed before mapping the KV chunk, with the hot/scratch split recomputed from the scratch policy and a `kMinPoolSlots` (24) floor; `reset()` frees the KV chunks, maps the borrowed pool granules back, and restores the original slot layout. Borrowed-prefill (`pp_begin`) is skipped while elastic KV can still grow. In decode batches (`T <= 8`) the pool admits missing experts into hot slots when the whole batch fits; otherwise it processes them sequentially in groups through the uniform scratch region, so small pools cannot deadlock even with `--cpu-experts 0`.

## Separate CMake builds

- `engine/src/nemochonk/pack/CMakeLists.txt` builds `ncpack_core`, `ncpack_gpu`, `strata-nemochonk-pack`, and registers `nc_make_fixtures` plus `test_*.cpp` tests from `engine/tests/nemochonk/`. Options include `NEMOCHONK_CUDA`, `NEMOCHONK_HIP`, `NEMOCHONK_SYCL`, `STRATA_EXPERIMENTAL_SM60`, `NEMOCHONK_VENDORED_ZSTD`, and `STRATA_KEEP_SYMBOLS`.
- `engine/src/nemochonk/hip/CMakeLists.txt` builds the HIP variant of the native CLI/runtime (`strata-nemochonk`, `ncx`, tests/probes).
- `engine/src/nemochonk/sycl/ncsy/CMakeLists.txt` builds the SYCL runtime from `ncsy_*.cpp` and `ncx_pack.cpp`; the executable target is `ncsy` with output name `strata-nemochonk`.

## Tests

- Main CMake: `nc_unit_test`, `ncx_codeccheck`, `ncx_cli`, `ncx_super` (when `NCX_TEST_MODEL` is set), `nc_cuda_config`, `ncx_dsa_topk_diff_test`, `ncx_pool_policy_test`, `ncx_ram_budget_test`, `ncx_bench_json_test`, `ncx_cpu_expert_diff_test` (plus manual `sm_80+` binary `ncx_expert_gpu_diff_test`).
- Pack CMake: `nc_make_fixtures` plus `test_backend_shaders_and_targets`, `test_codecs_and_cpu_simd`, `test_hw_policy_and_adaptive_tiers`, `test_mixers_gdp_and_dsa_mqa`, `test_bitplane_head_and_sampler`, `test_engine_c1_c8_parity`, `test_tier1_accelerators`, `test_tier2_tekken_sam_grammar`, `test_tier3_ep_multigpu`, `test_tier3_pack_audit_and_guards`.
- `tools/nemochonk_pack_audit.py` audits packs and release directories; `tools/nemochonk_serve_fixes_test.py` exercises the `ncx serve` protocol.
