# AGENTS.md

Engine tree for Mistral 5 NemoChonk (`strata-nemochonk`) and the `.strata` pack runtime (`ncx`).
Engine version source: `engine/CMakeLists.txt` (`0.1.85`).

## Where things are

- `engine/CMakeLists.txt` — shared version and optional parent entry (`STRATA_BUILD_NEMOCHONK`, `STRATA_ENABLE_CUDA`, `STRATA_HIP_GFX906`, `STRATA_BUILD_TESTS`).
- `engine/src/nemochonk/CMakeLists.txt` — main CMake build; targets `strata-nemochonk`, `ncx`, `nc_unit_test`, `ncx_cpu_expert_test`; CTest cases `nc_unit_test`, `ncx_codeccheck`, `ncx_cli`, `nc_cuda_config`.
- `engine/src/nemochonk/nc_*` — native engine: CLI/HTTP (`nc_main.cpp`, `nc_http_server.hpp`), loader and runtime (`nc_engine.*`, `nc_gguf.hpp`, `nc_safetensors.hpp`), kernels (`nc_kernels.*`, `nc_kquant_kernels.cu`), CPU experts (`nc_cpu_mxfp4*`), tokenizer/sampler (`nc_tekken*`, `nc_sampling.hpp`).
- `engine/src/nemochonk/ncx/` — `.strata` runtime `ncx`: pack reader (`ncx_pack.*`), codecs (`ncx_codec.cuh`), trunk/expert kernels (`ncx_kernels.*`, `ncx_expert_*`), CPU expert pool (`ncx_cpu_expert*`), planner/CLI/serve/tkbench (`ncx_main.cu`, `ncx_serve.inc`, `ncx_tkbench.inc`), peer/elastic/PP helpers.
- `engine/src/nemochonk/pack/` — separate pack-engine CMake build and sources (`nemochonk_*`, `sycl/`).
- `engine/src/nemochonk/hip/` — HIP CMake entry and probes.
- `engine/src/nemochonk/sycl/ncsy/` — SYCL runtime (`ncsy` target, output name `strata-nemochonk`), own `CMakeLists.txt` and `README.md`.
- `engine/include/strata/` — public headers (`nemochonk/`, `quant/`, `artifact/`, `hip_compat/`, `sycl_compat/`, `kernels/`).
- `engine/tests/nemochonk/` — CTest scripts (`check_ncx_cli.py`, `check_cuda_config.py`), reference/fixture generator (`nemochonk_pyref.py`), C++ tests (`test_*.cpp`).
- `engine/third_party/zstd-dec/` — bundled zstd decoder.
- `tools/` — `nemochonk_native_s6_convert.py` (original safetensors → Native-S6 pack), `nemochonk_pack_audit.py`, `nemochonk_serve_fixes_test.py`.
- `docs/` — [docs/NEMOCHONK.md](docs/NEMOCHONK.md), `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md`, `docs/nemochonk/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md`.

## Build and check

Main CUDA build:

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build-nemochonk -j
ctest --test-dir build-nemochonk --output-on-failure
```

- `-DNEMOCHONK_HIP=ON` builds the HIP path instead of CUDA.
- The parent `engine/CMakeLists.txt` adds `src/nemochonk` with `-DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_ENABLE_CUDA=ON`.
- Separate CMake entry points: `engine/src/nemochonk/pack/CMakeLists.txt`, `engine/src/nemochonk/hip/CMakeLists.txt`, `engine/src/nemochonk/sycl/ncsy/CMakeLists.txt`.

Direct checks:

```sh
./build-nemochonk/ncx codeccheck
./build-nemochonk/ncx s5check --model PACK
./build-nemochonk/ncx plan --model PACK --ctx 8192 --tmax 128
python3 tools/nemochonk_pack_audit.py --file PACK --verify-sha256
```

`ncx` plan flags: `--model`, `--ctx`, `--tmax`, `--gpu-total-gib`, `--gpu-actual`, `--vram-gib`, `--vram-reserve-mib`, `--taps golden|tkbench` (golden logit rows are capped at `min(Tmax, 8)`; tkbench adds the 512 MiB flush buffer). Runtime load, `--gpu-actual` and offline `plan` share one allocation accountant; runtime initializes CUDA/streams/events/cuBLAS workspace before checking actual free VRAM, models CUDA allocator granularity and pinned page tables, keeps the configured reserve (64 MiB default) plus a 16 MiB lazy-loading headroom, and `setup_experts()` still measures the final pool after the pinned RAM tier is allocated. The 256 MiB pinned-H2D probe runs before POOL sizing and is freed first. With `NCX_ELASTIC_KV=1` the plan includes the KV arena's initial mapping in `state`, backs the POOL with VMM granules, and grows KV by unmapping/trimming pool tail granules (restored on `reset()`).

## Rules for changes

- Read a file before editing it. Check every return; no silent failures.
- Keep `nemochonk_bitplane_head`, GGUF `nextn_predict_layers`, `NCX_SPEC_TAIL`, `kMaxTreeNodes`, `kMaxBatchRows`.
- No stubs, placeholders or dead code; removed features must be rejected explicitly.
- Keep `git diff --check` clean.
- Do not commit or push without explicit instruction.
- When porting or adapting code or fixes from upstream (`Niko1221/Strata`), credit the source in the commit message body (e.g. `Adapted from Niko1221/Strata@<sha> (#<issue/PR>)`) and preserve any third-party license/NOTICE entries.
- Update tests when behavior changes; keep changes uncommitted unless asked.
