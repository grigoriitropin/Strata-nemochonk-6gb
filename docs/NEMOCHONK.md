# Mistral 5 NemoChonk engine and `.strata` runtime

Engine version: `0.1.85` (`engine/CMakeLists.txt`).

The tree provides:

- `strata-nemochonk` — native engine CLI, benchmark runner, stdin/stdout serve mode, and OpenAI-compatible HTTP+SSE server.
- `ncx` — runtime for `.strata v3.1` packs: pack loader, VRAM planner, GPU kernels, CPU expert pool, serve mode, golden-vector checks, and benchmarks.

Architecture and file map: [NEMOCHONK_ENGINE_ARCHITECTURE.md](nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md).
Build options and integration details: [NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md](nemochonk/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md).

## Build

Requirements: CMake 3.24+, Ninja, C++20 compiler, and a CUDA Toolkit for the default NVIDIA build.
Set `CMAKE_CUDA_ARCHITECTURES` to the target GPU (for example `89-real` for RTX 4050); if omitted, CMake selects a default list based on the CUDA version.

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build-nemochonk -j
```

Targets:

- `strata-nemochonk` — native engine CLI/HTTP server (`nc_main.cpp`).
- `ncx` — `.strata` runtime (`ncx/ncx_main.cu`).
- `nc_unit_test` — native engine unit tests.
- `ncx_cpu_expert_test` — `ncx` CPU expert test binary.

`-DNEMOCHONK_HIP=ON` selects the HIP build instead of CUDA.
The parent `engine/CMakeLists.txt` adds `src/nemochonk` when configured with `-DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_ENABLE_CUDA=ON`.

Separate entry points:

- `engine/src/nemochonk/pack/CMakeLists.txt` — pack-engine CMake build and CTest suite.
- `engine/src/nemochonk/hip/CMakeLists.txt` — HIP CMake build.
- `engine/src/nemochonk/sycl/ncsy/CMakeLists.txt` — Intel SYCL runtime; see [sycl/ncsy/README.md](../engine/src/nemochonk/sycl/ncsy/README.md).

## Tests and checks

```sh
ctest --test-dir build-nemochonk --output-on-failure
```

Registered CTest cases in the main build:

- `nc_unit_test`
- `ncx_codeccheck`
- `ncx_cli` (when Python 3 is found)
- `nc_cuda_config` (NVIDIA + Ninja/Makefiles + Python 3)

Direct checks:

```sh
./build-nemochonk/ncx codeccheck
./build-nemochonk/ncx s5check --model /path/to/model.strata
python3 tools/nemochonk_pack_audit.py --file /path/to/model.strata --verify-sha256
```

The pack engine in `engine/src/nemochonk/pack/` registers its own CTest suite (`nc_make_fixtures` plus `test_*` targets from `engine/tests/nemochonk/`).

## Native `strata-nemochonk`

Usage summary (`strata-nemochonk --help`):

```text
strata-nemochonk --info --model DIR
strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]
strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]
strata-nemochonk --model DIR --serve [options]
strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]
```

`--model PATH` accepts a Hugging Face safetensors directory or a GGUF file/directory (auto-detected).
`--port` starts the OpenAI-compatible HTTP+SSE server (`/v1/chat/completions`, `/v1/models`, `/props`, `/health`); `--serve` uses the stdin/stdout line protocol.
See `nc_main.cpp` (`print_usage`) for the full option list.

## `ncx` runtime

`ncx` loads `.strata v3.1` packs and keeps the trunk on the GPU in its stored codec:

- `S5_K` / `S6_K` trunk tensors stay as packed superblocks (166 / 198 bytes per 256 weights) and use packed GEMV paths;
- `S8_K` is re-laid out on the GPU into int8 plus per-64 scales;
- other trunk codecs fall back to BF16;
- the embedding table stays in host RAM;
- routed experts stay packed in VRAM where loaded and are decoded on the fly (`S2_E8P`, `S3_K`, `MXFP4`); pool misses can be computed on the CPU by `ncx_cpu_expert` (the default worker count is one per physical core; `--cpu-experts N` overrides it).

### Commands

```sh
ncx plan    --model PACK --ctx N --tmax N [--gpu-total-gib G] [--vram-gib G] [--vram-reserve-mib M] [--taps golden|tkbench]
ncx serve   --model PACK --ctx N --tmax N [--prefix-cache 0|1] [--max-ckpts N]
ncx s5check --model PACK
ncx codeccheck
ncx run     --model PACK --ids 1,2,3 [--gen N]
ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N] [--teacher-dir DIR]
ncx tkbench --model PACK --ctx N --tmax N
ncx dumptaps --model PACK --ids 1,2,3 --taps DIR
```

Additional commands and options are defined in `ncx_main.cu`.

#### `plan`

`ncx plan` prints one JSON line with the VRAM breakdown:

```json
{"context_gib":0.780,"trunk_gib":2.928,"state_gib":0.105,"scratch_gib":1.016,"experts_gib":0.487,"expert_mode":"pool","pool_slots":156,"planned_start_vram_gib":5.315,"budget_gib":5.69}
```

- `--ctx` sets the maximum context; `--tmax` sets the maximum rows processed in one prefill chunk/scratch allocation.
- `expert_mode` is `full` when all routed experts fit in the remaining budget, otherwise `pool`.
- `--taps golden` accounts for the sliced LM-head buffers (`kLmHeadChunk = 32768`, logits rows `min(Tmax, 128)`) used by `golden`.
- `--taps tkbench` accounts for the 512 MiB L2-flush buffer allocated before the expert pool for `tkbench`.

#### `serve`

`ncx serve` speaks the stdin/stdout line protocol:

- startup: `INFO ...` lines, then `READY <max_ctx> stop`;
- input:
  - `GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma-separated token ids>`
  - `STOP` — cancels the `GEN` it follows
  - `QUIT` / `EXIT` — exits
- output: optional `RESUME <n>`, `PP <done> <total> <ms> <tok/s>`, `T <id>` per generated token, `DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <reused> <expert_hits> <expert_lookups>`, and `ERR <reason>` on invalid input.

#### `golden`, `s5check`, `codeccheck`, `tkbench`

- `golden` writes teacher-forced top-64 ids/values and logsumexp per position to `OUT/<id>.bin`; `--teacher-dir` adds teacher top-64 values.
- `s5check` reads the Section 5 golden records of `PACK`, decodes the codec vectors on the GPU, and compares decoded values and dot products with the stored references.
- `codeccheck` runs a synthetic `S5_K`/`S6_K` decode, packed GEMV (`M = 1..8`, FP32/BF16), and `xprep` + FWHT128 check without a model file.
- `tkbench` times single-token trunk kernels with an L2 flush between iterations.

## `.strata` pack layout

Packs are page-aligned to 16 KiB and carry six sections:

| Section | Contents |
| --- | --- |
| 0 | ZSTD-compressed JSON manifest (trunk tensor table, expert metadata, Section 2/5 metadata, `source_metrics`) |
| 1 | Trunk tensor data |
| 2 | Routing priors / metadata |
| 3 | Expert directory entries |
| 4 | Expert slabs |
| 5 | Golden codec vectors (JSON header + binary records) |

Section 5 records in the current `Compact-S5S6` pack cover `S2_E8P`, `S3_K`, `S6_K`, `S8_K`, `MXFP4`, and `S5_K`; `ncx s5check` verifies all records.
Source-pack quality metrics are stored under `source_metrics` in the manifest rather than as active quality claims of a repacked pack; the audit tool treats them separately.

## Tools

- `tools/nemochonk_pack_audit.py` — `.strata` pack / release-directory auditor:
  - `--file PACK [--verify-sha256] [--json]`
  - `--release-dir DIR [--strict] [--verify-sha256] [--json]`
  - `--quality-gate-endpoint URL [--json]`
- `tools/nemochonk_serve_fixes_test.py <ncx> <pack> <prompts.json>` — manual `ncx serve` protocol checks.
- `engine/tests/nemochonk/nemochonk_pyref.py make-all OUT_DIR` — builds synthetic `.strata` fixtures and reference outputs for the pack-engine CTest suite.

## License

Strata is MIT licensed. Third-party notices are in [NOTICE.md](../engine/src/nemochonk/NOTICE.md) and [engine/third_party/zstd-dec/LICENSE](../engine/third_party/zstd-dec/LICENSE).
