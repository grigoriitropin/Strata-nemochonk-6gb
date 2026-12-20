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
- `BF16` tensors decode directly through the `BF16` matrix path (used by the embedding rows and by dense trunk matrices stored as BF16);
- other trunk codecs fall back to BF16;
- the embedding table stays in host RAM;
- GDP packs may keep the fused `attention.w_gdp_in.weight` row block or split it into the core `attention.w_gdp_in.weight` plus BF16 `attention.w_decay.weight` and `attention.w_beta.weight` (both layouts are accepted; the split form avoids storing decay/beta inside the packed matrix);
- routed experts stay packed in VRAM where loaded and are decoded on the fly (`S2_E8P`, `S3_K`, `MXFP4`); pool misses can be computed on the CPU by `ncx_cpu_expert` (the default worker count is one per physical core; `--cpu-experts N` overrides it); when a decode batch (`T <= 8`) has more missing experts than the hot region can hold at once, they are processed sequentially in groups through the scratch region.

The device planner initializes the CUDA runtime, streams/events, cuBLAS and its workspace first, then measures actual free VRAM for the runtime check. It accounts for the remaining allocation sizes (including the decode-only CPU expert scratch), the device page tables of pinned host memory, the CUDA allocator granularity footprint, and a 16 MiB runtime headroom for lazy CUDA module loading. The default configured reserve is 64 MiB. On POOL cards the pinned-H2D link probe (a transient 256 MiB device buffer) runs before the expert pool is sized and is freed before the pool allocation, so a small reserve cannot starve the probe; a failed probe clears the CUDA error state and leaves CPU experts enabled. The final expert pool size is still measured after the pinned RAM tier is allocated. With `NCX_ELASTIC_KV=1` the planner includes the arena's initial physical mapping in `state_gib`: each DSA layer's K/V/indexer-key regions map at least an 8 MiB step clamped to the full-context reservation (ctx=8192 maps all 80 MiB on the first chunk). The POOL is backed by VMM granules in that mode, so further KV growth unmaps tail pool granules (preserving the 64 MiB reserve and 16 MiB headroom), recomputes the hot/scratch split with the same scratch policy as load, and never shrinks below the 24-slot pool minimum; `reset()` remaps the borrowed granules and restores the slot layout.

### Commands

```sh
ncx plan    --model PACK --ctx N --tmax N [--gpu-total-gib G | --gpu-actual] [--vram-gib G] [--vram-reserve-mib M] [--taps golden|tkbench]
ncx serve   --model PACK --ctx N --tmax N [--prefix-cache 0|1] [--max-ckpts N] [--ckpt-every N] [--ckpt-root-min N] [--park-mib N] [--park-min-tokens N]
ncx s5check --model PACK
ncx codeccheck
ncx run     --model PACK --ids 1,2,3 [--gen N]
ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N] [--teacher-dir DIR]
ncx tkbench --model PACK --ctx N --tmax N
ncx dumptaps --model PACK --ids 1,2,3 --taps DIR
ncx bench   --model PACK --prompts prompts.json --ids 1024 --gen 128 --ctx 8192 --tmax 1024 [--out out.json]
ncx gen     --model PACK --prompts prompts.json --first-prompt N --max-prompts M --gen G [--ctx N --tmax N]
```

Additional commands and options are defined in `ncx_main.cu`.

#### `plan`

`ncx plan` prints one JSON line with the VRAM breakdown. On a GPU with `--gpu-actual`:

```json
{"mode":"actual","service_gib":0.130,"trunk_gib":3.268,"state_gib":0.105,"scratch_gib":0.957,"allocator_gib":0.204,"pinned_gib":0.087,"experts_gib":0.859,"experts_bytes":921911296,"expert_mode":"pool","pool_slots":275,"planned_used_gib":5.608,"planned_start_vram_gib":5.608,"free_after_gib":0.077,"reserve_gib":0.062,"headroom_gib":0.016,"runtime_headroom_gib":0.016,"budget_gib":5.69}
```

- `--ctx` sets the maximum context; `--tmax` sets the maximum rows processed in one prefill chunk/scratch allocation.
- The default offline mode needs no GPU: it uses `--gpu-total-gib` (default `94.97`) as the budget, reports `service_gib = 0`, and accumulates the real requested allocation sizes. When the CUDA driver reports an allocation granularity it also models the allocator footprint (`allocator_gib`); without a driver it uses the requested-size sum.
- `--gpu-actual` initializes the CUDA runtime, streams/events, cuBLAS and workspace, and computes the plan from actual free VRAM through `ncx_mem_info`/`cudaMemGetInfo`. It cannot be combined with `--gpu-total-gib`.
- `expert_mode` is `full` when all routed experts fit in the remaining budget, otherwise `pool`; `experts_bytes`/`pool_slots` are the predicted pool allocation.
- `service_gib` is the measured runtime service footprint (CUDA context, streams/events, cuBLAS workspace); `state_gib` includes the full KV allocation for plain mode and the initial KV mapping for `NCX_ELASTIC_KV=1`; `allocator_gib` is the device allocator rounding/granularity footprint over the requested bytes; `pinned_gib` is the estimated device page-table cost of pinned host memory; `free_after_gib` is the predicted free VRAM after load (`reserve_gib` + `headroom_gib` are kept free by construction).
- `--taps golden` accounts for `min(Tmax, 8)` logit rows (logit batches use packed GEMV; there is no sliced LM-head chunk).
- `--taps tkbench` accounts for the 512 MiB L2-flush buffer allocated before the expert pool for `tkbench`.
- `runtime_headroom_gib` is kept free beyond the configured reserve so the reserve remains available after lazy CUDA module loading; runtime load and `--gpu-actual` use the same accounting code.
- `--vram-gib` caps the total device-memory budget; `--vram-reserve-mib` overrides the reserve when no `--vram-gib` cap is given (same policy as runtime load; the arch default is 64 MiB). The final runtime pool size is measured after the pinned RAM tier is actually allocated; the pinned-H2D probe is complete and freed before that pool sizing.

`ncx bench` reports VRAM hits, PCIe expert loads and CPU expert computes separately:
`expert_hit_rate` is the VRAM hit share over all routed expert accesses (`expert_requests = expert_vram_hits + expert_pcie_loads + expert_cpu_computes`), not only over GPU cache lookups. Use a real prompt file and `NCX_BENCH_DEEP=1` to decode from the end of the last prefill rather than from a short reset prompt.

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
- `codeccheck` runs synthetic `S5_K`/`S6_K`/`BF16` decode, packed GEMV (`M = 1..8`, FP32/BF16), `xprep` + FWHT128, and split 4-way BF16 extraction checks without a model file.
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

Section 5 records in the `Native-S6` pack cover `S6_K` and `MXFP4`; `ncx s5check` verifies all records. The records are generated from the converter's own vectors, not copied from another pack.
Source-pack quality metrics are stored under `source_metrics` in the manifest rather than as active quality claims of a repacked pack; the audit tool treats them separately.

## Tools

- `tools/nemochonk_native_s6_convert.py` — streaming converter from the original NemoChonk safetensors checkpoint to a Native-S6 `.strata` pack: `S6_K` + FWHT128 trunk matrices (FP8 E4M3 roundtrip applied identically where `.qscale_weight` exists), BF16 dense/embedding paths, split BF16 GDP decay/beta, bit-exact planar MXFP4 expert slabs, rank-uniform routing prior from the original router biases, and generated Section 5 vectors. It writes Section 0–5 with alignment and SHA-256 and links the output atomically.
- `tools/nemochonk_pack_audit.py` — `.strata` pack / release-directory auditor:
  - `--file PACK [--verify-sha256] [--json]`
  - `--release-dir DIR [--strict] [--verify-sha256] [--json]`
  - `--quality-gate-endpoint URL [--json]`
- `tools/nemochonk_serve_fixes_test.py <ncx> <pack> <prompts.json>` — manual `ncx serve` protocol checks.
- `engine/tests/nemochonk/nemochonk_pyref.py make-all OUT_DIR` — builds synthetic `.strata` fixtures and reference outputs for the pack-engine CTest suite.

## License

Strata is MIT licensed. Third-party notices are in [NOTICE.md](../engine/src/nemochonk/NOTICE.md) and [engine/third_party/zstd-dec/LICENSE](../engine/third_party/zstd-dec/LICENSE).
