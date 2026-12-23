# Strata-nemochonk-6gb

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) focused on running **Mistral 5 NemoChonk Nano-95B-A7B-Preview** (95.2B total / 6.7B active) on **6 GB VRAM** with up to **1M context**.

## Pre-built `.strata` Packs

Download quantized packs (`Speed` 42.00 GiB, `Quality` 47.73 GiB) and `tokenizer-serve/` from Hugging Face:

- **Base (`mistralai/NemoChonk-Nano-95B-A7B-Preview`):** [`DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb`](https://huggingface.co/DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb)
- **Heretic / abliterated (`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`):** [`DewDgiP/NemoChonk-Nano-95B-A7B-Heretic-Strata-6gb`](https://huggingface.co/DewDgiP/NemoChonk-Nano-95B-A7B-Heretic-Strata-6gb)

Example (base `Speed` pack; for `Heretic`, use the repo ID and filenames from its model card):

```sh
hf download DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb \
  --include "NemoChonk-Nano-95B-A7B-Speed.strata" \
  --include "SHA256SUMS.txt" \
  --include "tokenizer-serve/*" \
  --local-dir models
```

> These packs require this fork (`ncx` + `python3 -m server`) and are not compatible with vanilla Strata or `llama.cpp`.

> **AI Development Disclosure:** The quantization code/recipes, 6 GB VRAM engine optimizations, and server changes in this fork were developed by AI models (LLM agents) under human direction and testing. Automated tests, pack audits, and reproducible conversion/evaluation scripts are included in the repository for independent verification.

## Requirements

- **Tested on:** RTX 4050 Laptop (6 GB VRAM, SM89) + 64 GB system RAM (hot experts cached in VRAM, remaining experts in system RAM without SSD spillover at `512k` with default `--park-mib 4096`; for `Quality` at `1m`, use `--park-mib 2048`).
- **Build:** CMake 3.24+, Ninja, C++20 compiler, CUDA Toolkit.
- **Server:** Python 3.10+ with `jinja2`.

## Build

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU (for example `89-real` for RTX 4050):

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build-nemochonk -j
ctest --test-dir build-nemochonk --output-on-failure
```

## Run

Defaults in `python3 -m server` are tuned for 6 GiB VRAM: `--ctx 524288` (`512k`), `--kv q8_0`, `--idx bf16`, `--park-mib 4096`, `--park-min-tokens 1024`, `--host 127.0.0.1`, `--port 8080`. It finds `ncx` via `--ncx`, `STRATA_NCX`, `PATH`, or `./build-nemochonk/ncx`.

512K context (default):

```sh
python3 -m server --model models/NemoChonk-Nano-95B-A7B-Speed.strata
```

1M context on 6 GB VRAM (BF16 indexer offloaded to host RAM + VRAM ring, recommended for quality):

```sh
python3 -m server --model models/NemoChonk-Nano-95B-A7B-Speed.strata \
  --ctx 1m --idx bf16-offload --tmax 1024
```

1M context on 6 GB VRAM (`Q8_0` indexer in VRAM, faster, with some deep-context degradation):

```sh
python3 -m server --model models/NemoChonk-Nano-95B-A7B-Speed.strata \
  --ctx 1m --idx q8_0
```

## Benchmarks

Full tables, methodology, and reproduction commands: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). The evaluation runs and report assembly were performed by LLM agents under human direction; the evaluation harness and public corpus are included in [`tools/eval/`](tools/eval/README.md) for independent reproduction.

**Testbed:** `NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, PCIe Gen4 x8)`, driver `620.85.02`, CUDA `13.5` (`sm_89`), `Intel Core i5-12450H (4P+4E, 12T)`, `64 GB DDR4-3200 (dual-channel)`, `ncx 0.1.85` (Git HEAD `47fce60e1`). On DDR5 / wider memory buses and more-threaded CPUs, decode and CPU-expert speed will be higher: ~55–71% of expert accesses in the 4K–512K speed runs are computed on CPU. `BF16` is the default DSA indexer; `Q8_0` is opt-in only.

### Quality — Public Reproducible Corpus

`tools/eval/corpora/public_corpus.json` (SHA-256 `5b290f7c59413fbbec0fddafb15e8af05a4adfcb943d82fa72cc239076cd9336`, 8 blocks, 4,132 tokens, 4,124 positions), full-vocabulary float64 metrics vs the original safetensors. `Net correct` is pack-correct minus Original-correct on confident flips (`Flip50 / Flip80`).

| Model | Full KLD micro | Full KLD macro | Rev KLD | NLL / PPL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 | Flip80 | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 0.000000 | 0.000000 | 0.000000 | 2.006702 / 7.438746 | +0.00% | 100.00% | 100.00% | 100.00% | 62.25% | — | — | — |
| Our Speed | 0.060824 | 0.054314 | 0.059850 | 1.999198 / 7.383130 | -0.75% | 92.48% | 88.49% | 99.27% | 62.29% | 31/2842 (1.091%) | 1/2060 (0.049%) | -4 / 0 |
| Our Quality | 0.029698 | 0.025237 | 0.024731 | 2.015597 / 7.505207 | +0.89% | 96.10% | 93.62% | 99.64% | 62.37% | 14/2842 (0.493%) | 1/2060 (0.049%) | -1 / 0 |
| Strata Compact | 0.138300 | 0.127497 | 0.142359 | 2.026846 / 7.590113 | +2.03% | 88.39% | 82.92% | 98.16% | 62.29% | 59/2842 (2.076%) | 6/2060 (0.291%) | -5 / -2 |
| Strata Ultra | 0.044061 | 0.038432 | 0.041203 | 2.006837 / 7.439744 | +0.01% | 95.03% | 91.25% | 99.42% | 62.39% | 14/2842 (0.493%) | 2/2060 (0.097%) | 2 / 0 |

### Quality — Private Held-Out Corpus

Closed held-out corpus (5 blocks, 2,767 tokens, 2,762 positions; text not redistributed, results reported by anonymized block only in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).

| Model | Full KLD micro | Full KLD macro | Rev KLD | NLL / PPL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 | Flip80 | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 0.000000 | 0.000000 | 0.000000 | 2.529321 / 12.544979 | +0.00% | 100.00% | 100.00% | 100.00% | 56.12% | — | — | — |
| Our Speed | 0.037876 | 0.039394 | 0.037250 | 2.517246 / 12.394416 | -1.20% | 92.51% | 88.54% | 99.49% | 55.83% | 8/1642 (0.487%) | 2/1178 (0.170%) | -2 / 0 |
| Our Quality | 0.012471 | 0.013030 | 0.012067 | 2.521224 / 12.443819 | -0.81% | 95.29% | 93.22% | 99.86% | 56.08% | 9/1642 (0.548%) | 0/1178 (0.000%) | 1 / 0 |
| Strata Compact | 0.117354 | 0.121105 | 0.116261 | 2.528796 / 12.538399 | -0.05% | 86.46% | 81.80% | 98.52% | 55.76% | 32/1642 (1.949%) | 4/1178 (0.340%) | 5 / 0 |
| Strata Ultra | 0.023061 | 0.024035 | 0.021593 | 2.528999 / 12.540950 | -0.03% | 94.28% | 91.06% | 99.82% | 55.97% | 10/1642 (0.609%) | 1/1178 (0.085%) | 0 / 0 |

### 6 GB VRAM Fit (`ncx plan --gpu-actual`)

Pass criterion: `rc == 0`, plan JSON has no `ok:false`, and `ram_pack_experts == 0` (no SSD spillover). All PASS plans pin 14,336 experts in RAM (`ram_pageable_experts=0`, `ram_pack_experts=0`, 38.281/42.876/30.717/42.213 GiB pinned for Our Speed / Our Quality / Strata Compact / Strata Ultra), with `0.062` GiB reserve and `5.69` GiB budget.

| Plan | Our Speed | Our Quality | Strata Compact | Strata Ultra |
|---|---|---|---|---|
| 512k default (park 4096, tmax 512) | PASS — 5.608/5.69 GiB | PASS — 5.609/5.69 GiB | FAIL — VRAM (fixed 5.812 + 0.062 > 5.685 GiB) | FAIL — VRAM (fixed 5.812 + 0.062 > 5.685 GiB) |
| 1m BF16 offload (park 2048, tmax 1024) | PASS — 5.608/5.69 GiB | PASS — 5.609/5.69 GiB | PASS — 5.609/5.69 GiB | PASS — 5.608/5.69 GiB |
| 1m Q8_0 opt-in (park 2048, tmax 512) | PASS — 5.608/5.69 GiB | PASS — 5.609/5.69 GiB | FAIL — VRAM (fixed 5.879 + 0.062 > 5.685 GiB) | FAIL — VRAM (fixed 5.879 + 0.062 > 5.685 GiB) |

### Speed (`ncx bench`, `NCX_BENCH_DEEP=1`)

Cells are `prefill / decode tok/s`. Environment: `NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=bf16 NCX_BENCH_DEEP=1`, CPU experts auto (`NCX_CPU_EXPERTS` unset); VRAM used 5.62 GiB / 69 MiB free in every PASS run; all PASS runs report `ssd_reads=false` and `expert_pack_accesses=0` (0 disk reads at 32K+).

| Run | Our Speed | Our Quality | Strata Compact | Strata Ultra |
|---|---|---|---|---|
| 4K (4,096 ids, ctx 8192) | 559.0 / 27.79 | 472.0 / 25.65 | 840.3 / 28.40 | 776.1 / 26.54 |
| 32K (ctx 524288, park 4096) | 572.0 / 27.68 | 488.3 / 24.98 | FAIL (VRAM) | FAIL (VRAM) |
| 128K (ctx 524288, park 4096) | 525.5 / 29.47 | 455.6 / 25.49 | FAIL (VRAM) | FAIL (VRAM) |
| 512K deep (520,192 ids, ctx 524288, park 4096) | 413.5 / 26.24 | 370.3 / 23.25 | FAIL (VRAM) | FAIL (VRAM) |
| 1M BF16 offload 32K (ctx 1048576, park 2048) | 654.9 / 25.78 | 576.6 / 23.72 | 776.8 / 24.93 | 745.4 / 23.41 |
| 1M BF16 offload 128K (ctx 1048576, park 2048) | 542.8 / 18.99 | 488.1 / 17.94 | 623.9 / 18.31 | 601.5 / 17.04 |
| 1M BF16 offload 524,288 (ctx 1048576, park 2048) | 330.5 / 8.73 | 310.3 / 8.46 | not run | not run |
| 1M Q8_0 opt-in 128K (ctx 1048576, park 2048) | 526.3 / 29.46 | not measured (plan PASS) | FAIL (plan, VRAM) | FAIL (plan, VRAM) |

Important: `1M BF16 offload` uses `--idx bf16-offload` (the default indexer is `BF16`); `1M Q8_0 opt-in` is not the default recommendation. Full 32K/128K/512K/1M tables, block breakdowns, and the BF16 vs Q8_0 indexer comparison (`4K`–`128K`) are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Models

- Mistral 5 NemoChonk Nano-95B-A7B

## Backends

- NVIDIA CUDA
- AMD HIP/ROCm (untested)
- Intel SYCL (untested)

## Documentation

- [server/README.md](server/README.md) — OpenAI-compatible HTTP/SSE server, flags, and endpoints.
- [docs/NEMOCHONK.md](docs/NEMOCHONK.md) — `ncx` runtime, planner, env vars, commands, and pack format.
- [docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md](docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md) — engine architecture and file map.
- [docs/nemochonk/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md](docs/nemochonk/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md) — CMake builds and porting guide.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — quality (public and private held-out), 6 GB VRAM fit, speed, and BF16 vs Q8_0 indexer benchmarks.
- [tools/recipes/README.md](tools/recipes/README.md) — reproducing `Speed` and `Quality` `.strata` packs from original safetensors.
- [tools/eval/README.md](tools/eval/README.md) — public full-vocabulary KLD evaluation harness.

## License

Strata is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Niko1221 and the Strata contributors.

Third-party components are covered by their own licenses: see [NOTICE.md](engine/src/nemochonk/NOTICE.md) and the [bundled decoder license](engine/third_party/zstd-dec/LICENSE). Their notices must be retained when redistributing source or binaries.

## Acknowledgments & Attribution

- **Strata** (upstream engine) — MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
- **Mistral 5 NemoChonk Nano 95B-A7B** (original model weights, not included in this repository) — Mistral 5 Ecosystem Open-Weight License (Attribution notice: `2026 - Mistral`). Any redistributed `.strata` weight packs derived from the original model must retain the original model license and attribution notice.
- **Rank-1 Hessian polish idea** — inspired by the centered rank-1 coordinate descent rule described in [`ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF`](https://huggingface.co/ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF). The quantization code in `tools/quant/` was implemented independently for `S*_K` codecs, and calibration activations were collected independently.
