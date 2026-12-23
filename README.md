# Strata-nemochonk-6gb

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) focused on running **Mistral 5 NemoChonk Nano-95B-A7B-Preview** (95.2B total / 6.7B active) on **6 GB VRAM** with up to **1M context**.

## Pre-built `.strata` Packs

Download quantized packs (`Speed` 42.00 GiB, `Quality` 47.73 GiB) and `tokenizer-serve/` from Hugging Face: [`DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb`](https://huggingface.co/DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb).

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

Quality and speed benchmarks will be added after the fresh eval pass on the final engine. Note that the evaluation runs and reports are also conducted by LLM agents; the evaluation harness and public corpus are included in [`tools/eval/`](tools/eval/README.md) for independent reproduction.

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
