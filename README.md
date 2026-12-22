# Strata

A fork of Strata focused on running Mistral 5 NemoChonk Nano-95B-A7B on systems with 6GB VRAM.

## Models

- Mistral 5 NemoChonk Nano-95B-A7B

## Backends

- NVIDIA CUDA
- AMD HIP/ROCm (untested)
- Intel SYCL (untested)

## Documentation

See [docs/NEMOCHONK.md](docs/NEMOCHONK.md).

## License

Strata is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Niko1221 and the Strata contributors.

Third-party components are covered by their own licenses: see [NOTICE.md](engine/src/nemochonk/NOTICE.md) and the [bundled decoder license](engine/third_party/zstd-dec/LICENSE). Their notices must be retained when redistributing source or binaries.

## Acknowledgments & Attribution

- **Strata** (upstream engine) — MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
- **Mistral 5 NemoChonk Nano 95B-A7B** (original model weights, not included in this repository) — Mistral 5 Ecosystem Open-Weight License (Attribution notice: `2026 - Mistral`). Any redistributed `.strata` weight packs derived from the original model must retain the original model license and attribution notice.
- **Rank-1 Hessian polish idea** — inspired by the centered rank-1 coordinate descent rule described in [`ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF`](https://huggingface.co/ilmmatias/NemoChonk-Nano-95B-A7B-Preview-ZNQ-GGUF). The quantization code in `tools/quant/` was implemented independently for `S*_K` codecs, and calibration activations were collected independently.
