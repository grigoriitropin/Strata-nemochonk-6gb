# Benchmarks

Fresh benchmark results for the four `NemoChonk-Nano-95B-A7B` `.strata` packs on the final
`ncx 0.1.85` engine, measured against the original unquantized
`mistralai/NemoChonk-Nano-95B-A7B-Preview` safetensors checkpoint.

> **AI execution disclosure:** The evaluation runs and report assembly for this document were
> performed by LLM agents under human direction and testing. The public evaluation harness and
> corpus are included in [`tools/eval/`](../tools/eval/README.md) so the public numbers can be
> independently reproduced.

## Testbed & Methodology

### Testbed

| Item | Value |
| --- | --- |
| GPU | `NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, PCIe Gen4 x8)` (6141 MiB total VRAM) |
| Driver / CUDA | NVIDIA driver `620.85.02`; CUDA `13.5` (`sm_89`); `nvcc` V13.5.79 |
| CPU | `Intel Core i5-12450H (4P+4E, 12T)` (8 physical cores, 12 logical threads, up to 4400 MHz) |
| RAM | `64 GB DDR4-3200 (dual-channel)` (62.533 GiB visible to the OS; 35.266 GiB zram swap, compressed in RAM) |
| OS | Linux 7.3.9-arch1-1 x86_64, glibc 2.44 |
| Engine | `ncx 0.1.85` — `strata-nemochonk 0.1.85 (ncx runtime, NemoChonk .strata v3.1, CUDA)`, Release, `CMAKE_CUDA_ARCHITECTURES=89-real` |
| Git HEAD | `47fce60e1` (`47fce60e153edfd6e30d680ebac1e973257adc31730b98da4cf569946dd9705c`, branch `main`, clean tree) |
| CTest | 10 tests: 9 passed, 1 skipped (`ncx_super`), 0 failed (29.2 s) |

> **Memory / CPU scaling note:** On DDR5 or wider memory buses, and on CPUs with more threads,
> decode speed and CPU-expert throughput will be higher because a large share of expert accesses
> are computed on the CPU — **~55–71%** of expert accesses in the 4K–512K speed runs below. The
> numbers in this document are for DDR4-3200 dual-channel and 12 threads.

### Build and environment

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real
cmake --build build-nemochonk -j
ctest --test-dir build-nemochonk --output-on-failure
```

### Packs

All four packs were SHA-256 verified before benchmarking. Sizes are exact from the files
(GB = 10^9 bytes, GiB = 2^30 bytes).

| Pack | Role | File | Size (GB) | Size (GiB) | Bytes | SHA-256 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Our Speed | this fork | `NemoChonk-Nano-95B-A7B-Speed.strata` | 45.099467 | 42.002151 | 45,099,466,752 | `b2b73859f9d9b375ac0e35bb46cab57eca360ea7c6bb83bc684223b19536f487` |
| Our Quality | this fork | `NemoChonk-Nano-95B-A7B-Quality.strata` | 51.245859 | 47.726425 | 51,245,858,816 | `824885ecfc99c668b6f08070743720eba612f0eddf94f90d8900d8b5a54d2fda` |
| Strata Compact | upstream Strata reference | `NemoChonk-Nano-95B-A7B-Compact.strata` | 38.153667 | 35.533371 | 38,153,666,560 | `27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812` |
| Strata Ultra | upstream Strata reference | `NemoChonk-Nano-95B-A7B-Ultra.strata` | 50.699125 | 47.217239 | 50,699,124,736 | `ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c` |

Reference original safetensors: 4 shards, `63,290,582,542` bytes (`63.290583 GB` / `58.943948 GiB`).
All packs share 28 MoE layers, 512 experts per layer (14,336 expert slabs), 869 tensors
(`Our Speed`, `Our Quality`) or 805 tensors (`Strata Compact`, `Strata Ultra`).

**Codecs:**

| Pack | Manifest tier | Expert slabs (14,336) | All-tensor codecs |
| --- | --- | --- | --- |
| Our Speed | `speedv3_43` | W1 `MXFP4_R1D2` (14,336) / W2 `S3_K` (FWHT128 + IW + rank-1; 14,336) | `BF16` 385, `F32` 337, `S4_K` 22, `S5_K` 38, `S6_K` 37, `S8_K` 49, `U8` 1 |
| Our Quality | `quality_41` | W1 `MXFP4_R1D2` (14,336) / W2 `MXFP4_W2_R1D2` (14,324) + raw `MXFP4` fallback (12) | `BF16` 386, `F32` 337, `S6_K` 97, `S8_K` 48, `U8` 1 |
| Strata Compact | `compact` | `S2_E8P` 15,726, `S3_K` 5,261, `MXFP4` 7,685 (W1: 9,197 / 2,393 / 2,746; W2: 6,529 / 2,868 / 4,939) | `BF16` 156, `F32` 502, `S6_K` 1, `S8_K` 145, `U8` 1 |
| Strata Ultra | `ultra` | `S2_E8P` 1,839, `S3_K` 2,663, `MXFP4` 24,170 (W1: 1,211 / 1,907 / 11,218; W2: 628 / 756 / 12,952) | `BF16` 156, `F32` 502, `S8_K` 146, `U8` 1 |

`Our Quality` uses strict `MXFP4_R1D2` W1 scale encoding (`u64 r1_d2`) and
`MXFP4_W2_R1D2` W2 scale encoding (`r1_d2` + escapes, raw MXFP4 fallback when the blob is
>= 98,304 B; 12 experts). `Our Speed` uses `r1_d2_u64` W1 and `S3_K` W2 with FWHT128 + IW +
rank-1. Compact/Ultra use FWHT on both W1 and W2.

### Quality methodology

- **Public corpus:** [`tools/eval/corpora/public_corpus.json`](../tools/eval/corpora/public_corpus.json),
  SHA-256 `5b290f7c59413fbbec0fddafb15e8af05a4adfcb943d82fa72cc239076cd9336`, 8 blocks,
  **4,132 tokens**, **4,124 next-token positions**.
- **Private held-out corpus:** a closed held-out corpus (5 blocks, **2,767 tokens**, **2,762
  positions**) evaluated with the same harness; its text is not redistributed and its block names
  are anonymized below as `Block 1`–`Block 4` and `Block 5 (special)`.
- **Logits:** original safetensors logits were produced on CPU by
  `tools/eval/runner_original.py` + `original_kernels.c` (`float32`, `--threads 12`, 0 MiB VRAM);
  pack logits were dumped by `ncx golden` with `NCX_CPU_EXPERTS=0` (GPU-only, bit-reproducible,
  `--ctx 1024 --tmax 1024`).
- **Metrics:** all probabilities, KLD, and NLL values are computed in `float64` over the full
  `262,144`-token vocabulary. `Full KLD = KL(P_orig || P_pack)`, `Reverse KLD =
  KL(P_pack || P_orig)`. `NLL/PPL`, `ΔNLL`, `ΔPPL%`, `Top-1 %`, `Top-5 overlap`, `Orig Top-1
  in Pack Top-5 %`, `GT Top-1 Acc %`, and `Flip50/Flip80` in the summary tables are micro
  (pooled over all positions). `Full KLD macro` is the equal-weight mean over blocks; `p95/p99/max`
  in the summary table are over the pooled micro positions (`numpy.percentile`, linear
  interpolation). Per-block tables report per-block values with delta versus the original block
  NLL/PPL. `Flip50`/`Flip80` = Original top-1 probability `>= 0.5` / `>= 0.8` and pack top-1
  differs; cells show `flips/confident (rate among confident)`. `Net correct` =
  `flip50_net_pack_minus_orig_correct / flip80_net_pack_minus_orig_correct` (pack correct on
  flips minus Original correct on flips).
- **Validation:** all logit files had the expected size and zero NaN/Inf (20,620 finite rows on
  public: Original + 4 packs × 4,124; 13,810 finite rows on private: Original + 4 packs × 2,762),
  original NLL/top-5 matched metadata, and golden top-64 ids/values matched logits exactly.

### Exact commands (public quality pass)

```sh
# 1. Original safetensors reference logits (CPU float32)
python3 tools/eval/runner_original.py \
  --model-dir /path/to/mistral-5-nemochonk-original \
  --corpus tools/eval/corpora/public_corpus.json \
  --out-logits "$OUT/orig_logits.f32" \
  --meta-out "$OUT/orig_logits_meta.json" \
  --kernels-so "$OUT/original_kernels.so" \
  --threads 12

# 2. Pack logits (GPU-only, per pack; prompts.json follows corpus block order)
NCX_CPU_EXPERTS=0 ./build-nemochonk/ncx golden \
  --model "models/NemoChonk-Nano-95B-A7B-$PACK.strata" \
  --prompts "$OUT/prompts.json" \
  --out "$OUT/golden_$PACK" \
  --full-logits-out "$OUT/logits_$PACK.f32" \
  --ctx 1024 --tmax 1024

# 3. Full-vocabulary float64 evaluation
python3 tools/eval/eval_kld.py \
  --corpus tools/eval/corpora/public_corpus.json \
  --orig-meta "$OUT/orig_logits_meta.json" \
  --orig-logits "$OUT/orig_logits.f32" \
  --pack Speed="$OUT/logits_Speed.f32" --golden Speed="$OUT/golden_Speed" \
  --pack Quality="$OUT/logits_Quality.f32" --golden Quality="$OUT/golden_Quality" \
  --pack Compact="$OUT/logits_Compact.f32" --golden Compact="$OUT/golden_Compact" \
  --pack Ultra="$OUT/logits_Ultra.f32" --golden Ultra="$OUT/golden_Ultra" \
  --model Speed="models/NemoChonk-Nano-95B-A7B-Speed.strata" \
  --model Quality="models/NemoChonk-Nano-95B-A7B-Quality.strata" \
  --model Compact="models/NemoChonk-Nano-95B-A7B-Compact.strata" \
  --model Ultra="models/NemoChonk-Nano-95B-A7B-Ultra.strata" \
  --special-block pub_special_tokens \
  --output "$OUT/public_eval_results.json"
```

The private held-out corpus was evaluated with the same three commands, replacing the corpus
path and the `--special-block` argument (the private corpus path, hash, and block names are not
published here). Raw `*.f32` logits were removed after validation and metrics; JSON results,
golden files, and logs were retained.

## Quality — Public Reproducible Corpus

Corpus: `tools/eval/corpora/public_corpus.json` (8 blocks, 4,132 tokens, 4,124 positions),
SHA-256 `5b290f7c59413fbbec0fddafb15e8af05a4adfcb943d82fa72cc239076cd9336`.

### Summary (4 packs vs Original)

| Model | Size | Trunk VRAM (GiB) | Full KLD micro | Full KLD macro | Full KLD p95 | Full KLD p99 | Full KLD max | Rev KLD micro | NLL micro | PPL micro | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (Flip50 / Flip80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 63.290583 GB (58.943948 GiB) | — (CPU runner) | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 2.006702 | 7.438746 | 0.000000 | +0.00% | 100.00% | 100.00% | 100.00% | 62.25% | — | — | — |
| Our Speed | 45.099467 GB (42.002151 GiB) | 2.965 | 0.060824 | 0.054314 | 0.141499 | 1.033091 | 9.565872 | 0.059850 | 1.999198 | 7.383130 | -0.007505 | -0.75% | 92.48% | 88.49% | 99.27% | 62.29% | 31/2842 (1.091%) | 1/2060 (0.049%) | -4 / 0 |
| Our Quality | 51.245859 GB (47.726425 GiB) | 3.362 | 0.029698 | 0.025237 | 0.037202 | 0.444503 | 7.140377 | 0.024731 | 2.015597 | 7.505207 | +0.008895 | +0.89% | 96.10% | 93.62% | 99.64% | 62.37% | 14/2842 (0.493%) | 1/2060 (0.049%) | -1 / 0 |
| Strata Compact | 38.153667 GB (35.533371 GiB) | 4.330 | 0.138300 | 0.127497 | 0.417007 | 2.980255 | 11.265138 | 0.142359 | 2.026846 | 7.590113 | +0.020144 | +2.03% | 88.39% | 82.92% | 98.16% | 62.29% | 59/2842 (2.076%) | 6/2060 (0.291%) | -5 / -2 |
| Strata Ultra | 50.699125 GB (47.217239 GiB) | 4.330 | 0.044061 | 0.038432 | 0.077861 | 0.687819 | 11.061340 | 0.041203 | 2.006837 | 7.439744 | +0.000134 | +0.01% | 95.03% | 91.25% | 99.42% | 62.39% | 14/2842 (0.493%) | 2/2060 (0.097%) | 2 / 0 |

Notes: `Size` for Original is the four-shard safetensors total. `Trunk VRAM (GiB)` is the
`trunk_gib` value from `ncx plan --gpu-actual` (for Strata Compact/Ultra the passing 1M BF16
offload plan is used because the 512k plan fails before emitting fields). Original is the
reference (KLD = 0 by definition; Flip columns are not applicable). `p95/p99/max` are micro.

### Per-block summary

| Block | Tokens | Positions | Original NLL | Original PPL | Original GT Top-1 Acc % | Our Speed KLD mean | Our Quality KLD mean | Strata Compact KLD mean | Strata Ultra KLD mean |
|---|---|---|---|---|---|---|---|---|---|
| pub_en_prose | 368 | 367 | 2.593478 | 13.376209 | 43.05% | 0.024999 | 0.005409 | 0.070453 | 0.011182 |
| pub_code_diff | 602 | 601 | 1.157428 | 3.181738 | 76.71% | 0.015192 | 0.003364 | 0.050695 | 0.008669 |
| pub_tool_json | 646 | 645 | 3.401290 | 30.002783 | 50.39% | 0.260867 | 0.158920 | 0.517189 | 0.218951 |
| pub_reasoning | 624 | 623 | 1.464280 | 4.324427 | 72.23% | 0.021200 | 0.007533 | 0.053188 | 0.011159 |
| pub_long_copy | 720 | 719 | 1.319404 | 3.741192 | 70.24% | 0.024715 | 0.004588 | 0.063968 | 0.009337 |
| pub_multilang_eu | 429 | 428 | 2.097016 | 8.141840 | 57.71% | 0.021156 | 0.004211 | 0.076707 | 0.011523 |
| pub_multilang_asia | 465 | 464 | 1.898439 | 6.675467 | 57.97% | 0.031305 | 0.006511 | 0.088032 | 0.012964 |
| pub_special_tokens | 278 | 277 | 2.870366 | 17.643472 | 54.87% | 0.035080 | 0.011361 | 0.099746 | 0.023668 |

### Per-block detail — by pack

#### Our Speed

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_en_prose | 368 | 367 | 0.024999 | 0.068017 | 0.121667 | 0.178882 | 0.025591 | 2.608827 | 13.583114 | +0.015350 | +1.55% | 90.74% | 89.10% | 99.73% | 43.60% | 1/186 (0.538%) | 0/109 (0.000%) | -1 / 0 |
| pub_code_diff | 602 | 601 | 0.015192 | 0.063988 | 0.125144 | 0.567144 | 0.015260 | 1.155361 | 3.175170 | -0.002067 | -0.21% | 95.51% | 90.18% | 99.83% | 76.21% | 2/485 (0.412%) | 0/392 (0.000%) | 0 / 0 |
| pub_tool_json | 646 | 645 | 0.260867 | 1.314673 | 4.812491 | 9.565872 | 0.251398 | 3.346949 | 28.415904 | -0.054341 | -5.29% | 85.58% | 83.44% | 96.12% | 50.08% | 18/429 (4.196%) | 1/271 (0.369%) | -2 / 0 |
| pub_reasoning | 624 | 623 | 0.021200 | 0.084991 | 0.288264 | 1.049603 | 0.021696 | 1.459450 | 4.303593 | -0.004829 | -0.48% | 95.18% | 91.30% | 99.84% | 72.07% | 4/493 (0.811%) | 0/380 (0.000%) | 0 / 0 |
| pub_long_copy | 720 | 719 | 0.024715 | 0.098881 | 0.245574 | 1.146877 | 0.025393 | 1.311547 | 3.711910 | -0.007858 | -0.78% | 93.46% | 86.40% | 99.72% | 71.21% | 1/516 (0.194%) | 0/421 (0.000%) | 1 / 0 |
| pub_multilang_eu | 429 | 428 | 0.021156 | 0.075492 | 0.121108 | 0.207039 | 0.021216 | 2.115628 | 8.294790 | +0.018611 | +1.88% | 93.93% | 90.09% | 100.00% | 58.64% | 1/265 (0.377%) | 0/184 (0.000%) | -1 / 0 |
| pub_multilang_asia | 465 | 464 | 0.031305 | 0.097475 | 0.280613 | 0.388729 | 0.032782 | 1.915734 | 6.791923 | +0.017295 | +1.74% | 91.81% | 90.43% | 100.00% | 57.11% | 4/286 (1.399%) | 0/180 (0.000%) | -1 / 0 |
| pub_special_tokens | 278 | 277 | 0.035080 | 0.118124 | 0.446003 | 0.630921 | 0.036248 | 2.842847 | 17.164556 | -0.027519 | -2.71% | 94.58% | 89.10% | 100.00% | 54.51% | 0/182 (0.000%) | 0/123 (0.000%) | 0 / 0 |

#### Our Quality

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_en_prose | 368 | 367 | 0.005409 | 0.015901 | 0.026222 | 0.043384 | 0.005367 | 2.609050 | 13.586145 | +0.015573 | +1.57% | 94.01% | 94.44% | 100.00% | 42.51% | 0/186 (0.000%) | 0/109 (0.000%) | 0 / 0 |
| pub_code_diff | 602 | 601 | 0.003364 | 0.015975 | 0.029080 | 0.096220 | 0.003375 | 1.158161 | 3.184072 | +0.000733 | +0.07% | 98.67% | 94.64% | 100.00% | 76.71% | 0/485 (0.000%) | 0/392 (0.000%) | 0 / 0 |
| pub_tool_json | 646 | 645 | 0.158920 | 0.638818 | 3.951800 | 7.140377 | 0.126601 | 3.446972 | 31.405152 | +0.045682 | +4.67% | 92.09% | 89.83% | 97.83% | 49.92% | 9/429 (2.098%) | 1/271 (0.369%) | -1 / 0 |
| pub_reasoning | 624 | 623 | 0.007533 | 0.034001 | 0.099134 | 0.475401 | 0.007446 | 1.472819 | 4.361513 | +0.008539 | +0.86% | 97.59% | 95.28% | 100.00% | 72.07% | 2/493 (0.406%) | 0/380 (0.000%) | 1 / 0 |
| pub_long_copy | 720 | 719 | 0.004588 | 0.019226 | 0.039931 | 0.111340 | 0.004526 | 1.316002 | 3.728487 | -0.003402 | -0.34% | 96.66% | 92.10% | 99.86% | 71.21% | 1/516 (0.194%) | 0/421 (0.000%) | 1 / 0 |
| pub_multilang_eu | 429 | 428 | 0.004211 | 0.015978 | 0.025802 | 0.048614 | 0.004204 | 2.095942 | 8.133098 | -0.001074 | -0.11% | 96.73% | 95.42% | 100.00% | 58.18% | 0/265 (0.000%) | 0/184 (0.000%) | 0 / 0 |
| pub_multilang_asia | 465 | 464 | 0.006511 | 0.022379 | 0.055548 | 0.176873 | 0.006410 | 1.901252 | 6.694273 | +0.002813 | +0.28% | 95.91% | 94.83% | 100.00% | 57.97% | 2/286 (0.699%) | 0/180 (0.000%) | -2 / 0 |
| pub_special_tokens | 278 | 277 | 0.011361 | 0.030215 | 0.123880 | 0.836117 | 0.013251 | 2.860768 | 17.474937 | -0.009598 | -0.96% | 97.11% | 94.51% | 100.00% | 55.60% | 0/182 (0.000%) | 0/123 (0.000%) | 0 / 0 |

#### Strata Compact

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_en_prose | 368 | 367 | 0.070453 | 0.221311 | 0.427971 | 0.885070 | 0.069682 | 2.616648 | 13.689761 | +0.023171 | +2.34% | 87.19% | 85.40% | 99.18% | 44.14% | 0/186 (0.000%) | 0/109 (0.000%) | 0 / 0 |
| pub_code_diff | 602 | 601 | 0.050695 | 0.204880 | 0.493284 | 2.307603 | 0.049957 | 1.160258 | 3.190758 | +0.002831 | +0.28% | 92.35% | 83.83% | 99.17% | 75.37% | 6/485 (1.237%) | 2/392 (0.510%) | -2 / -2 |
| pub_tool_json | 646 | 645 | 0.517189 | 3.570168 | 7.156534 | 11.265138 | 0.531202 | 3.389922 | 29.663642 | -0.011368 | -1.13% | 81.40% | 76.40% | 92.40% | 50.70% | 24/429 (5.594%) | 4/271 (1.476%) | -3 / 0 |
| pub_reasoning | 624 | 623 | 0.053188 | 0.214992 | 0.746387 | 2.066124 | 0.052647 | 1.514597 | 4.547587 | +0.050317 | +5.16% | 93.42% | 85.75% | 99.20% | 73.35% | 8/493 (1.623%) | 0/380 (0.000%) | 4 / 0 |
| pub_long_copy | 720 | 719 | 0.063968 | 0.273777 | 0.612387 | 1.018198 | 0.070287 | 1.374754 | 3.954105 | +0.055350 | +5.69% | 90.13% | 81.28% | 99.44% | 69.96% | 5/516 (0.969%) | 0/421 (0.000%) | -1 / 0 |
| pub_multilang_eu | 429 | 428 | 0.076707 | 0.272284 | 0.496517 | 2.048112 | 0.080576 | 2.066650 | 7.898319 | -0.030366 | -2.99% | 84.81% | 84.67% | 99.07% | 59.11% | 1/265 (0.377%) | 0/184 (0.000%) | -1 / 0 |
| pub_multilang_asia | 465 | 464 | 0.088032 | 0.322934 | 0.568877 | 1.800276 | 0.090891 | 1.967077 | 7.149749 | +0.068638 | +7.10% | 86.64% | 84.66% | 99.35% | 56.68% | 9/286 (3.147%) | 0/180 (0.000%) | -1 / 0 |
| pub_special_tokens | 278 | 277 | 0.099746 | 0.453022 | 1.391904 | 4.157467 | 0.104222 | 2.835010 | 17.030570 | -0.035356 | -3.47% | 90.25% | 85.20% | 98.92% | 54.51% | 6/182 (3.297%) | 0/123 (0.000%) | -1 / 0 |

#### Strata Ultra

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pub_en_prose | 368 | 367 | 0.011182 | 0.031365 | 0.042076 | 0.511631 | 0.010674 | 2.585649 | 13.271899 | -0.007829 | -0.78% | 94.82% | 93.68% | 99.73% | 43.87% | 0/186 (0.000%) | 0/109 (0.000%) | 0 / 0 |
| pub_code_diff | 602 | 601 | 0.008669 | 0.036695 | 0.114103 | 0.274046 | 0.008686 | 1.153413 | 3.168991 | -0.004014 | -0.40% | 97.34% | 92.18% | 99.83% | 76.71% | 0/485 (0.000%) | 0/392 (0.000%) | 0 / 0 |
| pub_tool_json | 646 | 645 | 0.218951 | 0.796152 | 4.694309 | 11.061340 | 0.197792 | 3.412912 | 30.353499 | +0.011622 | +1.17% | 89.61% | 85.80% | 96.90% | 49.77% | 10/429 (2.331%) | 2/271 (0.738%) | -1 / 0 |
| pub_reasoning | 624 | 623 | 0.011159 | 0.050008 | 0.155357 | 0.522847 | 0.011927 | 1.471255 | 4.354697 | +0.006975 | +0.70% | 96.63% | 93.35% | 100.00% | 72.71% | 2/493 (0.406%) | 0/380 (0.000%) | 1 / 0 |
| pub_long_copy | 720 | 719 | 0.009337 | 0.040155 | 0.084618 | 0.344877 | 0.009528 | 1.316050 | 3.728666 | -0.003354 | -0.33% | 96.24% | 89.57% | 99.86% | 70.79% | 1/516 (0.194%) | 0/421 (0.000%) | 1 / 0 |
| pub_multilang_eu | 429 | 428 | 0.011523 | 0.039177 | 0.107275 | 0.232848 | 0.012277 | 2.092567 | 8.105696 | -0.004449 | -0.44% | 96.03% | 93.55% | 100.00% | 57.71% | 0/265 (0.000%) | 0/184 (0.000%) | 0 / 0 |
| pub_multilang_asia | 465 | 464 | 0.012964 | 0.048898 | 0.091008 | 0.249084 | 0.013102 | 1.910116 | 6.753874 | +0.011677 | +1.17% | 93.53% | 92.76% | 99.78% | 57.97% | 1/286 (0.350%) | 0/180 (0.000%) | 1 / 0 |
| pub_special_tokens | 278 | 277 | 0.023668 | 0.075373 | 0.613942 | 0.984016 | 0.027407 | 2.844715 | 17.196665 | -0.025650 | -2.53% | 97.11% | 92.20% | 100.00% | 54.87% | 0/182 (0.000%) | 0/123 (0.000%) | 0 / 0 |

### Special-token slice — `pub_special_tokens` (20/277)

Definition: positions inside `pub_special_tokens` where either the target token or the Original
top-1 token is one of `[1, 2, 3, 4, 7, 8, 9, 34, 35]`. Counts: 277 block positions; 20 selected
by either criterion (11 target-in-special, 15 Original-top1-in-special, 6 both, 20 either).

| Model | NLL | PPL | ΔNLL | ΔPPL% | Full KLD mean | p95 | p99 | max | Rev KLD mean | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 8.529712 | 5062.985736 | 0.000000 | +0.00% | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% | 100.00% | 100.00% | 20.00% | — | — | — |
| Our Speed | 8.282195 | 3952.861564 | -0.247517 | -21.93% | 0.119553 | 0.434073 | 0.503043 | 0.520285 | 0.121398 | 95.00% | 85.00% | 100.00% | 25.00% | 0/12 (0.000%) | 0/6 (0.000%) | 0 / 0 |
| Our Quality | 8.655121 | 5739.460740 | +0.125409 | +13.36% | 0.031369 | 0.103595 | 0.184479 | 0.204700 | 0.032938 | 95.00% | 88.00% | 100.00% | 25.00% | 0/12 (0.000%) | 0/6 (0.000%) | 0 / 0 |
| Strata Compact | 8.225927 | 3736.585072 | -0.303784 | -26.20% | 0.309374 | 0.709067 | 1.967993 | 2.282724 | 0.320409 | 70.00% | 74.00% | 95.00% | 30.00% | 3/12 (25.000%) | 0/6 (0.000%) | 0 / 0 |
| Strata Ultra | 8.152699 | 3472.741024 | -0.377012 | -31.41% | 0.124300 | 0.824750 | 0.950457 | 0.981883 | 0.179531 | 85.00% | 88.00% | 100.00% | 25.00% | 0/12 (0.000%) | 0/6 (0.000%) | 0 / 0 |

## Quality — Private Held-Out Corpus

> **Closed held-out corpus:** this section is separate from the public reproducible corpus. The
> corpus text is not distributed, its file name/path/hash are intentionally omitted, and block
> names are anonymized as `Block 1`–`Block 4` and `Block 5 (special)`. It contains 5 blocks,
> **2,767 tokens**, and **2,762 positions**. Metrics use the same float64 full-vocabulary
> methodology and the same Original safetensors reference as the public corpus. The evaluation
> run and report assembly were performed by LLM agents.

### Summary (4 packs vs Original)

| Model | Size | Trunk VRAM (GiB) | Full KLD micro | Full KLD macro | Full KLD p95 | Full KLD p99 | Full KLD max | Rev KLD micro | NLL micro | PPL micro | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (Flip50 / Flip80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 63.290583 GB (58.943948 GiB) | — (CPU runner) | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 2.529321 | 12.544979 | 0.000000 | +0.00% | 100.00% | 100.00% | 100.00% | 56.12% | — | — | — |
| Our Speed | 45.099467 GB (42.002151 GiB) | 2.965 | 0.037876 | 0.039394 | 0.084291 | 0.401693 | 10.467148 | 0.037250 | 2.517246 | 12.394416 | -0.012074 | -1.20% | 92.51% | 88.54% | 99.49% | 55.83% | 8/1642 (0.487%) | 2/1178 (0.170%) | -2 / 0 |
| Our Quality | 51.245859 GB (47.726425 GiB) | 3.362 | 0.012471 | 0.013030 | 0.023776 | 0.136877 | 5.820035 | 0.012067 | 2.521224 | 12.443819 | -0.008097 | -0.81% | 95.29% | 93.22% | 99.86% | 56.08% | 9/1642 (0.548%) | 0/1178 (0.000%) | 1 / 0 |
| Strata Compact | 38.153667 GB (35.533371 GiB) | 4.330 | 0.117354 | 0.121105 | 0.329033 | 1.668223 | 10.506623 | 0.116261 | 2.528796 | 12.538399 | -0.000525 | -0.05% | 86.46% | 81.80% | 98.52% | 55.76% | 32/1642 (1.949%) | 4/1178 (0.340%) | 5 / 0 |
| Strata Ultra | 50.699125 GB (47.217239 GiB) | 4.330 | 0.023061 | 0.024035 | 0.046327 | 0.303615 | 9.279859 | 0.021593 | 2.528999 | 12.540950 | -0.000321 | -0.03% | 94.28% | 91.06% | 99.82% | 55.97% | 10/1642 (0.609%) | 1/1178 (0.085%) | 0 / 0 |

Notes: `Trunk VRAM (GiB)` as above; Original is the reference (KLD = 0 by definition). `Flip`
columns show `flips/confident (rate among confident)`; `Net correct` is pack-correct minus
Original-correct on flips. `p95/p99/max` are micro.

### Per-block summary (`Block 1`–`Block 5 (special)`)

| Block | Tokens | Positions | Original NLL | Original PPL | Original GT Top-1 Acc % | Our Speed KLD mean | Our Quality KLD mean | Strata Compact KLD mean | Strata Ultra KLD mean |
|---|---|---|---|---|---|---|---|---|---|
| Block 1 | 572 | 571 | 1.924779 | 6.853632 | 67.95% | 0.011275 | 0.002773 | 0.041093 | 0.006757 |
| Block 2 | 562 | 561 | 2.887460 | 17.947670 | 47.06% | 0.019506 | 0.006570 | 0.073318 | 0.011938 |
| Block 3 | 548 | 547 | 2.908082 | 18.321631 | 46.80% | 0.017393 | 0.004963 | 0.074794 | 0.010087 |
| Block 4 | 569 | 568 | 1.726813 | 5.622704 | 68.13% | 0.020568 | 0.005213 | 0.079596 | 0.010470 |
| Block 5 (special) | 516 | 515 | 3.292269 | 26.903850 | 49.51% | 0.128228 | 0.045631 | 0.336724 | 0.080922 |

### Per-block detail — by pack

#### Our Speed

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Block 1 | 572 | 571 | 0.011275 | 0.041045 | 0.088913 | 0.298756 | 0.011205 | 1.926634 | 6.866362 | +0.001856 | +0.19% | 95.97% | 87.57% | 99.30% | 67.43% | 1/394 (0.254%) | 0/336 (0.000%) | -1 / 0 |
| Block 2 | 562 | 561 | 0.019506 | 0.062394 | 0.103084 | 0.143851 | 0.019819 | 2.863239 | 17.518181 | -0.024221 | -2.39% | 93.94% | 89.66% | 100.00% | 47.24% | 0/281 (0.000%) | 0/202 (0.000%) | 0 / 0 |
| Block 3 | 548 | 547 | 0.017393 | 0.047234 | 0.134117 | 0.237123 | 0.017437 | 2.916877 | 18.483467 | +0.008794 | +0.88% | 89.95% | 90.16% | 99.63% | 45.89% | 0/236 (0.000%) | 0/128 (0.000%) | 0 / 0 |
| Block 4 | 569 | 568 | 0.020568 | 0.080116 | 0.164621 | 0.714414 | 0.020434 | 1.724462 | 5.609502 | -0.002351 | -0.23% | 94.72% | 88.10% | 99.82% | 68.49% | 0/406 (0.000%) | 0/304 (0.000%) | 0 / 0 |
| Block 5 (special) | 516 | 515 | 0.128228 | 0.401402 | 2.355985 | 10.467148 | 0.124705 | 3.245092 | 25.664064 | -0.047178 | -4.61% | 87.38% | 87.15% | 98.64% | 48.93% | 7/325 (2.154%) | 2/208 (0.962%) | -1 / 0 |

#### Our Quality

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Block 1 | 572 | 571 | 0.002773 | 0.011244 | 0.023678 | 0.051120 | 0.002686 | 1.929684 | 6.887336 | +0.004906 | +0.49% | 96.85% | 92.33% | 99.82% | 67.25% | 1/394 (0.254%) | 0/336 (0.000%) | -1 / 0 |
| Block 2 | 562 | 561 | 0.006570 | 0.020917 | 0.034398 | 0.075645 | 0.006621 | 2.879214 | 17.800283 | -0.008246 | -0.82% | 97.15% | 93.26% | 100.00% | 47.24% | 1/281 (0.356%) | 0/202 (0.000%) | 1 / 0 |
| Block 3 | 548 | 547 | 0.004963 | 0.013525 | 0.022490 | 0.083005 | 0.004957 | 2.912508 | 18.402897 | +0.004426 | +0.44% | 91.59% | 94.15% | 99.63% | 46.44% | 1/236 (0.424%) | 0/128 (0.000%) | 0 / 0 |
| Block 4 | 569 | 568 | 0.005213 | 0.019107 | 0.035342 | 0.203909 | 0.005188 | 1.724416 | 5.609245 | -0.002397 | -0.24% | 97.01% | 93.66% | 100.00% | 68.84% | 1/406 (0.246%) | 0/304 (0.000%) | 1 / 0 |
| Block 5 (special) | 516 | 515 | 0.045631 | 0.140535 | 0.949413 | 5.820035 | 0.043537 | 3.250333 | 25.798924 | -0.041937 | -4.11% | 93.59% | 92.66% | 99.81% | 49.51% | 5/325 (1.538%) | 0/208 (0.000%) | 0 / 0 |

#### Strata Compact

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Block 1 | 572 | 571 | 0.041093 | 0.178656 | 0.312456 | 1.197644 | 0.040204 | 1.921394 | 6.830474 | -0.003385 | -0.34% | 92.64% | 81.75% | 99.12% | 67.43% | 1/394 (0.254%) | 0/336 (0.000%) | -1 / 0 |
| Block 2 | 562 | 561 | 0.073318 | 0.254054 | 0.402021 | 1.044159 | 0.072096 | 2.930364 | 18.734447 | +0.042904 | +4.38% | 86.10% | 82.21% | 99.64% | 47.77% | 2/281 (0.712%) | 0/202 (0.000%) | 2 / 0 |
| Block 3 | 548 | 547 | 0.074794 | 0.228885 | 0.505399 | 1.639121 | 0.079440 | 2.956141 | 19.223651 | +0.048059 | +4.92% | 84.10% | 84.06% | 98.54% | 44.97% | 2/236 (0.847%) | 0/128 (0.000%) | -1 / 0 |
| Block 4 | 569 | 568 | 0.079596 | 0.328139 | 0.591880 | 1.056132 | 0.083598 | 1.756349 | 5.791254 | +0.029536 | +3.00% | 87.85% | 80.77% | 99.12% | 68.31% | 7/406 (1.724%) | 0/304 (0.000%) | 3 / 0 |
| Block 5 (special) | 516 | 515 | 0.336724 | 1.816887 | 6.431995 | 10.506623 | 0.323832 | 3.162852 | 23.637906 | -0.129418 | -12.14% | 80.97% | 80.16% | 95.92% | 49.13% | 20/325 (6.154%) | 4/208 (1.923%) | 2 / 0 |

#### Strata Ultra

| Block | Tokens | Positions | Full KLD mean | p95 | p99 | max | Rev KLD mean | NLL | PPL | ΔNLL | ΔPPL% | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Block 1 | 572 | 571 | 0.006757 | 0.025322 | 0.062732 | 0.397687 | 0.006629 | 1.924540 | 6.851995 | -0.000239 | -0.02% | 97.20% | 89.07% | 99.82% | 67.60% | 0/394 (0.000%) | 0/336 (0.000%) | 0 / 0 |
| Block 2 | 562 | 561 | 0.011938 | 0.038416 | 0.078808 | 0.125821 | 0.011845 | 2.902282 | 18.215668 | +0.014822 | +1.49% | 95.72% | 91.16% | 100.00% | 47.59% | 2/281 (0.712%) | 0/202 (0.000%) | 0 / 0 |
| Block 3 | 548 | 547 | 0.010087 | 0.032935 | 0.052949 | 0.164509 | 0.010021 | 2.907371 | 18.308593 | -0.000712 | -0.07% | 93.42% | 93.53% | 100.00% | 45.52% | 1/236 (0.424%) | 0/128 (0.000%) | -1 / 0 |
| Block 4 | 569 | 568 | 0.010470 | 0.040922 | 0.087779 | 0.201222 | 0.010487 | 1.723158 | 5.602195 | -0.003654 | -0.36% | 94.37% | 91.13% | 100.00% | 68.66% | 1/406 (0.246%) | 0/304 (0.000%) | 1 / 0 |
| Block 5 (special) | 516 | 515 | 0.080922 | 0.310493 | 1.205041 | 9.279859 | 0.073344 | 3.279452 | 26.561220 | -0.012817 | -1.27% | 90.29% | 90.45% | 99.22% | 49.32% | 6/325 (1.846%) | 1/208 (0.481%) | 0 / 0 |

### Special-token slice — Block 5 (special) (34/515)

Definition: positions inside `Block 5 (special)` where either the target token or the Original
top-1 token is one of `[1, 2, 3, 4, 7, 8, 9, 34, 35]`. Counts: 515 block positions; 34 selected
by either criterion (11 target-in-special, 26 Original-top1-in-special, 3 both, 34 either).

| Model | NLL | PPL | ΔNLL | ΔPPL% | Full KLD mean | p95 | p99 | max | Rev KLD mean | Top-1 % | Top-5 overlap | Orig Top-1 in Pack Top-5 % | GT Top-1 Acc % | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) | Net correct (F50 / F80) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original | 9.043320 | 8461.821804 | 0.000000 | +0.00% | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.00% | 100.00% | 100.00% | 5.88% | — | — | — |
| Our Speed | 8.928489 | 7543.855907 | -0.114831 | -10.85% | 0.316815 | 1.182922 | 2.113703 | 2.420139 | 0.345881 | 76.47% | 75.29% | 97.06% | 8.82% | 0/11 (0.000%) | 0/7 (0.000%) | 0 / 0 |
| Our Quality | 8.701922 | 6014.458931 | -0.341398 | -28.92% | 0.139865 | 1.040653 | 1.168160 | 1.202719 | 0.175494 | 88.24% | 84.71% | 100.00% | 8.82% | 0/11 (0.000%) | 0/7 (0.000%) | 0 / 0 |
| Strata Compact | 8.397364 | 4435.360497 | -0.645956 | -47.58% | 1.025656 | 6.101012 | 6.960326 | 7.175798 | 1.324919 | 61.76% | 63.53% | 82.35% | 11.76% | 0/11 (0.000%) | 0/7 (0.000%) | 0 / 0 |
| Strata Ultra | 8.786040 | 6542.275919 | -0.257279 | -22.68% | 0.238633 | 1.161080 | 1.540637 | 1.699987 | 0.246518 | 70.59% | 82.35% | 94.12% | 5.88% | 0/11 (0.000%) | 0/7 (0.000%) | 0 / 0 |

## 6 GB VRAM / 64 GB RAM Fit (`ncx plan --gpu-actual`)

Planning was done with `ncx plan --gpu-actual` (hardware-probed actual free VRAM and available
RAM), `NCX_KV_OFFLOAD=1`, `NCX_KV_TYPE=q8_0`, `NCX_IDX_TYPE=bf16` (except the opt-in Q8_0
indexer case), `--park-mib` as listed. Pass criterion: `rc == 0`, plan JSON does not report
`ok:false`, and `ram_pack_experts == 0` (no SSD spillover). On successful plans all
`14,336` experts are pinned in RAM (`ram_pinned_experts=14336`, `ram_pageable_experts=0`,
`ram_pack_experts=0`), with `reserve_gib=0.062` and plan `budget_gib=5.69` GiB.

```sh
# 512k default (park 4096)
NCX_PLAN_DETAIL=1 NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=bf16 \
./build-nemochonk/ncx plan --gpu-actual --ctx 524288 --tmax 512 --park-mib 4096 \
  --model models/NemoChonk-Nano-95B-A7B-"$PACK".strata

# 1m BF16-offload indexer (park 2048)
NCX_PLAN_DETAIL=1 NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=bf16 NCX_IDX_OFFLOAD=1 \
./build-nemochonk/ncx plan --gpu-actual --ctx 1048576 --tmax 1024 --park-mib 2048 \
  --model models/NemoChonk-Nano-95B-A7B-"$PACK".strata

# 1m Q8_0 opt-in indexer (park 2048; BF16 remains the default)
NCX_PLAN_DETAIL=1 NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=q8_0 \
./build-nemochonk/ncx plan --gpu-actual --ctx 1048576 --tmax 512 --park-mib 2048 \
  --model models/NemoChonk-Nano-95B-A7B-"$PACK".strata
```

### 512k default (park 4096, tmax 512)

| Pack | Result | Used / budget (GiB) | Trunk | State | Scratch | VRAM experts | Pool slots (hot + scratch) | Free after (GiB) | RAM avail / mandatory / expert budget (GiB) | RAM committed (GiB) | RAM load peak (GiB) | RAM pinned / pageable / pack experts | RAM pinned (GiB) | idx offload / cache / host (MiB) | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | PASS | 5.608 / 5.69 | 2.965 | 1.029 | 0.314 | 1.084 | 396 (347+49) | 0.078 | 56.636 / 7.336 / 47.300 | 45.618 | 6.625 | 14336 / 0 / 0 | 38.281 | false / 1024 / 0 | — |
| Our Quality | PASS | 5.609 / 5.69 | 3.362 | 1.029 | 0.314 | 0.678 | 217 (190+27) | 0.077 | 56.789 / 8.080 / 46.709 | 50.956 | 8.498 | 14336 / 0 / 0 | 42.876 | false / 1024 / 0 | — |
| Strata Compact | FAIL | — | — | — | — | — | — | — | — | — | — | — | — | — | insufficient VRAM: fixed footprint 5.812 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB |
| Strata Ultra | FAIL | — | — | — | — | — | — | — | — | — | — | — | — | — | insufficient VRAM: fixed footprint 5.812 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB |

### 1m BF16 offload (park 2048, tmax 1024)

| Pack | Result | Used / budget (GiB) | Trunk | State | Scratch | VRAM experts | Pool slots (hot + scratch) | Free after (GiB) | RAM avail / mandatory / expert budget (GiB) | RAM committed (GiB) | RAM load peak (GiB) | RAM pinned / pageable / pack experts | RAM pinned (GiB) | idx offload / cache / host (MiB) | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | PASS | 5.608 / 5.69 | 2.965 | 0.030 | 0.487 | 1.904 | 696 (609+87) | 0.078 | 56.710 / 9.494 / 45.216 | 47.775 | 10.750 | 14336 / 0 / 0 | 38.281 | true / 1 / 2048 | — |
| Our Quality | PASS | 5.609 / 5.69 | 3.362 | 0.030 | 0.487 | 1.498 | 481 (421+60) | 0.076 | 56.792 / 10.238 / 44.555 | 53.114 | 12.623 | 14336 / 0 / 0 | 42.876 | true / 1 / 2048 | — |
| Strata Compact | PASS | 5.609 / 5.69 | 4.330 | 0.030 | 0.487 | 0.555 | 183 (161+22) | 0.077 | 56.862 / 9.303 / 45.559 | 40.020 | 11.605 | 14336 / 0 / 0 | 30.717 | true / 1 / 2048 | — |
| Strata Ultra | PASS | 5.608 / 5.69 | 4.330 | 0.030 | 0.487 | 0.533 | 171 (150+21) | 0.078 | 56.862 / 9.494 / 45.368 | 51.707 | 11.983 | 14336 / 0 / 0 | 42.213 | true / 1 / 2048 | — |

### 1m Q8_0 opt-in (park 2048, tmax 512)

| Pack | Result | Used / budget (GiB) | Trunk | State | Scratch | VRAM experts | Pool slots (hot + scratch) | Free after (GiB) | RAM avail / mandatory / expert budget (GiB) | RAM committed (GiB) | RAM load peak (GiB) | RAM pinned / pageable / pack experts | RAM pinned (GiB) | idx offload / cache / host (MiB) | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | PASS | 5.608 / 5.69 | 2.965 | 1.091 | 0.314 | 1.017 | 372 (326+46) | 0.078 | 56.871 / 7.487 / 47.384 | 45.768 | 8.750 | 14336 / 0 / 0 | 38.281 | false / 1088 / 0 | — |
| Our Quality | PASS | 5.609 / 5.69 | 3.362 | 1.091 | 0.314 | 0.612 | 196 (172+24) | 0.076 | 56.812 / 8.231 / 46.581 | 51.107 | 10.623 | 14336 / 0 / 0 | 42.876 | false / 1088 / 0 | — |
| Strata Compact | FAIL | — | — | — | — | — | — | — | — | — | — | — | — | — | insufficient VRAM: fixed footprint 5.879 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB |
| Strata Ultra | FAIL | — | — | — | — | — | — | — | — | — | — | — | — | — | insufficient VRAM: fixed footprint 5.879 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB |

`512k park2048` was not run: no pack had `ram_pack_experts > 0` on the `512k park4096` plan
(`Our Speed=0`, `Our Quality=0`; `Strata Compact` and `Strata Ultra` failed VRAM planning before
RAM fields were produced).

## Speed (`ncx bench`, `NCX_BENCH_DEEP=1`)

- Shared token stream: concatenate the 8 blocks of `public_corpus.json` in order (4,132 base
  tokens), tile cyclically to 1,048,576 tokens; token-file SHA-256
  `20a36176438a0a01603ae4882ac2e25c601fa2835a1e99caa0436ff9286a51f6`. Because the 4,132-token
  corpus repeats cyclically at depths above 4K, `expert_hit_rate` on these reproducible runs can
  be slightly higher than on fully unique long text.
- Server-realistic environment: `NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=bf16
  NCX_BENCH_DEEP=1`, CPU experts auto (`NCX_CPU_EXPERTS` unset). The 1M Q8_0 opt-in runs set
  `NCX_IDX_TYPE=q8_0`; the 1M BF16 offload runs additionally set `NCX_IDX_OFFLOAD=1`.
- `gen=64` for 4K/32K/128K and 1M 32K/128K; `gen=32` for the 512K deep and 1M 524,288-token
  runs. `tmax=512` except 1M BF16 offload (`tmax=1024`).
- `VRAM used / free` and `RAM alloc` are sampled after decode (not peak during `pp_begin`;
  load-time RAM peaks are reported in the `ncx plan` tables above).
- `Expert hit / PCIe / CPU share` are shares of expert requests (`expert_hit_rate`,
  `expert_pcie_share`, `expert_cpu_share`); counts follow in the last column. `SSD reads /
  count / expert disk bytes / pack accesses` comes from `ssd_reads`, `ssd_read_count`,
  `disk_read_bytes` (`expert_disk_read_bytes`), and `expert_pack_accesses`. Note that
  `ssd_reads` / `expert_pack_accesses` count logical PACK-tier slab reads (which may hit OS page
  cache), whereas `expert disk bytes` (`disk_read_bytes`) is physical storage I/O from
  `/proc/self/io`.
- Every PASS run has `ssd_reads=false`, `ssd_read_count=0`, and zero pack-expert accesses
  (`expert_pack_accesses=0`, `expert_pack_experts=0`). The two 4K runs with 24,576 B / 36,864 B
  of `expert_disk_read_bytes` still show `ssd_reads=false` and `expert_pack_accesses=0`; all
  32K/128K/512K/1M runs report `disk_read_bytes=0` and `expert_pack_accesses=0`.

```sh
NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=bf16 NCX_BENCH_DEEP=1 \
./build-nemochonk/ncx bench \
  --model "models/NemoChonk-Nano-95B-A7B-$PACK.strata" \
  --prompts "$OUT/tokens.json" \
  --ids <DEPTH> --gen <64|32> \
  --ctx <8192|524288|1048576> --tmax <512|1024> \
  [--park-mib <4096|2048>] --out "$OUT/<run>.json"
```

Exact configurations: 4K = `--ids 4096 --gen 64 --ctx 8192 --tmax 512`; 32K = `--ids 32768
--gen 64 --ctx 524288 --tmax 512 --park-mib 4096`; 128K = `--ids 131072 --gen 64 --ctx 524288
--tmax 512 --park-mib 4096`; 512K deep = `--ids 520192 --gen 32 --ctx 524288 --tmax 512
--park-mib 4096`; 1M BF16 offload (env adds `NCX_IDX_OFFLOAD=1`) = `--ids 32768|131072 --gen 64`
or `--ids 524288 --gen 32`, `--ctx 1048576 --tmax 1024 --park-mib 2048`; 1M Q8_0 opt-in =
`NCX_IDX_TYPE=q8_0`, `--ids 32768|131072 --gen 64`, `--ctx 1048576 --tmax 512 --park-mib 2048`.

### 4K (`4,096` ids, ctx 8192)

| Pack | Depth (ids) | ctx / tmax / park | gen | Result | Wall (s) | Prefill (tok/s) | Decode (tok/s) | VRAM used / free | RAM alloc (GiB) | SSD reads / count / expert disk bytes / pack accesses | Expert hit / PCIe / CPU share | Expert req / VRAM hits / PCIe loads / CPU computes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | 4,096 | 8192 / 512 / — | 64 | PASS | 50.977 | 559.0 | 27.79 | 5.62 GiB / 69 MiB | 39.115 | false / 0 / 24576 / 0 | 37.68% / 3.13% / 59.19% | 17920 / 6753 / 561 / 10606 |
| Our Quality | 4,096 | 8192 / 512 / — | 64 | PASS | 58.278 | 472.0 | 25.65 | 5.62 GiB / 69 MiB | 44.453 | false / 0 / 0 / 0 | 32.61% / 3.97% / 63.43% | 17920 / 5843 / 711 / 11366 |
| Strata Compact | 4,096 | 8192 / 512 / — | 64 | PASS | 42.134 | 840.3 | 28.40 | 5.62 GiB / 69 MiB | 31.360 | false / 0 / 36864 / 0 | 23.62% / 6.13% / 70.25% | 17920 / 4232 / 1099 / 12589 |
| Strata Ultra | 4,096 | 8192 / 512 / — | 64 | PASS | 52.061 | 776.1 | 26.54 | 5.62 GiB / 69 MiB | 43.046 | false / 0 / 0 / 0 | 22.66% / 6.33% / 71.01% | 17920 / 4060 / 1135 / 12725 |

### 32K / 128K (ctx 524288, park 4096)

| Pack | Depth (ids) | ctx / tmax / park | gen | Result | Wall (s) | Prefill (tok/s) | Decode (tok/s) | VRAM used / free | RAM alloc (GiB) | SSD reads / count / expert disk bytes / pack accesses | Expert hit / PCIe / CPU share | Expert req / VRAM hits / PCIe loads / CPU computes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | 32,768 | 524288 / 512 / 4096 | 64 | PASS | 99.923 | 572.0 | 27.68 | 5.62 GiB / 69 MiB | 41.208 | false / 0 / 0 / 0 | 31.13% / 4.72% / 64.16% | 17920 / 5578 / 845 / 11497 |
| Our Quality | 32,768 | 524288 / 512 / 4096 | 64 | PASS | 119.408 | 488.3 | 24.98 | 5.62 GiB / 69 MiB | 46.547 | false / 0 / 0 / 0 | 28.24% / 5.46% / 66.30% | 17920 / 5061 / 978 / 11881 |
| Strata Compact | 32,768 | 524288 / 512 / 4096 | 64 | FAIL (VRAM) | — | — | — | — | — | — | — | — |
| Strata Ultra | 32,768 | 524288 / 512 / 4096 | 64 | FAIL (VRAM) | — | — | — | — | — | — | — | — |
| Our Speed | 131,072 | 524288 / 512 / 4096 | 64 | PASS | 290.701 | 525.5 | 29.47 | 5.62 GiB / 69 MiB | 41.208 | false / 0 / 0 / 0 | 42.34% / 3.16% / 54.50% | 17920 / 7587 / 567 / 9766 |
| Our Quality | 131,072 | 524288 / 512 / 4096 | 64 | PASS | 336.070 | 455.6 | 25.49 | 5.62 GiB / 69 MiB | 46.547 | false / 0 / 0 / 0 | 32.00% / 5.23% / 62.77% | 17920 / 5735 / 937 / 11248 |
| Strata Compact | 131,072 | 524288 / 512 / 4096 | 64 | FAIL (VRAM) | — | — | — | — | — | — | — | — |
| Strata Ultra | 131,072 | 524288 / 512 / 4096 | 64 | FAIL (VRAM) | — | — | — | — | — | — | — | — |

Note: `Strata Compact` and `Strata Ultra` fail VRAM planning at 32K and 128K with
`insufficient VRAM: fixed footprint 5.812 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB`.

### 512K deep (`520,192` ids, ctx 524288, park 4096)

| Pack | Depth (ids) | ctx / tmax / park | gen | Result | Wall (s) | Prefill (tok/s) | Decode (tok/s) | VRAM used / free | RAM alloc (GiB) | SSD reads / count / expert disk bytes / pack accesses | Expert hit / PCIe / CPU share | Expert req / VRAM hits / PCIe loads / CPU computes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | 520,192 | 524288 / 512 / 4096 | 32 | PASS | 1295.428 | 413.5 | 26.24 | 5.62 GiB / 69 MiB | 41.208 | false / 0 / 0 / 0 | 39.94% / 4.04% / 56.02% | 8960 / 3579 / 362 / 5019 |
| Our Quality | 520,192 | 524288 / 512 / 4096 | 32 | PASS | 1458.287 | 370.3 | 23.25 | 5.62 GiB / 69 MiB | 46.547 | false / 0 / 0 / 0 | 30.59% / 5.86% / 63.55% | 8960 / 2741 / 525 / 5694 |
| Strata Compact | 520,192 | 524288 / 512 / 4096 | 32 | FAIL (VRAM) | — | — | — | — | — | — | — | — |
| Strata Ultra | 520,192 | 524288 / 512 / 4096 | 32 | FAIL (VRAM) | — | — | — | — | — | — | — | — |

Note: `Strata Compact` and `Strata Ultra` fail VRAM planning at 512K with the same
`insufficient VRAM: fixed footprint 5.812 GiB plus 0.062 GiB reserve exceeds budget 5.685 GiB`.

### 1M BF16 offload (ctx 1048576, park 2048, tmax 1024)

| Pack | Depth (ids) | ctx / tmax / park | gen | Result | Wall (s) | Prefill (tok/s) | Decode (tok/s) | VRAM used / free | RAM alloc (GiB) | SSD reads / count / expert disk bytes / pack accesses | Expert hit / PCIe / CPU share | Expert req / VRAM hits / PCIe loads / CPU computes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | 32,768 | 1048576 / 1024 / 2048 | 64 | PASS | 92.513 | 654.9 | 25.78 | 5.62 GiB / 69 MiB | 45.342 | false / 0 / 0 / 0 | 37.94% / 3.27% / 58.79% | 17920 / 6798 / 586 / 10536 |
| Our Quality | 32,768 | 1048576 / 1024 / 2048 | 64 | PASS | 110.613 | 576.6 | 23.72 | 5.62 GiB / 69 MiB | 50.681 | false / 0 / 0 / 0 | 32.71% / 4.41% / 62.88% | 17920 / 5862 / 790 / 11268 |
| Strata Compact | 32,768 | 1048576 / 1024 / 2048 | 64 | PASS | 81.396 | 776.8 | 24.93 | 5.62 GiB / 69 MiB | 37.587 | false / 0 / 0 / 0 | 22.72% / 6.80% / 70.48% | 17920 / 4072 / 1218 / 12630 |
| Strata Ultra | 32,768 | 1048576 / 1024 / 2048 | 64 | PASS | 93.726 | 745.4 | 23.41 | 5.62 GiB / 69 MiB | 49.274 | false / 0 / 0 / 0 | 20.29% / 7.52% / 72.19% | 17920 / 3636 / 1347 / 12937 |
| Our Speed | 131,072 | 1048576 / 1024 / 2048 | 64 | PASS | 286.535 | 542.8 | 18.99 | 5.62 GiB / 69 MiB | 45.342 | false / 0 / 0 / 0 | 50.41% / 2.07% / 47.52% | 17920 / 9034 / 371 / 8515 |
| Our Quality | 131,072 | 1048576 / 1024 / 2048 | 64 | PASS | 325.130 | 488.1 | 17.94 | 5.62 GiB / 69 MiB | 50.681 | false / 0 / 0 / 0 | 44.50% / 2.86% / 52.64% | 17920 / 7975 / 512 / 9433 |
| Strata Compact | 131,072 | 1048576 / 1024 / 2048 | 64 | PASS | 250.271 | 623.9 | 18.31 | 5.62 GiB / 69 MiB | 37.587 | false / 0 / 0 / 0 | 30.40% / 5.34% / 64.26% | 17920 / 5447 / 957 / 11516 |
| Strata Ultra | 131,072 | 1048576 / 1024 / 2048 | 64 | PASS | 268.649 | 601.5 | 17.04 | 5.62 GiB / 69 MiB | 49.274 | false / 0 / 0 / 0 | 27.15% / 6.34% / 66.51% | 17920 / 4865 / 1137 / 11918 |
| Our Speed | 524,288 | 1048576 / 1024 / 2048 | 32 | PASS | 1629.442 | 330.5 | 8.73 | 5.62 GiB / 69 MiB | 45.342 | false / 0 / 0 / 0 | 55.27% / 1.71% / 43.02% | 8960 / 4952 / 153 / 3855 |
| Our Quality | 524,288 | 1048576 / 1024 / 2048 | 32 | PASS | 1745.620 | 310.3 | 8.46 | 5.62 GiB / 69 MiB | 50.681 | false / 0 / 0 / 0 | 50.20% / 2.42% / 47.38% | 8960 / 4498 / 217 / 4245 |

Note: the 524,288-token 1M BF16 offload point was measured for `Our Speed` and `Our Quality`
only; 32K and 128K were measured for all four packs.

### 1M Q8_0 opt-in (ctx 1048576, park 2048, tmax 512)

| Pack | Depth (ids) | ctx / tmax / park | gen | Result | Wall (s) | Prefill (tok/s) | Decode (tok/s) | VRAM used / free | RAM alloc (GiB) | SSD reads / count / expert disk bytes / pack accesses | Expert hit / PCIe / CPU share | Expert req / VRAM hits / PCIe loads / CPU computes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Our Speed | 32,768 | 1048576 / 512 / 2048 | 64 | PASS | 99.711 | 573.4 | 27.79 | 5.62 GiB / 69 MiB | 43.335 | false / 0 / 0 / 0 | 30.36% / 4.93% / 64.72% | 17920 / 5440 / 883 / 11597 |
| Our Speed | 131,072 | 1048576 / 512 / 2048 | 64 | PASS | 288.449 | 526.3 | 29.46 | 5.62 GiB / 69 MiB | 43.335 | false / 0 / 0 / 0 | 41.74% / 3.30% / 54.96% | 17920 / 7480 / 592 / 9848 |

Note: measured only for `Our Speed` at 32K and 128K, as planned. The 1M Q8_0 plan fails VRAM
for `Strata Compact` and `Strata Ultra` with `insufficient VRAM: fixed footprint 5.879 GiB plus
0.062 GiB reserve exceeds budget 5.685 GiB`; `BF16` remains the default indexer and Q8_0 is
opt-in, not the default recommendation.

## Indexer Quantization: BF16 vs Q8_0 (`4K`, `8K`, `16K`, `32K`, `128K`)

Fresh comparison of the DSA indexer in `BF16` versus `Q8_0` on `Our Speed` and `Our Quality`.
All runs were fresh in this pass; earlier dumps were not reused. `BF16` is the default
indexer; `Q8_0` is an opt-in option and is not recommended as the default. In each run both
indexer variants use the same pack, prompts, `--ctx 131072 --tmax 512`, and
`NCX_CPU_EXPERTS=0 NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0`; only `NCX_IDX_TYPE` changes.

### Prompts

- Open-text deterministic prompts built from freshly tokenized open repository docs
  (`AGENTS.md`, `README.md`, `docs/NEMOCHONK.md`,
  `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md`,
  `docs/nemochonk/NEMOCHONK_PORTING_AND_INTEGRATION_GUIDE.md`, `tools/eval/README.md`,
  `tools/recipes/README.md`, `server/README.md`, `tools/eval/eval_kld.py`) — 32,823 filler
  tokens (3,473 unique token ids), tiled cyclically.
- Shared 512-token tail on all five depths: `public_corpus.json` block `pub_long_copy`
  `ids[-512:]` (excluded from filler), first token `1050`, last token `13253`, suffix SHA-256
  `53a3ce6d27367b3962f0815a5d4f113df419ec5c2c1eb0d72bd3e2fae4d3da4d`.
- Exact token depths: `4,096`, `8,192`, `16,384`, `32,768`, `131,072`; 1,046,193-byte
  `prompts.json`, SHA-256 `02d60fc6c15b44d568745a7684b285d726741c3dcb9742f3e55c42bd4368b7d0`. All ids are in vocabulary (`7..228027`), no prompt is
  all-zero, and the tail is identical at every depth.
- Evaluation rows: last 512 target positions per depth (positions `depth-513 .. depth-2`,
  0-based); 8 DSA layers × 512 positions × 5 depths = **20,480 top-2048 rows per run** and
  **81,920 rows across all 4 runs**.

```sh
NCX_CPU_EXPERTS=0 NCX_KV_OFFLOAD=1 NCX_KV_TYPE=q8_0 NCX_IDX_TYPE=<bf16|q8_0> \
NCX_DUMP_TOPK="$OUT/topk.bin" NCX_DUMP_TOPK_TAIL=512 NCX_FULL_LOGITS_TAIL=512 \
./build-nemochonk/ncx golden \
  --model "models/NemoChonk-Nano-95B-A7B-$PACK.strata" \
  --prompts "$OUT/prompts.json" \
  --out "$OUT/golden" \
  --full-logits-out "$OUT/tail.f32" \
  --ctx 131072 --tmax 512
```

Run wall times (all `rc=0`): `Our Speed` BF16 439.254 s, Q8_0 439.904 s; `Our Quality` BF16
527.087 s, Q8_0 530.831 s. Metrics: `Full KLD = KL(P_BF16 || P_Q8_0)` over all 262,144 tokens
(float64); `Reverse KLD = KL(P_Q8_0 || P_BF16)`; `overlap` = count (and fraction of 2048) of
shared keys in the top-2048 selection, `Jaccard = |A∩B| / |A∪B|` over 512 positions × 8 layers
(4,096 rows) per depth; `Top-1 agree` over the 512 tail logits; `Flip50/Flip80` = BF16
top-1 probability `>= 0.5`/`>= 0.8` and Q8_0 top-1 differs, shown as `flips/confident (rate)`.
`overlap mean` includes the mean fraction in parentheses.

Validation: 0 NaN/Inf in all logits (4 runs × 2,560 rows × 262,144), all 8 layers × 512
positions present at all depths (81,920 topk rows total, 0 missing / 0 duplicate), every row
has 2,048 unique, strictly ascending, causal indices (`0 <= idx <= position`, observed range
`0..131070`), golden-tail top-64 ids/values match exactly, and the determinism gate (`Our Speed`
BF16 depth 8192, two fresh repeats A/B) is byte-identical for golden, tail logits, and topk
dump and matches the main run. Raw `tail.f32` files were deleted after validation and metric
calculation; topk dumps, golden files, metrics, and logs were retained.

### Our Speed — BF16 vs Q8_0

| Depth | Top-2048 overlap mean (fraction) | overlap p5 | overlap min | Jaccard mean | Jaccard p5 | Jaccard min | Full KLD mean | p95 | p99 | max | Rev KLD mean | Top-1 agree | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 2030.95 (99.17%) | 2004.75 | 1720 | 0.983657 | 0.958637 | 0.723906 | 0.001853 | 0.007640 | 0.013177 | 0.090589 | 0.001828 | 97.85% | 0/296 (0.000%) | 0/206 (0.000%) |
| 8,192 | 2019.02 (98.59%) | 1976.00 | 1591 | 0.972432 | 0.932075 | 0.635130 | 0.001548 | 0.006558 | 0.010920 | 0.017359 | 0.001556 | 97.07% | 0/301 (0.000%) | 0/208 (0.000%) |
| 16,384 | 2011.36 (98.21%) | 1967.00 | 1656 | 0.965249 | 0.923908 | 0.678689 | 0.001589 | 0.006335 | 0.016492 | 0.037889 | 0.001593 | 97.66% | 0/304 (0.000%) | 0/208 (0.000%) |
| 32,768 | 1994.85 (97.40%) | 1937.00 | 1419 | 0.950200 | 0.897175 | 0.530071 | 0.001572 | 0.006389 | 0.012801 | 0.047300 | 0.001562 | 96.88% | 0/289 (0.000%) | 0/201 (0.000%) |
| 131,072 | 1913.84 (93.45%) | 1745.00 | 924 | 0.882167 | 0.742237 | 0.291299 | 0.001586 | 0.006139 | 0.012818 | 0.052306 | 0.001595 | 97.46% | 0/292 (0.000%) | 0/209 (0.000%) |

### Our Quality — BF16 vs Q8_0

| Depth | Top-2048 overlap mean (fraction) | overlap p5 | overlap min | Jaccard mean | Jaccard p5 | Jaccard min | Full KLD mean | p95 | p99 | max | Rev KLD mean | Top-1 agree | Flip50 (flips/conf, rate) | Flip80 (flips/conf, rate) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 2029.55 (99.10%) | 2004.00 | 1472 | 0.982407 | 0.957935 | 0.560976 | 0.001659 | 0.008185 | 0.011580 | 0.026009 | 0.001695 | 98.83% | 0/296 (0.000%) | 0/210 (0.000%) |
| 8,192 | 2017.42 (98.51%) | 1982.75 | 850 | 0.971666 | 0.938247 | 0.261861 | 0.001355 | 0.005451 | 0.010154 | 0.025429 | 0.001354 | 97.46% | 0/300 (0.000%) | 0/211 (0.000%) |
| 16,384 | 2010.93 (98.19%) | 1968.00 | 1581 | 0.964897 | 0.924812 | 0.628628 | 0.001376 | 0.005800 | 0.012126 | 0.042185 | 0.001387 | 98.63% | 0/304 (0.000%) | 0/212 (0.000%) |
| 32,768 | 1990.52 (97.19%) | 1932.00 | 216 | 0.947025 | 0.892791 | 0.055670 | 0.001886 | 0.008923 | 0.019196 | 0.033139 | 0.001877 | 98.24% | 0/288 (0.000%) | 0/209 (0.000%) |
| 131,072 | 1913.40 (93.43%) | 1747.00 | 988 | 0.881714 | 0.743721 | 0.317889 | 0.001653 | 0.006023 | 0.012427 | 0.026787 | 0.001657 | 98.24% | 0/295 (0.000%) | 0/214 (0.000%) |

Note: On this self-contained 512-token `pub_long_copy` tail, local dependencies sit inside the
last 512 tokens, so tail logit KLD stays around `0.0014–0.0019` even as `Q8_0` top-2048
selection drifts monotonically with depth (down to `93.4%` mean overlap / `0.882` mean Jaccard
at `128K`, with worst-row drops to `216–988 / 2048`, Jaccard min `0.056–0.318`). Because tasks
relying on distant context depend directly on accurate top-2048 retrieval, `BF16` remains the
default indexer (`BF16` + `NCX_IDX_OFFLOAD=1` at `1M` is byte-identical to full `BF16`).
