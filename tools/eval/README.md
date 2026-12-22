# Evaluation Tools (`tools/eval/`)

Fully self-contained, public evaluation harness for measuring **full-vocabulary KLD**
(`262,144` tokens, `float64`), Reverse KLD, NLL/PPL, top-1/top-5 agreement, ground-truth
accuracy, and high-confidence flips of `.strata` packs against the original unquantized
Mistral 5 NemoChonk Nano 95B-A7B checkpoint.

Large artifacts (model weights, `orig_logits.f32`, pack logits, compiled `.so`/binaries,
and any private holdout corpora) stay outside Git.

## Files

- `corpora/public_corpus.json` (+ `.sha256`) — ready-to-use, license-clean, multi-domain,
  multilingual public benchmark (`8` blocks, `4,132` tokens, `4,124` next-token positions):
  - `pub_en_prose` (`368` tok) — English technical prose
  - `pub_code_diff` (`602` tok) — Python/C++ bug report, stacktrace, unified diff
  - `pub_tool_json` (`646` tok) — multi-turn `[TOOL_CALLS]` / `[TOOL_RESULTS]` + strict JSON
  - `pub_reasoning` (`624` tok) — `[THINK]` step-by-step math & logic
  - `pub_long_copy` (`720` tok) — paths, checksums, constants & exact recall
  - `pub_multilang_eu` (`429` tok) — German, French, Spanish, Polish, Russian
  - `pub_multilang_asia` (`465` tok) — Chinese, Japanese, Korean, Vietnamese, Hindi
  - `pub_special_tokens` (`278` tok) — bilingual EN/RU protocol & special-token boundaries
- `runner_original.py` — CPU float32 layer-by-layer runner for the original HF safetensors
  checkpoint (`nc_engine.cu` semantics: FP8 block-32 roundtrip, MXFP4 without FWHT, 3-stream
  wide residual, GDP Householder-3, DSA NoPE MQA, FP32 logits). Peak ~5 GiB RAM, 0 MiB VRAM.
- `original_kernels.c` — OpenMP C helpers for `runner_original.py`.
- `eval_kld.py` — float64 full-vocab evaluator for one or more packs against `orig_logits.f32`.
- `check_overlap.py` — suffix-automaton n-gram overlap check against calibration token streams.
- `tekken_tok.cpp` — standalone wrapper around `engine/src/nemochonk/nc_tekken.hpp`.

## Custom / Private Corpus Format

Pass any independent JSON file via `--corpus` using this schema (a JSON array of blocks):

```json
[
  {
    "name": "my_block",
    "text": "Raw UTF-8 text...",
    "ids": [1001, 1002, 1003],
    "n_tokens": 3
  }
]
```

## Build Helpers

```sh
gcc -O3 -fopenmp -shared -fPIC tools/eval/original_kernels.c \
  -o /path/to/original_kernels.so -lm

g++ -O2 -std=c++17 -Iengine/src/nemochonk \
  tools/eval/tekken_tok.cpp -o /path/to/tekken_tok
```

## Quick Start (Public Corpus)

1. Compute reference full-vocab logits from the original safetensors (`~4–5 min`, CPU-only):

```sh
python3 tools/eval/runner_original.py \
  --model-dir /path/to/mistral-5-nemochonk-original \
  --corpus tools/eval/corpora/public_corpus.json \
  --out-logits /path/to/orig_logits.f32 \
  --meta-out /path/to/orig_logits_meta.json \
  --kernels-so /path/to/original_kernels.so \
  --threads 12
```

2. Build a `prompts.json` file matching corpus order (`[{"id": b["name"], "ids": b["ids"]} for b in corpus]`) and dump full logits for each pack (`NCX_CPU_EXPERTS=0` gives bit-reproducible GPU-only runs):

```sh
NCX_CPU_EXPERTS=0 ./build-nemochonk/ncx golden \
  --model /path/to/NemoChonk-Nano-95B-A7B-Quality.strata \
  --prompts /path/to/prompts.json \
  --out /path/to/golden_quality \
  --full-logits-out /path/to/quality_logits.f32 \
  --ctx 1024 --tmax 1024
```

3. Compare one or more packs against `orig_logits.f32`:

```sh
python3 tools/eval/eval_kld.py \
  --corpus tools/eval/corpora/public_corpus.json \
  --orig-meta /path/to/orig_logits_meta.json \
  --orig-logits /path/to/orig_logits.f32 \
  --pack Quality=/path/to/quality_logits.f32 --golden Quality=/path/to/golden_quality \
  --pack Speed=/path/to/speed_logits.f32 --golden Speed=/path/to/golden_speed \
  --model Quality=/path/to/NemoChonk-Nano-95B-A7B-Quality.strata \
  --model Speed=/path/to/NemoChonk-Nano-95B-A7B-Speed.strata \
  --special-block pub_special_tokens \
  --output /path/to/public_eval_results.json
```

To evaluate a **private holdout corpus**, simply replace `tools/eval/corpora/public_corpus.json`
with `--corpus /path/to/private_corpus.json` (and adjust `--special-block` if applicable).
`eval_kld.py` reports micro/macro Full KLD, Reverse KLD, NLL/PPL, top-1/top-5 agreement,
ground-truth accuracy, `Flip50`/`Flip80`, Full-vs-Top-64 decomposition, and the special-token slice.
