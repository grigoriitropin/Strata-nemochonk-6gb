# NemoChonk Pack Recipes (`speed` & `quality`)

Machine-readable recipes for `tools/nemochonk_convert.py`, which builds `.strata` packs
directly from the original Mistral 5 NemoChonk Nano 95B-A7B safetensors checkpoint.

## Profiles

| Recipe | Output size | Trunk VRAM | Experts | Trunk |
|---|---:|---:|---|---|
| `speed.json` | `42.00 GiB` | `2.97 GiB` | All 14,336 homogeneous `175`-page slabs: W1 `MXFP4_R1D2` (lossless), W2 `S3_K` (`FWHT128 + IW + rank-1`, `flags=2`) | `GDP-in` `S4_K`/`S5_K`, `Shared W1` `S5_K`, embeddings `S8_K + FWHT128`; `GDP/DSA wo` & `DSA wq` `S8_K`; `Dense`, `Shared W2`, `LM head` `S6_K` |
| `quality.json` | `47.73 GiB` | `3.36 GiB` | All 14,336 original MXFP4 (no FWHT, no requant): W1 `MXFP4_R1D2`, W2 `MXFP4_W2_R1D2` (12 raw `MXFP4` fallbacks) | `GDP/DSA wo` & `DSA wq` `S8_K`; `GDP-in`, `Dense`, `Shared` `S6_K rank-1`; `LM head` `S6_K clip`; embeddings `BF16` |

> **Note:** `"tier"` and `"section5_generator"` fields (`speedv3_43` / `quality_41`) are kept
> as-is so rebuilds match the verified pack SHA-256 checksums byte-for-byte.

## Step 1: Build the C quantization library

`tools/nemochonk_convert.py` compiles `tools/quant/speedplus_quant.c` automatically on demand,
or you can build it once explicitly (keep `.so` outside Git):

```sh
make -C tools/quant
```

## Step 2: Collect calibration activations (local, not included in Git)

Both recipes read activation statistics from two subdirectories inside `--calib-dir`:
- `act64k_calib` — MoE + trunk activation moments (e.g., ~64K tokens of representative text: code, agent traces, JSON, docs).
- `act_wo_eval` — activation moments for attention `wo` projections (`GDP wo` / `DSA wo`).

Because `ncx calib` runs on a `.strata` pack (raw safetensors trunk does not fit in 6 GB VRAM),
pick one of two starting points:

- **From scratch (only original safetensors):** build a temporary `Native-S6` bootstrap pack first.
  `tools/nemochonk_native_s6_convert.py` requires **no calibration** and converts directly from
  the original safetensors:
  ```sh
  python3 tools/nemochonk_native_s6_convert.py \
    /path/to/mistral-5-nemochonk-original \
    /path/to/bootstrap-native-s6.strata
  ```
  Use that bootstrap pack as `--model` below, then delete it after Step 3 if you no longer need it.
- **From an existing pack:** if you already have `Quality` or `Speed`, pass it directly as
  `--model` below (re-calibrating on `Quality` is slightly closer to the original safetensors).

Then run `ncx calib` on your own calibration prompts JSON (`ncx calib` automatically disables
layer-major super-prefill so every MoE activation dump is written, and exits non-zero on write
errors):

```sh
./build-nemochonk/ncx calib \
  --model /path/to/bootstrap-or-base-pack.strata \
  --prompts /path/to/calib_prompts.json \
  --out /path/to/calib/act64k_calib \
  --calib-trunk --calib-max-trunk-rows 2048 --ctx 2048 --tmax 1024

./build-nemochonk/ncx calib \
  --model /path/to/bootstrap-or-base-pack.strata \
  --prompts /path/to/wo_calib_prompts.json \
  --out /path/to/calib/act_wo_eval \
  --calib-trunk --calib-max-trunk-rows 1024 --ctx 2048 --tmax 1024
```

You can override the subdirectory names inside `calibration.dirs` in a custom recipe JSON.
Exact SHA-256 checksums of published packs depend on the exact calibration dumps used during
conversion; reproducing with a different calibration corpus produces functionally equivalent packs
with different checksums.

## Step 3: Convert directly from original safetensors

```sh
# Quality profile (~9 min on 12-thread CPU)
python3 tools/nemochonk_convert.py \
  --profile quality \
  --original /path/to/mistral-5-nemochonk-original \
  --calib-dir /path/to/calib \
  --quant-so tools/quant/speedplus_quant.so \
  --work-dir /path/to/work_quality \
  --out /path/to/NemoChonk-Nano-95B-A7B-Quality.strata

# Speed profile (~25 min on 12-thread CPU)
python3 tools/nemochonk_convert.py \
  --profile speed \
  --original /path/to/mistral-5-nemochonk-original \
  --calib-dir /path/to/calib \
  --quant-so tools/quant/speedplus_quant.so \
  --work-dir /path/to/work_speed \
  --out /path/to/NemoChonk-Nano-95B-A7B-Speed.strata
```

Add `--resume` to reuse cached per-layer binaries in `--work-dir`.

## Step 4: Verify the built pack

```sh
python3 tools/nemochonk_pack_audit.py --file /path/to/PACK.strata --verify-sha256
./build-nemochonk/ncx s5check --model /path/to/PACK.strata
```

## Licensing

Original weights are not included in this repository. Any redistributed `.strata` packs derived
from Mistral 5 NemoChonk Nano 95B-A7B must retain the **Mistral 5 Ecosystem Open-Weight License**
and attribution notice **`2026 - Mistral`**.
