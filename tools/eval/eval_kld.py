#!/usr/bin/env python3
"""Stage 3.3: full-vocabulary float64 evaluation of one or more packs against Original."""
from __future__ import annotations

import os

# Worker processes do single-threaded numpy work; keep BLAS/OpenMP from oversubscribing cores.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPECIAL_TOKEN_IDS = [1, 2, 3, 4, 7, 8, 9, 34, 35]

_ORIG_FIELDS = [
    "lse", "nll", "top1", "top5", "top64", "top64_vals", "p_top1", "correct",
]
_PACK_FIELDS = [
    "lse", "nll", "top1", "top5", "top64", "top64_vals",
    "kld_full", "kld_rev",
    "top5_exact_set", "top5_seq_match", "top5_overlap_count",
    "orig_top1_in_pack_top5", "pack_top1_in_orig_top5", "top64_overlap_count",
    "kld_top64_orig_renorm", "kld_top64_union_renorm", "kld_top64_pack_renorm",
    "mass_orig_top64_orig", "mass_orig_top64_pack",
    "mass_pack_top64_orig", "mass_pack_top64_pack",
    "mass_union_orig", "mass_union_pack",
    "partial_top64_orig_kld", "tail_top64_orig_kld",
    "partial_top64_pack_kld", "tail_top64_pack_kld",
    "partial_top64_union_kld", "tail_top64_union_kld",
    "pack_correct",
]

_W: dict = {}


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _softmax(a: np.ndarray) -> tuple[float, np.ndarray]:
    m = float(a.max())
    e = a - m
    np.exp(e, out=e)
    s = float(e.sum())
    lse = m + math.log(s)
    e /= s
    return lse, e


def _top64(a: np.ndarray) -> np.ndarray:
    idx = np.argpartition(-a, 63)[:64]
    order = np.lexsort((idx, -a[idx]))
    return idx[order]


def _clean_nonneg(v: float, label: str, row: int) -> float:
    if v < 0.0:
        if v > -1e-9:
            return 0.0
        raise RuntimeError(f"{label} is negative ({v!r}) at row {row}")
    return float(v)


def _init_worker(paths: dict[str, str], pack_names: tuple[str, ...], rows: int, vocab: int,
                 targets: np.ndarray) -> None:
    _W["mm"] = {
        name: np.memmap(path, dtype="<f4", mode="r", shape=(rows, vocab))
        for name, path in paths.items()
    }
    _W["pack_names"] = tuple(pack_names)
    _W["targets"] = np.asarray(targets, dtype=np.int64)
    _W["V"] = int(vocab)


def _eval_chunk(bounds: tuple[int, int]) -> dict:
    start, end = bounds
    vocab = _W["V"]
    targets = _W["targets"]
    mm = _W["mm"]
    pack_names = _W["pack_names"]
    cols = {"orig": {k: [] for k in _ORIG_FIELDS}}
    for pname in pack_names:
        cols[pname] = {k: [] for k in _PACK_FIELDS}
    for r in range(start, end):
        t = int(targets[r])
        if not (0 <= t < vocab):
            raise RuntimeError(f"target out of range at row {r}: {t}")

        x = np.asarray(mm["orig"][r], dtype=np.float64)
        if not np.isfinite(x).all():
            raise RuntimeError(f"non-finite Original logits at row {r}")
        lse_x, px = _softmax(x)
        sx = _top64(x)
        top1_x = int(sx[0])
        top5_x = sx[:5]
        vals_x = x[sx].astype(np.float32)
        p1_x = float(px[top1_x])
        nll_x = _clean_nonneg(lse_x - float(x[t]), "Original NLL", r)
        corr_x = bool(top1_x == t)
        set_x5 = set(int(i) for i in top5_x.tolist())
        set_x64 = set(int(i) for i in sx.tolist())

        oc = cols["orig"]
        oc["lse"].append(lse_x)
        oc["nll"].append(nll_x)
        oc["top1"].append(top1_x)
        oc["top5"].append([int(i) for i in top5_x.tolist()])
        oc["top64"].append([int(i) for i in sx.tolist()])
        oc["top64_vals"].append(vals_x)
        oc["p_top1"].append(p1_x)
        oc["correct"].append(corr_x)

        for pname in pack_names:
            y = np.asarray(mm[pname][r], dtype=np.float64)
            if not np.isfinite(y).all():
                raise RuntimeError(f"non-finite {pname} logits at row {r}")
            lse_y, py = _softmax(y)
            sy = _top64(y)
            top1_y = int(sy[0])
            top5_y = sy[:5]
            vals_y = y[sy].astype(np.float32)
            nll_y = _clean_nonneg(lse_y - float(y[t]), f"{pname} NLL", r)
            corr_y = bool(top1_y == t)

            diff = x - y
            kld_full = _clean_nonneg(
                float(np.dot(px, diff)) + (lse_y - lse_x), f"{pname} Full KLD", r
            )
            kld_rev = _clean_nonneg(
                -float(np.dot(py, diff)) + (lse_x - lse_y), f"{pname} Reverse KLD", r
            )

            # Original top-64 support (forward KL, full probabilities).
            px_sx = px[sx]
            py_sx = py[sx]
            mx_sx = float(px_sx.sum())
            my_sx = float(py_sx.sum())
            lr_sx = (x[sx] - lse_x) - (y[sx] - lse_y)
            partial_sx = float(np.dot(px_sx, lr_sx))
            kld_sx_ren = _clean_nonneg(
                float(np.dot(px_sx / mx_sx, lr_sx)) - math.log(mx_sx) + math.log(my_sx),
                f"{pname} Top64-orig renormalized KLD", r,
            )

            # Pack top-64 support.
            px_sy = px[sy]
            py_sy = py[sy]
            mx_sy = float(px_sy.sum())
            my_sy = float(py_sy.sum())
            lr_sy = (x[sy] - lse_x) - (y[sy] - lse_y)
            partial_sy = float(np.dot(px_sy, lr_sy))
            kld_sy_ren = _clean_nonneg(
                float(np.dot(px_sy / mx_sy, lr_sy)) - math.log(mx_sy) + math.log(my_sy),
                f"{pname} Top64-pack renormalized KLD", r,
            )

            # Union of both top-64 supports.
            union = np.union1d(sx, sy)
            px_u = px[union]
            py_u = py[union]
            mx_u = float(px_u.sum())
            my_u = float(py_u.sum())
            lr_u = (x[union] - lse_x) - (y[union] - lse_y)
            partial_u = float(np.dot(px_u, lr_u))
            kld_u_ren = _clean_nonneg(
                float(np.dot(px_u / mx_u, lr_u)) - math.log(mx_u) + math.log(my_u),
                f"{pname} Top64-union renormalized KLD", r,
            )

            set_y5 = set(int(i) for i in top5_y.tolist())
            set_y64 = set(int(i) for i in sy.tolist())
            pc = cols[pname]
            pc["lse"].append(lse_y)
            pc["nll"].append(nll_y)
            pc["top1"].append(top1_y)
            pc["top5"].append([int(i) for i in top5_y.tolist()])
            pc["top64"].append([int(i) for i in sy.tolist()])
            pc["top64_vals"].append(vals_y)
            pc["kld_full"].append(kld_full)
            pc["kld_rev"].append(kld_rev)
            pc["top5_exact_set"].append(bool(set_x5 == set_y5))
            pc["top5_seq_match"].append(bool(np.array_equal(top5_x, top5_y)))
            pc["top5_overlap_count"].append(int(len(set_x5 & set_y5)))
            pc["orig_top1_in_pack_top5"].append(bool(top1_x in set_y5))
            pc["pack_top1_in_orig_top5"].append(bool(top1_y in set_x5))
            pc["top64_overlap_count"].append(int(len(set_x64 & set_y64)))
            pc["kld_top64_orig_renorm"].append(kld_sx_ren)
            pc["kld_top64_union_renorm"].append(kld_u_ren)
            pc["kld_top64_pack_renorm"].append(kld_sy_ren)
            pc["mass_orig_top64_orig"].append(mx_sx)
            pc["mass_orig_top64_pack"].append(my_sx)
            pc["mass_pack_top64_orig"].append(mx_sy)
            pc["mass_pack_top64_pack"].append(my_sy)
            pc["mass_union_orig"].append(mx_u)
            pc["mass_union_pack"].append(my_u)
            pc["partial_top64_orig_kld"].append(partial_sx)
            pc["tail_top64_orig_kld"].append(kld_full - partial_sx)
            pc["partial_top64_pack_kld"].append(partial_sy)
            pc["tail_top64_pack_kld"].append(kld_full - partial_sy)
            pc["partial_top64_union_kld"].append(partial_u)
            pc["tail_top64_union_kld"].append(kld_full - partial_u)
            pc["pack_correct"].append(corr_y)

    out = {"start": start, "end": end}
    for key in ("orig",) + tuple(pack_names):
        out[key] = {k: np.asarray(v) for k, v in cols[key].items()}
    return out


def _dist_stats(vals: np.ndarray) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"count": 0, "mean": None, "p95": None, "p99": None, "max": None, "min": None}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "p95": float(np.percentile(a, 95.0, method="linear")),
        "p99": float(np.percentile(a, 99.0, method="linear")),
        "max": float(a.max()),
        "min": float(a.min()),
    }


def _macro_dist(blocks_list: list[dict]) -> dict:
    def avg(key: str):
        vals = [b[key] for b in blocks_list if b.get(key) is not None]
        return float(sum(vals) / len(vals)) if vals else None

    maxima = [b["max"] for b in blocks_list if b.get("max") is not None]
    minima = [b["min"] for b in blocks_list if b.get("min") is not None]
    return {
        "blocks": len(blocks_list),
        "mean": avg("mean"),
        "p95": avg("p95"),
        "p99": avg("p99"),
        "max": float(max(maxima)) if maxima else None,
        "min": float(min(minima)) if minima else None,
        "mean_of_block_max": avg("max"),
    }


def _mean_float(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _safe_rate(num: int, den: int) -> float | None:
    return float(num) / float(den) if den else None


def _nll_on_mask(nll: np.ndarray, mask: np.ndarray) -> dict:
    vals = nll[mask]
    n = int(vals.size)
    s = float(vals.sum())
    mean = s / n if n else None
    return {
        "n_positions": n,
        "sum_nll": s,
        "mean_nll": mean,
        "ppl": float(math.exp(mean)) if mean is not None else None,
    }


def _accuracy_on_mask(correct: np.ndarray, mask: np.ndarray) -> dict:
    vals = correct[mask]
    n = int(vals.size)
    ok = int(vals.sum())
    return {
        "n_positions": n,
        "correct_count": ok,
        "accuracy": _safe_rate(ok, n),
    }


def _agreement_on_mask(orig: dict, pack: dict, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    x1 = orig["top1"][mask]
    y1 = pack["top1"][mask]
    matches = int((x1 == y1).sum())
    ov5 = pack["top5_overlap_count"][mask].astype(np.float64)
    ov64 = pack["top64_overlap_count"][mask].astype(np.float64)
    return {
        "n_positions": n,
        "top1_match_count": matches,
        "top1_agreement_rate": _safe_rate(matches, n),
        "top5_exact_set_agreement_rate": float(pack["top5_exact_set"][mask].mean()) if n else None,
        "top5_exact_sequence_rate": float(pack["top5_seq_match"][mask].mean()) if n else None,
        "top5_overlap_mean_count": float(ov5.mean()) if n else None,
        "top5_overlap_mean_fraction": float(ov5.mean() / 5.0) if n else None,
        "orig_top1_in_pack_top5_rate": float(pack["orig_top1_in_pack_top5"][mask].mean()) if n else None,
        "pack_top1_in_orig_top5_rate": float(pack["pack_top1_in_orig_top5"][mask].mean()) if n else None,
        "top64_overlap_mean_count": float(ov64.mean()) if n else None,
        "top64_overlap_mean_fraction": float(ov64.mean() / 64.0) if n else None,
    }


def _flips_on_mask(orig: dict, pack: dict, mask: np.ndarray, threshold: float) -> dict:
    p_top1 = orig["p_top1"][mask]
    x1 = orig["top1"][mask]
    y1 = pack["top1"][mask]
    n = int(mask.sum())
    conf = p_top1 >= threshold
    flips = conf & (y1 != x1)
    n_conf = int(conf.sum())
    n_flip = int(flips.sum())
    ok_pack = pack["pack_correct"][mask]
    ok_orig = orig["correct"][mask]
    pack_ok = int((flips & ok_pack).sum())
    orig_ok = int((flips & ok_orig).sum())
    neither = int((flips & (~ok_pack) & (~ok_orig)).sum())
    return {
        "n_rows": n,
        "n_conf": n_conf,
        "n_flips": n_flip,
        "flip_rate_among_conf": _safe_rate(n_flip, n_conf),
        "flip_rate_among_conf_weighted": _safe_rate(n_flip, n_conf),
        "flip_rate_all_rows": _safe_rate(n_flip, n),
        "flip_rate_all_rows_weighted": _safe_rate(n_flip, n),
        "pack_correct_on_flips": pack_ok,
        "orig_correct_on_flips": orig_ok,
        "neither_correct_on_flips": neither,
        "pack_correct_rate_on_flips": _safe_rate(pack_ok, n_flip),
        "orig_correct_rate_on_flips": _safe_rate(orig_ok, n_flip),
        "net_pack_minus_orig_correct": int(pack_ok - orig_ok),
    }


def _macro_accuracy(block_stats: list[dict], total_n: int) -> dict:
    correct = sum(int(b["correct_count"]) for b in block_stats)
    n_positions = sum(int(b["n_positions"]) for b in block_stats)
    return {
        "n_positions": n_positions,
        "n_blocks": len(block_stats),
        "correct_count": correct,
        "accuracy": _mean_float(b["accuracy"] for b in block_stats),
        "accuracy_weighted": _safe_rate(correct, n_positions),
    }


def _macro_agreement(block_stats: list[dict]) -> dict:
    n = sum(int(b["n_positions"]) for b in block_stats)
    matches = sum(int(b["top1_match_count"]) for b in block_stats)
    return {
        "n_positions": n,
        "n_blocks": len(block_stats),
        "top1_match_count": matches,
        "top1_agreement_rate": _mean_float(b["top1_agreement_rate"] for b in block_stats),
        "top1_agreement_rate_weighted": _safe_rate(matches, n),
        "top5_exact_set_agreement_rate": _mean_float(b["top5_exact_set_agreement_rate"] for b in block_stats),
        "top5_exact_sequence_rate": _mean_float(b["top5_exact_sequence_rate"] for b in block_stats),
        "top5_overlap_mean_count": _mean_float(b["top5_overlap_mean_count"] for b in block_stats),
        "top5_overlap_mean_fraction": _mean_float(b["top5_overlap_mean_fraction"] for b in block_stats),
        "orig_top1_in_pack_top5_rate": _mean_float(b["orig_top1_in_pack_top5_rate"] for b in block_stats),
        "pack_top1_in_orig_top5_rate": _mean_float(b["pack_top1_in_orig_top5_rate"] for b in block_stats),
        "top64_overlap_mean_count": _mean_float(b["top64_overlap_mean_count"] for b in block_stats),
        "top64_overlap_mean_fraction": _mean_float(b["top64_overlap_mean_fraction"] for b in block_stats),
    }


def _macro_flips(block_stats: list[dict]) -> dict:
    n_rows = sum(int(b["n_rows"]) for b in block_stats)
    n_conf = sum(int(b["n_conf"]) for b in block_stats)
    n_flip = sum(int(b["n_flips"]) for b in block_stats)
    pack_ok = sum(int(b["pack_correct_on_flips"]) for b in block_stats)
    orig_ok = sum(int(b["orig_correct_on_flips"]) for b in block_stats)
    neither = sum(int(b["neither_correct_on_flips"]) for b in block_stats)
    return {
        "n_rows": n_rows,
        "n_blocks": len(block_stats),
        "n_conf": n_conf,
        "n_flips": n_flip,
        "flip_rate_among_conf": _mean_float(b["flip_rate_among_conf"] for b in block_stats),
        "flip_rate_among_conf_weighted": _safe_rate(n_flip, n_conf),
        "flip_rate_all_rows": _mean_float(b["flip_rate_all_rows"] for b in block_stats),
        "flip_rate_all_rows_weighted": _safe_rate(n_flip, n_rows),
        "pack_correct_on_flips": pack_ok,
        "orig_correct_on_flips": orig_ok,
        "neither_correct_on_flips": neither,
        "pack_correct_rate_on_flips": _mean_float(b["pack_correct_rate_on_flips"] for b in block_stats),
        "orig_correct_rate_on_flips": _mean_float(b["orig_correct_rate_on_flips"] for b in block_stats),
        "pack_correct_rate_on_flips_weighted": _safe_rate(pack_ok, n_flip),
        "orig_correct_rate_on_flips_weighted": _safe_rate(orig_ok, n_flip),
        "net_pack_minus_orig_correct": int(pack_ok - orig_ok),
    }


def _load_golden_bin(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<i", f.read(4))[0]
        raw = f.read()
    rec_dtype = np.dtype([
        ("lse", "<f4"),
        ("ids", "<i4", (64,)),
        ("vals", "<f4", (64,)),
        ("tat", "<f4", (64,)),
    ])
    if rec_dtype.itemsize != 772:
        raise RuntimeError(f"unexpected record size {rec_dtype.itemsize}")
    if len(raw) < n * rec_dtype.itemsize:
        raise RuntimeError(f"short golden file {path}: need {n * rec_dtype.itemsize}, have {len(raw)}")
    rec = np.frombuffer(raw, dtype=rec_dtype, count=n)
    return {"n": n, "lse": rec["lse"], "ids": rec["ids"], "vals": rec["vals"]}


def _verify_golden_dir(golden_dir: Path, pack_data: dict, block_items: list[tuple]) -> dict:
    result = {"golden_dir": str(golden_dir), "exists": golden_dir.is_dir(), "blocks": {}}
    if not golden_dir.is_dir():
        return result
    total_rows = 0
    total_id_ok = 0
    total_val_ok = 0
    for name, off, npos, _mask in block_items:
        g = _load_golden_bin(golden_dir / f"{name}.bin")
        our_ids = pack_data["top64"][off:off + npos].astype(np.int32)
        our_vals = pack_data["top64_vals"][off:off + npos].astype(np.float32)
        our_lse = pack_data["lse"][off:off + npos].astype(np.float64)
        g_ids = g["ids"][:npos].astype(np.int32)
        g_vals = g["vals"][:npos].astype(np.float32)
        g_lse = g["lse"][:npos].astype(np.float64)
        ids_ok = np.all(our_ids == g_ids, axis=1)
        vals_ok = np.all(our_vals == g_vals, axis=1)
        lse_diff = np.abs(our_lse - g_lse)
        rows = int(npos)
        id_ok = int(ids_ok.sum())
        val_ok = int(vals_ok.sum())
        total_rows += rows
        total_id_ok += id_ok
        total_val_ok += val_ok
        result["blocks"][name] = {
            "golden_positions": int(g["n"]),
            "positions_compared": rows,
            "top64_ids_exact_rows": id_ok,
            "top64_ids_exact_rate": _safe_rate(id_ok, rows),
            "top64_vals_exact_rows": val_ok,
            "top64_vals_exact_rate": _safe_rate(val_ok, rows),
            "lse_max_abs_diff": float(lse_diff.max()) if rows else None,
            "lse_max_abs_diff_within_1e-5_rows": int((lse_diff <= 1e-5).sum()),
        }
    result["total_positions_compared"] = total_rows
    result["top64_ids_exact_rows_total"] = total_id_ok
    result["top64_vals_exact_rows_total"] = total_val_ok
    result["all_top64_ids_exact"] = bool(total_id_ok == total_rows)
    result["all_top64_vals_exact"] = bool(total_val_ok == total_rows)
    return result


def _parse_name_path(spec: str, opt: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise SystemExit(f"{opt} expects NAME=PATH, got {spec!r}")
    name, p = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise SystemExit(f"{opt}: empty name in {spec!r}")
    return name, Path(p).expanduser().resolve()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Full-vocabulary float64 evaluation of one or more packs against Original logits."
    )
    ap.add_argument("--corpus", type=Path, required=True, help="Corpus JSON path")
    ap.add_argument("--orig-meta", type=Path, required=True, help="Original logits metadata JSON path")
    ap.add_argument("--orig-logits", type=Path, required=True, help="Original full-vocab logits (.f32) path")
    ap.add_argument("--pack", action="append", default=[], metavar="NAME=LOGITS_PATH",
                    help="Pack full-vocab logits file (repeatable, ordered)")
    ap.add_argument("--golden", action="append", default=[], metavar="NAME=GOLDEN_DIR",
                    help="Optional ncx golden output directory for a pack")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PACK_PATH",
                    help="Optional .strata model path for report metadata")
    ap.add_argument("--special-block", default="ru_agent_tags",
                    help="Corpus block name for the special-token slice (omit if absent)")
    ap.add_argument("--special-token-ids", default="1,2,3,4,7,8,9,34,35",
                    help="Comma-separated special token ids for the special-token slice")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("STAGE33_WORKERS", os.cpu_count() or 1)))
    ap.add_argument("--output", type=Path, default=Path("eval_kld_results.json"))
    args = ap.parse_args()
    t_all = time.perf_counter()

    if not args.pack:
        raise SystemExit("at least one --pack NAME=LOGITS_PATH is required")
    pack_paths: dict[str, Path] = {}
    for spec in args.pack:
        name, path = _parse_name_path(spec, "--pack")
        if name.lower() == "orig" or name == "Original":
            raise SystemExit(f"reserved pack name: {name}")
        if name in pack_paths:
            raise SystemExit(f"duplicate pack name: {name}")
        pack_paths[name] = path
    pack_names = tuple(pack_paths.keys())

    golden_dirs: dict[str, Path] = {}
    for spec in args.golden:
        name, path = _parse_name_path(spec, "--golden")
        if name not in pack_paths:
            raise SystemExit(f"--golden names unknown pack {name!r}")
        golden_dirs[name] = path
    model_paths: dict[str, Path] = {}
    for spec in args.model:
        name, path = _parse_name_path(spec, "--model")
        if name not in pack_paths:
            raise SystemExit(f"--model names unknown pack {name!r}")
        model_paths[name] = path
    try:
        special_token_ids = [int(x) for x in args.special_token_ids.split(",") if x.strip()]
    except ValueError as e:
        raise SystemExit(f"--special-token-ids: {e}") from e

    corpus_path = args.corpus.resolve()
    meta_path = args.orig_meta.resolve()
    orig_logits_path = args.orig_logits.resolve()
    output_path = args.output.resolve()

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    blocks = meta["blocks"]
    corpus_by_name = {b["name"]: b for b in corpus}
    block_names = [b["name"] for b in blocks]
    if [b["name"] for b in corpus] != block_names:
        raise RuntimeError("corpus.json block order differs from orig_logits_meta.json")

    targets_list: list[int] = []
    expected_off = 0
    for b in blocks:
        cb = corpus_by_name[b["name"]]
        ids = cb["ids"]
        n_tokens = int(b["n_tokens"])
        npos = int(b["n_positions"])
        if len(ids) != n_tokens or npos != n_tokens - 1:
            raise RuntimeError(f"layout mismatch for block {b['name']}")
        if int(b["row_offset"]) != expected_off:
            raise RuntimeError(f"non-contiguous row_offset for block {b['name']}")
        targets_list.extend(int(x) for x in ids[1:])
        expected_off += npos
    R = expected_off
    shape = meta["logits"]["shape"]
    if len(shape) != 2:
        raise RuntimeError(f"unexpected logits shape in meta: {shape}")
    R_meta, V = int(shape[0]), int(shape[1])
    if R != R_meta or int(meta["logits"]["row_count"]) != R:
        raise RuntimeError(f"meta row layout mismatch: R={R} shape={shape} row_count={meta['logits']['row_count']}")
    targets = np.asarray(targets_list, dtype=np.int64)
    if targets.size != R:
        raise RuntimeError("targets length mismatch")

    expected_bytes = R * V * 4
    paths: dict[str, Path] = {"orig": orig_logits_path}
    for name in pack_names:
        paths[name] = pack_paths[name]
    input_info: dict[str, dict] = {}
    for key, path in paths.items():
        sz = path.stat().st_size
        if sz != expected_bytes:
            raise RuntimeError(f"{path} size {sz} != expected {expected_bytes}")
        input_info[key] = {
            "path": str(path),
            "bytes": sz,
            "expected_bytes": expected_bytes,
            "size_ok": True,
            "rows": R,
            "vocab_size": V,
            "dtype": "little-endian float32",
        }
    corpus_sha = _sha256(corpus_path)
    if corpus_sha != meta["corpus"]["sha256"]:
        raise RuntimeError(f"corpus sha mismatch: {corpus_sha} != {meta['corpus']['sha256']}")
    orig_sha = _sha256(orig_logits_path)
    if orig_sha != meta["logits"]["sha256"]:
        raise RuntimeError(f"orig logits sha mismatch: {orig_sha} != {meta['logits']['sha256']}")
    input_info["orig"]["sha256"] = orig_sha
    for name in pack_names:
        input_info[name]["sha256"] = _sha256(pack_paths[name])

    block_items = []
    for b in blocks:
        off = int(b["row_offset"])
        npos = int(b["n_positions"])
        mask = np.zeros(R, dtype=bool)
        mask[off:off + npos] = True
        block_items.append((b["name"], off, npos, mask))
    all_mask = np.ones(R, dtype=bool)

    # Full-vocabulary row evaluation in parallel.
    t_eval0 = time.perf_counter()
    worker_paths = {k: str(v) for k, v in paths.items()}
    chunk = 32
    bounds = [(i, min(i + chunk, R)) for i in range(0, R, chunk)]
    with ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)),
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(worker_paths, pack_names, R, V, targets),
    ) as ex:
        results = list(ex.map(_eval_chunk, bounds))
    t_eval = time.perf_counter() - t_eval0
    results.sort(key=lambda d: d["start"])
    got = 0
    for res in results:
        if int(res["start"]) != got:
            raise RuntimeError(f"chunk gap: expected {got}, got {res['start']}")
        got = int(res["end"])
    if got != R:
        raise RuntimeError(f"chunks cover {got} rows, expected {R}")

    per_row: dict[str, dict[str, np.ndarray]] = {}
    for model_key in ("orig",) + pack_names:
        fields = _ORIG_FIELDS if model_key == "orig" else _PACK_FIELDS
        per_row[model_key] = {}
        for field in fields:
            arr = np.concatenate([res[model_key][field] for res in results], axis=0)
            if arr.shape[0] != R:
                raise RuntimeError(f"{model_key}.{field} rows {arr.shape[0]} != {R}")
            per_row[model_key][field] = arr

    orig = per_row["orig"]
    packs = {name: per_row[name] for name in pack_names}

    golden_checks = {
        name: _verify_golden_dir(golden_dirs[name], packs[name], block_items)
        for name in pack_names if name in golden_dirs
    }

    # NLL/PPL (float64 log-softmax over the full vocabulary).
    def build_nll(nll_arr: np.ndarray) -> dict:
        per_block = {
            name: _nll_on_mask(nll_arr, mask)
            for name, _off, _npos, mask in block_items
        }
        micro = _nll_on_mask(nll_arr, all_mask)
        means = [per_block[name]["mean_nll"] for name in block_names]
        block_ppls = [per_block[name]["ppl"] for name in block_names]
        macro_mean = float(np.mean(means))
        macro = {
            "n_positions": R,
            "n_blocks": len(block_names),
            "mean_nll": macro_mean,
            "ppl": float(math.exp(macro_mean)),
            "arithmetic_mean_block_ppl": float(np.mean(block_ppls)),
        }
        return {"per_block": per_block, "micro": micro, "macro": macro}

    nll_by_model = {"Original": build_nll(orig["nll"])}
    for name in pack_names:
        nll_by_model[name] = build_nll(packs[name]["nll"])

    def build_nll_delta(pack_nll: dict, orig_nll: dict) -> dict:
        per_block = {}
        for name in block_names:
            p = pack_nll["per_block"][name]
            o = orig_nll["per_block"][name]
            per_block[name] = {
                "delta_nll": float(p["mean_nll"] - o["mean_nll"]),
                "delta_ppl_pct": float((p["ppl"] / o["ppl"] - 1.0) * 100.0),
            }
        pm, om = pack_nll["micro"], orig_nll["micro"]
        micro = {
            "delta_nll": float(pm["mean_nll"] - om["mean_nll"]),
            "delta_ppl_pct": float((pm["ppl"] / om["ppl"] - 1.0) * 100.0),
        }
        a, b = pack_nll["macro"], orig_nll["macro"]
        block_dn = [per_block[n]["delta_nll"] for n in block_names]
        block_dp = [per_block[n]["delta_ppl_pct"] for n in block_names]
        macro = {
            "delta_nll": float(a["mean_nll"] - b["mean_nll"]),
            "delta_ppl_pct": float((a["ppl"] / b["ppl"] - 1.0) * 100.0),
            "mean_block_delta_nll": float(np.mean(block_dn)),
            "mean_block_delta_ppl_pct": float(np.mean(block_dp)),
        }
        return {"per_block": per_block, "micro": micro, "macro": macro}

    nll_delta = {
        name: build_nll_delta(nll_by_model[name], nll_by_model["Original"])
        for name in pack_names
    }

    meta_nll_check = {}
    max_block_nll_diff = 0.0
    max_block_ppl_diff = 0.0
    meta_per_block = {b["name"]: b for b in meta["nll"]["per_block"]}
    for name in block_names:
        ours = nll_by_model["Original"]["per_block"][name]
        theirs = meta_per_block[name]
        dn = abs(float(ours["mean_nll"]) - float(theirs["mean_nll"]))
        dp = abs(float(ours["ppl"]) - float(theirs["ppl"]))
        max_block_nll_diff = max(max_block_nll_diff, dn)
        max_block_ppl_diff = max(max_block_ppl_diff, dp)
        meta_nll_check[name] = {
            "script_mean_nll": float(ours["mean_nll"]),
            "meta_mean_nll": float(theirs["mean_nll"]),
            "abs_diff_mean_nll": float(dn),
            "script_ppl": float(ours["ppl"]),
            "meta_ppl": float(theirs["ppl"]),
            "abs_diff_ppl": float(dp),
        }
    meta_nll_check["micro"] = {
        "script_mean_nll": float(nll_by_model["Original"]["micro"]["mean_nll"]),
        "meta_all_positions_mean_nll": float(meta["nll"]["all_positions_mean_nll"]),
        "abs_diff_mean_nll": abs(
            float(nll_by_model["Original"]["micro"]["mean_nll"]) - float(meta["nll"]["all_positions_mean_nll"])
        ),
        "script_ppl": float(nll_by_model["Original"]["micro"]["ppl"]),
        "meta_all_positions_ppl": float(meta["nll"]["all_positions_ppl"]),
        "abs_diff_ppl": abs(
            float(nll_by_model["Original"]["micro"]["ppl"]) - float(meta["nll"]["all_positions_ppl"])
        ),
    }
    meta_nll_check["max_block_abs_diff_mean_nll"] = float(max_block_nll_diff)
    meta_nll_check["max_block_abs_diff_ppl"] = float(max_block_ppl_diff)
    meta_nll_check["all_match_1e-4"] = bool(
        max_block_nll_diff < 1e-4 and max_block_ppl_diff < 1e-4
        and meta_nll_check["micro"]["abs_diff_mean_nll"] < 1e-4
        and meta_nll_check["micro"]["abs_diff_ppl"] < 1e-4
    )

    # Original top-5 metadata spot checks.
    sample_check = {
        "checked": 0,
        "top5_ids_mismatches": 0,
        "top5_vals_max_abs_diff": 0.0,
        "nll_max_abs_diff": 0.0,
        "target_id_mismatches": 0,
        "top5_rank_mismatches": 0,
    }
    for s in meta["sanity"]["top5_samples"]:
        r = int(s["row"])
        sample_check["checked"] += 1
        if int(s["target_id"]) != int(targets[r]):
            sample_check["target_id_mismatches"] += 1
        ours_ids = [int(x) for x in orig["top5"][r].tolist()]
        if ours_ids != [int(x) for x in s["top5_ids"]]:
            sample_check["top5_ids_mismatches"] += 1
        ours_vals = orig["top64_vals"][r, :5].astype(np.float64)
        their_vals = np.asarray(s["top5_vals"], dtype=np.float64)
        sample_check["top5_vals_max_abs_diff"] = max(
            sample_check["top5_vals_max_abs_diff"], float(np.max(np.abs(ours_vals - their_vals)))
        )
        sample_check["nll_max_abs_diff"] = max(
            sample_check["nll_max_abs_diff"], abs(float(orig["nll"][r]) - float(s["nll"]))
        )
        tgt = int(s["target_id"])
        rank = None
        if tgt in [int(x) for x in orig["top64"][r].tolist()]:
            rank = [int(x) for x in orig["top64"][r].tolist()].index(tgt)
        if rank != s["target_rank_in_top64"]:
            sample_check["top5_rank_mismatches"] += 1

    # Full KLD / Reverse KLD.
    def build_kld(kld_full: np.ndarray, kld_rev: np.ndarray) -> dict:
        per_block = {
            name: {
                "full_kld": _dist_stats(kld_full[mask]),
                "reverse_kld": _dist_stats(kld_rev[mask]),
            }
            for name, _off, _npos, mask in block_items
        }
        micro = {
            "full_kld": _dist_stats(kld_full),
            "reverse_kld": _dist_stats(kld_rev),
        }
        macro = {
            "full_kld": _macro_dist([per_block[n]["full_kld"] for n in block_names]),
            "reverse_kld": _macro_dist([per_block[n]["reverse_kld"] for n in block_names]),
        }
        return {"per_block": per_block, "micro": micro, "macro": macro}

    kld_section = {
        name: build_kld(packs[name]["kld_full"], packs[name]["kld_rev"])
        for name in pack_names
    }

    # Top-1 / Top-5 agreement.
    def build_agreement(pack_data: dict) -> dict:
        per_block = {
            name: _agreement_on_mask(orig, pack_data, mask)
            for name, _off, _npos, mask in block_items
        }
        micro = _agreement_on_mask(orig, pack_data, all_mask)
        macro = _macro_agreement([per_block[n] for n in block_names])
        return {"per_block": per_block, "micro": micro, "macro": macro}

    agreement_section = {name: build_agreement(packs[name]) for name in pack_names}

    # Ground-truth top-1 accuracy (full-vocab argmax == target).
    def build_accuracy(correct_arr: np.ndarray) -> dict:
        per_block = {
            name: _accuracy_on_mask(correct_arr, mask)
            for name, _off, _npos, mask in block_items
        }
        micro = _accuracy_on_mask(correct_arr, all_mask)
        macro = _macro_accuracy([per_block[n] for n in block_names], R)
        return {"per_block": per_block, "micro": micro, "macro": macro}

    accuracy_section = {"Original": build_accuracy(orig["correct"])}
    for name in pack_names:
        accuracy_section[name] = build_accuracy(packs[name]["pack_correct"])

    # Confident flips against Original.
    def build_flips(pack_data: dict, threshold: float) -> dict:
        per_block = {
            name: _flips_on_mask(orig, pack_data, mask, threshold)
            for name, _off, _npos, mask in block_items
        }
        micro = _flips_on_mask(orig, pack_data, all_mask, threshold)
        macro = _macro_flips([per_block[n] for n in block_names])
        return {"per_block": per_block, "micro": micro, "macro": macro}

    flips_section = {
        name: {
            "flip50": build_flips(packs[name], 0.5),
            "flip80": build_flips(packs[name], 0.8),
        }
        for name in pack_names
    }

    # Full KLD vs Top-64 KLD.
    def build_top64_analysis(pack_data: dict) -> dict:
        def block_stats(mask: np.ndarray) -> dict:
            n = int(mask.sum())
            full_mean = float(pack_data["kld_full"][mask].mean()) if n else None
            k64_orig = float(pack_data["kld_top64_orig_renorm"][mask].mean()) if n else None
            k64_union = float(pack_data["kld_top64_union_renorm"][mask].mean()) if n else None
            k64_pack = float(pack_data["kld_top64_pack_renorm"][mask].mean()) if n else None
            tail_orig = float(pack_data["tail_top64_orig_kld"][mask].mean()) if n else None
            tail_union = float(pack_data["tail_top64_union_kld"][mask].mean()) if n else None
            mass_orig_own = float(pack_data["mass_orig_top64_orig"][mask].mean()) if n else None
            mass_orig_pack = float(pack_data["mass_orig_top64_pack"][mask].mean()) if n else None
            mass_union_orig = float(pack_data["mass_union_orig"][mask].mean()) if n else None
            mass_union_pack = float(pack_data["mass_union_pack"][mask].mean()) if n else None
            p_partial_orig = float(pack_data["partial_top64_orig_kld"][mask].mean()) if n else None
            p_partial_union = float(pack_data["partial_top64_union_kld"][mask].mean()) if n else None
            return {
                "n_positions": n,
                "full_kld_mean": full_mean,
                "top64_orig_renorm_kld_mean": k64_orig,
                "top64_union_renorm_kld_mean": k64_union,
                "top64_pack_renorm_kld_mean": k64_pack,
                "orig_top64_mass_of_orig": mass_orig_own,
                "orig_top64_mass_of_pack": mass_orig_pack,
                "pack_top64_mass_of_orig": (
                    float(pack_data["mass_pack_top64_orig"][mask].mean()) if n else None
                ),
                "pack_top64_mass_of_pack": (
                    float(pack_data["mass_pack_top64_pack"][mask].mean()) if n else None
                ),
                "union_top64_mass_of_orig": mass_union_orig,
                "union_top64_mass_of_pack": mass_union_pack,
                "tail_mass_orig_beyond_top64": (
                    float((1.0 - pack_data["mass_orig_top64_orig"][mask]).mean()) if n else None
                ),
                "tail_mass_orig_beyond_union_top64": (
                    float((1.0 - pack_data["mass_union_orig"][mask]).mean()) if n else None
                ),
                "partial_top64_orig_kld_mean": p_partial_orig,
                "tail_top64_orig_kld_mean": tail_orig,
                "partial_top64_union_kld_mean": p_partial_union,
                "tail_top64_union_kld_mean": tail_union,
                "top64_orig_renorm_vs_full_pct": (
                    float((k64_orig / full_mean) * 100.0) if full_mean else None
                ),
                "top64_union_renorm_vs_full_pct": (
                    float((k64_union / full_mean) * 100.0) if full_mean else None
                ),
                "underestimate_full_minus_top64_orig_pct": (
                    float((1.0 - k64_orig / full_mean) * 100.0) if full_mean else None
                ),
                "underestimate_full_minus_top64_union_pct": (
                    float((1.0 - k64_union / full_mean) * 100.0) if full_mean else None
                ),
                "tail_top64_orig_fraction_of_full": (
                    float(tail_orig / full_mean) if full_mean else None
                ),
                "tail_top64_union_fraction_of_full": (
                    float(tail_union / full_mean) if full_mean else None
                ),
            }

        per_block = {
            name: block_stats(mask)
            for name, _off, _npos, mask in block_items
        }
        micro = block_stats(all_mask)
        blocks_list = [per_block[n] for n in block_names]
        mean_keys = [
            k for k in blocks_list[0].keys()
            if k not in ("n_positions",)
        ]
        macro = {"n_blocks": len(block_names)}
        for k in mean_keys:
            macro[k] = _mean_float(b[k] for b in blocks_list)
        return {"per_block": per_block, "micro": micro, "macro": macro}

    top64_section = {name: build_top64_analysis(packs[name]) for name in pack_names}

    def get_kld_mean(model: str, scope: str) -> float:
        k = kld_section[model]
        if scope in block_names:
            return float(k["per_block"][scope]["full_kld"]["mean"])
        return float(k[scope]["full_kld"]["mean"])

    def get_rev_mean(model: str, scope: str) -> float:
        k = kld_section[model]
        if scope in block_names:
            return float(k["per_block"][scope]["reverse_kld"]["mean"])
        return float(k[scope]["reverse_kld"]["mean"])

    def get_nll_mean(model: str, scope: str) -> float:
        n = nll_by_model[model]
        if scope in block_names:
            return float(n["per_block"][scope]["mean_nll"])
        return float(n[scope]["mean_nll"])

    scopes = list(block_names) + ["micro", "macro"]

    # Legacy direct comparison retained when both named packs are evaluated.
    direct_section = None
    if "Native-S6" in pack_names and "Speed+" in pack_names:
        direct_per_block = {}
        for name in block_names:
            orig_nll = get_nll_mean("Original", name)
            n6_kld = get_kld_mean("Native-S6", name)
            sp_kld = get_kld_mean("Speed+", name)
            n6_nll = get_nll_mean("Native-S6", name)
            sp_nll = get_nll_mean("Speed+", name)
            d_kld = sp_kld - n6_kld
            d_nll = sp_nll - n6_nll
            d_nll_orig_n6 = n6_nll - orig_nll
            d_nll_orig_sp = sp_nll - orig_nll
            direct_per_block[name] = {
                "full_kld_native_s6": n6_kld,
                "full_kld_speedplus": sp_kld,
                "delta_full_kld_speedplus_minus_native_s6": float(d_kld),
                "reverse_kld_native_s6": get_rev_mean("Native-S6", name),
                "reverse_kld_speedplus": get_rev_mean("Speed+", name),
                "nll_original": orig_nll,
                "nll_native_s6": n6_nll,
                "nll_speedplus": sp_nll,
                "delta_nll_speedplus_minus_native_s6": float(d_nll),
                "delta_nll_vs_original_native_s6": float(d_nll_orig_n6),
                "delta_nll_vs_original_speedplus": float(d_nll_orig_sp),
                "abs_nll_distance_to_original_native_s6": float(abs(d_nll_orig_n6)),
                "abs_nll_distance_to_original_speedplus": float(abs(d_nll_orig_sp)),
                "closer_by_full_kld": (
                    "Native-S6" if d_kld > 0 else ("Speed+" if d_kld < 0 else "tie")
                ),
                "closer_by_nll_distance": (
                    "Native-S6" if abs(d_nll_orig_n6) < abs(d_nll_orig_sp)
                    else ("Speed+" if abs(d_nll_orig_sp) < abs(d_nll_orig_n6) else "tie")
                ),
            }

        def scope_direct(scope: str) -> dict:
            orig_nll = get_nll_mean("Original", scope)
            n6_kld = get_kld_mean("Native-S6", scope)
            sp_kld = get_kld_mean("Speed+", scope)
            n6_nll = get_nll_mean("Native-S6", scope)
            sp_nll = get_nll_mean("Speed+", scope)
            d_kld = sp_kld - n6_kld
            d_nll = sp_nll - n6_nll
            d_nll_orig_n6 = n6_nll - orig_nll
            d_nll_orig_sp = sp_nll - orig_nll
            return {
                "full_kld_native_s6": n6_kld,
                "full_kld_speedplus": sp_kld,
                "delta_full_kld_speedplus_minus_native_s6": float(d_kld),
                "reverse_kld_native_s6": get_rev_mean("Native-S6", scope),
                "reverse_kld_speedplus": get_rev_mean("Speed+", scope),
                "nll_original": orig_nll,
                "nll_native_s6": n6_nll,
                "nll_speedplus": sp_nll,
                "delta_nll_speedplus_minus_native_s6": float(d_nll),
                "delta_nll_vs_original_native_s6": float(d_nll_orig_n6),
                "delta_nll_vs_original_speedplus": float(d_nll_orig_sp),
                "abs_nll_distance_to_original_native_s6": float(abs(d_nll_orig_n6)),
                "abs_nll_distance_to_original_speedplus": float(abs(d_nll_orig_sp)),
                "closer_by_full_kld": (
                    "Native-S6" if d_kld > 0 else ("Speed+" if d_kld < 0 else "tie")
                ),
                "closer_by_nll_distance": (
                    "Native-S6" if abs(d_nll_orig_n6) < abs(d_nll_orig_sp)
                    else ("Speed+" if abs(d_nll_orig_sp) < abs(d_nll_orig_n6) else "tie")
                ),
            }

        direct_section = {
            "definition": {
                "delta_full_kld": "KLD(Speed+) - KLD(Native-S6); positive => Native-S6 closer by Full KLD",
                "delta_nll": "NLL(Speed+) - NLL(Native-S6)",
                "closer_by_nll_distance": "smaller |NLL - NLL_Original|",
            },
            "per_block": direct_per_block,
            "micro": scope_direct("micro"),
            "macro": scope_direct("macro"),
        }
        direct_section["blocks_native_s6_closer_by_full_kld"] = [
            n for n in block_names if direct_per_block[n]["closer_by_full_kld"] == "Native-S6"
        ]
        direct_section["blocks_speedplus_closer_by_full_kld"] = [
            n for n in block_names if direct_per_block[n]["closer_by_full_kld"] == "Speed+"
        ]
        direct_section["blocks_native_s6_closer_by_nll_distance"] = [
            n for n in block_names if direct_per_block[n]["closer_by_nll_distance"] == "Native-S6"
        ]
        direct_section["blocks_speedplus_closer_by_nll_distance"] = [
            n for n in block_names if direct_per_block[n]["closer_by_nll_distance"] == "Speed+"
        ]

    # Special-token slice in the configured block, when present.
    special_section = None
    if args.special_block in block_names and special_token_ids:
        sb_off = next(int(b["row_offset"]) for b in blocks if b["name"] == args.special_block)
        sb_npos = next(int(b["n_positions"]) for b in blocks if b["name"] == args.special_block)
        special_arr = np.asarray(special_token_ids, dtype=np.int64)
        sb_mask = np.zeros(R, dtype=bool)
        sb_mask[sb_off:sb_off + sb_npos] = True
        target_special = np.isin(targets, special_arr)
        orig_top1_special = np.isin(orig["top1"], special_arr)
        special_mask = sb_mask & (target_special | orig_top1_special)
        special_counts = {
            "ru_positions": int(sb_npos),
            "n_selected": int(special_mask.sum()),
            "n_target_in_special": int((sb_mask & target_special).sum()),
            "n_orig_top1_in_special": int((sb_mask & orig_top1_special).sum()),
            "n_both_target_and_orig_top1_special": int((sb_mask & target_special & orig_top1_special).sum()),
            "n_either_target_or_orig_top1_special": int(special_mask.sum()),
        }
        special_section = {
            "block": args.special_block,
            "definition": "target_id in SPECIAL or Original top-1 id in SPECIAL; restricted to the block",
            "special_token_ids": special_token_ids,
            "counts": special_counts,
            "selected_positions_within_block": [
                int(i - sb_off) for i in np.nonzero(special_mask)[0].tolist()
            ],
            "NLL": {
                "Original": _nll_on_mask(orig["nll"], special_mask),
                **{name: _nll_on_mask(packs[name]["nll"], special_mask) for name in pack_names},
            },
            "KLD": {
                name: {
                    "full_kld": _dist_stats(packs[name]["kld_full"][special_mask]),
                    "reverse_kld": _dist_stats(packs[name]["kld_rev"][special_mask]),
                }
                for name in pack_names
            },
            "top1_top5_agreement": {
                name: _agreement_on_mask(orig, packs[name], special_mask)
                for name in pack_names
            },
            "ground_truth_top1_accuracy": {
                "Original": _accuracy_on_mask(orig["correct"], special_mask),
                **{name: _accuracy_on_mask(packs[name]["pack_correct"], special_mask) for name in pack_names},
            },
            "confident_flips": {
                name: {
                    "flip50": _flips_on_mask(orig, packs[name], special_mask, 0.5),
                    "flip80": _flips_on_mask(orig, packs[name], special_mask, 0.8),
                }
                for name in pack_names
            },
        }
        special_section["NLL"]["delta_vs_Original"] = {
            name: {
                "delta_nll": float(
                    special_section["NLL"][name]["mean_nll"]
                    - special_section["NLL"]["Original"]["mean_nll"]
                ),
                "delta_ppl_pct": float(
                    (
                        special_section["NLL"][name]["ppl"]
                        / special_section["NLL"]["Original"]["ppl"]
                        - 1.0
                    ) * 100.0
                ),
            }
            for name in pack_names
        }

    # Flat summary table: per-block + micro + macro for every pack.
    def pick_scope(group: dict, scope: str) -> dict:
        if scope in block_names:
            return group["per_block"][scope]
        return group[scope]

    def get_delta(pack: str, scope: str) -> dict:
        d = nll_delta[pack]
        if scope in block_names:
            return d["per_block"][scope]
        return d[scope]

    summary_rows = []
    for model in pack_names:
        for scope in scopes:
            if scope in block_names:
                scope_type = "block"
                n_positions = int(next(b["n_positions"] for b in blocks if b["name"] == scope))
            elif scope == "micro":
                scope_type = "micro"
                n_positions = R
            else:
                scope_type = "macro"
                n_positions = R
            kld_s = pick_scope(kld_section[model], scope)["full_kld"]
            rev_s = pick_scope(kld_section[model], scope)["reverse_kld"]
            nll_s = pick_scope(nll_by_model[model], scope)
            nll_orig_s = pick_scope(nll_by_model["Original"], scope)
            delta_s = get_delta(model, scope)
            agr_s = pick_scope(agreement_section[model], scope)
            acc_pack = pick_scope(accuracy_section[model], scope)
            acc_orig = pick_scope(accuracy_section["Original"], scope)
            f50 = pick_scope(flips_section[model]["flip50"], scope)
            f80 = pick_scope(flips_section[model]["flip80"], scope)
            summary_rows.append({
                "model": model,
                "scope": scope,
                "scope_type": scope_type,
                "n_positions": n_positions,
                "full_kld_mean": kld_s["mean"],
                "full_kld_p95": kld_s["p95"],
                "full_kld_p99": kld_s["p99"],
                "full_kld_max": kld_s["max"],
                "reverse_kld_mean": rev_s["mean"],
                "nll_mean": nll_s["mean_nll"],
                "ppl": nll_s["ppl"],
                "original_nll_mean": nll_orig_s["mean_nll"],
                "original_ppl": nll_orig_s["ppl"],
                "delta_nll_vs_original": delta_s["delta_nll"],
                "delta_ppl_pct_vs_original": delta_s["delta_ppl_pct"],
                "top1_agreement_rate": agr_s["top1_agreement_rate"],
                "top5_overlap_mean_fraction": agr_s["top5_overlap_mean_fraction"],
                "top5_overlap_mean_count": agr_s["top5_overlap_mean_count"],
                "top5_exact_set_agreement_rate": agr_s["top5_exact_set_agreement_rate"],
                "top5_exact_sequence_rate": agr_s["top5_exact_sequence_rate"],
                "orig_top1_in_pack_top5_rate": agr_s["orig_top1_in_pack_top5_rate"],
                "pack_top1_in_orig_top5_rate": agr_s["pack_top1_in_orig_top5_rate"],
                "top64_overlap_mean_count": agr_s["top64_overlap_mean_count"],
                "ground_truth_top1_accuracy_pack": acc_pack["accuracy"],
                "ground_truth_top1_accuracy_original": acc_orig["accuracy"],
                "flip50_n_conf": f50["n_conf"],
                "flip50_n_flips": f50["n_flips"],
                "flip50_rate_among_conf": f50["flip_rate_among_conf"],
                "flip50_pack_correct_on_flips": f50["pack_correct_on_flips"],
                "flip50_orig_correct_on_flips": f50["orig_correct_on_flips"],
                "flip50_neither_correct_on_flips": f50["neither_correct_on_flips"],
                "flip50_pack_correct_rate_on_flips": f50["pack_correct_rate_on_flips"],
                "flip50_orig_correct_rate_on_flips": f50["orig_correct_rate_on_flips"],
                "flip50_net_pack_minus_orig_correct": f50["net_pack_minus_orig_correct"],
                "flip80_n_conf": f80["n_conf"],
                "flip80_n_flips": f80["n_flips"],
                "flip80_rate_among_conf": f80["flip_rate_among_conf"],
                "flip80_pack_correct_on_flips": f80["pack_correct_on_flips"],
                "flip80_orig_correct_on_flips": f80["orig_correct_on_flips"],
                "flip80_neither_correct_on_flips": f80["neither_correct_on_flips"],
                "flip80_pack_correct_rate_on_flips": f80["pack_correct_rate_on_flips"],
                "flip80_orig_correct_rate_on_flips": f80["orig_correct_rate_on_flips"],
                "flip80_net_pack_minus_orig_correct": f80["net_pack_minus_orig_correct"],
            })

    # Generic verdict across all packs.
    micro_kld = {name: float(kld_section[name]["micro"]["full_kld"]["mean"]) for name in pack_names}
    macro_kld = {name: float(kld_section[name]["macro"]["full_kld"]["mean"]) for name in pack_names}
    micro_nll = {name: float(nll_by_model[name]["micro"]["mean_nll"]) for name in ("Original",) + pack_names}
    macro_nll = {name: float(nll_by_model[name]["macro"]["mean_nll"]) for name in ("Original",) + pack_names}
    micro_acc = {name: float(accuracy_section[name]["micro"]["accuracy"]) for name in ("Original",) + pack_names}
    macro_acc = {name: float(accuracy_section[name]["macro"]["accuracy"]) for name in ("Original",) + pack_names}
    verdict = {
        "micro_full_kld": micro_kld,
        "macro_full_kld": macro_kld,
        "micro_full_kld_ranking": sorted(pack_names, key=lambda m: micro_kld[m]),
        "macro_full_kld_ranking": sorted(pack_names, key=lambda m: macro_kld[m]),
        "micro_abs_nll_distance_ranking": sorted(
            pack_names, key=lambda m: abs(micro_nll[m] - micro_nll["Original"])
        ),
        "macro_abs_nll_distance_ranking": sorted(
            pack_names, key=lambda m: abs(macro_nll[m] - macro_nll["Original"])
        ),
        "micro_accuracy_ranking": sorted(
            ["Original"] + list(pack_names), key=lambda m: -micro_acc[m]
        ),
        "macro_accuracy_ranking": sorted(
            ["Original"] + list(pack_names), key=lambda m: -macro_acc[m]
        ),
        "micro_nll": micro_nll,
        "macro_nll": macro_nll,
        "micro_accuracy": micro_acc,
        "macro_accuracy": macro_acc,
    }

    elapsed = time.perf_counter() - t_all
    report = {
        "task": "Stage 3.3: full-vocabulary KLD/PPL/top-1/confident flips for packs vs Original",
        "inputs": {
            "corpus": {
                "path": str(corpus_path),
                "sha256": corpus_sha,
                "sha256_matches_meta": True,
                "blocks": [
                    {
                        "name": b["name"],
                        "n_tokens": int(b["n_tokens"]),
                        "n_positions": int(b["n_positions"]),
                        "row_offset": int(b["row_offset"]),
                    }
                    for b in blocks
                ],
            },
            "orig_logits_meta": {"path": str(meta_path)},
            "logits": input_info,
            "packs": {
                name: {
                    "logits_path": str(pack_paths[name]),
                    "golden_dir": str(golden_dirs[name]) if name in golden_dirs else None,
                    "model_path": str(model_paths[name]) if name in model_paths else None,
                }
                for name in pack_names
            },
        },
        "methodology": {
            "logit_dtype": "little-endian float32 on disk, cast to float64 before all probability/KLD/NLL calculations",
            "vocab_size": V,
            "all_expressions_float64": True,
            "no_vocab_truncation_for_full_metrics": True,
            "softmax": "m=max(logits); p_i=exp(logits_i-m)/sum_j exp(logits_j-m); lse=m+log(sum)",
            "full_kld": "KL(P_orig || P_pack) = sum_i P_orig(i) * log(P_orig(i)/P_pack(i)) over all V tokens",
            "reverse_kld": "KL(P_pack || P_orig) over all V tokens",
            "percentile_method": "numpy.percentile linear interpolation",
            "micro": "pooled over all corpus positions",
            "macro": "equal-weight mean over blocks (for distributions: mean of per-block mean/p95/p99; max=max of block maxima)",
            "top64_orig_renorm_kld": (
                "Forward KL between Original and Pack distributions restricted to the Original top-64 token support "
                "and renormalized over those 64 tokens"
            ),
            "top64_union_renorm_kld": (
                "Forward KL between Original and Pack distributions restricted to the union of both top-64 token supports "
                "and renormalized over that union"
            ),
            "top64_pack_renorm_kld": (
                "Forward KL between Original and Pack distributions restricted to the Pack top-64 token support "
                "and renormalized over those 64 tokens"
            ),
            "top64_tail_decomposition": (
                "partial_top64_kld is the exact sum of full-vocabulary KL terms over the stated top-64 support using "
                "full-vocabulary normalized probabilities; tail_top64_kld = full_kld - partial_top64_kld; "
                "tail fraction is mean(tail)/mean(full)"
            ),
            "top5_agreement": (
                "top5_overlap_mean_count/fraction: mean set intersection with Original top-5; "
                "top5_exact_set_agreement_rate: identical top-5 id sets; top5_exact_sequence_rate: identical sorted list; "
                "orig_top1_in_pack_top5_rate / pack_top1_in_orig_top5_rate: directional top-1 membership"
            ),
            "flip50": "P_orig(top1_orig) >= 0.5 and top1_pack != top1_orig",
            "flip80": "P_orig(top1_orig) >= 0.8 and top1_pack != top1_orig",
            "flip_rates": (
                "primary per-block/micro flip_rate_among_conf = n_flips/n_conf; macro flip_rate_among_conf is "
                "equal-weight mean of block rates; weighted variants use pooled counts"
            ),
            "confident_flip_correctness": (
                "on flip rows compare pack top-1 == target and Original top-1 == target; "
                "pack_correct_on_flips/orig_correct_on_flips/neither_correct_on_flips are row counts"
            ),
            "ground_truth_top1_accuracy": "fraction of positions where full-vocabulary argmax logit equals corpus target id",
            "special_tokens": (
                f"within {args.special_block}, select positions where target_id OR Original top-1 id is in "
                f"{special_token_ids}"
            ),
        },
        "validation": {
            "all_files_expected_size": True,
            "all_rows_all_files_finite": True,
            "finite_rows_checked": R * (1 + len(pack_names)),
            "orig_logits_sha256_matches_meta": True,
            "corpus_sha256_matches_meta": True,
            "original_nll_vs_meta": meta_nll_check,
            "original_top5_samples_vs_meta": sample_check,
            "golden_top64_crosscheck": golden_checks,
        },
        "results": {
            "summary_table": {
                "scopes": scopes,
                "rows": summary_rows,
            },
            "nll_ppl_full_vocab": {
                "models": nll_by_model,
                "delta_vs_Original": nll_delta,
            },
            "full_kld_and_reverse_kld": kld_section,
            "full_kld_vs_top64_kld": top64_section,
            "top1_top5_agreement": agreement_section,
            "ground_truth_top1_accuracy": accuracy_section,
            "confident_flips": flips_section,
        },
        "verdict": verdict,
        "runtime": {
            "eval_seconds": round(t_eval, 3),
            "total_seconds": round(elapsed, 3),
            "workers": int(max(1, int(args.workers))),
            "chunk_rows": chunk,
        },
    }
    if direct_section is not None:
        report["results"]["speedplus_vs_native_s6"] = direct_section
    if special_section is not None:
        report["results"][f"special_tokens_{args.special_block}"] = special_section

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, output_path)
    print(json.dumps({
        "output": str(output_path),
        "eval_seconds": round(t_eval, 3),
        "total_seconds": round(elapsed, 3),
        "workers": int(max(1, int(args.workers))),
        "verdict": verdict,
        "validation_all_match": {
            "nll": meta_nll_check["all_match_1e-4"],
            "samples": (sample_check["top5_ids_mismatches"] == 0
                        and sample_check["target_id_mismatches"] == 0
                        and sample_check["nll_max_abs_diff"] < 1e-4),
            "golden": {
                name: bool(golden_checks[name].get("all_top64_ids_exact")
                           == golden_checks[name].get("all_top64_vals_exact") == True)
                for name in golden_checks
            },
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
