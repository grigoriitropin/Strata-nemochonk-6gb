#!/usr/bin/env python3
"""Unified deterministic converter from original Mistral 5 NemoChonk safetensors to .strata.

Profiles are selected by name (speed or quality) and parameterised by the small JSON recipes in
tools/recipes/.  The converter reads the original safetensors shards directly (read-only), uses
the compiled speedplus_quant.so OpenMP codec accelerator for FWHT128 / S*_K quantization /
lossless MXFP4 R1D2 packing, writes all sections 0..5 of the v3.1 pack atomically, and supports
resumable per-MoE-layer caching outside Git.

The reference FP8 E4M3 block-32 roundtrip is applied to every trunk weight matrix that has a
companion .qscale_weight tensor.  MXFP4_R1D2 W1 scale packing is strict (zero representability
exceptions allowed); MXFP4_W2_R1D2 falls back to raw MXFP4 when its compressed blob reaches
98,304 B.  No local absolute paths are embedded in this tool or its recipes.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import zstandard

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import nemochonk_native_s6_convert as n6  # noqa: E402

PAGE_ALIGN = 16384
TENSOR_ALIGN = 256
NUM_SECTIONS = 6
MAGIC = n6.MAGIC

CODE_S3_K = 3
CODE_S4_K = 4
CODE_S5_K = 5
CODE_S6_K = 6
CODE_S8_K = 8
CODE_MXFP4 = 9
CODE_MXFP4_R1D2 = 10
CODE_MXFP4_W2_R1D2 = 11

CODE_NAMES = {
    CODE_S3_K: "S3_K",
    CODE_S4_K: "S4_K",
    CODE_S5_K: "S5_K",
    CODE_S6_K: "S6_K",
    CODE_S8_K: "S8_K",
    CODE_MXFP4: "MXFP4",
    CODE_MXFP4_R1D2: "MXFP4_R1D2",
    CODE_MXFP4_W2_R1D2: "MXFP4_W2_R1D2",
}
BITS_OF = {"S3_K": 3, "S4_K": 4, "S5_K": 5, "S6_K": 6, "S8_K": 8}
SB_BYTES = {"S3_K": 102, "S4_K": 134, "S5_K": 166, "S6_K": 198, "S8_K": 262}
METHOD_MODE = {"clip": 0, "iw": 1, "rank1": 2}
CODE_ID_OF = {v: k for k, v in CODE_NAMES.items()}

EXP_STRUCT = n6.EXP_STRUCT
S3K_MAT_BYTES = (768 * 4096 // 256) * SB_BYTES["S3_K"]  # 1,253,376

# Fixed expert geometry for the 95B-A7B model (validated against dims/recipe).
IDIM = 4096
LAT = 768
W1_MX_DATA = IDIM * (LAT // 2)                 # 1,572,864 MXFP4 nibble data
W1_MX_SCALES = IDIM * (LAT // 32)              # 98,304 original UE8M0 scale plane
W1_R1D2_BYTES = IDIM * 8                       # 32,768 packed r1_d2_u64 scale bytes
W1_BYTES = W1_MX_DATA + W1_R1D2_BYTES          # 1,605,632 stored W1
W2_MX_DATA = LAT * (IDIM // 2)                 # 1,572,864
W2_MX_SCALES = LAT * (IDIM // 32)              # 98,304
W2_R1D2_FIXED = 4 + LAT + (LAT * 32)           # 25,348
W2_R1D2_RAW_LIMIT = 98304                      # raw W2 scale plane size

SPEED_SLAB_UNPADDED = W1_BYTES + S3K_MAT_BYTES # 2,859,008
SPEED_SLAB_BYTES = n6.align_up(SPEED_SLAB_UNPADDED, PAGE_ALIGN)  # 2,867,200
SPEED_SLAB_PAGES = SPEED_SLAB_BYTES // PAGE_ALIGN
SPEED_SLAB_PAD = SPEED_SLAB_BYTES - SPEED_SLAB_UNPADDED

W1_R1D2_SCALE_CODEC = "r1_d2_u64"
W2_R1D2_SCALE_CODEC = "MXFP4_W2_R1D2"
RANK1_SWEEPS_DEFAULT = 3
RANK1_DAMPING_DEFAULT = 0.05


# ---------------------------------------------------------------------------
# Quantitative codec accelerator (speedplus_quant.so)
# ---------------------------------------------------------------------------
class QuantLib:
    def __init__(self, so_path: Path):
        if not so_path.is_file():
            raise FileNotFoundError(f"quantization shared library not found: {so_path}")
        self.so_path = so_path
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.decode_mxfp4_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
        ]
        self.lib.fwht128_rows_inplace.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.pack_mxfp4_r1d2_u64.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.lib.pack_mxfp4_r1d2_u64.restype = ctypes.c_int
        self.lib.quantize_pack_sk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        self.lib.quantize_pack_sk.restype = ctypes.c_int

    def decode_mxfp4(self, w_raw: bytes, s_raw: bytes, rows: int, cols: int) -> np.ndarray:
        out = np.empty((rows, cols), dtype=np.float32)
        wb = np.frombuffer(w_raw, dtype=np.uint8)
        sb = np.frombuffer(s_raw, dtype=np.uint8)
        self.lib.decode_mxfp4_f32(wb.ctypes.data, sb.ctypes.data, rows, cols, out.ctypes.data)
        return out

    def fwht128_inplace(self, arr: np.ndarray) -> None:
        if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
            raise ValueError("fwht128_inplace requires contiguous float32")
        self.lib.fwht128_rows_inplace(arr.ctypes.data, arr.shape[0], arr.shape[1])

    def pack_r1d2_u64(self, s_raw: bytes, rows: int = IDIM) -> bytes:
        sb = np.frombuffer(s_raw, dtype=np.uint8)
        if sb.size != rows * (LAT // 32):
            raise ValueError(f"W1 scales size {sb.size} != {rows * (LAT // 32)}")
        out = np.empty(rows, dtype=np.uint64)
        rc = self.lib.pack_mxfp4_r1d2_u64(sb.ctypes.data, rows, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(
                "MXFP4_R1D2 violation: scale==255 or row span > 3 (strict; zero exceptions allowed)"
            )
        return out.astype("<u8").tobytes()

    def quantize_pack(self, W: np.ndarray, codec: str, mode: int = 0,
                      ex2: np.ndarray | None = None, mu: np.ndarray | None = None,
                      sweeps: int = RANK1_SWEEPS_DEFAULT,
                      damping: float = RANK1_DAMPING_DEFAULT) -> bytes:
        if codec not in BITS_OF:
            raise ValueError(f"unsupported quant codec: {codec}")
        rows, cols = W.shape
        if W.dtype != np.float32 or not W.flags["C_CONTIGUOUS"]:
            raise ValueError(f"{codec}: quantize_pack requires contiguous float32")
        if (rows * cols) % 256 or cols % 256:
            raise ValueError(f"{codec}: bad shape {rows}x{cols}")
        sbb = SB_BYTES[codec]
        out = np.empty((rows * cols // 256) * sbb, dtype=np.uint8)
        p_ex2 = ex2.ctypes.data if ex2 is not None else None
        p_mu = mu.ctypes.data if mu is not None else None
        rc = self.lib.quantize_pack_sk(
            W.ctypes.data, rows, cols, BITS_OF[codec], int(mode),
            p_ex2, p_mu, int(sweeps), float(damping), out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"quantize_pack_sk failed for {codec} {rows}x{cols} mode={mode}")
        return out.tobytes()


def clamped_relu2_quality(x: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    y = np.maximum(np.float32(0.0), np.float32(clamp) * np.tanh(x / np.float32(clamp)))
    return (y * y).astype(np.float32)


def clamped_relu2_speed(x: np.ndarray, clamp_scale: float = 16.0) -> np.ndarray:
    c = clamp_scale * np.tanh(x / clamp_scale)
    r = np.maximum(c, np.float32(0.0))
    return r * r


def sp_matrix_bytes(fmt: str, rows: int, cols: int) -> int:
    n = rows * cols
    if fmt in SB_BYTES:
        if n % 256:
            raise ValueError(f"{fmt} matrix {rows}x{cols} is not a multiple of 256 weights")
        return (n // 256) * SB_BYTES[fmt]
    return n6.matrix_bytes(fmt, rows, cols)


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def pread_all(fd: int, off: int, n: int) -> bytes:
    out = bytearray()
    pos = off
    left = n
    while left > 0:
        chunk = os.pread(fd, min(left, 8 << 20), pos)
        if not chunk:
            raise RuntimeError(f"short read at {pos}: wanted {n}, got {len(out)}")
        out.extend(chunk)
        pos += len(chunk)
        left -= len(chunk)
    return bytes(out)


# ---------------------------------------------------------------------------
# Lossless W1/W2 routed-expert packers
# ---------------------------------------------------------------------------
def pack_w1_r1d2_py(s1: np.ndarray) -> bytes:
    """Pure-NumPy reference for the strict MXFP4_R1D2 u64 row packer."""
    if s1.shape != (IDIM, LAT // 32) or s1.dtype != np.uint8:
        raise ValueError("W1 scales must have shape [4096, 24] uint8")
    lo = s1.min(axis=1).astype(np.uint64)
    hi = s1.max(axis=1).astype(np.uint64)
    if np.any(hi == 255) or np.any(lo == 255) or np.any(hi - lo > 3):
        bad = int(np.flatnonzero((hi == 255) | (hi - lo > 3))[0])
        raise ValueError(
            f"MXFP4_R1D2 unrepresentable row {bad}: "
            f"min={int(lo[bad])} max={int(hi[bad])}"
        )
    words = lo.copy()
    for c in range(LAT // 32):
        delta = (s1[:, c].astype(np.uint64) - lo)
        words |= delta << np.uint64(8 + 2 * c)
    return words.astype("<u8").tobytes()


def pack_w2_r1d2(s2: np.ndarray) -> tuple[bytes, int]:
    if s2.shape != (LAT, IDIM // 32) or s2.dtype != np.uint8:
        raise ValueError("W2 scales must have shape [768, 128] uint8")
    lo = s2.min(axis=1).astype(np.uint8)
    d = s2.astype(np.int16) - lo.astype(np.int16)[:, None]
    exc_mask = d > 2
    codes = np.where(exc_mask, 3, d).astype(np.uint8)
    c4 = codes.reshape(LAT, 32, 4)
    deltas = (c4[:, :, 0] | (c4[:, :, 1] << 2) |
              (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)
    idxs = np.flatnonzero(exc_mask.ravel()).astype(np.uint32)
    vals = s2.ravel()[idxs].astype(np.uint32)
    words = ((idxs << np.uint32(8)) | vals).astype("<u4")
    n_exc = int(idxs.size)
    blob = struct.pack("<I", n_exc) + lo.tobytes() + deltas.tobytes() + words.tobytes()
    if len(blob) != W2_R1D2_FIXED + 4 * n_exc:
        raise RuntimeError("internal W2 R1D2 size error")
    return blob, n_exc


def encode_expert_quality(src: n6.Source, qlib: QuantLib, lid: int, eid: int) -> dict:
    p = f"layers.{lid}.experts.{eid}."
    w1_l = src.expect(p + "w1.weight", "U8")
    s1_l = src.expect(p + "w1.weight_scale", "U8")
    w2_l = src.expect(p + "w2.weight", "U8")
    s2_l = src.expect(p + "w2.weight_scale", "U8")
    if w1_l.nbytes != W1_MX_DATA or s1_l.nbytes != W1_MX_SCALES:
        raise ValueError(f"expert {lid}/{eid}: unexpected W1 plane sizes")
    if w2_l.nbytes != W2_MX_DATA or s2_l.nbytes != W2_MX_SCALES:
        raise ValueError(f"expert {lid}/{eid}: unexpected W2 plane sizes")
    w1_raw = n6.src_pread(w1_l.path, w1_l.off, w1_l.nbytes)
    s1_raw = n6.src_pread(s1_l.path, s1_l.off, s1_l.nbytes)
    w2_raw = n6.src_pread(w2_l.path, w2_l.off, w2_l.nbytes)
    s2_raw = n6.src_pread(s2_l.path, s2_l.off, s2_l.nbytes)
    try:
        s1_packed = qlib.pack_r1d2_u64(s1_raw, IDIM)
    except RuntimeError as exc:
        raise RuntimeError(f"expert {lid}/{eid}: {exc}") from None
    s2_arr = np.frombuffer(s2_raw, dtype=np.uint8).reshape(LAT, IDIM // 32)
    w2_blob, n_exc = pack_w2_r1d2(s2_arr)
    if len(w2_blob) >= W2_R1D2_RAW_LIMIT:
        c2 = CODE_MXFP4
        w2_stored = w2_raw + s2_raw
        fallback = True
    else:
        c2 = CODE_MXFP4_W2_R1D2
        w2_stored = w2_raw + w2_blob
        fallback = False
    w1_stored = w1_raw + s1_packed
    return {
        "lid": lid, "eid": eid, "c1": CODE_MXFP4_R1D2, "c2": c2,
        "w1_stored": w1_stored, "w2_stored": w2_stored,
        "w1_bytes": len(w1_stored), "w2_bytes": len(w2_stored),
        "blob_bytes": len(w2_blob), "n_exc": n_exc, "fallback": fallback,
    }


# ---------------------------------------------------------------------------
# Speed profile routed-expert encoder (W1 lossless R1D2, W2 S3_K rank-1)
# ---------------------------------------------------------------------------
class SpeedLayerContext:
    def __init__(self, src: n6.Source, qlib: QuantLib, moe_dir: Path, lid: int,
                 dims: dict, recipe: dict):
        calib = recipe["calibration"]
        lam = float(calib["shrinkage_lambda"])
        sweeps = int(calib["rank1_sweeps"])
        damping = float(calib["rank1_damping"])
        token_cap = int(calib.get("expert_token_cap", 512))
        layer_rows = int(calib.get("layer_moment_rows", 64))

        n_exp = int(dims["NEXP"])
        lat = int(dims["LAT"])
        idim = int(dims["IDIM"])
        ntopk = int(dims["NTOPK"])
        clamp_scale = float(recipe.get("clamp_scale", 16.0))

        if lat != LAT or idim != IDIM:
            raise ValueError(f"unexpected expert geometry latent={lat} hidden={idim}")
        z_path = moe_dir / f"moe_L{lid}_z.bin"
        ids_path = moe_dir / f"moe_L{lid}_ids.bin"
        if not z_path.is_file() or not ids_path.is_file():
            raise FileNotFoundError(f"missing MoE calibration files for L{lid}: {z_path}, {ids_path}")
        z_raw = np.fromfile(z_path, dtype="<u2").reshape(-1, lat)
        z = (z_raw.astype(np.uint32) << 16).view(np.float32)
        ids = np.fromfile(ids_path, dtype="<i4").reshape(-1, ntopk)
        if ids.shape[0] != z.shape[0]:
            raise ValueError(f"L{lid}: z rows {z.shape[0]} != ids rows {ids.shape[0]}")
        counts = np.bincount(ids.reshape(-1), minlength=n_exp).astype(np.int32)
        if counts.size != n_exp:
            raise ValueError(f"L{lid}: expert count array size mismatch")

        order = np.argsort(ids.reshape(-1), kind="stable")
        tok_rows = (order // ids.shape[1]).astype(np.int32)
        starts = np.zeros(n_exp + 1, dtype=np.int64)
        np.cumsum(counts, out=starts[1:])

        zh = np.ascontiguousarray(z, dtype=np.float32).copy()
        qlib.fwht128_inplace(zh)
        z_mu_layer = np.mean(zh, axis=0, dtype=np.float64).astype(np.float32)
        z_ex2_layer = np.mean(zh.astype(np.float64) ** 2, axis=0).astype(np.float32)

        w2_mu_sum = np.zeros(idim, dtype=np.float64)
        w2_ex2_sum = np.zeros(idim, dtype=np.float64)
        w2_n_tot = 0
        step_e = max(1, n_exp // 32)
        for eid in range(0, n_exp, step_e):
            s0, s1 = int(starts[eid]), int(starts[eid + 1])
            if s1 - s0 == 0:
                continue
            rows_e = tok_rows[s0:min(s1, s0 + layer_rows)]
            p = f"layers.{lid}.experts.{eid}."
            w1_l = src.expect(p + "w1.weight", "U8")
            s1_l = src.expect(p + "w1.weight_scale", "U8")
            w1 = qlib.decode_mxfp4(
                n6.src_pread(w1_l.path, w1_l.off, w1_l.nbytes),
                n6.src_pread(s1_l.path, s1_l.off, s1_l.nbytes),
                idim, lat,
            )
            a = clamped_relu2_speed(z[rows_e] @ w1.T, clamp_scale).astype(np.float32, copy=False)
            ah = np.ascontiguousarray(a)
            qlib.fwht128_inplace(ah)
            w2_mu_sum += np.sum(ah.astype(np.float64), axis=0)
            w2_ex2_sum += np.sum(ah.astype(np.float64) ** 2, axis=0)
            w2_n_tot += len(rows_e)
        w2_mu_layer = (w2_mu_sum / max(w2_n_tot, 1)).astype(np.float32)
        w2_ex2_layer = (w2_ex2_sum / max(w2_n_tot, 1)).astype(np.float32)

        self.lid = lid
        self.z = z
        self.tok_rows = tok_rows
        self.starts = starts
        self.zh = zh
        self.z_mu_layer = z_mu_layer
        self.z_ex2_layer = z_ex2_layer
        self.w2_mu_layer = w2_mu_layer
        self.w2_ex2_layer = w2_ex2_layer
        self.lam = lam
        self.sweeps = sweeps
        self.damping = damping
        self.token_cap = token_cap
        self.clamp_scale = clamp_scale
        self.n_exp = n_exp
        self.idim = idim
        self.lat = lat

    def encode(self, src: n6.Source, qlib: QuantLib, eid: int) -> dict:
        p = f"layers.{self.lid}.experts.{eid}."
        w1_l = src.expect(p + "w1.weight", "U8")
        s1_l = src.expect(p + "w1.weight_scale", "U8")
        w2_l = src.expect(p + "w2.weight", "U8")
        s2_l = src.expect(p + "w2.weight_scale", "U8")
        if w1_l.nbytes != W1_MX_DATA or s1_l.nbytes != W1_MX_SCALES:
            raise ValueError(f"expert {self.lid}/{eid}: unexpected W1 plane sizes")
        if w2_l.nbytes != W2_MX_DATA or s2_l.nbytes != W2_MX_SCALES:
            raise ValueError(f"expert {self.lid}/{eid}: unexpected W2 plane sizes")
        w1_raw = n6.src_pread(w1_l.path, w1_l.off, w1_l.nbytes)
        s1_raw = n6.src_pread(s1_l.path, s1_l.off, s1_l.nbytes)
        w2_raw = n6.src_pread(w2_l.path, w2_l.off, w2_l.nbytes)
        s2_raw = n6.src_pread(s2_l.path, s2_l.off, s2_l.nbytes)

        s0, s1 = int(self.starts[eid]), int(self.starts[eid + 1])
        ne = s1 - s0
        if ne > 0:
            rows_e = self.tok_rows[s0:min(s1, s0 + self.token_cap)]
            ne_use = len(rows_e)
            alpha = float(ne_use) / (float(ne_use) + self.lam)
            zh_e = self.zh[rows_e]
            mu1 = np.ascontiguousarray(
                alpha * np.mean(zh_e, axis=0) + (1.0 - alpha) * self.z_mu_layer,
                dtype=np.float32,
            )
            ex2_1 = np.ascontiguousarray(
                alpha * np.mean(zh_e ** 2, axis=0) + (1.0 - alpha) * self.z_ex2_layer,
                dtype=np.float32,
            )
        else:
            rows_e = None
            alpha = 0.0
            mu1 = self.z_mu_layer
            ex2_1 = self.z_ex2_layer

        w1_f32 = qlib.decode_mxfp4(w1_raw, s1_raw, self.idim, self.lat)
        if rows_e is not None:
            a_e = clamped_relu2_speed(
                self.z[rows_e] @ w1_f32.T, self.clamp_scale
            ).astype(np.float32, copy=False)
            ah_e = np.ascontiguousarray(a_e)
            qlib.fwht128_inplace(ah_e)
            mu2 = np.ascontiguousarray(
                alpha * np.mean(ah_e, axis=0) + (1.0 - alpha) * self.w2_mu_layer,
                dtype=np.float32,
            )
            ex2_2 = np.ascontiguousarray(
                alpha * np.mean(ah_e ** 2, axis=0) + (1.0 - alpha) * self.w2_ex2_layer,
                dtype=np.float32,
            )
        else:
            mu2 = self.w2_mu_layer
            ex2_2 = self.w2_ex2_layer

        try:
            s1_packed = qlib.pack_r1d2_u64(s1_raw, self.idim)
        except RuntimeError as exc:
            raise RuntimeError(f"expert {self.lid}/{eid}: {exc}") from None
        w1_stored = w1_raw + s1_packed

        w2_f32 = qlib.decode_mxfp4(w2_raw, s2_raw, self.lat, self.idim)
        qlib.fwht128_inplace(w2_f32)
        w2_s3 = qlib.quantize_pack(
            w2_f32, "S3_K", mode=METHOD_MODE["rank1"],
            ex2=ex2_2, mu=mu2, sweeps=self.sweeps, damping=self.damping,
        )
        if len(w2_s3) != S3K_MAT_BYTES:
            raise RuntimeError(f"expert {self.lid}/{eid}: S3_K W2 size {len(w2_s3)} != {S3K_MAT_BYTES}")
        return {
            "lid": self.lid, "eid": eid, "c1": CODE_MXFP4_R1D2, "c2": CODE_S3_K,
            "w1_stored": w1_stored, "w2_stored": w2_s3,
            "w1_bytes": len(w1_stored), "w2_bytes": len(w2_s3),
        }


# ---------------------------------------------------------------------------
# Recipe / calibration path helpers
# ---------------------------------------------------------------------------
def strict_json_loads(text: str) -> dict:
    def reject_constant(x: str):
        raise ValueError(f"invalid JSON constant: {x}")
    return json.loads(text, parse_constant=reject_constant)


def load_recipe(profile: str, recipe_path: Path | None) -> tuple[dict, str, Path]:
    path = recipe_path if recipe_path is not None else (SCRIPT_DIR / "recipes" / f"{profile}.json")
    if not path.is_file():
        raise FileNotFoundError(f"recipe not found: {path}")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    recipe = strict_json_loads(raw.decode("utf-8"))
    if recipe.get("profile") != profile:
        raise ValueError(f"recipe profile {recipe.get('profile')!r} != requested {profile!r}")
    if recipe.get("schema_version") != "nemochonk_convert_recipe_v1":
        raise ValueError(f"unsupported recipe schema_version: {recipe.get('schema_version')!r}")
    model = recipe.get("model", {})
    if model.get("architecture") != n6.ARCH_NAME:
        raise ValueError(f"recipe model.architecture {model.get('architecture')!r} unsupported")
    if model.get("format_version") != n6.FORMAT_VERSION:
        raise ValueError(f"recipe model.format_version {model.get('format_version')!r} unsupported")
    out_cfg = recipe.get("output", {})
    if int(out_cfg.get("section5_version", -1)) != 31:
        raise ValueError("recipe output.section5_version must be 31")
    if out_cfg.get("section5_generator") not in ("quality_41", "speedv3_43"):
        raise ValueError(f"unsupported section5_generator {out_cfg.get('section5_generator')!r}")
    codes = out_cfg.get("section5_codes")
    if not isinstance(codes, list) or not codes or not all(isinstance(x, str) for x in codes):
        raise ValueError("recipe output.section5_codes must be a non-empty list of strings")
    dirs = recipe.get("calibration", {}).get("dirs", {})
    if not isinstance(dirs, dict) or not dirs:
        raise ValueError("recipe calibration.dirs missing")
    for role, rel in dirs.items():
        p = Path(str(rel))
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"calibration.dirs.{role} must be relative, got {rel!r}")
    return recipe, sha, path


def resolve_calib_role(calib_root: Path, recipe: dict, role: str) -> Path:
    rel = str(recipe["calibration"]["dirs"][role])
    cand = calib_root / rel
    if cand.is_dir():
        return cand
    if calib_root.is_dir() and calib_root.name == Path(rel).name:
        return calib_root
    raise FileNotFoundError(
        f"calibration directory for role {role!r} not found: {cand} "
        f"(pass the calibration root containing the recipe's relative directories)"
    )


def resolve_quant_so(explicit: Path | None, work_dir: Path) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--quant-so does not exist: {explicit}")
        return explicit
    env = os.environ.get("NEMOCHONK_QUANT_SO") or os.environ.get("NCX_QUANT_SO")
    if env:
        p = Path(env)
        if not p.is_file():
            raise FileNotFoundError(f"quantization library from environment not found: {p}")
        return p
    sibling = SCRIPT_DIR / "quant" / "speedplus_quant.so"
    if sibling.is_file():
        return sibling
    src = SCRIPT_DIR / "quant" / "speedplus_quant.c"
    if src.is_file():
        out_dir = work_dir / "quant"
        out_dir.mkdir(parents=True, exist_ok=True)
        so = out_dir / "speedplus_quant.so"
        stamp = out_dir / "speedplus_quant.c.sha256"
        src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        have_sha = stamp.read_text(encoding="utf-8").strip() if stamp.is_file() else ""
        if not so.is_file() or have_sha != src_sha:
            tmp = out_dir / f".speedplus_quant.so.tmp.{os.getpid()}"
            cmd = [
                "cc", "-O3", "-fopenmp", "-mavx2", "-march=native", "-shared", "-fPIC",
                str(src), "-lm", "-o", str(tmp),
            ]
            print(f"[quant] building speedplus_quant.so: {' '.join(cmd)}", flush=True)
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass
                raise RuntimeError(f"failed to compile speedplus_quant.so (rc={rc})")
            os.replace(tmp, so)
            tmp_stamp = out_dir / f".speedplus_quant.c.sha256.tmp.{os.getpid()}"
            tmp_stamp.write_text(src_sha + "\n", encoding="utf-8")
            os.replace(tmp_stamp, stamp)
        return so
    raise FileNotFoundError(
        "speedplus_quant.so not provided; pass --quant-so PATH "
        "(build: cc -O3 -fopenmp -mavx2 -march=native -shared -fPIC "
        "tools/quant/speedplus_quant.c -lm -o speedplus_quant.so)"
    )


# ---------------------------------------------------------------------------
# Trunk calibration moments
# ---------------------------------------------------------------------------
class Moments:
    def __init__(self, src: n6.Source, topo: dict, recipe: dict,
                 calib_root: Path, work_dir: Path):
        self.src = src
        self.topo = topo
        self.recipe = recipe
        self.trunk_dir = resolve_calib_role(calib_root, recipe, "trunk")
        self.wo_dir = resolve_calib_role(calib_root, recipe, "wo")
        self.cache_dir = work_dir / "moments"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dsa_index = {
            lid: i for i, lid in enumerate(
                [lid for lid in topo["all_lids"] if topo["mixer"].get(lid) == "dsa"]
            )
        }
        self.kind_counts: dict[str, int] = {}

    def spec(self, name: str):
        if name in ("output.weight", "lm_head.weight"):
            return None
        if not name.startswith("layers."):
            raise ValueError(f"unexpected quantized tensor name {name}")
        lid = int(name.split(".")[1])
        if name.endswith(".attention.w_gdp_in.weight"):
            return (self.trunk_dir / f"gdp_L{lid}_x.bin", 3072, 0, False, "gdp_in")
        if name.endswith(".attention.wo.weight"):
            if lid in self.dsa_index:
                return (self.wo_dir / f"dsa_S{self.dsa_index[lid]}_wo_x.bin",
                        4096, 1024, False, "dsa_wo")
            return (self.wo_dir / f"gdp_L{lid}_wo_x.bin", 1536, 1024, False, "gdp_wo")
        if name.endswith(".attention.wq.weight"):
            if lid not in self.dsa_index:
                raise ValueError(f"GDP wq should be fused into w_gdp_in: {name}")
            return (self.trunk_dir / f"dsa_S{self.dsa_index[lid]}_wq_x.bin",
                    3072, 0, False, "dsa_wq")
        if ".ffn.ffn.w1.weight" in name:
            return (self.trunk_dir / f"dense_L{lid}_w1_x.bin", 3072, 0, False, "dense_w1")
        if ".ffn.ffn.w2.weight" in name:
            return (self.trunk_dir / f"dense_L{lid}_w2_x.bin", 12288, 0, False, "dense_w2")
        if ".shared_experts.w1.weight" in name:
            return (self.trunk_dir / f"sh_L{lid}_w1_x.bin", 3072, 0, False, "shared_w1")
        if ".shared_experts.w2.weight" in name:
            return (self.trunk_dir / f"sh_L{lid}_w2pre_x.bin", 4096, 0, True, "shared_w2")
        raise ValueError(f"no calibration source for {name}")

    @staticmethod
    def load_bf16(path: Path, cols: int, max_rows: int) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"calibration activation dump missing: {path}")
        raw = np.fromfile(path, dtype="<u2")
        rows = raw.size // cols
        if max_rows > 0:
            rows = min(rows, max_rows)
        if rows <= 0:
            raise ValueError(f"empty calibration dump {path}")
        bits = raw[:rows * cols].reshape(rows, cols)
        return np.ascontiguousarray(n6.bf16_bits_to_f32(bits), dtype=np.float32)

    def get(self, name: str, method: str):
        if method == "clip":
            return None, None
        if method not in ("iw", "rank1"):
            raise ValueError(f"unknown trunk method {method!r}")
        sp = self.spec(name)
        if sp is None:
            raise ValueError(f"{name}: {method} method needs calibration moments")
        path, cols, max_rows, apply_relu, kind = sp
        if not path.is_file():
            raise FileNotFoundError(f"calibration activation dump missing: {path}")
        self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
        st = path.stat()
        key_src = (
            f"{name}|{method}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|"
            f"{cols}|{max_rows}|{int(apply_relu)}|relu2_v1"
        )
        key = hashlib.sha1(key_src.encode()).hexdigest()[:20]
        cache = self.cache_dir / f"moments_{key}.npz"
        if cache.is_file():
            try:
                z = np.load(cache)
                mu = np.ascontiguousarray(z["mu"], dtype=np.float32)
                ex2 = np.ascontiguousarray(z["ex2"], dtype=np.float32)
                if mu.shape == (cols,) and ex2.shape == (cols,):
                    return mu, ex2
            except Exception:
                pass
        x = self.load_bf16(path, cols, max_rows)
        if apply_relu:
            x = clamped_relu2_quality(x)
        xh = n6.fwht128_rows(x)
        mu = xh.mean(axis=0).astype(np.float32)
        ex2 = np.mean(xh * xh, axis=0).astype(np.float32)
        del x, xh
        mu = np.ascontiguousarray(mu, dtype=np.float32)
        ex2 = np.ascontiguousarray(ex2, dtype=np.float32)
        tmp = cache.with_name(f".{cache.name}.tmp.{os.getpid()}")
        with open(tmp, "wb") as f:
            np.savez(f, mu=mu, ex2=ex2)
        os.replace(tmp, cache)
        return mu, ex2


# ---------------------------------------------------------------------------
# Trunk planning and encoding
# ---------------------------------------------------------------------------
def classify_trunk(name: str, dsa_ids: set[int]) -> tuple[str, int]:
    if name == "tok_embeddings.weight":
        return "embedding", -1
    if name in ("output.weight", "lm_head.weight"):
        return "lm_head", -1
    if name.endswith(".attention.w_gdp_in.weight"):
        return "gdp_in", int(name.split(".")[1])
    if name.startswith("layers."):
        lid = int(name.split(".")[1])
        if name.endswith(".attention.wo.weight"):
            return ("dsa_wo" if lid in dsa_ids else "gdp_wo"), lid
        if name.endswith(".attention.wq.weight"):
            return "dsa_wq", lid
        if ".shared_experts.w1." in name:
            return "shared_w1", lid
        if ".shared_experts.w2." in name:
            return "shared_w2", lid
        if (".ffn.ffn." in name or ".feed_forward." in name) and (
                name.endswith(".w1.weight") or name.endswith(".w2.weight")):
            return "dense", lid
    return "other", -1


def _resolve_group_assignment(cfg: dict, lid: int) -> dict:
    if "split_by_layers" in cfg:
        split = cfg["split_by_layers"]
        spiky = set(int(x) for x in split["spiky_layers"])
        if lid in spiky:
            return dict(split["spiky"])
        return dict(split["calm"])
    if "method_by_layer" in cfg:
        table = cfg["method_by_layer"]
        for method, layers in table.items():
            if lid in [int(x) for x in layers]:
                out = {"codec": cfg["codec"], "method": method,
                       "fwht128": bool(cfg.get("fwht128", True))}
                return out
        raise ValueError(f"no method_by_layer entry for layer {lid} in group {cfg}")
    return {"codec": cfg["codec"], "method": cfg["method"],
            "fwht128": bool(cfg.get("fwht128", True))}


def resolve_trunk_assignment(name: str, dsa_ids: set[int], recipe: dict) -> dict:
    cat, lid = classify_trunk(name, dsa_ids)
    trunk = recipe["trunk"]
    if cat == "other":
        return {"category": cat, "raw": True, "codec": None, "method": None, "fwht128": False}
    if cat in ("embedding", "lm_head"):
        cfg = trunk[cat]
        codec = cfg["codec"]
        if codec == "BF16" and cfg.get("method") == "raw":
            return {"category": cat, "raw": True, "codec": "BF16", "method": "raw",
                    "fwht128": False, "layer": lid}
        return {"category": cat, "raw": False, "codec": codec,
                "method": cfg["method"], "fwht128": bool(cfg.get("fwht128", True)),
                "layer": lid}
    groups = trunk["groups"]
    if cat not in groups:
        raise ValueError(f"group {cat!r} missing from recipe trunk.groups for {name}")
    a = _resolve_group_assignment(groups[cat], lid)
    a.update({"category": cat, "raw": False, "layer": lid})
    return a


def validate_plan_and_assignments(src: n6.Source, plan: list, topo: dict,
                                  dims: dict, recipe: dict) -> tuple[list[dict], dict[str, int]]:
    model = recipe.get("model", {})
    if len(plan) != int(model.get("expected_trunk_tensors", len(plan))):
        raise RuntimeError(f"trunk plan has {len(plan)} tensors, recipe expects "
                           f"{model.get('expected_trunk_tensors')}")
    if len(topo["moe_lids"]) != int(model.get("expected_moe_layers", len(topo["moe_lids"]))):
        raise RuntimeError("MoE layer count mismatch vs recipe")
    if int(dims["NEXP"]) != int(model.get("expected_experts_per_layer", dims["NEXP"])):
        raise RuntimeError("experts per layer mismatch vs recipe")
    if int(dims["IDIM"]) != IDIM or int(dims["LAT"]) != LAT or int(dims["H"]) != 3072:
        raise RuntimeError(f"unexpected model dims: {dims}")
    dsa_ids = set(int(x) for x in
                  [lid for lid in topo["all_lids"] if topo["mixer"].get(lid) == "dsa"])
    assignments = []
    for t in plan:
        a = resolve_trunk_assignment(t.name, dsa_ids, recipe)
        if a["raw"]:
            if t.op not in ("bf16_weight", "bf16_raw", "bf16_qscale", "bf16_concat",
                            "f32_from_bf16", "f32_raw", "e8p_table", "up_proj_absorb"):
                raise RuntimeError(f"raw assignment on unsupported op {t.op} for {t.name}")
            a["format"] = t.fmt
        else:
            codec = a["codec"]
            method = a["method"]
            if codec not in SB_BYTES:
                raise ValueError(f"{t.name}: unsupported trunk codec {codec!r}")
            if method not in METHOD_MODE:
                raise ValueError(f"{t.name}: unsupported trunk method {method!r}")
            if t.op not in ("s6", "s6_fused_gdp") and not (
                    a["category"] == "embedding" and t.op == "bf16_weight"):
                raise ValueError(f"{t.name}: quantized assignment on op {t.op}")
            if not a["fwht128"]:
                raise ValueError(f"{t.name}: quantized trunk tensor must have fwht128=true")
            if t.name == "tok_embeddings.weight" and src.qscale_for(t.name, *n6.shape_rows_cols(t.shape)):
                raise RuntimeError("tok_embeddings.weight unexpectedly has qscale")
            if t.name == "lm_head.weight":
                raise RuntimeError("unexpected lm_head.weight name in plan")
            a["format"] = codec
        rows, cols = n6.shape_rows_cols(t.shape)
        a["shape"] = [int(x) for x in t.shape]
        a["rows"] = rows
        a["cols"] = cols
        a["bytes"] = sp_matrix_bytes(a["format"], rows, cols)
        assignments.append(a)
    return assignments, {"dsa_ids": sorted(dsa_ids)}


def _trunk_sink_writer(sink):
    # Accept either a SectionWriter-like object (has .write) or a plain callable.
    if callable(sink):
        return sink
    return sink.write


def write_bf16_source(src: n6.Source, name: str, sink) -> int:
    write = _trunk_sink_writer(sink)
    loc = src.expect(name, "BF16")
    rows, cols = n6.shape_rows_cols(loc.shape)
    q = src.qscale_for(name, rows, cols) if name.endswith(".weight") else None
    written = 0
    if q is None:
        left, pos = loc.nbytes, loc.off
        while left:
            n = min(left, 8 << 20)
            chunk = n6.src_pread(loc.path, pos, n)
            write(chunk)
            written += len(chunk)
            pos += len(chunk)
            left -= len(chunk)
    else:
        chunk_rows = max(1, min(rows, 512))
        for r0 in range(0, rows, chunk_rows):
            rc = min(chunk_rows, rows - r0)
            raw = n6.src_pread(loc.path, loc.off + r0 * cols * 2, rc * cols * 2)
            wbits = np.frombuffer(raw, dtype="<u2").reshape(rc, cols).copy()
            scales = np.frombuffer(
                n6.src_pread(q.path, q.off + r0 * (cols // 32) * 4, rc * (cols // 32) * 4),
                dtype="<f4",
            ).reshape(rc, cols // 32)
            out = n6.fp8_round_bf16(wbits, scales).astype("<u2").tobytes()
            write(out)
            written += len(out)
    return written


def write_f32_from_bf16(src: n6.Source, name: str, sink) -> int:
    write = _trunk_sink_writer(sink)
    loc = src.expect(name, "BF16")
    raw = n6.src_pread(loc.path, loc.off, loc.nbytes)
    out = n6.bf16_bits_to_f32(np.frombuffer(raw, dtype="<u2")).astype("<f4").tobytes()
    write(out)
    return len(out)


def write_f32_raw(src: n6.Source, name: str, sink) -> int:
    write = _trunk_sink_writer(sink)
    loc = src.expect(name, "F32")
    raw = n6.src_pread(loc.path, loc.off, loc.nbytes)
    write(raw)
    return len(raw)


def write_up_proj_absorb(src: n6.Source, up_name: str, norm_name: str, sink) -> int:
    write = _trunk_sink_writer(sink)
    up_loc = src.expect(up_name, "BF16")
    nloc = src.expect(norm_name, "BF16")
    rows, cols = n6.shape_rows_cols(up_loc.shape)
    q = src.qscale_for(up_name, rows, cols)
    norm_f = n6.bf16_bits_to_f32(
        np.frombuffer(n6.src_pread(nloc.path, nloc.off, cols * 2), dtype="<u2")
    ).astype(np.float32)
    written = 0
    chunk_rows = max(1, min(rows, 512))
    for r0 in range(0, rows, chunk_rows):
        rc = min(chunk_rows, rows - r0)
        wbits = np.frombuffer(
            n6.src_pread(up_loc.path, up_loc.off + r0 * cols * 2, rc * cols * 2),
            dtype="<u2",
        ).reshape(rc, cols).copy()
        if q is not None:
            scales = np.frombuffer(
                n6.src_pread(q.path, q.off + r0 * (cols // 32) * 4, rc * (cols // 32) * 4),
                dtype="<f4",
            ).reshape(rc, cols // 32)
            wbits = n6.fp8_round_bf16(wbits, scales)
        out = (n6.bf16_bits_to_f32(wbits) * norm_f[None, :]).astype(np.float32)
        data = n6.f32_to_bf16_bits(out).astype("<u2").tobytes()
        write(data)
        written += len(data)
    return written


def encode_trunk_quant(qlib: QuantLib, src: n6.Source, moments: Moments, t,
                       assignment: dict, recipe: dict, sink) -> int:
    write = _trunk_sink_writer(sink)
    codec = assignment["codec"]
    method = assignment["method"]
    mode = METHOD_MODE[method]
    calib = recipe["calibration"]
    sweeps = int(calib.get("rank1_sweeps", RANK1_SWEEPS_DEFAULT))
    damping = float(calib.get("rank1_damping", RANK1_DAMPING_DEFAULT))
    rows, cols = n6.shape_rows_cols(t.shape)
    mu, ex2 = moments.get(t.name, method)
    if mu is not None:
        mu = np.ascontiguousarray(mu, dtype=np.float32)
        ex2 = np.ascontiguousarray(ex2, dtype=np.float32)
    parts = t.data["parts"] if t.op == "s6_fused_gdp" else [t.data["src"]]
    total_rows = 0
    written = 0
    target_elems = 8_000_000
    for part in parts:
        loc = src.expect(part, "BF16")
        r, c = n6.shape_rows_cols(loc.shape)
        if c != cols:
            raise ValueError(f"{t.name}: part {part} cols {c} != {cols}")
        q = src.qscale_for(part, r, c)
        chunk_rows = max(1, min(r, max(1, target_elems // cols)))
        for r0 in range(0, r, chunk_rows):
            rc = min(chunk_rows, r - r0)
            raw = n6.src_pread(loc.path, loc.off + r0 * cols * 2, rc * cols * 2)
            wbits = np.frombuffer(raw, dtype="<u2").reshape(rc, cols).copy()
            if q is not None:
                scales = np.frombuffer(
                    n6.src_pread(q.path, q.off + r0 * (cols // 32) * 4,
                                 rc * (cols // 32) * 4),
                    dtype="<f4",
                ).reshape(rc, cols // 32)
                wbits = n6.fp8_round_bf16(wbits, scales)
            w = np.ascontiguousarray(n6.bf16_bits_to_f32(wbits), dtype=np.float32)
            qlib.fwht128_inplace(w)
            enc = qlib.quantize_pack(w, codec, mode, ex2=ex2, mu=mu,
                                     sweeps=sweeps, damping=damping)
            write(enc)
            written += len(enc)
            total_rows += rc
    if total_rows != rows:
        raise RuntimeError(f"{t.name}: wrote {total_rows} rows, expected {rows}")
    want = sp_matrix_bytes(codec, rows, cols)
    if written != want:
        raise RuntimeError(f"{t.name}: wrote {written} bytes, expected {want} for {codec}")
    return written


def encode_trunk_tensor(qlib: QuantLib, src: n6.Source, moments: Moments, t,
                        assignment: dict, recipe: dict, sink) -> int:
    if not assignment["raw"]:
        return encode_trunk_quant(qlib, src, moments, t, assignment, recipe, sink)
    write = _trunk_sink_writer(sink)
    if t.name == "tok_embeddings.weight":
        if src.qscale_for("tok_embeddings.weight", *n6.shape_rows_cols(t.shape)):
            raise RuntimeError("tok_embeddings.weight unexpectedly has qscale")
    if t.op in ("bf16_weight", "bf16_raw", "bf16_qscale"):
        return write_bf16_source(src, t.data["src"], write)
    if t.op == "bf16_concat":
        return sum(write_bf16_source(src, part, write) for part in t.data["parts"])
    if t.op == "f32_from_bf16":
        return write_f32_from_bf16(src, t.data["src"], write)
    if t.op == "f32_raw":
        return write_f32_raw(src, t.data["src"], write)
    if t.op == "e8p_table":
        data = n6.canonical_e8p_table_bytes()
        write(data)
        return len(data)
    if t.op == "up_proj_absorb":
        return write_up_proj_absorb(src, t.data["up"], t.data["norm"], write)
    raise RuntimeError(f"{t.name}: unsupported raw op {t.op}")


def expected_trunk_manifest(plan: list, assignments: list[dict]) -> list[dict]:
    out = []
    rel = 0
    for t, a in zip(plan, assignments):
        rel = align_up(rel, TENSOR_ALIGN)
        out.append({
            "name": t.name,
            "format": a["format"],
            "shape": [int(x) for x in t.shape],
            "offset": rel,
            "bytes": a["bytes"],
            "fwht128": bool(a["fwht128"]),
        })
        rel += a["bytes"]
    return out


# ---------------------------------------------------------------------------
# Routing prior and Section 5 golden vectors
# ---------------------------------------------------------------------------
def build_routing_prior(src: n6.Source, topo: dict, n_exp: int) -> bytes:
    rank_scores = (
        (n_exp - np.arange(n_exp, dtype=np.float64)) /
        (n_exp * (n_exp + 1) / 2.0)
    ).astype(np.float32)
    prior_vals = []
    for lid in topo["moe_lids"]:
        loc = src.expect(f"layers.{lid}.router_biases", "F32", (n_exp,))
        b = np.frombuffer(n6.src_pread(loc.path, loc.off, loc.nbytes), dtype="<f4")
        order = np.argsort(-b, kind="stable")
        pr = np.empty(n_exp, dtype=np.float32)
        pr[order] = rank_scores
        prior_vals.append(pr)
    prior = np.concatenate(prior_vals).astype("<f4")
    return prior.tobytes()


def build_quality_section5(qlib: QuantLib) -> bytes:
    """Section 5 v31 golden records for Quality (S6_K, S8_K, MXFP4)."""
    n = 2560
    idx = np.arange(n, dtype=np.float32)
    x = (np.sin(idx * np.float32(0.37) + np.float32(0.1)) * np.float32(0.6) +
         np.cos(idx * np.float32(0.11)) * np.float32(0.2)).astype(np.float32)
    xf = n6.fwht128_rows(x.reshape(1, n)).reshape(n)
    blob = bytearray()
    records = []

    def add_record(code: str, code_id: int, enc: bytes, dec: np.ndarray) -> None:
        eo = len(blob)
        blob.extend(enc)
        do = len(blob)
        blob.extend(dec.astype(np.float16).astype("<f2").tobytes())
        dot0 = float(np.sum(dec.astype(np.float64) * x.astype(np.float64)))
        dot1 = float(np.sum(dec.astype(np.float64) * xf.astype(np.float64)))
        records.append({
            "code": code, "code_id": code_id, "n_elems": n,
            "enc_offset": eo, "enc_bytes": len(enc), "dec_f16_offset": do,
            "dot_f32": dot0, "dot_fwht128": dot1,
        })

    def synthetic_w(total: int) -> np.ndarray:
        j = np.arange(total, dtype=np.float32)
        return ((np.sin(j * np.float32(0.23) + np.float32(0.4)) * np.float32(0.09) +
                 np.cos(j * np.float32(0.71)) * np.float32(0.04)).astype(np.float32)).reshape(10, 256)

    for code, code_id in (("S6_K", CODE_S6_K), ("S8_K", CODE_S8_K)):
        w = synthetic_w(n)
        wh = n6.fwht128_rows(w)
        enc = qlib.quantize_pack(np.ascontiguousarray(wh, dtype=np.float32), code, mode=0)
        arr = np.frombuffer(enc, dtype=np.uint8).reshape(-1, SB_BYTES[code])
        b = arr.shape[0]
        d16 = (arr[:, 0].astype(np.uint16) |
               (arr[:, 1].astype(np.uint16) << 8)).view(np.float16).astype(np.float32)
        u = arr[:, 2:6].astype(np.float32) / np.float32(255.0)
        eff = d16[:, None] * u
        if code == "S8_K":
            q = arr[:, 6:262].view(np.int8).astype(np.float32).reshape(b, 4, 64)
            dec = ((q * eff[:, :, None]).reshape(b, 4, 64).reshape(10, 256)).astype(np.float32)
        else:
            lo_b, hi_b = arr[:, 6:134], arr[:, 134:198]
            lo = np.empty((b, 256), dtype=np.uint8)
            lo[:, 0::2] = lo_b & 15
            lo[:, 1::2] = lo_b >> 4
            hi = np.empty((b, 256), dtype=np.uint8)
            for k in range(4):
                hi[:, k::4] = (hi_b >> (2 * k)) & 3
            q = (lo | (hi << 4)).astype(np.float32)
            dec = ((q.reshape(b, 4, 64) - np.float32(31.5)) *
                   eff[:, :, None]).reshape(10, 256).astype(np.float32)
        add_record(code, code_id, enc, dec.reshape(n))

    nb = n // 32
    xb = np.arange(1, n // 2 + 1, dtype=np.uint32)
    wbytes = (((xb * np.uint32(73) + np.uint32(19)) ^ (xb >> 3)) & np.uint32(0xFF)).astype(np.uint8)
    scales = (120 + ((np.arange(nb) * 7 + 3) % 12)).astype(np.uint8)
    raw4 = wbytes.tobytes() + scales.tobytes()
    dec4 = n6._decode_mxfp4_planar(raw4, n)
    add_record("MXFP4", CODE_MXFP4, raw4, dec4)

    x_off = len(blob)
    blob.extend(x.astype("<f4").tobytes())
    hdr = json.dumps({
        "version": 31, "seed": 20261222, "x_offset": x_off, "records": records,
    }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hdr)) + hdr + bytes(blob)


def _decode_wire_256(raw: bytes, code_id: int, rows: int, cols: int) -> np.ndarray:
    sbb = SB_BYTES[CODE_NAMES[code_id]]
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, sbb)
    b = arr.shape[0]
    d16 = (arr[:, 0].astype(np.uint16) |
           (arr[:, 1].astype(np.uint16) << 8)).view(np.float16).astype(np.float32)
    u = arr[:, 2:6].astype(np.float32) / np.float32(255.0)
    eff = d16[:, None] * u
    if code_id == CODE_S8_K:
        q = arr[:, 6:262].view(np.int8).astype(np.float32).reshape(b, 4, 64)
        return (q * eff[:, :, None]).reshape(rows, cols).astype(np.float32)
    if code_id == CODE_S6_K:
        lo_b, hi_b = arr[:, 6:134], arr[:, 134:198]
        lo = np.empty((b, 256), dtype=np.uint8)
        lo[:, 0::2] = lo_b & 15
        lo[:, 1::2] = lo_b >> 4
        hi = np.empty((b, 256), dtype=np.uint8)
        for k in range(4):
            hi[:, k::4] = (hi_b >> (2 * k)) & 3
        q = (lo | (hi << 4)).astype(np.float32)
        return (((q.reshape(b, 4, 64) - np.float32(31.5)) * eff[:, :, None])
                .reshape(rows, cols).astype(np.float32))
    if code_id in (CODE_S4_K, CODE_S5_K):
        lo_b = arr[:, 6:134]
        lo = np.empty((b, 256), dtype=np.uint8)
        lo[:, 0::2] = lo_b & 15
        lo[:, 1::2] = lo_b >> 4
        if code_id == CODE_S4_K:
            half = np.float32(7.5)
            q = lo.astype(np.float32)
        else:
            hi_b = arr[:, 134:166]
            hi = np.unpackbits(hi_b, axis=1, bitorder="little")
            q = (lo | (hi << 4)).astype(np.float32)
            half = np.float32(15.5)
        return (((q.reshape(b, 4, 64) - half) * eff[:, :, None])
                .reshape(rows, cols).astype(np.float32))
    if code_id == CODE_S3_K:
        lo_b, hi_b = arr[:, 6:70], arr[:, 70:102]
        lo = np.empty((b, 256), dtype=np.uint8)
        for k in range(4):
            lo[:, k::4] = (lo_b >> (2 * k)) & 3
        hi = np.unpackbits(hi_b, axis=1, bitorder="little")
        q = (lo | (hi << 2)).astype(np.float32)
        return (((q.reshape(b, 4, 64) - np.float32(3.5)) * eff[:, :, None])
                .reshape(rows, cols).astype(np.float32))
    raise ValueError(f"unsupported wire codec id {code_id}")


def build_speed_section5(qlib: QuantLib, codes: list[str]) -> bytes:
    """Section 5 v31 golden records for Speed (all trunk/expert wire codecs)."""
    n = 2560
    idx = np.arange(n, dtype=np.float32)
    x = (np.sin(idx * np.float32(0.37) + np.float32(0.1)) * np.float32(0.6) +
         np.cos(idx * np.float32(0.11)) * np.float32(0.2)).astype(np.float32)
    xf = n6.fwht128_rows(x.reshape(1, n)).reshape(n)
    blob = bytearray()
    records = []

    def add_record(code: str, code_id: int, enc: bytes, dec: np.ndarray) -> None:
        eo = len(blob)
        blob.extend(enc)
        do = len(blob)
        blob.extend(dec.astype(np.float16).astype("<f2").tobytes())
        dot0 = float(np.sum(dec.astype(np.float64) * x.astype(np.float64)))
        dot1 = float(np.sum(dec.astype(np.float64) * xf.astype(np.float64)))
        records.append({
            "code": code, "code_id": code_id, "n_elems": n,
            "enc_offset": eo, "enc_bytes": len(enc), "dec_f16_offset": do,
            "dot_f32": dot0, "dot_fwht128": dot1,
        })

    def synthetic_w(total: int) -> np.ndarray:
        j = np.arange(total, dtype=np.float32)
        return ((np.sin(j * np.float32(0.23) + np.float32(0.4)) * np.float32(0.09) +
                 np.cos(j * np.float32(0.71)) * np.float32(0.04)).astype(np.float32)).reshape(10, 256)

    for code in codes:
        if code == "MXFP4":
            nb = n // 32
            xb = np.arange(1, n // 2 + 1, dtype=np.uint32)
            wbytes = (((xb * np.uint32(73) + np.uint32(19)) ^ (xb >> 3)) &
                      np.uint32(0xFF)).astype(np.uint8)
            scales = (120 + ((np.arange(nb) * 7 + 3) % 12)).astype(np.uint8)
            raw4 = wbytes.tobytes() + scales.tobytes()
            dec4 = n6._decode_mxfp4_planar(raw4, n)
            add_record("MXFP4", CODE_MXFP4, raw4, dec4)
            continue
        if code not in CODE_ID_OF:
            raise ValueError(f"unsupported Section 5 code {code!r}")
        code_id = CODE_ID_OF[code]
        w = synthetic_w(n)
        wh = n6.fwht128_rows(w)
        enc = qlib.quantize_pack(np.ascontiguousarray(wh, dtype=np.float32), code, mode=0)
        dec = _decode_wire_256(enc, code_id, 10, 256).reshape(n)
        add_record(code, code_id, enc, dec)

    x_off = len(blob)
    blob.extend(x.astype("<f4").tobytes())
    hdr = json.dumps({
        "version": 31, "seed": 20261222, "x_offset": x_off, "records": records,
    }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(hdr)) + hdr + bytes(blob)


def build_section5_bytes(qlib: QuantLib, recipe: dict) -> tuple[bytes, bytes]:
    out_cfg = recipe["output"]
    gen = out_cfg.get("section5_generator")
    codes = [str(x) for x in out_cfg["section5_codes"]]
    if gen == "quality_41":
        raw = build_quality_section5(qlib)
    elif gen == "speedv3_43":
        raw = build_speed_section5(qlib, codes)
    else:
        raise ValueError(f"unknown section5_generator {gen!r}")
    pad = (-len(raw)) % PAGE_ALIGN
    return raw + bytes(pad), raw


# ---------------------------------------------------------------------------
# Layer caches
# ---------------------------------------------------------------------------
class LayerCache:
    def __init__(self, work_dir: Path):
        self.dir = work_dir / "experts"
        self.dir.mkdir(parents=True, exist_ok=True)

    def paths(self, lid: int) -> tuple[Path, Path]:
        base = self.dir / f"moe_L{lid}"
        return base.with_suffix(".bin"), base.with_suffix(".json")

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    def load_valid(self, lid: int, profile: str, recipe_sha: str,
                   source_sig: str, calib_sig: str,
                   want_size: int | None = None,
                   encoder_sig: str | None = None) -> tuple[dict, Path] | None:
        if not encoder_sig:
            return None
        pbin, pmeta = self.paths(lid)
        if not pbin.is_file() or not pmeta.is_file():
            return None
        try:
            meta = strict_json_loads(pmeta.read_text(encoding="utf-8"))
        except Exception:
            return None
        if (meta.get("profile") != profile or meta.get("recipe_sha256") != recipe_sha or
                int(meta.get("lid", -1)) != lid or
                meta.get("source_signature") != source_sig or
                meta.get("calib_signature") != calib_sig or
                meta.get("encoder_signature") != encoder_sig):
            return None
        size = pbin.stat().st_size
        if int(meta.get("size_bytes", -1)) != size:
            return None
        if want_size is not None and size != want_size:
            return None
        if self._sha256_file(pbin) != meta.get("sha256"):
            return None
        return meta, pbin

    def write_meta(self, lid: int, meta: dict) -> None:
        pbin, pmeta = self.paths(lid)
        tmp = pmeta.with_name(f".{pmeta.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, pmeta)


def source_signature(src: n6.Source, params: dict) -> str:
    shards = []
    seen_paths: set[str] = set()
    entries = []
    for name in sorted(src.tensors):
        t = src.tensors[name]
        if t.path not in seen_paths:
            seen_paths.add(t.path)
            st = os.stat(t.path)
            sha = LayerCache._sha256_file(Path(t.path))
            shards.append([os.path.basename(t.path), int(st.st_size), sha])
        entries.append([
            name, t.dtype, list(t.shape), int(t.nbytes),
            os.path.basename(t.path), int(t.off),
        ])
    shards.sort()
    payload = json.dumps({
        "params": params,
        "shards": shards,
        "tensors": entries,
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def layer_calib_signature(profile: str, lid: int, calib_root: Path, recipe: dict) -> str:
    if profile == "quality":
        return "none"
    moe_dir = resolve_calib_role(calib_root, recipe, "moe")
    h = hashlib.sha256()
    for suffix in ("_z.bin", "_ids.bin", "_wts.bin"):
        p = moe_dir / f"moe_L{lid}{suffix}"
        if not p.is_file():
            raise FileNotFoundError(f"missing MoE calibration file for L{lid}: {p}")
        h.update(f"{p.name}\0".encode("utf-8"))
        with open(p, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    break
                h.update(b)
        h.update(b"\0")
    return h.hexdigest()


def encoder_signature(qlib: QuantLib) -> str:
    h = hashlib.sha256()
    so_path = Path(qlib.so_path)
    h.update(b"quant_so\0")
    with open(so_path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    h.update(b"\0converter\0")
    with open(Path(__file__).resolve(), "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Selftest support
# ---------------------------------------------------------------------------
class RefPack:
    def __init__(self, path: Path):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        hdr = pread_all(self.fd, 0, PAGE_ALIGN)
        if hdr[:8] != MAGIC:
            raise RuntimeError(f"reference pack has bad magic: {path}")
        flags, profile, nsec, tile, pidx, pcnt = struct.unpack_from("<IHHHHH", hdr, 8)
        if nsec != NUM_SECTIONS:
            raise RuntimeError(f"reference pack has {nsec} sections, expected {NUM_SECTIONS}")
        self.sections = []
        for s in range(NUM_SECTIONS):
            off, ln, sha, idx, fl, res = struct.unpack_from("<QQ32sIIQ", hdr, 0x20 + s * 64)
            if off % PAGE_ALIGN or ln % PAGE_ALIGN or off + ln > self.size:
                raise RuntimeError(f"reference pack section {s} layout invalid")
            self.sections.append({
                "offset": off, "bytes": ln, "sha256": sha.hex(), "id": idx,
            })
        sec0 = pread_all(self.fd, self.sections[0]["offset"], self.sections[0]["bytes"])
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(sec0)).read()
        self.manifest = strict_json_loads(raw.decode("utf-8"))
        self._dir_raw = pread_all(self.fd, self.sections[3]["offset"], self.sections[3]["bytes"])
        if len(self._dir_raw) != 14336 * EXP_STRUCT.size:
            raise RuntimeError(f"reference Section 3 size unexpected: {len(self._dir_raw)}")
        self.dir_entries = []
        for i in range(14336):
            vals = EXP_STRUCT.unpack_from(self._dir_raw, i * EXP_STRUCT.size)
            self.dir_entries.append({
                "eid": vals[0], "c1": vals[1], "c2": vals[2], "reserved0": vals[3],
                "flags": vals[4], "body_off": vals[5], "slab_bytes": vals[6],
                "w2off": vals[7], "w1bytes": vals[8], "w2bytes": vals[9],
            })

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class CompareSink:
    def __init__(self, ref_fd: int, ref_off: int, want_bytes: int, label: str):
        self.ref_fd = ref_fd
        self.ref_off = ref_off
        self.want_bytes = want_bytes
        self.label = label
        self.pos = 0
        self.hash = hashlib.sha256()
        self.ref_hash = hashlib.sha256()

    def write(self, data: bytes) -> None:
        if not data:
            return
        pos = self.pos
        n = len(data)
        if pos + n > self.want_bytes:
            raise RuntimeError(f"{self.label}: wrote beyond expected {self.want_bytes} bytes")
        ref = os.pread(self.ref_fd, n, self.ref_off + pos)
        if len(ref) != n:
            raise RuntimeError(f"{self.label}: short reference read at {pos}")
        self.hash.update(data)
        self.ref_hash.update(ref)
        if data != ref:
            for i in range(n):
                if data[i] != ref[i]:
                    raise RuntimeError(
                        f"{self.label}: bitwise mismatch at byte {pos + i}: "
                        f"got 0x{data[i]:02x}, ref 0x{ref[i]:02x}"
                    )
        self.pos = pos + n

    def finish(self) -> tuple[str, str]:
        if self.pos != self.want_bytes:
            raise RuntimeError(f"{self.label}: wrote {self.pos}, expected {self.want_bytes}")
        return self.hash.hexdigest(), self.ref_hash.hexdigest()


def compare_blob(ref_fd: int, ref_off: int, data: bytes, label: str) -> tuple[str, str]:
    sink = CompareSink(ref_fd, ref_off, len(data), label)
    sink.write(data)
    return sink.finish()


def run_selftest(args, recipe: dict, recipe_sha: str, src: n6.Source,
                 params: dict, topo: dict, dims: dict, plan: list,
                 assignments: list[dict], moments: Moments, qlib: QuantLib,
                 calib_root: Path, work_dir: Path) -> int:
    ref_path = args.out
    if ref_path is None or not ref_path.is_file():
        raise SystemExit("--selftest requires --out to point to an existing reference .strata pack")
    ref = RefPack(ref_path)
    try:
        if ref.manifest.get("tier") != recipe["output"]["tier"]:
            raise RuntimeError(
                f"reference pack tier {ref.manifest.get('tier')!r} != recipe tier "
                f"{recipe['output']['tier']!r}"
            )
        print(f"[selftest:{args.profile}] reference={ref_path} recipe_sha256={recipe_sha}", flush=True)

        # All trunk metadata (name/format/shape/offset/bytes/fwht128) must match reference.
        expected_manifest = expected_trunk_manifest(plan, assignments)
        ref_trunk = ref.manifest["trunk_tensors"]
        if len(expected_manifest) != len(ref_trunk):
            raise RuntimeError("reference trunk tensor count mismatch")
        for i, (got, exp) in enumerate(zip(expected_manifest, ref_trunk)):
            if got != exp:
                raise RuntimeError(
                    f"trunk manifest entry {i} mismatch:\n  got {got}\n  ref {exp}"
                )
        print(f"[selftest:{args.profile}] all {len(expected_manifest)} trunk manifest entries match", flush=True)

        # Section 2 routing prior bitwise.
        prior = build_routing_prior(src, topo, int(dims["NEXP"]))
        sec2 = prior + bytes((-len(prior)) % PAGE_ALIGN)
        s2off = ref.sections[2]["offset"]
        ref_sec2 = pread_all(ref.fd, s2off, len(sec2))
        if sec2 != ref_sec2:
            raise RuntimeError("Section 2 routing prior bitwise mismatch")
        sec2_sha = hashlib.sha256(sec2).hexdigest()
        print(f"[selftest:{args.profile}] Section 2 match bytes={len(sec2)} sha256={sec2_sha}", flush=True)

        # Section 5 golden vectors bitwise for all recipe codecs.
        sec5, sec5_raw = build_section5_bytes(qlib, recipe)
        ref_sec5 = pread_all(ref.fd, ref.sections[5]["offset"], ref.sections[5]["bytes"])
        if sec5 != ref_sec5:
            raise RuntimeError(
                f"Section 5 bitwise mismatch (got {len(sec5)} B, ref {len(ref_sec5)} B)"
            )
        sec5_sha = hashlib.sha256(sec5).hexdigest()
        print(f"[selftest:{args.profile}] Section 5 match bytes={len(sec5)} raw={len(sec5_raw)} "
              f"codes={recipe['output']['section5_codes']} sha256={sec5_sha}", flush=True)

        result = {
            "profile": args.profile,
            "recipe_sha256": recipe_sha,
            "reference_pack": str(ref_path),
            "reference_tier": ref.manifest.get("tier"),
            "trunk_manifest_entries": len(expected_manifest),
            "trunk_manifest_all_match": True,
            "trunk_samples": [],
            "section2": {"bytes": len(sec2), "sha256": sec2_sha, "bitwise_equal": True},
            "section5": {
                "bytes": len(sec5), "raw_bytes": len(sec5_raw), "sha256": sec5_sha,
                "codes": recipe["output"]["section5_codes"], "bitwise_equal": True,
            },
            "experts": [],
        }

        # Trunk sample matrices bitwise against reference pack.
        ref_by_name = {t["name"]: t for t in ref_trunk}
        for t, a in zip(plan, assignments):
            if t.name not in recipe.get("selftest", {}).get("trunk_samples", []):
                continue
            rt = ref_by_name[t.name]
            if a["format"] != rt["format"] or a["bytes"] != rt["bytes"]:
                raise RuntimeError(f"{t.name}: sample assignment mismatch")
            ref_off = ref.sections[1]["offset"] + rt["offset"]
            sink = CompareSink(ref.fd, ref_off, rt["bytes"], t.name)
            t0 = time.time()
            got = encode_trunk_tensor(qlib, src, moments, t, a, recipe, sink)
            if got != rt["bytes"]:
                raise RuntimeError(f"{t.name}: encoded {got} != reference {rt['bytes']}")
            got_sha, ref_sha = sink.finish()
            rec = {
                "name": t.name, "category": a["category"], "format": a["format"],
                "method": a["method"], "fwht128": bool(a["fwht128"]),
                "shape": [int(x) for x in t.shape], "bytes": got,
                "sha256": got_sha, "ref_sha256": ref_sha,
                "bitwise_equal": got_sha == ref_sha,
                "elapsed_s": round(time.time() - t0, 3),
            }
            result["trunk_samples"].append(rec)
            print(f"[selftest:{args.profile}] trunk {t.name} {a['format']} "
                  f"{a.get('method') or 'raw'} bytes={got} bitwise=1 "
                  f"sha256={got_sha[:16]} in {rec['elapsed_s']:.2f}s", flush=True)
        if not result["trunk_samples"]:
            raise RuntimeError("recipe has no selftest.trunk_samples")

        # Expert slab checks.
        n_exp = int(dims["NEXP"])
        moe_lids = topo["moe_lids"]
        s4base = ref.sections[4]["offset"]
        if args.profile == "quality":
            normal_idx = None
            normal_n_exc = 0
            fallback_idx = None
            for i, e in enumerate(ref.dir_entries):
                if e["c2"] == CODE_MXFP4 and fallback_idx is None:
                    fallback_idx = i
                if e["c2"] == CODE_MXFP4_W2_R1D2 and normal_idx is None:
                    off = s4base + e["body_off"] + e["w2off"] + W2_MX_DATA
                    head = os.pread(ref.fd, 4, off)
                    if len(head) != 4:
                        raise RuntimeError("short reference read for expert n_exc")
                    n_exc = struct.unpack("<I", head)[0]
                    if n_exc > 0:
                        normal_idx = i
                        normal_n_exc = n_exc
                if normal_idx is not None and fallback_idx is not None:
                    break
            if normal_idx is None or fallback_idx is None:
                raise RuntimeError("could not locate normal-with-exceptions and fallback experts in reference")
            picks = [(normal_idx, "normal_exc"), (fallback_idx, "raw_fallback")]
            for idx, tag in picks:
                lid = int(moe_lids[idx // n_exp])
                eid = idx % n_exp
                re = ref.dir_entries[idx]
                t0 = time.time()
                e = encode_expert_quality(src, qlib, lid, eid)
                s1_loc = src.expect(f"layers.{lid}.experts.{eid}.w1.weight_scale", "U8")
                s1_arr = np.frombuffer(
                    n6.src_pread(s1_loc.path, s1_loc.off, s1_loc.nbytes), dtype=np.uint8
                ).reshape(IDIM, LAT // 32)
                if e["w1_stored"][W1_MX_DATA:] != pack_w1_r1d2_py(s1_arr):
                    raise RuntimeError(f"expert {lid}/{eid}: Python/C MXFP4_R1D2 pack mismatch")
                if e["fallback"] != (tag == "raw_fallback"):
                    raise RuntimeError(f"expert {lid}/{eid}: fallback={e['fallback']} tag={tag}")
                if tag == "normal_exc" and e["n_exc"] <= 0:
                    raise RuntimeError(f"expert {lid}/{eid}: expected n_exc>0, got {e['n_exc']}")
                unpadded = e["w1_bytes"] + e["w2_bytes"]
                slab_b = align_up(unpadded, PAGE_ALIGN)
                slab = e["w1_stored"] + e["w2_stored"] + bytes(slab_b - unpadded)
                got_tuple = (eid, CODE_MXFP4_R1D2, e["c2"], 0, 0,
                             re["body_off"], slab_b, W1_BYTES, e["w1_bytes"], e["w2_bytes"])
                ref_tuple = (re["eid"], re["c1"], re["c2"], re["reserved0"], re["flags"],
                             re["body_off"], re["slab_bytes"], re["w2off"],
                             re["w1bytes"], re["w2bytes"])
                if got_tuple != ref_tuple:
                    raise RuntimeError(f"expert {lid}/{eid} directory mismatch: {got_tuple} != {ref_tuple}")
                got_sha, ref_sha = compare_blob(
                    ref.fd, s4base + re["body_off"], slab, f"expert {lid}/{eid} slab"
                )
                rec = {
                    "lid": lid, "eid": eid, "tag": tag, "c2": e["c2"],
                    "c2_name": CODE_NAMES[e["c2"]], "n_exc": e["n_exc"],
                    "blob_bytes": e["blob_bytes"], "fallback": e["fallback"],
                    "slab_bytes": slab_b, "slab_pages": slab_b // PAGE_ALIGN,
                    "sha256": got_sha, "ref_sha256": ref_sha,
                    "bitwise_equal": got_sha == ref_sha,
                    "elapsed_s": round(time.time() - t0, 3),
                }
                result["experts"].append(rec)
                print(f"[selftest:{args.profile}] expert L{lid}/{eid} ({tag}) c2={rec['c2_name']} "
                      f"n_exc={e['n_exc']} slab={slab_b}B/{rec['slab_pages']}pg "
                      f"bitwise=1 sha256={got_sha[:16]} in {rec['elapsed_s']:.2f}s", flush=True)
        else:
            # Speed profile: all experts are homogeneous. Verify full directory + two experts.
            dir_buf = bytearray(14336 * EXP_STRUCT.size)
            for i in range(14336):
                eid = i % n_exp
                body_off = i * SPEED_SLAB_BYTES
                EXP_STRUCT.pack_into(
                    dir_buf, i * EXP_STRUCT.size,
                    eid, CODE_MXFP4_R1D2, CODE_S3_K, 0, 2,
                    body_off, SPEED_SLAB_BYTES, W1_BYTES, W1_BYTES, S3K_MAT_BYTES,
                )
            if bytes(dir_buf) != ref._dir_raw:
                raise RuntimeError("Section 3 homogeneous directory bitwise mismatch")
            result["directory"] = {
                "entries": 14336, "bytes": len(dir_buf),
                "sha256": hashlib.sha256(dir_buf).hexdigest(), "bitwise_equal": True,
            }
            print(f"[selftest:{args.profile}] Section 3 directory match bytes={len(dir_buf)} "
                  f"sha256={result['directory']['sha256'][:16]}", flush=True)
            moe_dir = resolve_calib_role(calib_root, recipe, "moe")
            first_lid = int(moe_lids[0])
            ctx = SpeedLayerContext(src, qlib, moe_dir, first_lid, dims, recipe)
            for eid in (0, 1):
                idx = eid
                re = ref.dir_entries[idx]
                t0 = time.time()
                e = ctx.encode(src, qlib, eid)
                s1_loc = src.expect(f"layers.{first_lid}.experts.{eid}.w1.weight_scale", "U8")
                s1_arr = np.frombuffer(
                    n6.src_pread(s1_loc.path, s1_loc.off, s1_loc.nbytes), dtype=np.uint8
                ).reshape(IDIM, LAT // 32)
                if e["w1_stored"][W1_MX_DATA:] != pack_w1_r1d2_py(s1_arr):
                    raise RuntimeError(f"expert {first_lid}/{eid}: Python/C MXFP4_R1D2 pack mismatch")
                unpadded = e["w1_bytes"] + e["w2_bytes"]
                if unpadded != SPEED_SLAB_UNPADDED:
                    raise RuntimeError(f"expert {first_lid}/{eid}: unexpected unpadded size {unpadded}")
                slab = e["w1_stored"] + e["w2_stored"] + bytes(SPEED_SLAB_PAD)
                got_tuple = (eid, CODE_MXFP4_R1D2, CODE_S3_K, 0, 2,
                             re["body_off"], SPEED_SLAB_BYTES, W1_BYTES,
                             W1_BYTES, S3K_MAT_BYTES)
                ref_tuple = (re["eid"], re["c1"], re["c2"], re["reserved0"], re["flags"],
                             re["body_off"], re["slab_bytes"], re["w2off"],
                             re["w1bytes"], re["w2bytes"])
                if got_tuple != ref_tuple:
                    raise RuntimeError(f"expert {first_lid}/{eid} directory mismatch")
                got_sha, ref_sha = compare_blob(
                    ref.fd, s4base + re["body_off"], slab, f"expert {first_lid}/{eid} slab"
                )
                rec = {
                    "lid": first_lid, "eid": eid, "tag": "homogeneous",
                    "c1": CODE_MXFP4_R1D2, "c2": CODE_S3_K,
                    "flags": 2, "slab_bytes": SPEED_SLAB_BYTES,
                    "slab_pages": SPEED_SLAB_PAGES,
                    "sha256": got_sha, "ref_sha256": ref_sha,
                    "bitwise_equal": got_sha == ref_sha,
                    "elapsed_s": round(time.time() - t0, 3),
                }
                result["experts"].append(rec)
                print(f"[selftest:{args.profile}] expert L{first_lid}/{eid} (homogeneous) "
                      f"W1=MXFP4_R1D2 W2=S3_K flags=2 slab={SPEED_SLAB_BYTES}B/{SPEED_SLAB_PAGES}pg "
                      f"bitwise=1 sha256={got_sha[:16]} in {rec['elapsed_s']:.2f}s", flush=True)

        result["ok"] = True
        out_json = work_dir / f"selftest_{args.profile}.json"
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[selftest:{args.profile}] OK result={out_json}", flush=True)
        return 0
    finally:
        ref.close()


# ---------------------------------------------------------------------------
# Full conversion
# ---------------------------------------------------------------------------
def compute_quality_layer(ctx: dict, lid: int, calib_sig: str) -> dict:
    src = ctx["src"]
    qlib = ctx["qlib"]
    n_exp = ctx["n_exp"]
    cache_bin, _ = ctx["cache"].paths(lid)
    tmp_bin = cache_bin.with_name(f".{cache_bin.name}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    entries = []
    body_off = 0
    t0 = time.time()
    try:
        with open(tmp_bin, "wb") as f:
            for eid in range(n_exp):
                e = encode_expert_quality(src, qlib, lid, eid)
                unpadded = e["w1_bytes"] + e["w2_bytes"]
                slab_b = align_up(unpadded, PAGE_ALIGN)
                pad = slab_b - unpadded
                w1 = e["w1_stored"]
                w2 = e["w2_stored"]
                f.write(w1)
                f.write(w2)
                if pad:
                    f.write(bytes(pad))
                h.update(w1)
                h.update(w2)
                if pad:
                    h.update(bytes(pad))
                entries.append({
                    "c2": e["c2"], "slab_bytes": slab_b, "w2bytes": e["w2_bytes"],
                    "n_exc": e["n_exc"], "blob_bytes": e["blob_bytes"],
                    "w2off": W1_BYTES,
                })
                body_off += slab_b
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_bin, cache_bin)
    except BaseException:
        try:
            tmp_bin.unlink()
        except FileNotFoundError:
            pass
        raise
    enc_sig = ctx.get("encoder_sig") or encoder_signature(qlib)
    meta = {
        "schema": 3, "profile": "quality", "recipe_sha256": ctx["recipe_sha"],
        "source_signature": ctx["source_sig"], "calib_signature": calib_sig,
        "encoder_signature": enc_sig, "lid": lid,
        "size_bytes": body_off, "sha256": h.hexdigest(), "entries": entries,
    }
    ctx["cache"].write_meta(lid, meta)
    print(f"  [experts:quality] L{lid} {n_exp} experts, {body_off / (1 << 30):.3f} GiB "
          f"in {time.time() - t0:.1f}s", flush=True)
    return meta


def compute_speed_layer(ctx: dict, lid: int, calib_sig: str) -> dict:
    src = ctx["src"]
    qlib = ctx["qlib"]
    n_exp = ctx["n_exp"]
    moe_dir = resolve_calib_role(ctx["calib_root"], ctx["recipe"], "moe")
    t0 = time.time()
    layer_ctx = SpeedLayerContext(src, qlib, moe_dir, lid, ctx["dims"], ctx["recipe"])
    cache_bin, _ = ctx["cache"].paths(lid)
    tmp_bin = cache_bin.with_name(f".{cache_bin.name}.tmp.{os.getpid()}")
    h = hashlib.sha256()
    total = 0
    try:
        with open(tmp_bin, "wb") as f:
            for eid in range(n_exp):
                e = layer_ctx.encode(src, qlib, eid)
                if e["w1_bytes"] != W1_BYTES or e["w2_bytes"] != S3K_MAT_BYTES:
                    raise RuntimeError(f"expert L{lid}/{eid}: unexpected stored sizes")
                slab = e["w1_stored"] + e["w2_stored"] + bytes(SPEED_SLAB_PAD)
                if len(slab) != SPEED_SLAB_BYTES:
                    raise RuntimeError(f"expert L{lid}/{eid}: bad slab size")
                f.write(slab)
                h.update(slab)
                total += len(slab)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_bin, cache_bin)
    except BaseException:
        try:
            tmp_bin.unlink()
        except FileNotFoundError:
            pass
        raise
    enc_sig = ctx.get("encoder_sig") or encoder_signature(qlib)
    meta = {
        "schema": 3, "profile": "speed", "recipe_sha256": ctx["recipe_sha"],
        "source_signature": ctx["source_sig"], "calib_signature": calib_sig,
        "encoder_signature": enc_sig, "lid": lid,
        "size_bytes": total, "sha256": h.hexdigest(),
        "slab_bytes": SPEED_SLAB_BYTES, "slab_pages": SPEED_SLAB_PAGES,
        "experts": n_exp,
    }
    ctx["cache"].write_meta(lid, meta)
    print(f"  [experts:speed] L{lid} {n_exp} experts, {total / (1 << 30):.3f} GiB "
          f"in {time.time() - t0:.1f}s", flush=True)
    return meta


def write_section5(fd: int, pos: int, qlib: QuantLib, recipe: dict,
                   sec_off: list[int], sec_len: list[int], sec_sha: list[bytes]) -> int:
    data, raw = build_section5_bytes(qlib, recipe)
    sec_off[5] = pos
    sec_len[5] = len(data)
    sec_sha[5] = hashlib.sha256(data).digest()
    n6.pwrite_all(fd, data, pos)
    print(f"[sec5] DONE: {len(data)} B (raw {len(raw)} B, version=31, "
          f"codes={recipe['output']['section5_codes']})", flush=True)
    return pos + len(data)


def build_manifest(recipe: dict, topo: dict, dims: dict, n_exp: int, total_exp: int,
                   prior: bytes, manifest_tensors: list[dict], assignments: list[dict],
                   expert_rco: dict) -> dict:
    profile = recipe["profile"]
    manifest = {
        "format_version": n6.FORMAT_VERSION,
        "architecture": n6.ARCH_NAME,
        "profile": 0,
        "tier": recipe["output"]["tier"],
        "expert_norm_absorbed_into_up_proj": True,
        "w1_apply_fwht": bool(recipe["output"].get("w1_apply_fwht", False)),
        "w2_apply_fwht": bool(recipe["output"].get("w2_apply_fwht", False)),
        "all_megatron_layer_ids": topo["all_lids"],
        "moe_layer_ids": topo["moe_lids"],
        "dense_layer_ids": topo["dense_lids"],
        "dsa_layer_ids": [lid for lid in topo["all_lids"]
                          if topo["mixer"].get(lid) == "dsa"],
        "num_moe_layers": len(topo["moe_lids"]),
        "num_experts_per_layer": n_exp,
        "n_experts": n_exp,
        "total_routed_experts": total_exp,
        "expert_hidden_dim": int(dims["IDIM"]),
        "latent_dim": int(dims["LAT"]),
        "vocab_size": int(dims["VOCAB"]),
        "dim": int(dims["H"]),
        "section2_layout": {
            "strp_prior_f32": {
                "offset": 0,
                "bytes": len(prior),
                "shape": [len(topo["moe_lids"]), n_exp],
                "dtype": "F32",
            }
        },
    }
    if profile == "quality":
        method_counts: dict[str, int] = {}
        codec_counts_trunk: dict[str, int] = {}
        for a in assignments:
            if a["raw"]:
                continue
            codec_counts_trunk[a["format"]] = codec_counts_trunk.get(a["format"], 0) + 1
            k = f"{a['codec']}_{a['method']}"
            method_counts[k] = method_counts.get(k, 0) + 1
        # Match the established Quality manifest key order.
        ordered_methods = {}
        for key in ("S6_K_clip", "S6_K_rank1", "S8_K_clip", "S8_K_rank1", "S8_K_iw"):
            if key in method_counts:
                ordered_methods[key] = method_counts[key]
        for key in method_counts:
            if key not in ordered_methods:
                ordered_methods[key] = method_counts[key]
        ordered_codecs = {}
        for key in ("S6_K", "S8_K"):
            if key in codec_counts_trunk:
                ordered_codecs[key] = codec_counts_trunk[key]
        for key in codec_counts_trunk:
            if key not in ordered_codecs:
                ordered_codecs[key] = codec_counts_trunk[key]
        manifest["rco_summary"] = {
            "codec_counts": expert_rco["codec_counts"],
            "trunk_codec_counts": ordered_codecs,
            "trunk_method_counts": ordered_methods,
            "w1_scale_codec": "MXFP4_R1D2 (u64 r1_d2, strict representability)",
            "w2_scale_codec": (
                W2_R1D2_SCALE_CODEC + " (r1_d2 + escapes; raw MXFP4 fallback if blob >= 98304 B)"
            ),
            "w2_raw_fallback_experts": expert_rco["raw_fallback_experts"],
            "quality_recipe_sha256": recipe["output"]["manifest_recipe_sha256"],
        }
        manifest["trunk_tensors"] = manifest_tensors
        manifest["quality_expert_stats"] = {
            "pages_hist": expert_rco["pages_hist"],
            "total_pages": expert_rco["total_pages"],
            "r1d2_exceptions_sum": expert_rco["n_exc_sum"],
            "r1d2_exceptions_max": expert_rco["n_exc_max"],
            "w2_r1d2_blob_bytes_min": expert_rco["blob_min"],
            "w2_r1d2_blob_bytes_sum": expert_rco["blob_sum"],
            "w2_r1d2_blob_bytes_max": expert_rco["blob_max"],
        }
    elif profile == "speed":
        trunk_fmt_counts: dict[str, int] = {}
        for a in assignments:
            trunk_fmt_counts[a["format"]] = trunk_fmt_counts.get(a["format"], 0) + 1
        manifest["rco_summary"] = {
            "codec_counts": expert_rco["codec_counts"],
            "protect_w1_mxfp4_blk": [int(x) for x in recipe["output"]["protect_w1_mxfp4_blk"]],
            "w1_scale_codec": W1_R1D2_SCALE_CODEC,
            "w2_scale_codec": "S3_K (FWHT128 + IW + rank-1)",
            "homogeneous_experts": True,
            "expert_slab_bytes": SPEED_SLAB_BYTES,
            "expert_slab_pages": SPEED_SLAB_PAGES,
            "expert_flags": 2,
            "trunk_codec_counts": dict(sorted(trunk_fmt_counts.items())),
        }
        manifest["trunk_tensors"] = manifest_tensors
    else:
        raise ValueError(f"unsupported profile {profile!r}")
    return manifest


def write_section0_and_header(fd: int, pos: int, manifest: dict,
                              sec_off: list[int], sec_len: list[int],
                              sec_sha: list[bytes], total_len: int) -> None:
    mj = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = zstandard.ZstdCompressor(level=19).compress(mj)
    sec0_len = align_up(len(comp) + 8, PAGE_ALIGN) if len(comp) + 8 > PAGE_ALIGN else PAGE_ALIGN
    skip_len = sec0_len - len(comp) - 8
    if skip_len < 0:
        raise RuntimeError("internal Section 0 padding error")
    sec0_bytes = comp + struct.pack("<II", 0x184D2A50, skip_len) + bytes(skip_len)
    if len(sec0_bytes) != sec0_len:
        raise RuntimeError("internal Section 0 size error")
    sec_off[0] = pos
    sec_len[0] = sec0_len
    sec_sha[0] = hashlib.sha256(sec0_bytes).digest()
    n6.pwrite_all(fd, sec0_bytes, pos)
    pos += sec0_len
    if pos != total_len:
        raise RuntimeError(f"internal total length mismatch: {pos} != {total_len}")
    hdr = bytearray(PAGE_ALIGN)
    hdr[0:8] = MAGIC
    struct.pack_into("<IHHHHH", hdr, 8, 1, 0, NUM_SECTIONS, 1, 0, 0)
    for s in range(NUM_SECTIONS):
        struct.pack_into("<QQ32sIIQ", hdr, 0x20 + s * 64,
                         sec_off[s], sec_len[s], sec_sha[s], s, 0 if s == 0 else 1, 0)
    n6.pwrite_all(fd, bytes(hdr), 0)
    print(f"[sec0] DONE: {sec0_len} B, tier={manifest['tier']}", flush=True)


def run_full_conversion(args, recipe: dict, recipe_sha: str, src: n6.Source,
                        params: dict, topo: dict, dims: dict, plan: list,
                        assignments: list[dict], qlib: QuantLib, calib_root: Path,
                        work_dir: Path, moments: Moments) -> int:
    out = args.out
    if out is None:
        raise SystemExit("--out FILE is required for full conversion")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing pack: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache = LayerCache(work_dir)
    src_sig = source_signature(src, params)
    enc_sig = encoder_signature(qlib)
    n_exp = int(dims["NEXP"])
    total_exp = len(topo["moe_lids"]) * n_exp
    if total_exp != 14336:
        raise RuntimeError(f"unexpected total experts {total_exp}")
    profile = args.profile
    ctx = {
        "src": src, "qlib": qlib, "recipe": recipe, "recipe_sha": recipe_sha,
        "n_exp": n_exp, "dims": dims, "calib_root": calib_root, "cache": cache,
        "source_sig": src_sig, "encoder_sig": enc_sig,
    }

    t_start = time.time()
    print(f"[convert:{profile}] out={out} recipe_sha256={recipe_sha} work={work_dir}", flush=True)
    print(f"[convert:{profile}] original={args.original} calib_root={calib_root}", flush=True)

    # Phase 1: compute or reuse per-MoE-layer expert caches.
    layer_metas: dict[int, dict] = {}
    for mslot, lid in enumerate(topo["moe_lids"]):
        want_size = (n_exp * SPEED_SLAB_BYTES) if profile == "speed" else None
        calib_sig = layer_calib_signature(profile, lid, calib_root, recipe)
        reused = None
        if args.resume:
            reused = cache.load_valid(
                lid, profile, recipe_sha, src_sig, calib_sig, want_size,
                encoder_sig=enc_sig,
            )
            if reused is not None:
                meta, pbin = reused
                layer_metas[lid] = meta
                print(f"[layer {mslot + 1}/{len(topo['moe_lids'])}] L{lid} CACHED "
                      f"({meta['size_bytes'] / (1 << 20):.1f} MiB)", flush=True)
                continue
        if profile == "quality":
            meta = compute_quality_layer(ctx, lid, calib_sig)
        else:
            meta = compute_speed_layer(ctx, lid, calib_sig)
        layer_metas[lid] = meta

    # Phase 2: assemble the pack atomically.
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    sec_off = [0] * NUM_SECTIONS
    sec_len = [0] * NUM_SECTIONS
    sec_sha: list[bytes] = [b""] * NUM_SECTIONS
    try:
        cursor = PAGE_ALIGN
        # ---- Section 1: trunk ----
        sec1 = n6.SectionWriter(fd, cursor)
        manifest_tensors: list[dict] = []
        t1 = time.time()
        for t, a in zip(plan, assignments):
            sec1.pad_to(TENSOR_ALIGN)
            rel_off = sec1.length
            got = encode_trunk_tensor(qlib, src, moments, t, a, recipe, sec1)
            if got != a["bytes"]:
                raise RuntimeError(f"{t.name}: wrote {got} != expected {a['bytes']}")
            manifest_tensors.append({
                "name": t.name, "format": a["format"], "shape": [int(x) for x in t.shape],
                "offset": rel_off, "bytes": a["bytes"], "fwht128": bool(a["fwht128"]),
            })
            if not a["raw"] and (t.name == "tok_embeddings.weight" or
                                 a["format"] not in ("S6_K",)):
                print(f"  [sec1] {t.name} -> {a['format']} ({a['bytes'] / (1 << 20):.2f} MiB)",
                      flush=True)
        sec_off[1], sec_len[1], sec_sha[1] = sec1.finish()
        cursor = sec_off[1] + sec_len[1]
        print(f"[sec1] DONE: {sec_len[1] / (1 << 30):.4f} GiB, {len(manifest_tensors)} tensors "
              f"in {time.time() - t1:.1f}s", flush=True)

        # ---- Section 2: routing prior ----
        prior = build_routing_prior(src, topo, n_exp)
        sec2 = n6.SectionWriter(fd, cursor)
        sec2.write(prior)
        sec_off[2], sec_len[2], sec_sha[2] = sec2.finish()
        cursor = sec_off[2] + sec_len[2]
        print(f"[sec2] DONE: routing prior {len(prior) // 4} floats ({sec_len[2]} B)", flush=True)

        # ---- Sections 3 and 4: expert directory and slabs ----
        if profile == "quality":
            dir_buf = bytearray(total_exp * EXP_STRUCT.size)
            body_off = 0
            pages_hist: dict[int, int] = {}
            codec_counts = {"MXFP4_R1D2": 0, "MXFP4_W2_R1D2": 0, "MXFP4": 0}
            raw_fallback = 0
            n_exc_sum = 0
            n_exc_max = 0
            blob_sum = 0
            blob_min = 1 << 60
            blob_max = 0
            idx = 0
            expected_sizes = []
            for mslot, lid in enumerate(topo["moe_lids"]):
                meta = layer_metas[lid]
                entries = meta["entries"]
                if len(entries) != n_exp:
                    raise RuntimeError(f"L{lid}: cached entries {len(entries)} != {n_exp}")
                if sum(int(x["slab_bytes"]) for x in entries) != int(meta["size_bytes"]):
                    raise RuntimeError(f"L{lid}: cached sizes sum mismatch")
                expected_sizes.append(int(meta["size_bytes"]))
                for eid, ent in enumerate(entries):
                    slab_b = int(ent["slab_bytes"])
                    c2 = int(ent["c2"])
                    w2b = int(ent["w2bytes"])
                    EXP_STRUCT.pack_into(
                        dir_buf, idx * EXP_STRUCT.size,
                        eid, CODE_MXFP4_R1D2, c2, 0, 0,
                        body_off, slab_b, W1_BYTES, W1_BYTES, w2b,
                    )
                    idx += 1
                    body_off += slab_b
                    codec_counts["MXFP4_R1D2"] += 1
                    if c2 == CODE_MXFP4:
                        codec_counts["MXFP4"] += 1
                        raw_fallback += 1
                    elif c2 == CODE_MXFP4_W2_R1D2:
                        codec_counts["MXFP4_W2_R1D2"] += 1
                    else:
                        raise RuntimeError(f"L{lid}/{eid}: unexpected W2 codec {c2}")
                    n_exc = int(ent["n_exc"])
                    blob_len = int(ent["blob_bytes"])
                    n_exc_sum += n_exc
                    n_exc_max = max(n_exc_max, n_exc)
                    blob_sum += blob_len
                    blob_min = min(blob_min, blob_len)
                    blob_max = max(blob_max, blob_len)
                    pages = slab_b // PAGE_ALIGN
                    pages_hist[pages] = pages_hist.get(pages, 0) + 1
            if idx != total_exp:
                raise RuntimeError("expert directory count mismatch")
            if body_off != sum(expected_sizes):
                raise RuntimeError("Section 4 total bytes mismatch")
            sec3 = n6.SectionWriter(fd, cursor)
            sec3.write(bytes(dir_buf))
            sec_off[3], sec_len[3], sec_sha[3] = sec3.finish()
            sec4_start = align_up(cursor + sec_len[3], PAGE_ALIGN)
            if sec4_start > cursor + sec_len[3]:
                n6.pwrite_all(fd, bytes(sec4_start - (cursor + sec_len[3])),
                              cursor + sec_len[3])
            sec4 = n6.SectionWriter(fd, sec4_start)
            t4 = time.time()
            for mslot, lid in enumerate(topo["moe_lids"]):
                meta = layer_metas[lid]
                pbin, _ = cache.paths(lid)
                left = int(meta["size_bytes"])
                with open(pbin, "rb") as f:
                    while left > 0:
                        chunk = f.read(min(left, 8 << 20))
                        if not chunk:
                            raise RuntimeError(f"L{lid}: short cached layer file")
                        sec4.write(chunk)
                        left -= len(chunk)
            sec_off[4], sec_len[4], sec_sha[4] = sec4.finish()
            if sec_len[4] != body_off:
                raise RuntimeError(f"Section 4 length {sec_len[4]} != {body_off}")
            cursor = sec_off[4] + sec_len[4]
            print(f"[sec3/4] DONE: {total_exp} experts, {sec_len[4] / (1 << 30):.4f} GiB "
                  f"in {time.time() - t4:.1f}s; pages={pages_hist}", flush=True)
            expert_rco = {
                "codec_counts": codec_counts,
                "raw_fallback_experts": raw_fallback,
                "n_exc_sum": n_exc_sum, "n_exc_max": n_exc_max,
                "blob_min": blob_min, "blob_sum": blob_sum, "blob_max": blob_max,
                "pages_hist": {str(k): pages_hist[k] for k in sorted(pages_hist)},
                "total_pages": sec_len[4] // PAGE_ALIGN,
            }
        else:
            # Speed profile: homogeneous directory known analytically.
            dir_buf = bytearray(total_exp * EXP_STRUCT.size)
            body_off = 0
            expected_sizes = []
            for mslot, lid in enumerate(topo["moe_lids"]):
                meta = layer_metas[lid]
                want = n_exp * SPEED_SLAB_BYTES
                if int(meta["size_bytes"]) != want:
                    raise RuntimeError(f"L{lid}: cached speed layer size {meta['size_bytes']} != {want}")
                expected_sizes.append(want)
                for eid in range(n_exp):
                    idx = mslot * n_exp + eid
                    EXP_STRUCT.pack_into(
                        dir_buf, idx * EXP_STRUCT.size,
                        eid, CODE_MXFP4_R1D2, CODE_S3_K, 0, 2,
                        body_off, SPEED_SLAB_BYTES, W1_BYTES, W1_BYTES, S3K_MAT_BYTES,
                    )
                    body_off += SPEED_SLAB_BYTES
            if body_off != sum(expected_sizes):
                raise RuntimeError("Section 4 total bytes mismatch")
            sec3 = n6.SectionWriter(fd, cursor)
            sec3.write(bytes(dir_buf))
            sec_off[3], sec_len[3], sec_sha[3] = sec3.finish()
            sec4_start = align_up(cursor + sec_len[3], PAGE_ALIGN)
            if sec4_start > cursor + sec_len[3]:
                n6.pwrite_all(fd, bytes(sec4_start - (cursor + sec_len[3])),
                              cursor + sec_len[3])
            sec4 = n6.SectionWriter(fd, sec4_start)
            t4 = time.time()
            for mslot, lid in enumerate(topo["moe_lids"]):
                meta = layer_metas[lid]
                pbin, _ = cache.paths(lid)
                left = int(meta["size_bytes"])
                with open(pbin, "rb") as f:
                    while left > 0:
                        chunk = f.read(min(left, 8 << 20))
                        if not chunk:
                            raise RuntimeError(f"L{lid}: short cached layer file")
                        sec4.write(chunk)
                        left -= len(chunk)
            sec_off[4], sec_len[4], sec_sha[4] = sec4.finish()
            if sec_len[4] != body_off:
                raise RuntimeError(f"Section 4 length {sec_len[4]} != {body_off}")
            cursor = sec_off[4] + sec_len[4]
            print(f"[sec3/4] DONE: {total_exp} experts, {sec_len[4] / (1 << 30):.4f} GiB "
                  f"in {time.time() - t4:.1f}s", flush=True)
            expert_rco = {"codec_counts": {"MXFP4_R1D2": total_exp, "S3_K": total_exp}}

        # ---- Section 5 ----
        cursor = write_section5(fd, cursor, qlib, recipe, sec_off, sec_len, sec_sha)

        # ---- Section 0 manifest ----
        trunk_fmt_counts: dict[str, int] = {}
        for a in assignments:
            trunk_fmt_counts[a["format"]] = trunk_fmt_counts.get(a["format"], 0) + 1
        manifest = build_manifest(recipe, topo, dims, n_exp, total_exp, prior,
                                  manifest_tensors, assignments, expert_rco)
        # Compute Section 0 length before writing (manifest now complete).
        mj = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        comp = zstandard.ZstdCompressor(level=19).compress(mj)
        sec0_len = align_up(len(comp) + 8, PAGE_ALIGN) if len(comp) + 8 > PAGE_ALIGN else PAGE_ALIGN
        total_len = cursor + sec0_len
        write_section0_and_header(fd, cursor, manifest, sec_off, sec_len, sec_sha, total_len)
        if total_len % PAGE_ALIGN:
            raise RuntimeError("final pack size is not 16 KiB aligned")
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(tmp, out)
        os.unlink(tmp)
        stats = {
            "ok": True, "profile": profile, "recipe_sha256": recipe_sha,
            "out": str(out), "total_bytes": total_len,
            "total_gib": total_len / (1 << 30),
            "elapsed_s": round(time.time() - t_start, 1),
            "sections": [
                {"id": s, "offset": sec_off[s], "bytes": sec_len[s], "sha256": sec_sha[s].hex()}
                for s in range(NUM_SECTIONS)
            ],
            "trunk_tensors": len(manifest_tensors),
            "trunk_format_counts": trunk_fmt_counts,
            "expert_stats": expert_rco,
        }
        stats_path = work_dir / f"conversion_stats_{profile}.json"
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"[convert:{profile}] WROTE {out} ({total_len} B = {total_len / (1 << 30):.6f} GiB) "
              f"in {time.time() - t_start:.1f}s; stats={stats_path}", flush=True)
        return 0
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=("speed", "quality"), required=True)
    ap.add_argument("--original", type=Path, required=True,
                    help="directory with original safetensors shards and params.json")
    ap.add_argument("--calib-dir", type=Path, required=True,
                    help="calibration root containing the recipe's relative calibration dirs")
    ap.add_argument("--out", type=Path, default=None,
                    help="output .strata path (full run) or existing reference pack (--selftest)")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="resumable work/cache directory outside Git (default: sibling of --out)")
    ap.add_argument("--selftest", action="store_true",
                    help="verify sample trunk matrices, both expert kinds, Sections 2/5 and "
                         "directory metadata bitwise against an existing pack passed as --out")
    ap.add_argument("--resume", action="store_true",
                    help="reuse valid per-MoE-layer caches in --work-dir")
    ap.add_argument("--recipe", type=Path, default=None,
                    help="recipe JSON (default: tools/recipes/<profile>.json)")
    ap.add_argument("--quant-so", type=Path, default=None,
                    help="compiled speedplus_quant.so path (default: env or bundled source build)")
    args = ap.parse_args()

    t_start = time.time()
    recipe, recipe_sha, recipe_path = load_recipe(args.profile, args.recipe)
    if not args.original.is_dir():
        raise SystemExit(f"--original is not a directory: {args.original}")
    if not args.calib_dir.is_dir():
        raise SystemExit(f"--calib-dir is not a directory: {args.calib_dir}")
    if args.out is None:
        raise SystemExit("--out is required")
    if args.work_dir is None:
        if args.selftest:
            work_dir = Path(tempfile.mkdtemp(prefix="nemochonk_selftest_"))
        else:
            work_dir = args.out.with_name(args.out.name + ".work")
    else:
        work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    qso = resolve_quant_so(args.quant_so, work_dir)
    qlib = QuantLib(qso)

    params = json.loads((args.original / "params.json").read_text(encoding="utf-8"))
    topo = n6.topology_from_params(params)
    dims = n6.dims_from_params(params)
    n6.fp8_block_size(params)
    src = n6.Source(args.original)
    plan, _ = n6.build_plan(src, params, topo, dims)
    assignments, meta = validate_plan_and_assignments(src, plan, topo, dims, recipe)
    moments = Moments(src, topo, recipe, args.calib_dir, work_dir)
    print(f"[convert:{args.profile}] recipe={recipe_path} sha256={recipe_sha}", flush=True)
    print(f"[convert:{args.profile}] source={args.original} tensors={len(plan)} "
          f"dsa_layers={meta['dsa_ids']}", flush=True)
    print(f"[convert:{args.profile}] quant_lib={qso} "
          f"sha256={hashlib.sha256(qso.read_bytes()).hexdigest()}", flush=True)

    if args.selftest:
        rc = run_selftest(args, recipe, recipe_sha, src, params, topo, dims, plan,
                          assignments, moments, qlib, args.calib_dir, work_dir)
        print(f"[convert:{args.profile}] selftest finished in {time.time() - t_start:.1f}s", flush=True)
        return rc

    return run_full_conversion(args, recipe, recipe_sha, src, params, topo, dims,
                               plan, assignments, qlib, args.calib_dir, work_dir, moments)


if __name__ == "__main__":
    raise SystemExit(main())
