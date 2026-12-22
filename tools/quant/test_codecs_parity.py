#!/usr/bin/env python3
"""Parity tests for tools/quant/s3_codecs.py against ncx_codec.cuh wire layouts
and Nemochonk Native-S6 converter's FWHT128 / S6_K decoder."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_codecs as sc


def pack_s3_wire_from_eff(q: np.ndarray, eff: np.ndarray) -> np.ndarray:
    """Pack S3_K [B, 4, 64] codes (0..7) and eff [B, 4] into exact ncx_codec.cuh [B, 102] bytes.
    Searches exact d16 in fp16 round(max(eff)) ± 1 to recover the exact (d16, u) header pair."""
    B = q.shape[0]
    smax = np.max(eff, axis=1).astype(np.float32)
    d16_base = smax.astype(np.float16).view(np.uint16)
    best_err = np.full(B, np.inf, dtype=np.float32)
    best_d16 = np.zeros(B, dtype=np.uint16)
    best_u = np.zeros((B, 4), dtype=np.uint8)
    for off in (-1, 0, 1):
        db = np.clip(d16_base.astype(np.int32) + off, 0, 0x7BFF).astype(np.uint16)
        deff = db.view(np.float16).astype(np.float32)
        u = np.where(deff[:, None] > 0, np.clip(np.rint(eff / np.maximum(deff[:, None], 1e-30) * 255.0), 0, 255), 0).astype(np.uint8)
        eff_r = deff[:, None] * (u.astype(np.float32) * np.float32(1.0 / 255.0))
        e = np.max(np.abs(eff_r - eff), axis=1)
        m = e < best_err
        best_err = np.where(m, e, best_err)
        best_d16 = np.where(m, db, best_d16)
        best_u = np.where(m[:, None], u, best_u)
    qf = q.reshape(B, 256).astype(np.uint8)
    # ncx_codec.cuh: lo[6 + (t>>2)] has 2-bit field at 2*(t&3); hi[70 + (t>>3)] has 1-bit at (t&7)
    lo = (qf[:, 0::4] & 3) | ((qf[:, 1::4] & 3) << 2) | ((qf[:, 2::4] & 3) << 4) | ((qf[:, 3::4] & 3) << 6)
    hi = np.zeros((B, 32), dtype=np.uint8)
    for k in range(8):
        hi |= ((qf[:, k::8] >> 2) & 1) << k
    hdr = np.zeros((B, 6), dtype=np.uint8)
    hdr[:, 0] = best_d16 & 0xFF
    hdr[:, 1] = (best_d16 >> 8).astype(np.uint8)
    hdr[:, 2:6] = best_u
    return np.concatenate([hdr, lo.astype(np.uint8), hi], axis=1)


def decode_s3_wire_ncx(raw: np.ndarray) -> np.ndarray:
    """Exact transcription of ncx_codec.cuh sb_dec(DC_S3, sb, t, ...)."""
    B = raw.shape[0]
    out = np.empty((B, 256), dtype=np.float32)
    d16 = (raw[:, 0].astype(np.uint16) | (raw[:, 1].astype(np.uint16) << 8)).view(np.float16).astype(np.float32)
    for t in range(256):
        eff = d16 * (raw[:, 2 + (t >> 6)].astype(np.float32) * np.float32(1.0 / 255.0))
        q = ((raw[:, 6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((raw[:, 70 + (t >> 3)] >> (t & 7)) & 1) << 2)
        out[:, t] = eff * (q.astype(np.float32) - np.float32(3.5))
    return out


def test_s3_wire_exact():
    rng = np.random.default_rng(123)
    W = (rng.standard_normal((8, 256)) * 0.05).astype(np.float32)
    wg = W.reshape(8, 4, 64)
    amax = np.max(np.abs(wg), axis=2).astype(np.float32)
    # Build exact FP16 d16 + uint8 u[4] header directly (matches encode_s6_optimised in converter)
    d16 = (np.max(amax, axis=1) / np.float32(3.5)).astype(np.float16).view(np.uint16)
    deff = d16.view(np.float16).astype(np.float32)
    u = np.clip(np.rint(amax / np.float32(3.5) / deff[:, None] * np.float32(255.0)), 1, 255).astype(np.uint8)
    eff = deff[:, None] * (u.astype(np.float32) * np.float32(1.0 / 255.0))
    q = sc._quant_codes(wg, eff, bits=3).astype(np.uint8)
    dec_ref = sc._dequant_codes(q.astype(np.float32), eff, bits=3)
    qf = q.reshape(8, 256)
    lo = (qf[:, 0::4] & 3) | ((qf[:, 1::4] & 3) << 2) | ((qf[:, 2::4] & 3) << 4) | ((qf[:, 3::4] & 3) << 6)
    hi = np.zeros((8, 32), dtype=np.uint8)
    for k in range(8):
        hi |= ((qf[:, k::8] >> 2) & 1) << k
    hdr = np.zeros((8, 6), dtype=np.uint8)
    hdr[:, 0] = d16 & 0xFF
    hdr[:, 1] = (d16 >> 8).astype(np.uint8)
    hdr[:, 2:6] = u
    raw = np.concatenate([hdr, lo.astype(np.uint8), hi], axis=1)
    assert raw.shape == (8, 102)
    dec_wire = decode_s3_wire_ncx(raw).reshape(8, 4, 64)
    max_diff = float(np.max(np.abs(dec_ref - dec_wire)))
    assert max_diff == 0.0, f"S3_K wire mismatch: max_diff={max_diff}"
    print(f"PASS test_s3_wire_exact (bit-exact, max_diff={max_diff:.3e})")


def test_fwht128_orthonormal():
    rng = np.random.default_rng(456)
    x = rng.standard_normal((4, 768)).astype(np.float32)
    hx = sc.fwht128_rows(x)
    hhx = sc.fwht128_rows(hx)
    err = float(np.max(np.abs(hhx - x)))
    assert err < 1e-5, f"FWHT128 involution error: {err}"
    print(f"PASS test_fwht128_orthonormal (involution max_diff={err:.3e})")


def test_all_sk_codecs_finite():
    rng = np.random.default_rng(789)
    W = (rng.standard_normal((16, 256)) * 0.04).astype(np.float32)
    X = (rng.standard_normal((64, 256)) + 0.8).astype(np.float32)
    mu = X.mean(axis=0)
    ex2 = np.mean(X * X, axis=0)
    prev = 1e9
    for bits in (3, 4, 5, 6, 8):
        dec = sc.quantize_sk(W, bits=bits, mode="iw", ex2=ex2, mu=mu)
        assert np.all(np.isfinite(dec))
        rel = float(np.linalg.norm(dec - W) / np.linalg.norm(W))
        assert rel < prev, f"S{bits}_K error {rel} did not improve over {prev}"
        prev = rel
        print(f"  S{bits}_K iw wL2={rel:.5f}")
    print("PASS test_all_sk_codecs_finite")


def test_rank1_improves_non_zero_mean():
    rng = np.random.default_rng(7)
    W = (rng.standard_normal((32, 768)) * 0.05).astype(np.float32)
    X = (rng.standard_normal((256, 768)) + 1.5).astype(np.float32)
    mu = X.mean(axis=0)
    ex2 = np.mean(X * X, axis=0)
    y = X @ W.T
    q_iw = sc.quantize_sk(W, 3, "iw", ex2=ex2)
    q_r1 = sc.quantize_sk(W, 3, "rank1", ex2=ex2, mu=mu)
    e_iw = float(np.linalg.norm(X @ q_iw.T - y) / np.linalg.norm(y))
    e_r1 = float(np.linalg.norm(X @ q_r1.T - y) / np.linalg.norm(y))
    assert e_r1 < e_iw * 0.8, f"rank1 failed to improve strongly: {e_iw} -> {e_r1}"
    print(f"PASS test_rank1_improves_non_zero_mean ({e_iw:.5f} -> {e_r1:.5f})")


if __name__ == "__main__":
    test_s3_wire_exact()
    test_fwht128_orthonormal()
    test_all_sk_codecs_finite()
    test_rank1_improves_non_zero_mean()
    print("ALL CODEC PARITY TESTS PASSED")
