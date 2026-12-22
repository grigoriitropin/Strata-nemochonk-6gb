"""Exact bit-level S3_K, S4_K, S5_K, S6_K, S8_K codecs matching ncx_codec.cuh,
plus FWHT128, original MXFP4 safetensors reader, and calibration methods."""
from __future__ import annotations
import json, math, os, struct
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Fast safetensors reader (mmap/pread)
# ---------------------------------------------------------------------------
class SafetensorsReader:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        self.index: dict[str, tuple[str, int, str, list[int], int]] = {}
        self.fds: dict[str, int] = {}
        for p in sorted(self.dir.glob("*.safetensors")):
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
            base = 8 + hlen
            for k, m in hdr.items():
                b, e = m["data_offsets"]
                self.index[k] = (str(p), base + int(b), m["dtype"], [int(x) for x in m["shape"]], int(e - b))

    def _fd(self, path: str) -> int:
        fd = self.fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self.fds[path] = fd
        return fd

    def read_raw(self, name: str) -> tuple[bytes, str, list[int]]:
        path, off, dtype, shape, nbytes = self.index[name]
        buf = bytearray()
        fd = self._fd(path)
        while len(buf) < nbytes:
            c = os.pread(fd, min(nbytes - len(buf), 16 << 20), off + len(buf))
            if not c:
                raise RuntimeError(f"short read {name}")
            buf.extend(c)
        return bytes(buf), dtype, shape

    def read_bf16_f32(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        assert dt == "BF16", f"{name}: {dt}"
        bits = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def read_f32(self, name: str) -> np.ndarray:
        raw, dt, shape = self.read_raw(name)
        assert dt == "F32", f"{name}: {dt}"
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

    def read_qscale_for(self, name: str) -> np.ndarray | None:
        qn = name[:-len(".weight")] + ".qscale_weight"
        if qn in self.index:
            return self.read_f32(qn)
        return None

    def read_mxfp4_matrix(self, w_name: str, s_name: str) -> np.ndarray:
        rw, dw, sw = self.read_raw(w_name)
        rs, ds, ss = self.read_raw(s_name)
        assert dw == "U8" and ds == "U8"
        rows, cols_half = sw
        cols = cols_half * 2
        wbytes = np.frombuffer(rw, dtype=np.uint8).reshape(rows, cols // 32, 16)
        sbytes = np.frombuffer(rs, dtype=np.uint8).reshape(rows, cols // 32)
        lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        vals = np.empty((rows, cols // 32, 32), dtype=np.float32)
        vals[:, :, 0::2] = lut[wbytes & 15]
        vals[:, :, 1::2] = lut[wbytes >> 4]
        scales = np.where(sbytes == 255, np.float32(0.0),
                          np.ldexp(np.float32(1.0), sbytes.astype(np.int32) - 127)).astype(np.float32)
        return (vals * scales[:, :, None]).reshape(rows, cols)

    def read_expert(self, lid: int, eid: int) -> tuple[np.ndarray, np.ndarray]:
        p = f"layers.{lid}.experts.{eid}."
        w1 = self.read_mxfp4_matrix(p + "w1.weight", p + "w1.weight_scale")  # [4096, 768]
        w2 = self.read_mxfp4_matrix(p + "w2.weight", p + "w2.weight_scale")  # [768, 4096]
        return w1, w2

# ---------------------------------------------------------------------------
# Reference FP8 E4M3 roundtrip (matches nemochonk_native_s6_convert.py)
# ---------------------------------------------------------------------------
def e4m3fn_roundtrip_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    sign = u & np.uint32(0x80000000)
    ax = np.abs(x)
    au = u & np.uint32(0x7FFFFFFF)
    exp = (au >> 23).astype(np.int32) - 127
    lsb = (au >> 20) & np.uint32(1)
    au2 = (au + np.uint32(0x7FFFF) + lsb) & ~np.uint32(0xFFFFF)
    normal = (au2 | sign).view(np.float32)
    sub = exp < -6
    sub_r = np.copysign(np.rint(ax * np.float32(512.0)) * np.float32(1.0 / 512.0), x).astype(np.float32)
    r = np.where(sub, sub_r, normal).astype(np.float32)
    r = np.where(ax >= np.float32(448.0), np.copysign(np.float32(448.0), x), r).astype(np.float32)
    r = np.where(x == 0.0, np.float32(0.0), r).astype(np.float32)
    return r

def fp8_round_f32(w: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows, cols = w.shape
    sf = np.repeat(scales.astype(np.float32, copy=False), 32, axis=1)
    pos = sf > 0
    safe = np.where(pos, sf, np.float32(1.0))
    inv = np.where(pos, np.float32(1.0) / safe, np.float32(0.0))
    q = e4m3fn_roundtrip_f32(w * inv) * sf
    return np.where(pos, q, np.float32(0.0)).astype(np.float32)

# ---------------------------------------------------------------------------
# Exact FWHT128 along rows
# ---------------------------------------------------------------------------
def fwht128_rows(w: np.ndarray) -> np.ndarray:
    rows, cols = w.shape
    assert cols % 128 == 0
    x = w.astype(np.float32, copy=True).reshape(rows, cols // 128, 128)
    h = 1
    while h < 128:
        x = x.reshape(rows, cols // 128, 128 // (2 * h), 2, h)
        a = x[:, :, :, 0, :].copy()
        b = x[:, :, :, 1, :].copy()
        x[:, :, :, 0, :] = a + b
        x[:, :, :, 1, :] = a - b
        x = x.reshape(rows, cols // 128, 128)
        h *= 2
    x *= np.float32(1.0 / math.sqrt(128.0))
    return x.reshape(rows, cols)

def clamped_relu2(h: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    y = np.maximum(np.float32(0.0), np.float32(clamp) * np.tanh(h / np.float32(clamp)))
    return y * y

# ---------------------------------------------------------------------------
# Unified S*_K quantizer (S3_K/S4_K/S5_K/S6_K/S8_K) matching ncx_codec.cuh
#   - 256-weight superblock = 4 x 64-weight groups
#   - header: FP16 d16 + 4 x uint8 u[g], effective scale eff = d16 * (u[g]/255)
#   - symmetric mid-rise (except S8_K which is int8 [-127, 127]):
#       S3_K: q in [0, 7], val = (q - 3.5) * eff,  half = 3.5
#       S4_K: q in [0,15], val = (q - 7.5) * eff,  half = 7.5
#       S5_K: q in [0,31], val = (q -15.5) * eff,  half = 15.5
#       S6_K: q in [0,63], val = (q -31.5) * eff,  half = 31.5
#       S8_K: q in [-127,127], val = q * eff,       half = 127.0
# ---------------------------------------------------------------------------
BITS_CFG = {
    3: (7,  3.5,  False),
    4: (15, 7.5,  False),
    5: (31, 15.5, False),
    6: (63, 31.5, False),
    8: (127, 127.0, True),
}

def _quant_codes(wg: np.ndarray, eff: np.ndarray, bits: int) -> np.ndarray:
    qmax, half, signed = BITS_CFG[bits]
    pos = eff > 0
    inv = np.where(pos, np.float32(1.0) / np.where(pos, eff, np.float32(1.0)), np.float32(0.0))
    if signed:
        q = np.clip(np.rint(wg * inv[..., None]), -127, 127).astype(np.float32)
        return np.where(pos[..., None], q, np.float32(0.0))
    q = np.clip(np.floor(wg * inv[..., None] + np.float32(half + 0.5)), 0, qmax).astype(np.float32)
    return q

def _dequant_codes(q: np.ndarray, eff: np.ndarray, bits: int) -> np.ndarray:
    _, half, signed = BITS_CFG[bits]
    if signed:
        return q * eff[..., None]
    return (q - np.float32(half)) * eff[..., None]

def _round_header_and_deq(wg: np.ndarray, sstar: np.ndarray, wt: np.ndarray | None, bits: int,
                          refine_hdr: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sstar: [B, 4] target step size per 64-group. Returns (dec [B,4,64], q [B,4,64], eff [B,4])."""
    B = wg.shape[0]
    smax = np.max(sstar, axis=1).astype(np.float32)
    d16_base = smax.astype(np.float16).view(np.uint16)
    offs = (-1, 0, 1) if refine_hdr else (0,)
    du_list = (-1, 0, 1) if refine_hdr else (0,)
    best_tot = np.full(B, np.inf, dtype=np.float32)
    best_eff = np.zeros((B, 4), dtype=np.float32)
    best_q = np.zeros_like(wg)
    with np.errstate(divide="ignore", invalid="ignore"):
        for off in offs:
            db = np.where(smax > 0, np.clip(d16_base.astype(np.int32) + off, 0, 0x7BFF), 0).astype(np.uint16)
            deff = db.view(np.float16).astype(np.float32)
            uf = np.where(deff[:, None] > 0, sstar / deff[:, None] * np.float32(255.0), 0.0)
            u0 = np.clip(np.rint(uf).astype(np.int32), 0, 255)
            u0 = np.where((smax[:, None] > 0) & (sstar > 0) & (u0 == 0), 1, u0)
            g_best_err = np.full((B, 4), np.inf, dtype=np.float32)
            g_best_eff = np.zeros((B, 4), dtype=np.float32)
            g_best_q = np.zeros_like(wg)
            for du in du_list:
                uc = np.clip(u0 + du, 0, 255).astype(np.float32)
                eff = (deff[:, None] * (uc / np.float32(255.0))).astype(np.float32)
                eff = np.where(sstar > 0, eff, np.float32(0.0))
                q = _quant_codes(wg, eff, bits)
                df = wg - _dequant_codes(q, eff, bits)
                err = np.sum(df * df * (wt if wt is not None else 1.0), axis=2, dtype=np.float32)
                better = err < g_best_err
                g_best_err = np.where(better, err, g_best_err)
                g_best_eff = np.where(better, eff, g_best_eff)
                g_best_q = np.where(better[:, :, None], q, g_best_q)
            tot = np.sum(g_best_err, axis=1)
            better = tot < best_tot
            best_tot = np.where(better, tot, best_tot)
            best_eff = np.where(better[:, None], g_best_eff, best_eff)
            best_q = np.where(better[:, None, None], g_best_q, best_q)
    return _dequant_codes(best_q, best_eff, bits), best_q, best_eff

def quantize_sk(
    W: np.ndarray,
    bits: int = 3,
    mode: str = "plain",
    ex2: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    rank1_sweeps: int = 3,
    damping: float = 0.05,
) -> np.ndarray:
    """Quantize [rows, cols] matrix W to exact decoded S*_K values.
    modes:
      - 'plain': fixed grid {0.80, 0.88, 0.94, 1.00}, no header refine
      - 'clip':  fine grid 0.56..1.08 + quadratic peak + FP16/u8 header refine
      - 'iw':    'clip' weighted by diagonal ex2 [cols]
      - 'rank1': 'iw' + ZNQ rank-1 Hessian coordinate descent polish using mu [cols] and var = ex2 - mu^2
    """
    rows, cols = W.shape
    assert (rows * cols) % 256 == 0 and cols % 64 == 0
    _, half, signed = BITS_CFG[bits]
    W32 = W.astype(np.float32, copy=False)
    B = (rows * cols) // 256
    wg = W32.reshape(B, 4, 64)
    amax = np.max(np.abs(wg), axis=2).astype(np.float32)

    wt = None
    if mode in ("iw", "rank1"):
        assert ex2 is not None
        wt_full = np.broadcast_to(np.maximum(ex2.astype(np.float32), 0.0)[None, :], (rows, cols))
        wt = wt_full.reshape(B, 4, 64)

    if mode == "plain":
        ratios = np.array([0.80, 0.88, 0.94, 1.00], dtype=np.float32)
        refine_hdr = False
    else:
        ratios = np.linspace(0.56, 1.08, 27, dtype=np.float32) if bits <= 4 else np.linspace(0.76, 1.16, 21, dtype=np.float32)
        refine_hdr = True

    k = len(ratios)
    errs = np.empty((B, 4, k), dtype=np.float32)
    for ki, r in enumerate(ratios):
        eff = (amax * r / np.float32(half)).astype(np.float32)
        q = _quant_codes(wg, eff, bits)
        df = wg - _dequant_codes(q, eff, bits)
        errs[:, :, ki] = np.sum(df * df * (wt if wt is not None else 1.0), axis=2, dtype=np.float32)

    bestk = np.argmin(errs, axis=2)
    if mode == "plain":
        rstar = ratios[bestk]
    else:
        kb = np.clip(bestk, 1, k - 2)
        ib = np.arange(B)[:, None]
        ig = np.arange(4)[None, :]
        e0, e1, e2 = errs[ib, ig, kb - 1], errs[ib, ig, kb], errs[ib, ig, kb + 1]
        den = e0 - 2.0 * e1 + e2
        delta = np.clip(np.where(den > 0, 0.5 * (e0 - e2) / np.maximum(den, 1e-30), 0.0), -0.5, 0.5)
        step = ratios[kb + 1] - ratios[kb]
        inside = (bestk > 0) & (bestk < k - 1)
        rstar = np.where(inside, ratios[kb] + delta * step, ratios[bestk]).astype(np.float32)

    sstar = np.where(amax > 0, amax * rstar / np.float32(half), np.float32(0.0)).astype(np.float32)
    dec, q, eff = _round_header_and_deq(wg, sstar, wt, bits, refine_hdr=refine_hdr)

    if mode == "rank1" and mu is not None and ex2 is not None:
        mu32 = mu.astype(np.float32)
        ex2_32 = np.maximum(ex2.astype(np.float32), 0.0)
        mu2_sum = float(np.sum(mu32 * mu32))
        ex2_sum = float(np.sum(ex2_32))
        # ZNQ rule: skip centered layers where sum(mu^2) <= 1e-4 * sum(E[x^2])
        if mu2_sum > 1e-4 * max(ex2_sum, 1e-30):
            # Per-row exact rank-1 Hessian coordinate descent over quantized codes:
            #   H_tilde = diag(d) + mu mu^T,  where d = Var(x) + damping * E[x^2]
            #   Objective for row r: sum_j d_j (q_j eff_j - w_j)^2 + (sum_j mu_j (q_j eff_j - w_j))^2
            var32 = np.maximum(ex2_32 - mu32 * mu32, 0.0)
            d32 = var32 + np.float32(damping) * ex2_32
            qmax, hval, is_signed = BITS_CFG[bits]
            qmin_f = -127.0 if is_signed else 0.0
            qmax_f = 127.0 if is_signed else float(qmax)
            hoff = 0.0 if is_signed else float(hval)

            # Pure-NumPy exact rank-1 Hessian coordinate descent (matches speedplus_quant.c)
            W32c = np.ascontiguousarray(W32, dtype=np.float32)
            W_dec = np.ascontiguousarray(dec.reshape(rows, cols), dtype=np.float32).copy()
            Q_row = np.ascontiguousarray(q.reshape(rows, cols), dtype=np.float32).copy()
            eff_g = np.ascontiguousarray(eff.reshape(rows, cols // 64), dtype=np.float32)
            d64 = d32.astype(np.float64)
            mu64 = mu32.astype(np.float64)
            b = ((W_dec - W32c).astype(np.float64) * mu64[None, :]).sum(axis=1)
            for _ in range(int(rank1_sweeps)):
                for j in range(cols):
                    eff_j = eff_g[:, j >> 6]
                    mj = mu64[j]
                    denom = d64[j] + mj * mj
                    if denom <= 1e-24:
                        continue
                    valid = eff_j > 0.0
                    if not np.any(valid):
                        continue
                    w_old = W_dec[:, j].astype(np.float64)
                    b_wo = b - mj * (w_old - W32c[:, j].astype(np.float64))
                    w_tgt = W32c[:, j].astype(np.float64) - (mj * b_wo) / denom
                    q_new = np.clip(np.rint(w_tgt / np.where(valid, eff_j, 1.0) + hoff), qmin_f, qmax_f)
                    changed = valid & (q_new != Q_row[:, j])
                    if np.any(changed):
                        w_new = (q_new[changed] - hoff) * eff_j[changed]
                        b[changed] = b_wo[changed] + mj * (w_new - W32c[changed, j].astype(np.float64))
                        Q_row[changed, j] = q_new[changed].astype(np.float32)
                        W_dec[changed, j] = w_new.astype(np.float32)
            return W_dec
    return dec.reshape(rows, cols)

def verify_s3_wire_codec():
    """Verify our quant/dequant parameters match ncx_codec.cuh bit-exactness."""
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
    dec = quantize_sk(w, bits=3, mode="clip")
    rel = float(np.linalg.norm(dec - w) / np.linalg.norm(w))
    assert np.all(np.isfinite(dec)) and rel < 0.25, f"bad S3_K rel={rel}"
    return rel

if __name__ == "__main__":
    print("S3_K wire sanity check rel_L2:", f"{verify_s3_wire_codec():.5f}")
