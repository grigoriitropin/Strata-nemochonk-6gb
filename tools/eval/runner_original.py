#!/usr/bin/env python3
"""Layer-by-layer original-safetensors runner for NemoChonk-Nano-95B-A7B.

Semantics mirror engine/src/nemochonk/nc_engine.cu + nc_kernels.cu on the original
BF16 / U8-MXFP4 / F32-qscale checkpoint (Stage 3.3 validation runner):
  * one logical Megatron block's weights resident at a time (experts are decoded one at
    a time from the read-only sharded safetensors into reusable scratch buffers)
  * five corpus blocks are completely independent (fresh attention/GDP state per block)
  * FP8 E4M3 block-32 fake quant on every BF16 linear with .qscale_weight (then BF16)
  * MXFP4 U8 experts with UE8M0 scales, W1 -> clamped-ReLU^2 (BF16-inside) -> W2
  * wide residual 3 FP32 streams, MoE shortcut reader on the pre-mixer streams
  * GDP: conv1d(k=4)+SiLU, Householder-3 delta-product recurrence, mamba2 gated o_norm
  * DSA NoPE MQA (all causal positions <= 572 < topk=2048, indexer path not taken)
  * float32 output logits (unemb_logits_in_fp32), full-row streaming, no full logits RAM
  * optional --dump-dir layer taps matching ncx calib/dumptaps file names
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import resource
import struct
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", message="The given NumPy array is not writable.*")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KERNELS_SO = os.path.join(SCRIPT_DIR, "original_kernels.so")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def parse_position_spec(spec: str) -> list[int]:
    """Parse comma-separated indices/ranges such as '0-23,260,282'."""
    out: list[int] = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo:
                raise ValueError(f"bad range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            v = int(part)
            if v < 0:
                raise ValueError(f"negative position {v}")
            out.append(v)
    seen: set[int] = set()
    uniq = []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def parse_layer_spec(spec: str, available: set[int]) -> set[int]:
    """Parse 'all', 'none', or comma-separated layer ids/ranges."""
    spec = spec.strip().lower()
    if spec in ("", "none"):
        return set()
    if spec == "all":
        return set(available)
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo < 0 or hi < lo:
                raise ValueError(f"bad layer range {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    unknown = sorted(x for x in out if x not in available)
    if unknown:
        raise ValueError(f"unknown layer ids {unknown}; available={sorted(available)}")
    return out


def _write_f32_raw(path: str, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    with open(path, "wb") as f:
        f.write(a.tobytes())


def _write_bf16_raw_from_f32(path: str, tensor: torch.Tensor) -> None:
    """Write BF16-valued float32 tensor as raw little-endian BF16 (high 16 bits)."""
    arr = np.ascontiguousarray(tensor.detach().to(torch.float32).cpu().numpy())
    bits = arr.view(np.uint32)
    # Values are already BF16-exact after bf16(); low 16 bits must be zero.
    low = (bits & np.uint32(0xFFFF)) != 0
    if bool(low.any()):
        raise RuntimeError(f"{os.path.basename(path)}: tensor is not BF16-exact")
    out = (bits >> np.uint32(16)).astype("<u2")
    with open(path, "wb") as f:
        f.write(out.tobytes())


class DumpSink:
    """Optional layer-activation dumps with names matching ncx calib/dumptaps."""

    def __init__(self, out_dir: str | None, layers: set[int], block_stream_pos: list[int],
                 block_stream_layers: set[int]):
        self.dir = out_dir
        self.layers = layers
        self.block_stream_pos = block_stream_pos
        self.block_stream_layers = block_stream_layers
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)

    def on(self, lid: int) -> bool:
        return self.dir is not None and lid in self.layers

    def bf16(self, name: str, tensor: torch.Tensor) -> None:
        if self.dir is not None:
            _write_bf16_raw_from_f32(os.path.join(self.dir, name), tensor)

    def f32(self, name: str, arr: np.ndarray) -> None:
        if self.dir is not None:
            _write_f32_raw(os.path.join(self.dir, name), arr)

    def int32(self, name: str, arr: np.ndarray) -> None:
        if self.dir is not None:
            a = np.ascontiguousarray(arr, dtype="<i4")
            with open(os.path.join(self.dir, name), "wb") as f:
                f.write(a.tobytes())

    def block_streams(self, block: int, streams: torch.Tensor) -> None:
        if self.dir is None or not self.block_stream_pos or block not in self.block_stream_layers:
            return
        n = int(streams.shape[0])
        for p in self.block_stream_pos:
            if p < 0 or p >= n:
                raise RuntimeError(f"block stream position {p} out of range N={n}")
        arr = streams.detach().cpu().numpy()
        sel = np.ascontiguousarray(arr[self.block_stream_pos, :, :], dtype="<f4")
        self.f32(f"block_{block:02d}.bin", sel)


def sha256_file(path: str, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


class Kernels:
    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        c = ctypes
        self.lib.apply_qscale_bf16_f32.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        self.lib.apply_qscale_bf16_f32.restype = None
        self.lib.decode_mxfp4_f32.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        self.lib.decode_mxfp4_f32.restype = None
        self.lib.gdp_conv_silu_block.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        self.lib.gdp_conv_silu_block.restype = None
        self.lib.gdp_recurrence_block.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p,
            c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_float, c.c_void_p,
        ]
        self.lib.gdp_recurrence_block.restype = None


class ModelReader:
    DTYPE_SIZE = {"BF16": 2, "F32": 4, "U8": 1}

    def __init__(self, model_dir: str, kernels: Kernels):
        self.dir = model_dir
        self.kernels = kernels
        self.fds: list[int] = []
        self.meta: dict[str, tuple[str, tuple[int, ...], int, int, int]] = {}
        self.fp8_cache = False
        self._load_index()

    def _load_index(self) -> None:
        idx_path = os.path.join(self.dir, "consolidated.safetensors.index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        weight_map = idx["weight_map"]
        shard_names = sorted(set(weight_map.values()))
        shard_index = {name: i for i, name in enumerate(shard_names)}
        for name in shard_names:
            path = os.path.join(self.dir, name)
            fd = os.open(path, os.O_RDONLY)
            self.fds.append(fd)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            hdr.pop("__metadata__", None)
            data_start = 8 + hlen
            si = shard_index[name]
            for tname, m in hdr.items():
                dt = m["dtype"]
                if dt not in self.DTYPE_SIZE:
                    raise RuntimeError(f"unsupported dtype {dt} for {tname}")
                shape = tuple(int(x) for x in m["shape"])
                b, e = int(m["data_offsets"][0]), int(m["data_offsets"][1])
                if e - b != prod(shape) * self.DTYPE_SIZE[dt]:
                    raise RuntimeError(f"byte-size mismatch for {tname}: {dt} {shape} offsets {b}:{e}")
                if tname in self.meta:
                    raise RuntimeError(f"duplicate tensor name {tname}")
                self.meta[tname] = (dt, shape, si, data_start + b, e - b)
        if len(self.meta) != len(weight_map):
            raise RuntimeError(f"index/header tensor count mismatch {len(self.meta)} vs {len(weight_map)}")

    def expect(self, name: str, dtype: str | None = None, shape: tuple[int, ...] | None = None) -> tuple[str, tuple[int, ...]]:
        if name not in self.meta:
            raise RuntimeError(f"missing tensor {name}")
        dt, sh = self.meta[name][0], self.meta[name][1]
        if dtype is not None and dt != dtype:
            raise RuntimeError(f"{name}: expected dtype {dtype}, got {dt}")
        if shape is not None and sh != tuple(shape):
            raise RuntimeError(f"{name}: expected shape {tuple(shape)}, got {sh}")
        return dt, sh

    def _pread(self, name: str) -> bytes:
        dt, sh, si, off, nbytes = self.meta[name]
        fd = self.fds[si]
        chunks = []
        got = 0
        while got < nbytes:
            b = os.pread(fd, nbytes - got, off + got)
            if not b:
                raise RuntimeError(f"short read {name}: {got}/{nbytes}")
            chunks.append(b)
            got += len(b)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def read_raw_bytes(self, name: str) -> bytes:
        if name not in self.meta:
            raise RuntimeError(f"missing tensor {name}")
        return self._pread(name)

    @staticmethod
    def _bf16_u16_to_torch_f32(u16_view: np.ndarray, shape: tuple[int, ...]) -> torch.Tensor:
        # torch bfloat16 view + conversion is exact RNE (verified against host bit formula)
        t = torch.from_numpy(u16_view.view(np.int16).reshape(shape)).view(torch.bfloat16).to(torch.float32)
        return t

    def read_bf16_f32(self, name: str, shape: tuple[int, ...] | None = None) -> torch.Tensor:
        dt, sh = self.expect(name, "BF16", shape)
        raw = self._pread(name)
        u16 = np.frombuffer(raw, dtype="<u2", count=prod(sh))
        if u16.size != prod(sh):
            raise RuntimeError(f"{name}: short BF16 buffer")
        return self._bf16_u16_to_torch_f32(u16, sh)

    def read_as_f32(self, name: str, shape: tuple[int, ...] | None = None) -> torch.Tensor:
        if name not in self.meta:
            raise RuntimeError(f"missing tensor {name}")
        dt, sh = self.meta[name][0], self.meta[name][1]
        if shape is not None and sh != tuple(shape):
            raise RuntimeError(f"{name}: expected shape {tuple(shape)}, got {sh}")
        if dt == "BF16":
            return self.read_bf16_f32(name, sh)
        if dt == "F32":
            raw = self._pread(name)
            arr = np.frombuffer(raw, dtype="<f4", count=prod(sh))
            if arr.size != prod(sh):
                raise RuntimeError(f"{name}: short F32 buffer")
            return torch.from_numpy(arr).clone().reshape(sh)
        raise RuntimeError(f"{name}: unsupported dtype {dt} for f32 read")

    def load_bf16_linear(self, name: str, rows: int, cols: int) -> torch.Tensor:
        return self.read_bf16_f32(name, (rows, cols))

    def load_fp8_linear(self, name: str, rows: int, cols: int) -> torch.Tensor:
        self.expect(name, "BF16", (rows, cols))
        qname = name[:-len(".weight")] + ".qscale_weight"
        self.expect(qname, "F32", (rows, cols // 32))
        wraw = self._pread(name)
        sraw = self._pread(qname)
        w_u16 = np.frombuffer(wraw, dtype="<u2", count=rows * cols)
        scales = np.frombuffer(sraw, dtype="<f4", count=rows * (cols // 32))
        if w_u16.size != rows * cols or scales.size != rows * (cols // 32):
            raise RuntimeError(f"short FP8 load buffer for {name}")
        out = np.empty((rows, cols), dtype=np.float32)
        self.kernels.lib.apply_qscale_bf16_f32(
            w_u16.ctypes.data, scales.ctypes.data, rows, cols, out.ctypes.data
        )
        return torch.from_numpy(out)

    def read_embedding_rows(self, name: str, ids: np.ndarray, dim: int) -> torch.Tensor:
        self.expect(name, "BF16", (262144, dim))
        _, _, si, off, _ = self.meta[name]
        fd = self.fds[si]
        row_bytes = dim * 2
        buf = np.empty((ids.shape[0], dim), dtype="<u2")
        for i, tid in enumerate(ids.tolist()):
            if tid < 0 or tid >= 262144:
                raise RuntimeError(f"token id out of range: {tid}")
            raw = os.pread(fd, row_bytes, off + tid * row_bytes)
            if len(raw) != row_bytes:
                raise RuntimeError(f"short embedding row read for token {tid}")
            buf[i] = np.frombuffer(raw, dtype="<u2")
        return self._bf16_u16_to_torch_f32(buf, (ids.shape[0], dim))

    def decode_expert_into(self, lid: int, eid: int, buf1: np.ndarray, buf2: np.ndarray) -> None:
        p = f"layers.{lid}.experts.{eid}."
        w1 = self._pread(p + "w1.weight")
        s1 = self._pread(p + "w1.weight_scale")
        w2 = self._pread(p + "w2.weight")
        s2 = self._pread(p + "w2.weight_scale")
        a1 = np.frombuffer(w1, dtype=np.uint8)
        b1 = np.frombuffer(s1, dtype=np.uint8)
        a2 = np.frombuffer(w2, dtype=np.uint8)
        b2 = np.frombuffer(s2, dtype=np.uint8)
        self.kernels.lib.decode_mxfp4_f32(a1.ctypes.data, b1.ctypes.data, 4096, 768, buf1.ctypes.data)
        self.kernels.lib.decode_mxfp4_f32(a2.ctypes.data, b2.ctypes.data, 768, 4096, buf2.ctypes.data)


# ---------------------------------------------------------------------------
# Topology / config
# ---------------------------------------------------------------------------

class Config:
    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "params.json"), "r", encoding="utf-8") as f:
            p = json.load(f)
        self.raw = p
        self.dim = int(p["dim"])
        self.vocab_size = int(p["vocab_size"])
        self.norm_eps = float(p["norm_eps"])
        self.n_sublayers = int(p["n_layers"])
        self.hidden_dim = int(p["hidden_dim"])
        self.head_dim = int(p["head_dim"])
        self.n_heads = int(p["n_heads"])
        self.n_kv_heads = int(p["n_kv_heads"])
        self.max_position_embeddings = int(p["max_position_embeddings"])
        self.tied_embeddings = bool(p["tied_embeddings"])
        self.unemb_logits_in_fp32 = bool(p["unemb_logits_in_fp32"])
        self.clamp_scale = float(p["squared_relu_tanh_clamp_scale"])
        self.pattern = p["hybrid_layer_pattern"]
        dsa = p["dsa"]
        self.dsa_topk = int(dsa["topk"])
        self.dsa_n_heads = int(dsa["n_heads"])
        self.dsa_head_dim = int(dsa["head_dim"])
        self.dsa_norm_eps = float(dsa["norm_eps"])
        self.dsa_sharing = dsa["sharing"].split(",")
        gdp = p["gdp"]
        self.gdp_n_qk_heads = int(gdp["n_qk_heads"])
        self.gdp_n_v_heads = int(gdp["n_v_heads"])
        self.gdp_qk_head_dim = int(gdp["qk_head_dim"])
        self.gdp_v_head_dim = int(gdp["v_head_dim"])
        self.gdp_conv_kernel = int(gdp["conv_kernel_size"])
        self.gdp_num_householder = int(gdp["num_householder"])
        decay = gdp.get("decay", {})
        lb = decay.get("lower_bound", None)
        self.gdp_decay_lower_bound = -1.0e30 if lb is None else float(lb)
        self.gdp_decay_activation = decay.get("activation", "softplus")
        self.gdp_output_gate = gdp.get("output_gate", "mamba2")
        moe = p["moe"]
        self.num_experts = int(moe["num_experts"])
        self.num_experts_per_tok = int(moe["num_experts_per_tok"])
        self.routed_scale = float(moe["routed_scale"])
        self.expert_hidden_dim = int(moe["expert_hidden_dim"])
        self.expert_latent_dim = int(moe["expert_latent_dim"])
        self.num_shared_experts = int(moe["num_shared_experts"])
        self.shortcut_moe_pos1 = bool(moe["shortcut_moe_pos1"])
        self.use_load_balancing_bias = bool(moe["use_load_balancing_bias"])
        self.router_bias_space = moe["router_bias_space"]
        self.renorm_strategy = moe["renorm_strategy"]
        self.experts_fake_quant = moe["experts_fake_quant"]
        resid = p["residual"]["wide_residual"]
        self.num_residuals = int(resid["num_residuals"])
        self.max_forget = float(resid["retention"]["max_forget"])
        self.wide_embedding = bool(resid["wide_embedding"])
        # validations of assumptions used by the runner
        if self.dim != 3072 or self.vocab_size != 262144:
            raise RuntimeError("unexpected core dimensions")
        if self.n_heads != 16 or self.head_dim != 256 or self.n_kv_heads != 1:
            raise RuntimeError("unexpected DSA attention geometry")
        if self.dsa_n_heads != 4 or self.dsa_head_dim != 128 or self.dsa_topk != 2048:
            raise RuntimeError("unexpected indexer geometry")
        if self.gdp_n_qk_heads != 24 or self.gdp_n_v_heads != 24:
            raise RuntimeError("unexpected GDP head counts")
        if self.gdp_qk_head_dim != 128 or self.gdp_v_head_dim != 64 or self.gdp_conv_kernel != 4:
            raise RuntimeError("unexpected GDP dims/conv")
        if self.gdp_num_householder != 3 or self.gdp_decay_activation != "softplus" or self.gdp_output_gate != "mamba2":
            raise RuntimeError("unexpected GDP config")
        if self.dsa_norm_eps != 1e-6:
            raise RuntimeError("unexpected dsa_norm_eps")
        if self.num_experts != 512 or self.num_experts_per_tok != 10 or self.num_shared_experts != 1:
            raise RuntimeError("unexpected MoE shape")
        if abs(self.routed_scale - 3.16) > 1e-9 or self.expert_hidden_dim != 4096 or self.expert_latent_dim != 768:
            raise RuntimeError("unexpected MoE dims/scale")
        if self.renorm_strategy != "NORMALIZED_SIGMOID" or self.router_bias_space != "score":
            raise RuntimeError("unexpected router config")
        if self.experts_fake_quant != "mxfp4" or not self.shortcut_moe_pos1 or not self.use_load_balancing_bias:
            raise RuntimeError("unexpected MoE flags")
        if self.num_residuals != 3 or self.wide_embedding:
            raise RuntimeError("unexpected wide residual config")
        if abs(self.clamp_scale - 16.0) > 1e-9:
            raise RuntimeError("unexpected clamp scale")
        if self.tied_embeddings or not self.unemb_logits_in_fp32:
            raise RuntimeError("unexpected embedding/logit flags")
        if self.hidden_dim != 12288:
            raise RuntimeError("unexpected dense hidden_dim")

        self.blocks: list[dict] = []
        share_modes = self.dsa_sharing
        if len(share_modes) != len(self.pattern):
            raise RuntimeError(f"dsa.sharing length {len(share_modes)} != pattern {len(self.pattern)}")
        n_gdp = n_dsa = n_moe = n_dense = 0
        for i, ch in enumerate(self.pattern):
            if ch in "M*":
                b = {
                    "block": len(self.blocks),
                    "mixer_sublayer": i,
                    "mixer": "GDP" if ch == "M" else "DSA",
                    "ffn": "NONE",
                    "ffn_sublayer": None,
                    "gdp_idx": None,
                    "dsa_idx": None,
                    "moe_idx": None,
                    "dense_idx": None,
                }
                if ch == "M":
                    b["gdp_idx"] = n_gdp
                    n_gdp += 1
                else:
                    b["dsa_idx"] = n_dsa
                    n_dsa += 1
                    b["has_dsa_indexer"] = (share_modes[i] == "full")
                self.blocks.append(b)
            elif ch == "-":
                if not self.blocks or self.blocks[-1]["ffn"] != "NONE":
                    raise RuntimeError(f"invalid pattern '-' at {i}")
                b = self.blocks[-1]
                b["ffn"] = "DENSE"
                b["ffn_sublayer"] = i
                b["dense_idx"] = n_dense
                n_dense += 1
            elif ch == "E":
                if not self.blocks or self.blocks[-1]["ffn"] != "NONE":
                    raise RuntimeError(f"invalid pattern 'E' at {i}")
                b = self.blocks[-1]
                b["ffn"] = "MOE"
                b["ffn_sublayer"] = b["mixer_sublayer"]
                b["moe_idx"] = n_moe
                n_moe += 1
            else:
                raise RuntimeError(f"unknown pattern char {ch!r}")
        self.num_gdp = n_gdp
        self.num_dsa = n_dsa
        self.num_moe = n_moe
        self.num_dense = n_dense
        if len(self.blocks) != 40 or (n_gdp, n_dsa, n_moe, n_dense) != (32, 8, 28, 4):
            raise RuntimeError(f"unexpected topology {len(self.blocks)} {(n_gdp, n_dsa, n_moe, n_dense)}")


def validate_all_headers(reader: ModelReader, cfg: Config) -> None:
    H = cfg.dim
    R = cfg.num_residuals
    dq = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim
    dk = cfg.gdp_n_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim
    dv = cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim
    dg = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim
    req = ["tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit"]
    reader.expect("tok_embeddings.weight", "BF16", (cfg.vocab_size, H))
    reader.expect("output.weight", "BF16", (cfg.vocab_size, H))
    reader.expect("norm.weight", "BF16", (H,))
    reader.expect("wide_residual_readout.read_logit", "BF16", (R,))
    # connection logits may be BF16 or F32
    for logit_name in ["wide_residual_readout.read_logit"]:
        reader.expect(logit_name, None, (R,))
    for b in cfg.blocks:
        mid = b["mixer_sublayer"]
        mp = f"layers.{mid}"
        reader.expect(f"{mp}.attention_norm.weight", "BF16", (H,))
        for suffix in ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"]:
            nm = f"{mp}.attention_connection.{suffix}"
            dt, sh = reader.expect(nm, None, (R,))
            if dt not in ("BF16", "F32"):
                raise RuntimeError(f"{nm}: unexpected logit dtype {dt}")
        if b["mixer"] == "GDP":
            ap = f"{mp}.attention"
            reader.expect(f"{ap}.wq.weight", "BF16", (dq, H))
            reader.expect(f"{ap}.wk.weight", "BF16", (dk, H))
            reader.expect(f"{ap}.wv.weight", "BF16", (dv, H))
            reader.expect(f"{ap}.wo_gate.weight", "BF16", (dg, H))
            reader.expect(f"{ap}.w_decay.weight", "BF16", (cfg.gdp_n_v_heads, H))
            reader.expect(f"{ap}.w_beta.weight", "BF16", (cfg.gdp_n_v_heads * cfg.gdp_num_householder, H))
            reader.expect(f"{ap}.q_conv1d.weight", "BF16", (dq, cfg.gdp_conv_kernel))
            reader.expect(f"{ap}.k_conv1d.weight", "BF16", (dk, cfg.gdp_conv_kernel))
            reader.expect(f"{ap}.v_conv1d.weight", "BF16", (dv, cfg.gdp_conv_kernel))
            reader.expect(f"{ap}.decay.A_log", "BF16", (cfg.gdp_n_v_heads,))
            reader.expect(f"{ap}.decay.dt_bias", "BF16", (cfg.gdp_n_v_heads,))
            reader.expect(f"{ap}.o_norm.weight", "BF16", (dg,))
            reader.expect(f"{ap}.wo.weight", "BF16", (H, dg))
            for nm in [f"{ap}.wq.weight", f"{ap}.wk.weight", f"{ap}.wv.weight", f"{ap}.wo_gate.weight",
                       f"{ap}.w_decay.weight", f"{ap}.w_beta.weight", f"{ap}.wo.weight"]:
                if f"{nm[:-len('.weight')]}.qscale_weight" in reader.meta:
                    raise RuntimeError(f"unexpected qscale on GDP weight {nm}")
        else:
            ap = f"{mp}.attention"
            qd = cfg.n_heads * cfg.head_dim
            kvd = cfg.n_kv_heads * cfg.head_dim
            for nm, shape in [
                (f"{ap}.wq.weight", (qd, H)),
                (f"{ap}.wk.weight", (kvd, H)),
                (f"{ap}.wv.weight", (kvd, H)),
                (f"{ap}.wo.weight", (H, qd)),
            ]:
                reader.expect(nm, "BF16", shape)
                reader.expect(nm[:-len(".weight")] + ".qscale_weight", "F32", (shape[0], shape[1] // 32))
        if b["ffn"] == "DENSE":
            fp = f"layers.{b['ffn_sublayer']}"
            reader.expect(f"{fp}.ffn_norm.weight", "BF16", (H,))
            for suffix in ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"]:
                nm = f"{fp}.ffn_connection.{suffix}"
                dt, sh = reader.expect(nm, None, (R,))
                if dt not in ("BF16", "F32"):
                    raise RuntimeError(f"{nm}: unexpected logit dtype {dt}")
            reader.expect(f"{fp}.ffn.ffn.w1.weight", "BF16", (cfg.hidden_dim, H))
            reader.expect(f"{fp}.ffn.ffn.w1.qscale_weight", "F32", (cfg.hidden_dim, H // 32))
            reader.expect(f"{fp}.ffn.ffn.w2.weight", "BF16", (H, cfg.hidden_dim))
            reader.expect(f"{fp}.ffn.ffn.w2.qscale_weight", "F32", (H, cfg.hidden_dim // 32))
        elif b["ffn"] == "MOE":
            fp = f"layers.{mid}"
            reader.expect(f"{fp}.ffn_norm.weight", "BF16", (H,))
            for suffix in ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"]:
                nm = f"{fp}.ffn_connection.{suffix}"
                dt, sh = reader.expect(nm, None, (R,))
                if dt not in ("BF16", "F32"):
                    raise RuntimeError(f"{nm}: unexpected logit dtype {dt}")
            reader.expect(f"{fp}.shortcut_moe_pre_norm.weight", "BF16", (H,))
            reader.expect(f"{fp}.shortcut_moe_reader.read_logit", "BF16", (R,))
            reader.expect(f"{fp}.gate.weight", "BF16", (cfg.num_experts, H))
            reader.expect(f"{fp}.router_biases", "F32", (cfg.num_experts,))
            L = cfg.expert_latent_dim
            I = cfg.expert_hidden_dim
            reader.expect(f"{fp}.routed_expert_down_proj.weight", "BF16", (L, H))
            reader.expect(f"{fp}.routed_expert_norm.weight", "BF16", (L,))
            reader.expect(f"{fp}.routed_expert_up_proj.weight", "BF16", (H, L))
            reader.expect(f"{fp}.shared_experts.w1.weight", "BF16", (I, H))
            reader.expect(f"{fp}.shared_experts.w1.qscale_weight", "F32", (I, H // 32))
            reader.expect(f"{fp}.shared_experts.w2.weight", "BF16", (H, I))
            reader.expect(f"{fp}.shared_experts.w2.qscale_weight", "F32", (H, I // 32))
            for e in range(cfg.num_experts):
                ep = f"{fp}.experts.{e}."
                reader.expect(ep + "w1.weight", "U8", (I, L // 2))
                reader.expect(ep + "w1.weight_scale", "U8", (I, L // 32))
                reader.expect(ep + "w2.weight", "U8", (L, I // 2))
                reader.expect(ep + "w2.weight_scale", "U8", (L, I // 32))
    # any needed tensor missing would have thrown above
    _ = req


# ---------------------------------------------------------------------------
# Forward primitives (torch float32, BF16-valued values kept in f32 tensors)
# ---------------------------------------------------------------------------

def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return bf16(torch.matmul(x, w.T))


def linear_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x, w.T)


def rmsnorm_f32_to_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    ss = (x * x).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(ss + eps)
    return bf16(x * inv * w)


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    f = torch.sigmoid(read_logit)
    f0, f1, f2 = float(f[0]), float(f[1]), float(f[2])
    mix = streams[:, 2, :] * f2
    mix.add_(streams[:, 1, :], alpha=f1)
    mix.add_(streams[:, 0, :], alpha=f0)
    mix = bf16(mix)
    ss = (mix * mix).mean(dim=1, keepdim=True)
    inv = torch.rsqrt(ss + eps)
    return bf16(mix * inv * norm_w)


def wide_write(streams: torch.Tensor, update: torch.Tensor, extra: torch.Tensor | None,
               write_logit: torch.Tensor, ret_logit: torch.Tensor, max_forget: float) -> None:
    u = update if extra is None else update + extra
    w = 2.0 * torch.sigmoid(write_logit)
    r = (1.0 - max_forget) + max_forget * torch.sigmoid(ret_logit)
    for s in range(3):
        sl = streams[:, s, :]
        sl.mul_(float(r[s]))
        sl.add_(u, alpha=float(w[s]))


def clamped_relu2_shared(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x * (1.0 / clamp_scale))
    c = torch.clamp(c, min=0.0)
    return bf16(c * c)


def clamped_relu2_expert(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x * (1.0 / clamp_scale))
    c = bf16(c)
    c = torch.where(x > 0.0, c, torch.zeros_like(c))
    return bf16(c * c)


def gdp_o_norm_gated(o: torch.Tensor, gate: torch.Tensor, norm_w: torch.Tensor,
                     eps: float, n_heads: int, dv: int) -> torch.Tensor:
    g = o * (gate * torch.sigmoid(gate))
    g3 = g.view(-1, n_heads, dv)
    inv = torch.rsqrt((g3 * g3).mean(dim=-1, keepdim=True) + eps)
    w = norm_w.view(1, n_heads, dv)
    return bf16(g3 * inv * w).reshape(-1, n_heads * dv)


def gdp_conv_inplace(x: torch.Tensor, w: torch.Tensor, blocks: list[tuple[int, int]], kernels: Kernels) -> None:
    C = x.shape[1]
    for s, e in blocks:
        n = e - s
        xs = x[s:e]
        if not xs.is_contiguous():
            raise RuntimeError("non-contiguous conv slice")
        kernels.lib.gdp_conv_silu_block(xs.data_ptr(), w.data_ptr(), n, C, xs.data_ptr())


def gdp_recurrence(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   decay: torch.Tensor, beta: torch.Tensor,
                   A_log: torch.Tensor, dt_bias: torch.Tensor,
                   blocks: list[tuple[int, int]], cfg: Config, kernels: Kernels) -> torch.Tensor:
    N = q.shape[0]
    H = cfg.gdp_n_v_heads
    dk = cfg.gdp_qk_head_dim
    dv = cfg.gdp_v_head_dim
    out = torch.empty((N, H * dv), dtype=torch.float32)
    lb = ctypes.c_float(cfg.gdp_decay_lower_bound)
    for s, e in blocks:
        n = e - s
        qs, ks, vs = q[s:e], k[s:e], v[s:e]
        ds, bs = decay[s:e], beta[s:e]
        os_ = out[s:e]
        for t in (qs, ks, vs, ds, bs, os_):
            if not t.is_contiguous():
                raise RuntimeError("non-contiguous recurrence slice")
        kernels.lib.gdp_recurrence_block(
            qs.data_ptr(), ks.data_ptr(), vs.data_ptr(),
            ds.data_ptr(), bs.data_ptr(), A_log.data_ptr(), dt_bias.data_ptr(),
            n, H, cfg.gdp_num_householder, dk, dv, lb, os_.data_ptr(),
        )
    return out


def dsa_attention_blocks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         blocks: list[tuple[int, int]], cfg: Config,
                         mask_cache: dict[int, torch.Tensor]) -> torch.Tensor:
    N = q.shape[0]
    nh = cfg.n_heads
    hd = cfg.head_dim
    scale = 1.0 / math.sqrt(float(hd))
    out = torch.empty((N, nh * hd), dtype=torch.float32)
    for s, e in blocks:
        T = e - s
        qs = q[s:e].reshape(T * nh, hd)
        ks = k[s:e]
        vs = v[s:e]
        scores = torch.matmul(qs, ks.T) * scale
        mask = mask_cache.get(T)
        if mask is None:
            mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
            mask_cache[T] = mask
        sc3 = scores.view(T, nh, T)
        sc3.masked_fill_(mask[:, None, :], float("-inf"))
        probs = torch.softmax(sc3, dim=-1)
        ctx = torch.matmul(probs.reshape(T * nh, T), vs)
        out[s:e] = bf16(ctx.reshape(T, nh * hd))
    return out


def run_moe(reader: ModelReader, cfg: Config, layer_id: int,
            lw: dict[str, torch.Tensor], shortcut_in: torch.Tensor, ffn_in: torch.Tensor,
            blocks: list[tuple[int, int]], expert_buf1: np.ndarray, expert_buf2: np.ndarray,
            expert_w1: torch.Tensor, expert_w2: torch.Tensor,
            dump: DumpSink) -> tuple[torch.Tensor, torch.Tensor]:
    N = shortcut_in.shape[0]
    E = cfg.num_experts
    K = cfg.num_experts_per_tok
    L = cfg.expert_latent_dim
    H = cfg.dim
    # Router: raw FP32 logits (no BF16 round), sigmoid(bias in score space), top-k stable id tie.
    r_logits = linear_f32(shortcut_in, lw["gate"])
    sig = torch.sigmoid(r_logits)
    scores = sig + lw["router_biases"].unsqueeze(0)
    top_idx = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :K]
    sel_sig = torch.gather(sig, 1, top_idx)
    sum_w = sel_sig.sum(dim=1, keepdim=True)
    inv = torch.where(sum_w > 0.0, cfg.routed_scale / torch.where(sum_w > 0.0, sum_w, torch.ones_like(sum_w)),
                      torch.zeros_like(sum_w))
    weights = sel_sig * inv
    latent = linear_bf16(shortcut_in, lw["down_proj"])
    if dump.on(layer_id):
        dump.bf16(f"moe_L{layer_id}_z.bin", latent)
        dump.int32(f"moe_L{layer_id}_ids.bin", top_idx.detach().cpu().numpy())
        dump.f32(f"moe_L{layer_id}_wts.bin", weights.detach().cpu().numpy())
    # Shared branch uses post-mixer ffn_in + ffn_norm.
    shared_inter = linear_bf16(ffn_in, lw["shared_w1"])
    if dump.on(layer_id):
        dump.bf16(f"sh_L{layer_id}_w2pre_x.bin", shared_inter)
    shared_inter = clamped_relu2_shared(shared_inter, cfg.clamp_scale)
    shared_out = linear_bf16(shared_inter, lw["shared_w2"])
    # Routed branch uses pre-mixer shortcut latent.
    task_tokens = torch.arange(N, dtype=torch.int64).unsqueeze(1).expand(N, K).reshape(-1)
    task_experts = top_idx.reshape(-1)
    task_weights = weights.reshape(-1)
    order = torch.argsort(task_experts, stable=True)
    sorted_e = task_experts[order]
    uniq, counts = torch.unique_consecutive(sorted_e, return_counts=True)
    task_out = torch.empty((N * K, L), dtype=torch.float32)
    filled = 0
    start = 0
    for j in range(uniq.numel()):
        eid = int(uniq[j].item())
        cnt = int(counts[j].item())
        task_ids = order[start:start + cnt]
        start += cnt
        tok_ids = task_tokens.index_select(0, task_ids)
        reader.decode_expert_into(layer_id, eid, expert_buf1, expert_buf2)
        x = latent.index_select(0, tok_ids)
        h = torch.matmul(x, expert_w1.T)
        h = clamped_relu2_expert(h, cfg.clamp_scale)
        y = torch.matmul(h, expert_w2.T)
        y.mul_(task_weights.index_select(0, task_ids).unsqueeze(1))
        task_out.index_copy_(0, task_ids, y)
        filled += cnt
        if not torch.isfinite(y).all():
            raise RuntimeError(f"non-finite expert output at lid={layer_id} layer={layer_id} eid={eid}")
    if filled != N * K or start != order.numel():
        raise RuntimeError(f"expert task coverage failed {filled}/{N * K}")
    latent_accum = task_out.view(N, K, L).sum(dim=1)
    latent_normed = rmsnorm_f32_to_bf16(latent_accum, lw["routed_norm"], cfg.norm_eps)
    routed_out = linear_bf16(latent_normed, lw["up_proj"])
    return routed_out, shared_out


def load_layer_weights(reader: ModelReader, cfg: Config, spec: dict) -> dict[str, torch.Tensor]:
    H = cfg.dim
    R = cfg.num_residuals
    mid = spec["mixer_sublayer"]
    mp = f"layers.{mid}"
    lw: dict[str, torch.Tensor] = {}
    lw["attn_norm"] = reader.read_bf16_f32(f"{mp}.attention_norm.weight", (H,))
    lw["attn_read"] = reader.read_as_f32(f"{mp}.attention_connection.reader.read_logit", (R,))
    lw["attn_write"] = reader.read_as_f32(f"{mp}.attention_connection.writer.write_logit", (R,))
    lw["attn_ret"] = reader.read_as_f32(f"{mp}.attention_connection.writer.discount.retention_logit", (R,))
    if spec["mixer"] == "GDP":
        ap = f"{mp}.attention"
        dq = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim
        dk = cfg.gdp_n_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim
        dv = cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.gdp_v_head_dim
        dg = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim
        lw["wq"] = reader.load_bf16_linear(f"{ap}.wq.weight", dq, H)
        lw["wk"] = reader.load_bf16_linear(f"{ap}.wk.weight", dk, H)
        lw["wv"] = reader.load_bf16_linear(f"{ap}.wv.weight", dv, H)
        lw["wo_gate"] = reader.load_bf16_linear(f"{ap}.wo_gate.weight", dg, H)
        lw["w_decay"] = reader.load_bf16_linear(f"{ap}.w_decay.weight", cfg.gdp_n_v_heads, H)
        lw["w_beta"] = reader.load_bf16_linear(f"{ap}.w_beta.weight", cfg.gdp_n_v_heads * cfg.gdp_num_householder, H)
        lw["q_conv"] = reader.read_bf16_f32(f"{ap}.q_conv1d.weight", (dq, cfg.gdp_conv_kernel))
        lw["k_conv"] = reader.read_bf16_f32(f"{ap}.k_conv1d.weight", (dk, cfg.gdp_conv_kernel))
        lw["v_conv"] = reader.read_bf16_f32(f"{ap}.v_conv1d.weight", (dv, cfg.gdp_conv_kernel))
        lw["A_log"] = reader.read_as_f32(f"{ap}.decay.A_log", (cfg.gdp_n_v_heads,))
        lw["dt_bias"] = reader.read_as_f32(f"{ap}.decay.dt_bias", (cfg.gdp_n_v_heads,))
        lw["o_norm"] = reader.read_bf16_f32(f"{ap}.o_norm.weight", (dg,))
        lw["wo"] = reader.load_bf16_linear(f"{ap}.wo.weight", H, dg)
        lw["layer_id"] = mid
    else:
        ap = f"{mp}.attention"
        qd = cfg.n_heads * cfg.head_dim
        kvd = cfg.n_kv_heads * cfg.head_dim
        lw["wq"] = reader.load_fp8_linear(f"{ap}.wq.weight", qd, H)
        lw["wk"] = reader.load_fp8_linear(f"{ap}.wk.weight", kvd, H)
        lw["wv"] = reader.load_fp8_linear(f"{ap}.wv.weight", kvd, H)
        lw["wo"] = reader.load_fp8_linear(f"{ap}.wo.weight", H, qd)
        lw["layer_id"] = mid
    if spec["ffn"] == "DENSE":
        fid = spec["ffn_sublayer"]
        fp = f"layers.{fid}"
        lw["ffn_norm"] = reader.read_bf16_f32(f"{fp}.ffn_norm.weight", (H,))
        lw["ffn_read"] = reader.read_as_f32(f"{fp}.ffn_connection.reader.read_logit", (R,))
        lw["ffn_write"] = reader.read_as_f32(f"{fp}.ffn_connection.writer.write_logit", (R,))
        lw["ffn_ret"] = reader.read_as_f32(f"{fp}.ffn_connection.writer.discount.retention_logit", (R,))
        lw["dense_w1"] = reader.load_fp8_linear(f"{fp}.ffn.ffn.w1.weight", cfg.hidden_dim, H)
        lw["dense_w2"] = reader.load_fp8_linear(f"{fp}.ffn.ffn.w2.weight", H, cfg.hidden_dim)
    elif spec["ffn"] == "MOE":
        fp = f"layers.{mid}"
        lw["ffn_norm"] = reader.read_bf16_f32(f"{fp}.ffn_norm.weight", (H,))
        lw["ffn_read"] = reader.read_as_f32(f"{fp}.ffn_connection.reader.read_logit", (R,))
        lw["ffn_write"] = reader.read_as_f32(f"{fp}.ffn_connection.writer.write_logit", (R,))
        lw["ffn_ret"] = reader.read_as_f32(f"{fp}.ffn_connection.writer.discount.retention_logit", (R,))
        lw["shortcut_pre_norm"] = reader.read_bf16_f32(f"{fp}.shortcut_moe_pre_norm.weight", (H,))
        lw["shortcut_read"] = reader.read_as_f32(f"{fp}.shortcut_moe_reader.read_logit", (R,))
        lw["gate"] = reader.load_bf16_linear(f"{fp}.gate.weight", cfg.num_experts, H)
        lw["router_biases"] = reader.read_as_f32(f"{fp}.router_biases", (cfg.num_experts,))
        L = cfg.expert_latent_dim
        I = cfg.expert_hidden_dim
        lw["down_proj"] = reader.load_bf16_linear(f"{fp}.routed_expert_down_proj.weight", L, H)
        lw["routed_norm"] = reader.read_bf16_f32(f"{fp}.routed_expert_norm.weight", (L,))
        lw["up_proj"] = reader.load_bf16_linear(f"{fp}.routed_expert_up_proj.weight", H, L)
        lw["shared_w1"] = reader.load_fp8_linear(f"{fp}.shared_experts.w1.weight", I, H)
        lw["shared_w2"] = reader.load_fp8_linear(f"{fp}.shared_experts.w2.weight", H, I)
    return lw


def tensor_bytes(d) -> int:
    if isinstance(d, torch.Tensor):
        return d.numel() * d.element_size()
    if isinstance(d, dict):
        return sum(tensor_bytes(v) for v in d.values())
    return 0


def run_forward(reader: ModelReader, cfg: Config, kernels: Kernels,
                corpus_blocks: list[dict], dump: DumpSink) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Returns (final_h_rows, targets, info) after running all 40 blocks over selected corpus blocks."""
    t_start = time.perf_counter()
    N = sum(len(b["ids"]) for b in corpus_blocks)
    H = cfg.dim
    offsets = []
    cur = 0
    for b in corpus_blocks:
        n = len(b["ids"])
        offsets.append((cur, cur + n))
        cur += n
    all_ids = np.concatenate([np.asarray(b["ids"], dtype=np.int64) for b in corpus_blocks])
    if not np.isfinite(all_ids).all():
        raise RuntimeError("bad token ids")
    t0 = time.perf_counter()
    emb = reader.read_embedding_rows("tok_embeddings.weight", all_ids, H)
    streams = emb.unsqueeze(1).expand(N, cfg.num_residuals, H).clone()
    if not torch.isfinite(streams).all():
        raise RuntimeError("non-finite embeddings")
    t_emb = time.perf_counter() - t0
    log(f"[runner] embeddings: N={N}, {t_emb:.2f}s, streams={streams.shape} ({streams.numel()*4/2**20:.1f} MiB)")

    # reusable expert scratch: one expert's decoded matrices at a time (2 x 12 MiB)
    I = cfg.expert_hidden_dim
    L = cfg.expert_latent_dim
    expert_buf1 = np.empty((I, L), dtype=np.float32)
    expert_buf2 = np.empty((L, I), dtype=np.float32)
    expert_w1 = torch.from_numpy(expert_buf1)
    expert_w2 = torch.from_numpy(expert_buf2)
    mask_cache: dict[int, torch.Tensor] = {}

    layer_times = []
    max_layer_weight_bytes = 0
    stop = False
    for spec in cfg.blocks:
        if stop:
            break
        b = spec["block"]
        t_l0 = time.perf_counter()
        lw = load_layer_weights(reader, cfg, spec)
        t_load = time.perf_counter() - t_l0
        wbytes = tensor_bytes({k: v for k, v in lw.items() if isinstance(v, torch.Tensor)})
        max_layer_weight_bytes = max(max_layer_weight_bytes, wbytes)
        t_c0 = time.perf_counter()

        mid = spec["mixer_sublayer"]
        mixer_in = wide_read(streams, lw["attn_read"], lw["attn_norm"], cfg.norm_eps)
        if spec["mixer"] == "GDP":
            if dump.on(mid):
                dump.bf16(f"gdp_L{mid}_x.bin", mixer_in)
        else:
            if dump.on(mid):
                dump.bf16(f"dsa_S{spec['dsa_idx']}_wq_x.bin", mixer_in)
        shortcut_in = None
        if spec["ffn"] == "MOE":
            # Engine reads shortcut branch from streams BEFORE the mixer write (shortcut_moe_pos1).
            shortcut_in = wide_read(streams, lw["shortcut_read"], lw["shortcut_pre_norm"], cfg.norm_eps)

        if spec["mixer"] == "GDP":
            dg = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim
            q = linear_bf16(mixer_in, lw["wq"])
            k = linear_bf16(mixer_in, lw["wk"])
            v = linear_bf16(mixer_in, lw["wv"])
            gate = linear_bf16(mixer_in, lw["wo_gate"])
            decay = linear_bf16(mixer_in, lw["w_decay"])
            beta = linear_bf16(mixer_in, lw["w_beta"])
            gdp_conv_inplace(q, lw["q_conv"], offsets, kernels)
            gdp_conv_inplace(k, lw["k_conv"], offsets, kernels)
            gdp_conv_inplace(v, lw["v_conv"], offsets, kernels)
            o = gdp_recurrence(q, k, v, decay, beta, lw["A_log"], lw["dt_bias"],
                               offsets, cfg, kernels)
            del q, k, v, decay, beta
            onorm = gdp_o_norm_gated(o, gate, lw["o_norm"], cfg.norm_eps,
                                     cfg.gdp_n_v_heads, cfg.gdp_v_head_dim)
            del o, gate
            if dump.on(mid):
                dump.bf16(f"gdp_L{mid}_wo_x.bin", onorm)
            mixer_out = linear_bf16(onorm, lw["wo"])
            del onorm
        else:
            qd = cfg.n_heads * cfg.head_dim
            q = linear_bf16(mixer_in, lw["wq"])
            k = linear_bf16(mixer_in, lw["wk"])
            v = linear_bf16(mixer_in, lw["wv"])
            ctx = dsa_attention_blocks(q, k, v, offsets, cfg, mask_cache)
            del q, k, v
            if dump.on(mid):
                dump.bf16(f"dsa_S{spec['dsa_idx']}_wo_x.bin", ctx)
            mixer_out = linear_bf16(ctx, lw["wo"])
            del ctx
        del mixer_in
        wide_write(streams, mixer_out, None, lw["attn_write"], lw["attn_ret"], cfg.max_forget)
        del mixer_out

        if spec["ffn"] == "DENSE":
            ffn_in = wide_read(streams, lw["ffn_read"], lw["ffn_norm"], cfg.norm_eps)
            fid = spec["ffn_sublayer"]
            if dump.on(fid):
                dump.bf16(f"dense_L{fid}_w1_x.bin", ffn_in)
            inter = linear_bf16(ffn_in, lw["dense_w1"])
            del ffn_in
            inter = clamped_relu2_shared(inter, cfg.clamp_scale)
            if dump.on(fid):
                dump.bf16(f"dense_L{fid}_w2_x.bin", inter)
            ffn_out = linear_bf16(inter, lw["dense_w2"])
            del inter
            wide_write(streams, ffn_out, None, lw["ffn_write"], lw["ffn_ret"], cfg.max_forget)
            del ffn_out
        elif spec["ffn"] == "MOE":
            ffn_in = wide_read(streams, lw["ffn_read"], lw["ffn_norm"], cfg.norm_eps)
            if dump.on(mid):
                dump.bf16(f"sh_L{mid}_w1_x.bin", ffn_in)
            routed_out, shared_out = run_moe(
                reader, cfg, mid, lw, shortcut_in, ffn_in,
                offsets, expert_buf1, expert_buf2, expert_w1, expert_w2, dump)
            del ffn_in, shortcut_in
            wide_write(streams, routed_out, shared_out, lw["ffn_write"], lw["ffn_ret"], cfg.max_forget)
            del routed_out, shared_out

        if not torch.isfinite(streams).all():
            raise RuntimeError(f"non-finite streams after block {b}")
        dump.block_streams(b, streams)

        t_comp = time.perf_counter() - t_c0
        t_l = time.perf_counter() - t_l0
        layer_times.append({"block": b, "mixer": spec["mixer"], "ffn": spec["ffn"],
                            "load_s": round(t_load, 4), "compute_s": round(t_comp, 4),
                            "total_s": round(t_l, 4), "weight_mib": round(wbytes / 2**20, 2)})
        log(f"[runner] block {b:02d}/39 {spec['mixer']:3s}+{spec['ffn']:5s} "
            f"load={t_load:.2f}s compute={t_comp:.2f}s weights={wbytes/2**20:.0f}MiB "
            f"elapsed={time.perf_counter()-t_start:.1f}s")
        del lw
        gc.collect()

    t_final0 = time.perf_counter()
    final_read_logit = reader.read_as_f32("wide_residual_readout.read_logit", (cfg.num_residuals,))
    final_norm_w = reader.read_as_f32("norm.weight", (H,))
    final_h = wide_read(streams, final_read_logit, final_norm_w, cfg.norm_eps)
    if not torch.isfinite(final_h).all():
        raise RuntimeError("non-finite final hidden states")
    dump.bf16("lm_head_x.bin", final_h)
    del streams
    # Build row selection: positions 0..n-2 for each corpus block (next-token positions)
    row_index_parts = []
    targets_parts = []
    block_rows = []
    roff = 0
    for b, (s, e) in zip(corpus_blocks, offsets):
        ids = np.asarray(b["ids"], dtype=np.int64)
        n = ids.shape[0]
        idx = torch.arange(s, e - 1, dtype=torch.int64)
        row_index_parts.append(idx)
        tg = torch.from_numpy(ids[1:].copy())
        targets_parts.append(tg)
        block_rows.append({
            "name": b["name"],
            "n_tokens": int(n),
            "position_start": 0,
            "position_end": int(n - 1),
            "row_offset": int(roff),
            "n_positions": int(n - 1),
        })
        roff += n - 1
    row_indices = torch.cat(row_index_parts)
    targets = torch.cat(targets_parts)
    final_h_rows = final_h.index_select(0, row_indices)
    del final_h
    t_final = time.perf_counter() - t_final0
    info = {
        "N_tokens": N,
        "offsets": offsets,
        "block_rows": block_rows,
        "row_indices": row_indices,
        "targets": targets,
        "t_emb": t_emb,
        "t_layers": time.perf_counter() - t_start - t_emb - t_final,
        "t_final": t_final,
        "layer_times": layer_times,
        "max_layer_weight_bytes": max_layer_weight_bytes,
    }
    log(f"[runner] layers done in {info['t_layers']:.1f}s; final read+norm {t_final:.3f}s; rows={final_h_rows.shape[0]}")
    return final_h_rows, targets, info


def load_topology_config(model_dir: str) -> Config:
    return Config(model_dir)


def stream_logits(cfg: Config, reader: ModelReader, final_h_rows: torch.Tensor,
                  targets: torch.Tensor, block_rows: list[dict], info: dict,
                  out_logits: str | None, top64_out: str | None) -> dict:
    t0 = time.perf_counter()
    R = final_h_rows.shape[0]
    V = cfg.vocab_size
    H = cfg.dim
    reader.expect("output.weight", "BF16", (V, H))
    raw = reader.read_raw_bytes("output.weight")
    if len(raw) != V * H * 2:
        raise RuntimeError("output.weight raw size mismatch")
    out_w_bf = torch.from_numpy(np.frombuffer(raw, dtype="<i2", count=V * H).reshape(V, H)).view(torch.bfloat16)
    mm = None
    tmp_path = None
    if out_logits is not None:
        tmp_path = out_logits + ".tmp"
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        mm = np.memmap(tmp_path, dtype="<f4", mode="w+", shape=(R, V))
    lse = torch.full((R,), float("-inf"), dtype=torch.float64)
    target_logit = torch.full((R,), float("nan"), dtype=torch.float32)
    got_target = torch.zeros(R, dtype=torch.bool)
    top_vals = None
    top_ids = None
    KTOP = 64
    VS = 16384
    nan_seen = False
    for v0 in range(0, V, VS):
        v1 = min(V, v0 + VS)
        wc = out_w_bf[v0:v1].to(torch.float32)
        logits = torch.matmul(final_h_rows, wc.T)
        del wc
        if not torch.isfinite(logits).all():
            nan_seen = True
            raise RuntimeError(f"non-finite logits in vocab chunk {v0}:{v1}")
        # NLL
        lse = torch.logaddexp(lse, torch.logsumexp(logits, dim=1).to(torch.float64))
        m = (targets >= v0) & (targets < v1)
        if m.any():
            ri = torch.nonzero(m, as_tuple=False).squeeze(1)
            tgt = targets.index_select(0, ri) - v0
            target_logit.index_copy_(0, ri, logits[ri, tgt])
            got_target.index_fill_(0, ri, True)
        # top-64 streaming merge
        cv, ci = torch.topk(logits, k=KTOP, dim=1, largest=True, sorted=True)
        if top_vals is None:
            top_vals = cv
            top_ids = ci.to(torch.int64)
        else:
            cat_v = torch.cat([top_vals, cv], dim=1)
            cat_i = torch.cat([top_ids, ci.to(torch.int64) + v0], dim=1)
            nv, ni = torch.topk(cat_v, k=KTOP, dim=1, largest=True, sorted=True)
            top_vals = nv
            top_ids = torch.gather(cat_i, 1, ni)
        if top_vals is not None and top_vals is cv:
            top_ids = ci.to(torch.int64) + v0
        if mm is not None:
            mm[:, v0:v1] = logits.numpy()
        del logits
    if not got_target.all():
        raise RuntimeError("some targets never seen in logits stream")
    if mm is not None:
        mm.flush()
        del mm
        mm = None
        # verify file size
        exp_bytes = R * V * 4
        sz = os.path.getsize(tmp_path)
        if sz != exp_bytes:
            raise RuntimeError(f"logits temp size {sz} != expected {exp_bytes}")
    nll = (lse - target_logit.to(torch.float64))
    if not torch.isfinite(nll).all():
        raise RuntimeError("non-finite NLL")
    # per-block stats
    per_block = []
    for br in block_rows:
        ro = br["row_offset"]
        np_ = br["n_positions"]
        vals = nll[ro:ro + np_]
        mean = float(vals.mean().item())
        per_block.append({
            "name": br["name"],
            "n_positions": int(np_),
            "mean_nll": mean,
            "ppl": float(math.exp(mean)),
            "min_nll": float(vals.min().item()),
            "max_nll": float(vals.max().item()),
        })
    all_mean = float(nll.mean().item())
    t_stream = time.perf_counter() - t0
    del out_w_bf, raw, final_h_rows
    # Save top64 compact if requested
    if top64_out is not None:
        np.savez_compressed(top64_out,
                            ids=top_ids.numpy().astype(np.int32),
                            vals=top_vals.numpy().astype(np.float32))
        log(f"[runner] saved top64 -> {top64_out}")
    logits_sha = None
    logits_bytes = None
    if tmp_path is not None:
        logits_sha = sha256_file(tmp_path)
        logits_bytes = os.path.getsize(tmp_path)
        if out_logits is not None:
            os.replace(tmp_path, out_logits)
        log(f"[runner] logits streamed in {t_stream:.1f}s: sha256={logits_sha} bytes={logits_bytes}")
    else:
        log(f"[runner] logits streamed (not saved) in {t_stream:.1f}s")
    return {
        "nll_all_mean": all_mean,
        "ppl_all": float(math.exp(all_mean)),
        "per_block": per_block,
        "t_stream": t_stream,
        "logits_sha256": logits_sha,
        "logits_bytes": logits_bytes,
        "top_ids": top_ids,
        "top_vals": top_vals,
        "nll_per_row": nll,
        "target_logit": target_logit,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Original-safetensors layerwise runner (NemoChonk-Nano-95B-A7B).")
    ap.add_argument("--model-dir", required=True, help="Original HF safetensors directory (params.json + shards)")
    ap.add_argument("--corpus", required=True, help="Path to corpus.json")
    ap.add_argument("--corpus-sha", default=None, help="Optional expected SHA-256 of corpus.json")
    ap.add_argument("--blocks", default="all", help="all or comma-separated corpus block names")
    ap.add_argument("--out-logits", default="orig_logits.f32", help="Full-vocab logits output path (unless --no-write-logits)")
    ap.add_argument("--meta-out", default="orig_logits_meta.json", help="Metadata JSON output path")
    ap.add_argument("--no-write-logits", action="store_true", help="Compute logits stream without writing them")
    ap.add_argument("--top64-out", default=None, help="Optional .npz top-64 output")
    ap.add_argument("--kernels-so", default=DEFAULT_KERNELS_SO, help="Compiled original_kernels.so path")
    ap.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1), help="PyTorch CPU threads")
    ap.add_argument("--dump-dir", default=None, help="Optional directory for layer-activation dumps")
    ap.add_argument("--dump-layers", default="", help="Comma-separated layer ids/ranges ('all' or 'none') for calib-style dumps")
    ap.add_argument("--dump-block-streams-positions", default="", help="Token positions/ranges for streams after every block (block_NN.bin)")
    ap.add_argument("--dump-block-streams-layers", default="all", help="Comma-separated block indices/ranges ('all' or 'none') for block stream dumps")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    log(f"[runner] torch={torch.__version__} threads={torch.get_num_threads()} numpy={np.__version__}")

    corpus_path = os.path.abspath(args.corpus)
    corpus_sha = sha256_file(corpus_path)
    if args.corpus_sha and corpus_sha != args.corpus_sha:
        raise RuntimeError(f"corpus sha mismatch: {corpus_sha} != {args.corpus_sha}")
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    if args.blocks == "all":
        selected = corpus
    else:
        wanted = [x.strip() for x in args.blocks.split(",") if x.strip()]
        by_name = {b["name"]: b for b in corpus}
        for w in wanted:
            if w not in by_name:
                raise RuntimeError(f"unknown block {w}")
        # keep corpus order
        selected = [b for b in corpus if b["name"] in set(wanted)]
    if not selected:
        raise RuntimeError("no corpus blocks selected")
    for b in selected:
        if not isinstance(b.get("ids"), list) or len(b["ids"]) != int(b["n_tokens"]):
            raise RuntimeError(f"bad corpus block {b.get('name')}")

    cfg = Config(args.model_dir)
    kernels = Kernels(args.kernels_so)
    reader = ModelReader(args.model_dir, kernels)
    t_val = time.perf_counter()
    validate_all_headers(reader, cfg)
    log(f"[runner] headers validated: {len(reader.meta)} tensors in {time.perf_counter()-t_val:.2f}s")
    max_len = max(len(b["ids"]) for b in selected)
    if max_len > cfg.dsa_topk:
        raise RuntimeError(f"block length {max_len} > dsa_topk {cfg.dsa_topk}: indexer path not implemented")
    log(f"[runner] selected blocks: " + ", ".join(f"{b['name']}({len(b['ids'])})" for b in selected))

    available_layers = set()
    for spec in cfg.blocks:
        available_layers.add(int(spec["mixer_sublayer"]))
        if spec["ffn"] == "DENSE":
            available_layers.add(int(spec["ffn_sublayer"]))
    dump_layers = parse_layer_spec(args.dump_layers, available_layers)
    block_stream_pos = parse_position_spec(args.dump_block_streams_positions)
    if args.dump_block_streams_layers.strip().lower() in ("", "none"):
        block_stream_layers: set[int] = set()
    elif args.dump_block_streams_layers.strip().lower() == "all":
        block_stream_layers = set(range(len(cfg.blocks)))
    else:
        block_stream_layers = parse_layer_spec(args.dump_block_streams_layers, set(range(len(cfg.blocks))))
    if args.dump_dir:
        log(f"[runner] dump dir={os.path.abspath(args.dump_dir)} layers={sorted(dump_layers)} "
            f"block_stream_pos={block_stream_pos} block_stream_layers={sorted(block_stream_layers)}")
    dump = DumpSink(args.dump_dir, dump_layers, block_stream_pos, block_stream_layers)

    t_all = time.perf_counter()
    with torch.inference_mode():
        final_h_rows, targets, info = run_forward(reader, cfg, kernels, selected, dump)
        out_logits = None if args.no_write_logits else args.out_logits
        st = stream_logits(cfg, reader, final_h_rows, targets, info["block_rows"], info,
                          out_logits, args.top64_out)
    t_total = time.perf_counter() - t_all
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    peak_rss_kb = max(peak_rss_kb, int(line.split()[1]))
                    break
    except OSError:
        pass

    # top-5 samples for sanity (generic positions per block)
    sample_rows = []
    for br in info["block_rows"]:
        n_pos = br["n_positions"]
        positions = sorted(set(p for p in (0, min(1, n_pos - 1), n_pos // 4, n_pos // 2, (3 * n_pos) // 4, max(0, n_pos - 1))
                                if 0 <= p < n_pos))
        for p in positions:
            r = br["row_offset"] + p
            ids = st["top_ids"][r, :5].tolist()
            vals = st["top_vals"][r, :5].tolist()
            tgt = int(info["targets"][r].item())
            sample_rows.append({
                "block": br["name"], "position": int(p), "row": int(r),
                "target_id": tgt,
                "target_logit": float(st["target_logit"][r].item()),
                "target_rank_in_top64": (int((st["top_ids"][r] == tgt).nonzero()[0].item())
                                          if bool((st["top_ids"][r] == tgt).any()) else None),
                "top5_ids": [int(x) for x in ids],
                "top5_vals": [float(x) for x in vals],
                "nll": float(st["nll_per_row"][r].item()),
            })

    # build metadata
    meta = {
        "task": "Stage 3.3 Task 2 original-safetensors layerwise runner",
        "model_dir": os.path.abspath(args.model_dir),
        "architecture": "NemoChonk-Nano-95B-A7B (40 logical blocks: 32 GDP + 8 DSA, 28 MoE + 4 dense, 3-stream wide residual)",
        "runner": {
            "script": os.path.abspath(__file__),
            "script_sha256": sha256_file(os.path.abspath(__file__)),
            "kernels_c": os.path.join(SCRIPT_DIR, "original_kernels.c"),
            "kernels_so": os.path.abspath(args.kernels_so),
            "stack": f"Python {sys.version.split()[0]} + PyTorch {torch.__version__} CPU (MKL) + OpenMP C helpers",
            "threads": int(args.threads),
            "policy": "one logical block weights in RAM at a time; routed experts decoded one at a time into 2x12 MiB scratch; no CUDA allocation",
        },
        "corpus": {
            "path": corpus_path,
            "sha256": corpus_sha,
            "selected_blocks": [b["name"] for b in selected],
            "total_tokens_all_corpus": int(sum(int(b["n_tokens"]) for b in corpus)),
            "total_tokens_selected": int(sum(len(b["ids"]) for b in selected)),
        },
        "logits": {
            "path": os.path.abspath(out_logits) if out_logits else None,
            "written": bool(out_logits),
            "format": "raw little-endian float32, row-major [n_positions, 262144]",
            "dtype": "float32",
            "shape": [int(st["nll_per_row"].shape[0]), int(cfg.vocab_size)],
            "row_count": int(st["nll_per_row"].shape[0]),
            "expected_bytes": int(st["nll_per_row"].shape[0] * cfg.vocab_size * 4),
            "bytes": st["logits_bytes"],
            "sha256": st["logits_sha256"],
            "row_layout": "blocks in corpus order; within each block rows are positions 0..n_tokens-2 (target ids[1..n_tokens-1])",
            "row_order_blocks": info["block_rows"],
        },
        "blocks": info["block_rows"],
        "sanity": {
            "nan_inf_logits": False,
            "nan_inf_streams": False,
            "vocab_size": int(cfg.vocab_size),
            "targets_checked": int(st["nll_per_row"].numel()),
            "dsa_indexer_path_taken": False,
            "dsa_note": f"max block tokens {max_len} <= dsa_topk {cfg.dsa_topk}; all causal positions included without indexer top-k",
            "top5_samples": sample_rows,
        },
        "nll": {
            "all_positions_mean_nll": st["nll_all_mean"],
            "all_positions_ppl": st["ppl_all"],
            "all_positions_count": int(st["nll_per_row"].numel()),
            "per_block": st["per_block"],
        },
        "timing": {
            "total_s": round(t_total, 3),
            "embeddings_s": round(info["t_emb"], 3),
            "layers_s": round(info["t_layers"], 3),
            "final_head_hidden_s": round(info["t_final"], 3),
            "logits_stream_and_nll_s": round(st["t_stream"], 3),
            "per_layer": info["layer_times"],
        },
        "memory": {
            "peak_rss_mib": round(peak_rss_kb / 1024.0, 1),
            "peak_rss_gib": round(peak_rss_kb / (1024.0 * 1024.0), 3),
            "peak_vram_mib_runner": 0.0,
            "peak_vram_note": "runner is CPU-only (PyTorch CPU/MKL + OpenMP C helpers), makes no CUDA calls; GPU VRAM used by this process is 0 MiB",
            "max_layer_weight_mib": round(info["max_layer_weight_bytes"] / 2**20, 1),
            "layer_weight_policy": "weights of each logical block are loaded into a fresh dict and discarded (del + gc.collect) before the next block; expert weights streamed per expert",
        },
    }
    with open(args.meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    log(f"[runner] meta written -> {args.meta_out}")
    print(json.dumps({
        "blocks": meta["corpus"]["selected_blocks"],
        "rows": meta["logits"]["row_count"],
        "logits_sha256": meta["logits"]["sha256"],
        "nll_all_mean": meta["nll"]["all_positions_mean_nll"],
        "ppl_all": meta["nll"]["all_positions_ppl"],
        "per_block": meta["nll"]["per_block"],
        "total_s": meta["timing"]["total_s"],
        "peak_rss_gib": meta["memory"]["peak_rss_gib"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
