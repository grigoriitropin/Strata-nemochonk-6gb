"""Exercise ncx argument and header checks before model loading."""
from pathlib import Path
import os
import struct
import subprocess
import sys
import tempfile


def reject(args, code, reason, env=None):
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    result = subprocess.run([sys.argv[1], *args], capture_output=True, text=True, env=run_env)
    if result.returncode != code or reason not in result.stderr:
        raise AssertionError(f"{args} env={env}: exit {result.returncode}, stderr={result.stderr!r}")


for flag in ("--ctx", "--tmax"):
    for value in ("abc", "-1", "0", "16x", "1.5", "2147483648", ""):
        reject(["plan", flag, value], 2, f"{flag} must be a positive integer")
    reject(["plan", flag], 2, f"{flag} must be a positive integer")

for flag in ("--vram-gib", "--ram-gib", "--gpu-total-gib"):
    for value in ("abc", "inf", "nan", "0", "-1"):
        reject(["plan", flag, value], 2, f"{flag} must be a positive finite number")

for value in ("abc", "inf", "nan", ""):
    reject(["plan", "--vram-reserve-mib", value], 2, "--vram-reserve-mib must be a finite number")

for value in ("0", "1", "2", "nan"):
    reject(["plan", "--peer-share0", value], 2, "--peer-share0 must be strictly between 0 and 1")

reject(["plan", "--gpu-actual", "--gpu-total-gib", "5"], 2, "--gpu-actual and --gpu-total-gib are mutually exclusive")

for flag in ("--ckpt-every", "--ckpt-root-min", "--park-mib", "--park-min-tokens"):
    for value in ("-1", "abc", "1x", "", "2147483648"):
        reject(["plan", flag, value], 2, f"{flag} must be a non-negative integer")
    reject(["plan", flag], 2, f"{flag} must be a non-negative integer")

# KV offload configuration is validated before the model file is opened.
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_KV_OFFLOAD=1 and NCX_ELASTIC_KV=1 are incompatible",
       env={"NCX_KV_OFFLOAD": "1", "NCX_ELASTIC_KV": "1"})
for value in ("-1", "abc", "1x", "", "2147483648"):
    reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
           "NCX_KV_CACHE_TOKENS must be a non-negative integer",
           env={"NCX_KV_OFFLOAD": "1", "NCX_KV_CACHE_TOKENS": value})
for value in ("-1", "abc", "1x", "", "2047", "65537", "2147483648"):
    reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
           "NCX_KV_WORK_ROWS must be an integer in [2048, 65536]",
           env={"NCX_KV_OFFLOAD": "1", "NCX_KV_WORK_ROWS": value})

for env_name in ("NCX_IDX_TYPE", "NCX_KV_TYPE"):
    for value in ("int8", "q8", "Q8_0", "", "bf16,q8_0"):
        reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
               f"{env_name} must be bf16 or q8_0", env={env_name: value})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_KV_TYPE=q8_0 requires NCX_KV_OFFLOAD=1", env={"NCX_KV_TYPE": "q8_0"})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_QCHECK=1 requires NCX_IDX_TYPE=bf16 and NCX_KV_TYPE=bf16",
       env={"NCX_QCHECK": "1", "NCX_IDX_TYPE": "q8_0"})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_QCHECK=1 requires NCX_KV_OFFLOAD=0 and NCX_ELASTIC_KV=0",
       env={"NCX_QCHECK": "1", "NCX_KV_OFFLOAD": "1"})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_IDX_OFFLOAD=1 requires NCX_IDX_TYPE=bf16",
       env={"NCX_IDX_OFFLOAD": "1", "NCX_IDX_TYPE": "q8_0"})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_IDX_OFFLOAD=1 is incompatible with NCX_QCHECK=1",
       env={"NCX_IDX_OFFLOAD": "1", "NCX_QCHECK": "1"})
reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
       "NCX_IDX_OFFLOAD=1 and NCX_ELASTIC_KV=1 are incompatible",
       env={"NCX_IDX_OFFLOAD": "1", "NCX_ELASTIC_KV": "1"})
for value in ("-1", "abc", "1x", "", "2147483648"):
    reject(["plan", "--model", "/nonexistent/pack.strata", "--ctx", "8192"], 2,
           "NCX_IDX_CACHE_TOKENS must be a non-negative integer",
           env={"NCX_IDX_OFFLOAD": "1", "NCX_IDX_CACHE_TOKENS": value})

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "unsupported.strata"
    for profile in (3, 4):
        # An unsupported header must be rejected before attempting to decode the manifest.
        header = struct.pack("<8sIHH", b"STRATA\x00\x01", 1, profile, 6)
        path.write_bytes(header.ljust(16384, b"\x00"))
        for cmd in (["plan", "--model", path], ["--info", path]):
            reject([*cmd, "--ctx", "8192", "--tmax", "512", "--peer-share0", "0.5"], 1,
                   f"unsupported .strata profile={profile}")
