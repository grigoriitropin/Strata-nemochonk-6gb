"""Exercise ncx argument and header checks before model loading."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def reject(args, code, reason):
    result = subprocess.run([sys.argv[1], *args], capture_output=True, text=True)
    if result.returncode != code or reason not in result.stderr:
        raise AssertionError(f"{args}: exit {result.returncode}, stderr={result.stderr!r}")


for flag in ("--ctx", "--tmax"):
    for value in ("abc", "-1", "0", "16x", "1.5", "2147483648", ""):
        reject(["plan", flag, value], 2, f"{flag} must be a positive integer")
    reject(["plan", flag], 2, f"{flag} must be a positive integer")

for flag in ("--vram-gib", "--ram-gib", "--gpu-total-gib"):
    for value in ("abc", "inf", "nan", "0", "-1"):
        reject(["plan", flag, value], 2, f"{flag} must be a positive finite number")

for value in ("0", "1", "2", "nan"):
    reject(["plan", "--peer-share0", value], 2, "--peer-share0 must be strictly between 0 and 1")

reject(["plan", "--gpu-actual", "--gpu-total-gib", "5"], 2, "--gpu-actual and --gpu-total-gib are mutually exclusive")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "unsupported.strata"
    for profile in (3, 4):
        # An unsupported header must be rejected before attempting to decode the manifest.
        header = struct.pack("<8sIHH", b"STRATA\x00\x01", 1, profile, 6)
        path.write_bytes(header.ljust(16384, b"\x00"))
        for cmd in (["plan", "--model", path], ["--info", path]):
            reject([*cmd, "--ctx", "8192", "--tmax", "512", "--peer-share0", "0.5"], 1,
                   f"unsupported .strata profile={profile}")
