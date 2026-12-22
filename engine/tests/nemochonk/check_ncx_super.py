"""Regression checks for the ncx super-batch prefill (layer-major chunks) and serve rollback.

Runs only when a real .strata pack is supplied (NCX_TEST_MODEL or the second argument); exits 77
otherwise so CTest reports SKIP. The test compares the super path against the old chunk path
(NCX_PP_CHUNK=1024) on deterministic greedy decode and asserts the super log lines, partial
chunks, checkpoint restore and STOP cancellation between super-batch layers.
"""
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

GEN = 4
CTX = 8192
TMAX = 1024


def make_ids(seed, n):
    """Deterministic token ids below VOCAB; avoid control tokens 2..4 that split serve turns."""
    out = [16 + (seed % 250000)]
    x = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    for _ in range(n - 1):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        out.append(16 + (x % 261000))
    return out


class Serve:
    def __init__(self, binary, args, env, log_path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen(
            [binary, "serve", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
        )
        self.lines = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self.read_until(lambda s: s.startswith("READY"), 300.0)

    def _reader(self):
        try:
            for line in self.proc.stdout:
                self.lines.put(line.rstrip("\n"))
        finally:
            self.lines.put(None)

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, pred, timeout):
        deadline = time.monotonic() + timeout
        seen = []
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(0.01, min(0.1, deadline - time.monotonic())))
            except queue.Empty:
                if self.proc.poll() is not None and self.lines.empty():
                    raise RuntimeError(f"engine exited; recent lines={seen[-5:]!r}")
                continue
            if line is None:
                raise RuntimeError(f"engine EOF; recent lines={seen[-5:]!r}")
            seen.append(line)
            if pred(line):
                return line, seen
        raise RuntimeError(f"timeout waiting for engine line; recent lines={seen[-5:]!r}")

    def gen(self, toks, max_new):
        self.send(f"GEN {max_new} temperature=0 " + ",".join(map(str, toks)))
        _, lines = self.read_until(lambda s: s.startswith("DONE") or s.startswith("ERR"), 600.0)
        resumed = None
        tokens = []
        done = None
        for line in lines:
            if line.startswith("RESUME "):
                resumed = int(line.split()[1])
            elif line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                done = line
            elif line.startswith("ERR"):
                raise RuntimeError(f"engine error: {line}")
        if done is None:
            raise RuntimeError(f"missing DONE line; lines={lines[-5:]!r}")
        return {"done": done, "resumed": resumed, "tokens": tokens}

    def log_size(self):
        return os.path.getsize(self.log_path)

    def wait_log(self, offset, needle, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with open(self.log_path, errors="ignore") as f:
                f.seek(offset)
                if needle in f.read():
                    return
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited while waiting for log {needle!r}")
            time.sleep(0.02)
        raise RuntimeError(f"timeout waiting for log {needle!r}")

    def close(self):
        try:
            self.send("QUIT")
        except Exception:
            pass
        try:
            rc = self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
            rc = self.proc.wait()
        self.log.close()
        return rc


def done_finish(done):
    parts = done.split()
    if len(parts) < 9:
        raise AssertionError(f"malformed DONE line: {done!r}")
    return parts[5], int(parts[1])


def main():
    binary = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else ""
    if not model:
        model = os.environ.get("NCX_TEST_MODEL", "")
    if not model or not os.path.isfile(model):
        print("SKIP: set NCX_TEST_MODEL (or pass the .strata path) to run the model-dependent super-batch test")
        return 77

    base_env = {k: v for k, v in os.environ.items() if not k.startswith("NCX_")}
    base_env.update(
        {
            "NCX_KV_OFFLOAD": "1",
            "NCX_KV_TYPE": "q8_0",
            "NCX_IDX_TYPE": "q8_0",
            "NCX_KV_CACHE_TOKENS": "512",
            "NCX_CPU_EXPERTS": "0",
        }
    )
    ref_env = dict(base_env)
    ref_env["NCX_PP_CHUNK"] = "1024"

    p_part = make_ids(0x1101, 2503)
    p_tail = make_ids(0x2202, 5500)
    p_branch = p_tail[:4096] + make_ids(0x3303, 200)
    p_cancel_long = make_ids(0x4404, 7000)
    p_cancel_next = p_cancel_long[:4096] + make_ids(0x5505, 180)
    p_cancel_fresh = make_ids(0x6606, 7000)
    p_small = make_ids(0x7707, 700)

    ref_prompts = {
        "part": p_part,
        "tail": p_tail,
        "branch": p_branch,
        "cancel_next": p_cancel_next,
        "small": p_small,
    }

    with tempfile.TemporaryDirectory(prefix="ncx-super-") as td:
        # 1) Old chunk path reference (super disabled by NCX_PP_CHUNK, no prefix cache).
        ref_cmd = [
            "--model", model, "--ctx", str(CTX), "--tmax", str(TMAX),
            "--prefix-cache", "0", "--park-mib", "0", "--ckpt-every", "0",
        ]
        ref = Serve(binary, ref_cmd, ref_env, os.path.join(td, "ref.err"))
        ref_tokens = {}
        try:
            for name, toks in ref_prompts.items():
                r = ref.gen(toks, GEN)
                if r["resumed"] is not None:
                    raise AssertionError(f"reference {name}: unexpected RESUME {r['resumed']}")
                ref_tokens[name] = r["tokens"]
        finally:
            rc_ref = ref.close()
        if rc_ref != 0:
            raise AssertionError(f"reference server exited {rc_ref}")

        # 2) Super-batch server with checkpoints; no parking so engine state is direct.
        sup_cmd = [
            "--model", model, "--ctx", str(CTX), "--tmax", str(TMAX),
            "--ckpt-every", "4096", "--ckpt-root-min", "0", "--max-ckpts", "8", "--park-mib", "0",
        ]
        sup_log = os.path.join(td, "sup.err")
        sup = Serve(binary, sup_cmd, base_env, sup_log)
        timings = {}
        try:
            # Partial super-batch: span=2503 -> S=3 with a 455-token last chunk.
            r_part = sup.gen(p_part, GEN)
            assert r_part["resumed"] is None and r_part["tokens"] == ref_tokens["part"], r_part

            # S=4 full 4096 batch followed by a 1404-token batch (2 super chunks, last partial).
            r_tail = sup.gen(p_tail, GEN)
            assert r_tail["resumed"] is None and r_tail["tokens"] == ref_tokens["tail"], r_tail

            # Checkpoint restore at 4096 (inside the prompt): diverge after the checkpoint.
            r_branch = sup.gen(p_branch, GEN)
            assert r_branch["resumed"] == 4096, r_branch
            assert r_branch["tokens"] == ref_tokens["branch"], r_branch

            # Cancellation during the 2nd super-batch after the 4096 prefix committed.
            sup.send("GEN 1 temperature=0 " + ",".join(map(str, p_cancel_long)))
            pp_line, pre_lines = sup.read_until(
                lambda s: s.startswith("PP ") and len(s.split()) > 2 and s.split()[1] == "4096", 600.0
            )
            assert not any(s.startswith("RESUME ") for s in pre_lines), pre_lines
            time.sleep(0.2)  # let the second super-batch enter its layer loop
            t_stop = time.monotonic()
            sup.send("STOP")
            done, stop_lines = sup.read_until(lambda s: s.startswith("DONE") or s.startswith("ERR"), 30.0)
            cancel_wait = time.monotonic() - t_stop
            if done.startswith("ERR"):
                raise AssertionError(f"cancel request error: {done}")
            finish, made = done_finish(done)
            assert finish == "stopped" and made == 0, done
            assert cancel_wait < 2.0, f"STOP took {cancel_wait:.3f}s after PP 4096 ({pp_line})"
            timings["cancel_batch2_s"] = cancel_wait

            # Rolled back to 4096: next prompt shares that prefix and matches the fresh reference.
            r_next = sup.gen(p_cancel_next, GEN)
            assert r_next["resumed"] == 4096, r_next
            assert r_next["tokens"] == ref_tokens["cancel_next"], r_next

            # Cancellation during the first super-batch (rollback to pos 0).
            log_off = sup.log_size()
            sup.send("GEN 1 temperature=0 " + ",".join(map(str, p_cancel_fresh)))
            sup.wait_log(log_off, "[super] layer-major", 60.0)
            time.sleep(0.15)
            t_stop = time.monotonic()
            sup.send("STOP")
            done, _ = sup.read_until(lambda s: s.startswith("DONE") or s.startswith("ERR"), 30.0)
            cancel_first_wait = time.monotonic() - t_stop
            if done.startswith("ERR"):
                raise AssertionError(f"cancel request error: {done}")
            finish, made = done_finish(done)
            assert finish == "stopped" and made == 0, done
            assert cancel_first_wait < 2.0, f"first-batch STOP took {cancel_first_wait:.3f}s"
            timings["cancel_batch1_s"] = cancel_first_wait

            # State after the aborted first batch must match a fresh non-super run.
            r_small = sup.gen(p_small, GEN)
            assert r_small["resumed"] is None and r_small["tokens"] == ref_tokens["small"], r_small
        finally:
            rc_sup = sup.close()
        if rc_sup != 0:
            raise AssertionError(f"super server exited {rc_sup}")

        with open(sup_log, errors="ignore") as f:
            log_text = f.read()
        s4 = log_text.count("[super] layer-major 4 x 1024 tokens")
        s3 = log_text.count("[super] layer-major 3 x 1024 tokens")
        freed = log_text.count("[super] freed, restored")
        if s4 < 3 or s3 < 1 or freed < 4:
            raise AssertionError(f"super log counts s4={s4} s3={s3} freed={freed}")

        print(
            "PASS ncx super-batch: s4=%d s3=%d freed=%d cancel_batch2=%.3fs cancel_batch1=%.3fs"
            % (s4, s3, freed, timings["cancel_batch2_s"], timings["cancel_batch1_s"])
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
