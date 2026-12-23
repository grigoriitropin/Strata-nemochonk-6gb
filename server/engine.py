"""Supervises one `ncx serve` child process and speaks its line protocol."""
from __future__ import annotations

import collections
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

_EOF = object()
DRAIN_TIMEOUT_S = 120.0
STOP_WAIT_S = 10.0
QUEUE_BEAT_S = float(os.environ.get("STRATA_QUEUE_BEAT_S", "10"))
if QUEUE_BEAT_S <= 0:
    QUEUE_BEAT_S = 10.0


class EngineError(RuntimeError):
    """Base error for the resident `ncx serve` process."""


class EngineStartupError(EngineError):
    """The engine could not start or never printed READY."""


class EngineDied(EngineError):
    """The engine process exited or the protocol pipe broke."""


class EngineRequestCancelled(EngineError):
    """The caller cancelled while waiting for the engine to become ready."""


class EngineRequestError(EngineError):
    """The engine answered a GEN line with `ERR <code> ...`."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class NcxServeEngine:
    """One resident `ncx serve --model PACK.strata ...` process.

    Requests are serialized (the line protocol is one sequence at a time); `generate()`
    yields ("token", id), ("resume", n), ("progress", {...}) and finally ("done", info).
    """

    def __init__(
        self,
        ncx_path: str | Path,
        model_path: str | Path,
        ctx: int,
        *,
        tmax: int | None = None,
        cpu_experts: int | None = None,
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        ready_timeout: float = 1800.0,
        queue_beat_s: float | None = None,
        log: Callable[[str], None] = print,
    ):
        self.ncx_path = Path(ncx_path)
        self.model_path = Path(model_path)
        self.ctx = int(ctx)
        if self.ctx <= 0:
            raise ValueError("ctx must be a positive integer")
        self.tmax = tmax
        self.cpu_experts = cpu_experts
        self.extra_args = list(extra_args or [])
        self.env = dict(env) if env is not None else None
        self.ready_timeout = float(ready_timeout)
        self.queue_beat_s = float(QUEUE_BEAT_S if queue_beat_s is None else queue_beat_s)
        if self.queue_beat_s <= 0:
            raise ValueError("queue_beat_s must be positive")
        self._log = log

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._turn_cond = threading.Condition()
        self._turn_waiters: collections.deque[object] = collections.deque()
        self._turn_busy = False
        self._state_lock = threading.Lock()
        self._state = "not_started"
        self._closing = False
        self._ready = threading.Event()
        self._startup_error: EngineStartupError | None = None
        self._info: dict[str, str] = {}
        self._max_ctx: int | None = None
        self._can_stop = False
        self._lines: queue.Queue[Any] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def info(self) -> dict[str, str]:
        return dict(self._info)

    @property
    def max_ctx(self) -> int:
        return int(self._max_ctx if self._max_ctx is not None else self.ctx)

    @property
    def can_stop(self) -> bool:
        return self._can_stop

    def alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None and not self._closing

    def _set_state(self, state: str) -> None:
        with self._state_lock:
            self._state = state

    def stderr_tail(self) -> str:
        with self._state_lock:
            lines = list(self._stderr_tail)
        return "\n".join(lines)

    @property
    def failure(self) -> str | None:
        return str(self._startup_error) if self._startup_error is not None else None

    def _death_note(self) -> str:
        proc = self._proc
        rc = proc.poll() if proc is not None else None
        parts = ["the ncx engine process is not running"]
        if rc is not None:
            parts.append(f"(exit code {rc})")
        tail = self.stderr_tail()
        if tail:
            parts.append("; last stderr: " + tail[-1200:])
        return " ".join(parts)

    # ------------------------------------------------------------------ start
    def _build_args(self) -> list[str]:
        args = [
            str(self.ncx_path),
            "serve",
            "--model",
            str(self.model_path),
            "--ctx",
            str(self.ctx),
        ]
        if self.tmax is not None:
            args.extend(["--tmax", str(int(self.tmax))])
        if self.cpu_experts is not None:
            args.extend(["--cpu-experts", str(int(self.cpu_experts))])
        args.extend(self.extra_args)
        return args

    def start(self) -> None:
        with self._start_lock:
            if self._proc is not None:
                return
            if self._closing:
                raise EngineStartupError("the engine is shutting down")
            if not self.ncx_path.is_file():
                raise EngineStartupError(f"ncx executable not found: {self.ncx_path}")
            if not self.model_path.is_file():
                raise EngineStartupError(f"model file not found: {self.model_path}")
            args = self._build_args()
            self._ready.clear()
            self._startup_error = None
            self._info = {}
            self._max_ctx = None
            self._can_stop = False
            self._stderr_tail.clear()
            self._lines = queue.Queue()
            self._set_state("starting")
            self._log(f"[strata-openai] starting engine: {' '.join(args)}")
            try:
                proc = subprocess.Popen(
                    args,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=self.env,
                )
            except OSError as exc:
                self._startup_error = EngineStartupError(f"cannot start {self.ncx_path}: {exc}")
                self._set_state("failed")
                self._ready.set()
                raise self._startup_error from exc
            self._proc = proc
            self._stdout_thread = threading.Thread(
                target=self._stdout_loop, args=(proc,), name="ncx-stdout", daemon=True
            )
            self._stderr_thread = threading.Thread(
                target=self._stderr_loop, args=(proc,), name="ncx-stderr", daemon=True
            )
            self._stdout_thread.start()
            self._stderr_thread.start()

    def _parse_info_line(self, line: str) -> None:
        fields: dict[str, str] = {}
        for token in line.split()[1:]:
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value
        self._info = fields

    def _stdout_loop(self, proc: subprocess.Popen[str]) -> None:
        ready_seen = False
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if not ready_seen:
                    if line.startswith("INFO "):
                        self._parse_info_line(line)
                        continue
                    if line.startswith("READY "):
                        parts = line.split()
                        try:
                            max_ctx = int(parts[1])
                        except (IndexError, ValueError):
                            self._startup_error = EngineStartupError(
                                f"the engine printed a malformed READY line: {line[:200]!r}"
                            )
                            self._set_state("failed")
                            self._ready.set()
                            continue
                        if max_ctx <= 0:
                            self._startup_error = EngineStartupError(
                                f"the engine reported an invalid context size: {max_ctx}"
                            )
                            self._set_state("failed")
                            self._ready.set()
                            continue
                        self._max_ctx = max_ctx
                        self._can_stop = "stop" in parts[2:]
                        ready_seen = True
                        self._set_state("ready")
                        self._log(
                            f"[strata-openai] engine ready: max_ctx={max_ctx} "
                            f"stop={'yes' if self._can_stop else 'no'} vocab={self._info.get('vocab', '?')}"
                        )
                        self._ready.set()
                        continue
                    if line.startswith("ERR"):
                        self._startup_error = EngineStartupError(
                            f"the engine refused startup: {line[4:].strip()}"
                        )
                        self._set_state("failed")
                        self._ready.set()
                        continue
                    self._log(f"[strata-openai] engine stdout before READY: {line[:200]}")
                    continue
                self._lines.put(line)
        except Exception as exc:  # noqa: BLE001 - surface reader failure to waiting request threads
            if not self._closing:
                self._log(f"[strata-openai] engine stdout reader failed: {type(exc).__name__}: {exc}")
                if not ready_seen:
                    self._startup_error = EngineStartupError(
                        f"failed reading engine stdout: {type(exc).__name__}: {exc}"
                    )
        finally:
            try:
                rc = proc.wait()
            except Exception as exc:  # noqa: BLE001
                rc = None
                if not self._closing:
                    self._log(f"[strata-openai] wait for engine failed: {exc}")
            if not ready_seen:
                if self._startup_error is None:
                    self._startup_error = EngineStartupError(
                        f"the engine exited before READY (exit code {rc}): {self.stderr_tail()[-800:]}"
                    )
                self._set_state("failed")
                self._ready.set()
            else:
                if not self._closing:
                    self._log(f"[strata-openai] engine exited (code {rc}): {self.stderr_tail()[-800:]}")
                    with self._state_lock:
                        self._state = "exited" if rc == 0 else "failed"
            self._lines.put(_EOF)

    def _stderr_loop(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                with self._state_lock:
                    self._stderr_tail.append(line)
                self._log(f"[ncx] {line}")
        except Exception as exc:  # noqa: BLE001
            if not self._closing:
                self._log(f"[strata-openai] engine stderr reader failed: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ ready / send
    def wait_ready(
        self,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        self.start()
        wait_s = self.ready_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + wait_s
        while not self._ready.is_set():
            if cancel_event is not None and cancel_event.is_set():
                raise EngineRequestCancelled("request cancelled while waiting for the engine")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineStartupError(f"the engine did not print READY within {wait_s:.0f} s")
            self._ready.wait(min(0.2, remaining))
        if self._startup_error is not None:
            raise self._startup_error
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise EngineDied(self._death_note())
        return self.max_ctx

    def _send(self, line: str) -> None:
        proc = self._proc
        if proc is None:
            raise EngineDied("the engine was never started")
        if proc.stdin is None:
            raise EngineDied("the engine stdin pipe is unavailable")
        if proc.poll() is not None:
            raise EngineDied(self._death_note())
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineDied(f"cannot write to the engine: {exc}; {self._death_note()}") from exc

    @staticmethod
    def _sampling_keys(sampling: dict[str, Any]) -> list[str]:
        keys: list[str] = []
        temperature = sampling.get("temperature")
        if temperature is not None and float(temperature) > 0.0:
            keys.append(f"temperature={float(temperature)!r}")
        top_p = sampling.get("top_p")
        if top_p is not None and float(top_p) < 1.0:
            keys.append(f"top_p={float(top_p)!r}")
        top_k = sampling.get("top_k")
        if top_k is not None and int(top_k) > 0:
            keys.append(f"top_k={int(top_k)}")
        min_p = sampling.get("min_p")
        if min_p is not None:
            keys.append(f"min_p={float(min_p)!r}")
        seed = sampling.get("seed")
        if seed is not None and int(seed) > 0:
            keys.append(f"seed={int(seed)}")
        return keys

    @staticmethod
    def _parse_done(line: str) -> dict[str, Any]:
        parts = line.split()
        if len(parts) < 9:
            raise EngineError(f"malformed DONE line from engine: {line[:200]!r}")
        try:
            info: dict[str, Any] = {
                "made": int(parts[1]),
                "prompt_tokens": int(parts[2]),
                "pp_ms": float(parts[3]),
                "tg_ms": float(parts[4]),
                "finish": parts[5],
                "reused": int(parts[6]),
                "hits": int(parts[7]),
                "lookups": int(parts[8]),
            }
        except ValueError as exc:
            raise EngineError(f"malformed DONE line from engine: {line[:200]!r}") from exc
        if len(parts) > 9:
            info["extra"] = parts[9:]
        return info

    # ------------------------------------------------------------------ generate
    def generate(
        self,
        token_ids: list[int],
        max_new: int,
        sampling: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[tuple[str, Any]]:
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        if max_new < 0:
            raise ValueError("max_new must not be negative")
        sampling = dict(sampling or {})
        return self._generate(token_ids, int(max_new), sampling, cancel_event)

    def _remove_turn_waiter(self, waiter: object) -> None:
        with self._turn_cond:
            try:
                self._turn_waiters.remove(waiter)
            except ValueError:
                return
            self._turn_cond.notify_all()

    def _release_turn(self) -> None:
        with self._turn_cond:
            self._turn_busy = False
            self._turn_cond.notify_all()

    def _generate(
        self,
        token_ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        cancel_event: threading.Event | None,
    ) -> Iterator[tuple[str, Any]]:
        self.wait_ready(cancel_event=cancel_event)
        waiter = object()
        with self._turn_cond:
            if cancel_event is not None and cancel_event.is_set():
                raise EngineRequestCancelled("request cancelled while waiting for the engine")
            self._turn_waiters.append(waiter)
        turn_acquired = False
        gen_sent = False
        finished = False
        stopped_sent = False
        stop_at: float | None = None
        try:
            next_beat = time.monotonic() + self.queue_beat_s
            while not turn_acquired:
                if cancel_event is not None and cancel_event.is_set():
                    raise EngineRequestCancelled("request cancelled while waiting for the engine")
                with self._turn_cond:
                    if cancel_event is not None and cancel_event.is_set():
                        raise EngineRequestCancelled("request cancelled while waiting for the engine")
                    if (
                        self._turn_waiters
                        and self._turn_waiters[0] is waiter
                        and not self._turn_busy
                    ):
                        self._turn_waiters.popleft()
                        self._turn_busy = True
                        turn_acquired = True
                        break
                    wait_s = min(0.1, max(0.0, next_beat - time.monotonic()))
                    if wait_s > 0:
                        self._turn_cond.wait(wait_s)
                if time.monotonic() >= next_beat:
                    yield ("ping", None)
                    next_beat = time.monotonic() + self.queue_beat_s
            if cancel_event is not None and cancel_event.is_set():
                raise EngineRequestCancelled("request cancelled before generating")
            self.wait_ready(cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                raise EngineRequestCancelled("request cancelled before generating")
            keys = self._sampling_keys(sampling)
            prompt = ",".join(str(int(t)) for t in token_ids)
            head = " ".join(["GEN", str(max_new), *keys])
            self._send(f"{head} {prompt}")
            gen_sent = True
            while True:
                if (
                    cancel_event is not None
                    and cancel_event.is_set()
                    and not stopped_sent
                    and self._can_stop
                ):
                    self._send("STOP")
                    stopped_sent = True
                    stop_at = time.monotonic()
                try:
                    line = self._lines.get(timeout=0.1)
                except queue.Empty:
                    proc = self._proc
                    if proc is not None and proc.poll() is not None and self._lines.empty():
                        raise EngineDied(self._death_note())
                    if (
                        stopped_sent
                        and stop_at is not None
                        and time.monotonic() - stop_at > DRAIN_TIMEOUT_S
                    ):
                        self._kill_process("engine did not answer STOP")
                        raise EngineDied("the engine did not end the request after STOP")
                    continue
                if line is _EOF:
                    raise EngineDied(self._death_note())
                if line.startswith("T "):
                    value = line[2:].strip()
                    try:
                        tid = int(value)
                    except ValueError as exc:
                        raise EngineError(f"malformed token line from engine: {line[:200]!r}") from exc
                    yield ("token", tid)
                    continue
                if line.startswith("DONE"):
                    info = self._parse_done(line)
                    finished = True
                    yield ("done", info)
                    return
                if line.startswith("ERR"):
                    rest = line[4:].strip()
                    if rest:
                        code, _, message = rest.partition(" ")
                        message = message.strip() or code
                    else:
                        code, message = "engine_error", "engine error"
                    finished = True
                    raise EngineRequestError(code, message)
                if line.startswith("RESUME "):
                    parts = line.split()
                    try:
                        reused = int(parts[1])
                    except (IndexError, ValueError) as exc:
                        raise EngineError(f"malformed RESUME line from engine: {line[:200]!r}") from exc
                    yield ("resume", reused)
                    continue
                if line.startswith("PP "):
                    parts = line.split()
                    try:
                        progress = {
                            "done": int(parts[1]),
                            "total": int(parts[2]),
                            "ms": float(parts[3]),
                            "tok_s": float(parts[4]),
                        }
                    except (IndexError, ValueError) as exc:
                        raise EngineError(f"malformed PP line from engine: {line[:200]!r}") from exc
                    yield ("progress", progress)
                    continue
                self._log(f"[strata-openai] ignoring unexpected engine line: {line[:200]}")
        finally:
            if not turn_acquired:
                self._remove_turn_waiter(waiter)
            try:
                if gen_sent and not finished:
                    self._stop_and_drain(stopped_sent)
            finally:
                if turn_acquired:
                    self._release_turn()

    def _stop_and_drain(self, stop_already_sent: bool) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            if not stop_already_sent and self._can_stop:
                try:
                    self._send("STOP")
                except EngineDied:
                    pass
            deadline = time.monotonic() + DRAIN_TIMEOUT_S
            while time.monotonic() < deadline:
                try:
                    line = self._lines.get(timeout=0.1)
                except queue.Empty:
                    if proc.poll() is not None and self._lines.empty():
                        return
                    continue
                if line is _EOF:
                    return
                if isinstance(line, str):
                    if line.startswith("DONE"):
                        try:
                            self._parse_done(line)
                        except EngineError as exc:
                            self._log(f"[strata-openai] {exc}")
                        return
                    if line.startswith("ERR"):
                        return
            self._kill_process("engine did not finish STOP drain")
            raise EngineDied("the engine did not end the stopped request in time")

    # ------------------------------------------------------------------ shutdown
    def _kill_process(self, reason: str) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            self._log(f"[strata-openai] stopping engine: {reason}")
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._log("[strata-openai] engine did not exit after kill")
            except OSError as exc:
                self._log(f"[strata-openai] stop engine failed: {exc}")
        self._set_state("failed")

    def close(self) -> None:
        with self._start_lock:
            if self._proc is None:
                return
            self._closing = True
            proc = self._proc
        self._set_state("closing")
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                self._kill_process("shutdown timed out")
            except OSError as exc:
                self._log(f"[strata-openai] waiting for engine shutdown failed: {exc}")
        if self._startup_error is None:
            self._startup_error = EngineStartupError("the engine was stopped")
        self._set_state("closed")
        self._ready.set()
        self._lines.put(_EOF)
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        # Close pipes after reader threads have stopped or timed out.
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
