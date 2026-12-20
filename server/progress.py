"""Console progress lines in the style of Strata's headless server."""
from __future__ import annotations

import time
from typing import Callable

RATE_MIN_SPAN_S = 0.25


class ProgressReporter:
    """Prints prefill/decode progress and a final done line for one request.

    Mirrors the headless Strata console: a line at most once per second while
    the prompt is read or the reply is generated, then one `[strata] done:` line
    with tokens, speed, finish reason and prefill statistics.
    """

    def __init__(
        self,
        log: Callable[[str], None],
        *,
        prompt_tokens: int,
        max_tokens: int,
        request_id: str,
        every: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._log = log
        self._clock = clock
        self._every = float(every)
        self.started = self._clock()
        self._last_log = self.started
        self.prompt_tokens = int(prompt_tokens)
        self.max_tokens = int(max_tokens)
        self.request_id = request_id
        self.phase = "reading the prompt"
        self.generated = 0
        self.first_token_at: float | None = None
        self._prompt_done = 0
        self._prompt_total = self.prompt_tokens
        self._prefill_tps: float | None = None

    def note_prefill(self, done: int, total: int, tok_s: float | None) -> None:
        """Progress of the prompt read (`PP` line from ncx serve)."""
        self._prompt_done = int(done)
        if total:
            self._prompt_total = int(total)
        if tok_s is not None:
            self._prefill_tps = float(tok_s)
        if self.first_token_at is None:
            self._maybe_log(self._clock())

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def note_token(self, in_think: bool) -> None:
        """One generated token arrived; the first one starts the answer clock."""
        now = self._clock()
        if self.first_token_at is None:
            self.first_token_at = now
            if self.phase == "reading the prompt":
                self.phase = "thinking" if in_think else "answering"
        self.generated += 1
        self._maybe_log(now)

    def _maybe_log(self, now: float) -> None:
        if now - self._last_log < self._every:
            return
        self._last_log = now
        elapsed = now - self.started
        if self.first_token_at is None:
            done = self._prompt_done
            total = self._prompt_total if self._prompt_total else self.prompt_tokens
            line = f"[strata] reading the prompt: {done:,} of {total:,} tokens, {elapsed:.0f} s so far"
            if self._prefill_tps is not None:
                line += f" ({self._prefill_tps:.1f} tok/s)"
        else:
            span = now - self.first_token_at
            rate = self.generated / max(RATE_MIN_SPAN_S, span)
            line = (
                f"[strata] {self.phase}: {self.generated} of max {self.max_tokens} tokens, "
                f"{rate:.1f} tok/s, {elapsed:.0f} s"
            )
        self._log(line)

    def finish(self, info, finish_reason: str) -> None:
        """The final done line; `info` carries the engine's timing figures."""
        now = self._clock()
        elapsed = now - self.started
        rate: float | None = None
        if info.completion_tokens >= 2 and info.tg_ms > 0:
            rate = info.completion_tokens / (info.tg_ms / 1000.0)
        elif self.generated and self.first_token_at is not None:
            span = now - self.first_token_at
            if span >= RATE_MIN_SPAN_S:
                rate = self.generated / span
        rate_txt = f"{rate:.1f} tok/s" if rate is not None else "no speed"
        fresh = max(0, info.prompt_tokens - info.reused)
        if fresh > 0 and info.pp_ms > 0:
            prefill = (
                f", prompt {info.prompt_tokens} tokens (cached {info.reused}, "
                f"prefill {fresh / (info.pp_ms / 1000.0):.1f} tok/s in {info.pp_ms / 1000.0:.1f} s)"
            )
        else:
            prefill = f", prompt {info.prompt_tokens} tokens (cached {info.reused})"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self._log(
            f"[strata] done: {info.completion_tokens} tokens in {elapsed:.0f} s ({rate_txt}) "
            f"({finish_reason}){prefill} [request {self.request_id}, {stamp}]"
        )
