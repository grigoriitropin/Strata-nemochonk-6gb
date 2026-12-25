"""Turn engine token events into OpenAI deltas: reasoning, content and tool calls."""
from __future__ import annotations

import contextlib
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from .engine import NcxServeEngine
from .output import OutputParser, StopFilter
from .progress import ProgressReporter
from .tokenizer import Tokenizer

BUFFER_KEEPALIVE_S = 5.0


@dataclass
class CompletionInfo:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    reused: int
    pp_ms: float
    tg_ms: float


class _CombinedCancel:
    """An event view that is set when the client leaves or a stop string hits."""

    def __init__(self, *events: threading.Event | None):
        self._events = [event for event in events if event is not None]

    def is_set(self) -> bool:
        return any(event.is_set() for event in self._events)


def run_completion(
    engine: NcxServeEngine,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    max_new: int,
    sampling: dict[str, Any],
    stops: list[str],
    progress_log: Callable[[str], None] | None = None,
    request_id: str = "",
    cancel_event: threading.Event | None = None,
    tools: list[dict] | None = None,
    declared_only: bool = False,
    stream_tools: bool = False,
    raw_ids: list[int] | None = None,
) -> Iterator[tuple]:
    """Yield ("reasoning"|"content", text), ("tool_call", index, id, name, args),
    ("tool_call_start", index, id, name), ("tool_call_args", index, fragment),
    ("tool_call_done", index, id, name, args), ("ping", progress) and finally
    ("finish", CompletionInfo).

    When `raw_ids` is passed, every generated token id is appended to it before any
    detokenization or output parsing, for malformed-call diagnostics.
    """
    parser = OutputParser(tools=tools, declared_only=declared_only, stream_args=stream_tools)
    stop_filter = StopFilter(stops)
    detok = tokenizer.detokenizer()
    eos_id = tokenizer.ids.get("</s>")
    engine_stop = threading.Event()
    stop_hit = False
    tool_calls_count = 0
    next_tool_index = 0
    open_tool: tuple[int, str, str] | None = None
    reasoning_tokens = 0
    reporter = (
        ProgressReporter(
            progress_log,
            prompt_tokens=len(prompt_ids),
            max_tokens=max_new,
            request_id=request_id,
        )
        if progress_log is not None
        else None
    )

    def convert(events: list[tuple]) -> list[tuple]:
        nonlocal tool_calls_count, next_tool_index, open_tool
        out: list[tuple] = []
        for event in events:
            if stop_filter.hit is not None:
                break
            kind = event[0]
            if kind == "reasoning":
                held = stop_filter.flush()
                if held:
                    out.append(("content", held))
                if event[1]:
                    out.append(("reasoning", event[1]))
            elif kind == "content":
                safe = stop_filter.feed(event[1])
                if safe:
                    out.append(("content", safe))
                if stop_filter.hit is not None:
                    break
            elif kind == "tool_call_start":
                held = stop_filter.flush()
                if held:
                    out.append(("content", held))
                name = event[1]
                call_id = f"call_{uuid.uuid4().hex[:24]}"
                index = next_tool_index
                next_tool_index += 1
                open_tool = (index, call_id, name)
                out.append(("tool_call_start", index, call_id, name))
            elif kind == "tool_call_args":
                if open_tool is not None and event[1]:
                    out.append(("tool_call_args", open_tool[0], event[1]))
            elif kind == "tool_call_done":
                if open_tool is not None:
                    index, call_id, name = open_tool
                    open_tool = None
                    tool_calls_count += 1
                    out.append(("tool_call_done", index, call_id, name, event[2]))
            elif kind == "tool_call_abort":
                open_tool = None
            elif kind == "tool_call":
                held = stop_filter.flush()
                if held:
                    out.append(("content", held))
                name, arguments = event[1], event[2]
                call_id = f"call_{uuid.uuid4().hex[:24]}"
                index = next_tool_index
                next_tool_index += 1
                tool_calls_count += 1
                out.append(("tool_call", index, call_id, name, arguments))
        return out

    combined_cancel = (
        _CombinedCancel(cancel_event, engine_stop)
        if cancel_event is not None
        else engine_stop
    )
    engine_beat = float(getattr(engine, "queue_beat_s", BUFFER_KEEPALIVE_S))
    keepalive_s = min(BUFFER_KEEPALIVE_S, engine_beat) if engine_beat > 0 else BUFFER_KEEPALIVE_S
    last_emit = time.monotonic()
    stream = engine.generate(prompt_ids, max_new, sampling, cancel_event=combined_cancel)
    with contextlib.closing(stream):
        for item in stream:
            kind = item[0]
            if kind == "ping":
                yield ("ping", item[1])
                last_emit = time.monotonic()
                continue
            if kind == "token":
                if stop_hit:
                    continue
                tid = int(item[1])
                if raw_ids is not None:
                    raw_ids.append(tid)
                if eos_id is not None and tid == eos_id:
                    if reporter is not None:
                        reporter.note_token(parser.in_think)
                    continue
                was_thinking = parser.in_think
                if was_thinking:
                    reasoning_tokens += 1
                text = detok.feed(tid)
                emitted = False
                if text:
                    special = (
                        tokenizer.special_token_text(tid)
                        if hasattr(tokenizer, "special_token_text")
                        else None
                    )
                    events = parser.feed(text, special=special)
                    if reporter is not None:
                        for event in events:
                            if event[0] == "reasoning":
                                reporter.set_phase("thinking")
                            elif event[0] == "content":
                                reporter.set_phase("answering")
                            elif event[0] in ("tool_call", "tool_call_start"):
                                reporter.set_phase(f"writing a tool call: {event[1]}")
                        if parser.state == "args" and parser.name.strip():
                            reporter.set_phase(f"writing a tool call: {parser.name.strip()}")
                    for delta in convert(events):
                        yield delta
                        emitted = True
                        last_emit = time.monotonic()
                    if reporter is not None:
                        reporter.note_token(parser.in_think)
                    if stop_filter.hit is not None:
                        stop_hit = True
                        engine_stop.set()
                elif reporter is not None:
                    reporter.note_token(parser.in_think)
                if not emitted and not stop_hit and (time.monotonic() - last_emit) >= keepalive_s:
                    yield ("ping", None)
                    last_emit = time.monotonic()
                continue
            if kind == "progress":
                progress = item[1]
                if reporter is not None:
                    reporter.note_prefill(
                        progress.get("done", 0),
                        progress.get("total", 0),
                        progress.get("tok_s"),
                    )
                yield ("ping", progress)
                last_emit = time.monotonic()
                continue
            if kind in ("resume", "done"):
                if kind == "resume":
                    continue
                raw = item[1]
                if not stop_hit:
                    tail = detok.finish()
                    if tail:
                        events = parser.feed(tail)
                        for delta in convert(events):
                            yield delta
                        if stop_filter.hit is not None:
                            stop_hit = True
                    if not stop_hit:
                        events = parser.finish()
                        for delta in convert(events):
                            yield delta
                        if stop_filter.hit is not None:
                            stop_hit = True
                    if not stop_hit:
                        held = stop_filter.flush()
                        if held:
                            yield ("content", held)
                engine_finish = raw.get("finish")
                if engine_finish not in ("stop", "length", "stopped"):
                    raise RuntimeError(f"engine finished with an unsupported reason: {engine_finish!r}")
                if engine_finish == "length" and not stop_hit:
                    finish_reason = "length"
                else:
                    finish_reason = "stop"
                if tool_calls_count and finish_reason == "stop":
                    finish_reason = "tool_calls"
                prompt_tokens = int(raw.get("prompt_tokens") or len(prompt_ids))
                completion_tokens = max(0, int(raw.get("made") or 0))
                info = CompletionInfo(
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    reasoning_tokens=reasoning_tokens,
                    reused=int(raw.get("reused") or 0),
                    pp_ms=float(raw.get("pp_ms") or 0.0),
                    tg_ms=float(raw.get("tg_ms") or 0.0),
                )
                if reporter is not None:
                    reporter.finish(info, finish_reason)
                yield ("finish", info)
                return
            raise RuntimeError(f"unknown engine event: {kind!r}")
    raise RuntimeError("the engine stream ended without a DONE line")
