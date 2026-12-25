"""Incremental parser for NemoChonk model output and stop-sequence filtering.

The model writes reasoning as `[THINK]...[/THINK]` and tool calls as
`[TOOL_CALLS]NAME[ARGS]{json}` (one tag pair per call, or the accepted array form
`[TOOL_CALLS][{"name": ..., "arguments": {...}}, ...]`).  Events are yielded only
when whole tags / calls are known, so a partial marker is never emitted.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

THINK = "[THINK]"
THINK_END = "[/THINK]"
CALLS = "[TOOL_CALLS]"
ARGS = "[ARGS]"

MAX_NAME_CHARS = 256
MAX_ARGS_CHARS = 4 * 1024 * 1024
MAX_GAP_CHARS = 64

_NAME_STOPS = (ARGS, CALLS, THINK, THINK_END)
_ARRAY_OPEN = re.compile(r"\[\s*\{")
_ARRAY_WAIT = re.compile(r"\[\s+")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text}")
    return value


def _strict_json_loads(text: str) -> Any:
    """RFC 8259 JSON only: reject NaN/Infinity and overflowing numbers."""
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def _partial_at(buf: str, tags: tuple[str, ...]) -> int:
    """Start of a suffix of `buf` that is a proper prefix of one of `tags`, or -1."""
    start = max(0, len(buf) - max(len(t) for t in tags) + 1)
    c = buf.find("[", start)
    while c >= 0:
        tail = buf[c:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return c
        c = buf.find("[", c + 1)
    return -1


def _earliest(buf: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
    best, which = -1, None
    for tag in tags:
        pos = buf.find(tag)
        if pos >= 0 and (best < 0 or pos < best):
            best, which = pos, tag
    return best, which


def _scan_balanced(s: str, open_ch: str, close_ch: str) -> int:
    """Index past the balanced value at the start of `s`.

    -1 while not closed yet, -2 when `s` does not start with `open_ch`, and -2 for a
    mismatched closing character.
    """
    i = 0
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        return -1
    if s[i] != open_ch:
        return -2
    depth = 0
    in_str = False
    esc = False
    for k in range(i, len(s)):
        ch = s[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return k + 1 if ch == close_ch else -2
    return -1


def _incomplete_escape_tail(s: str) -> int:
    """Characters to hold back at the end of an open JSON string so a `\\uXXXX` escape is not split across chunks."""
    n = len(s)
    start = max(0, n - 5)
    for idx in range(n - 1, start - 1, -1):
        if s[idx] == "\\":
            bs = 0
            j = idx
            while j >= 0 and s[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 1:
                tail = s[idx + 1:]
                if not tail:
                    return 1
                if tail[0] == "u" and len(tail) < 5 and all(c in "0123456789abcdefABCDEF" for c in tail[1:]):
                    return n - idx
            break
    return 0


class OutputParser:
    """Stateful NemoChonk output parser.

    Feed text with `feed(text)` and close with `feed("", final=True)` (or `finish()`).
    Each returned event is one of:
      ("reasoning", text)
      ("content", text)
      ("tool_call", name, canonical_json_arguments)
      ("tool_call_start", name)                   # only when stream_args=True
      ("tool_call_args", json_fragment)           # only when stream_args=True
      ("tool_call_done", name, raw_json)          # only when stream_args=True
      ("tool_call_abort", raw_text)               # only when stream_args=True
    """

    def __init__(self, *, max_args_chars: int = MAX_ARGS_CHARS,
                 tools: Any = None, declared_only: bool = False,
                 stream_args: bool = False):
        self.state = "text"  # text | think | name | args | args_stream | array
        self.buf = ""
        self.name = ""
        self.calls = 0
        self.max_args_chars = max_args_chars
        self.stream_args = bool(stream_args)
        self._call_text = ""
        self._s_raw = ""
        self._s_depth = 0
        self._s_in_str = False
        self._s_esc = False
        self._s_sent = 0
        self._stream_pos = 0
        self._genuine_calls: list[int] = []
        self.declared_only = bool(declared_only)
        self.schemas: set[str] = set()
        for tool in tools or ():
            if isinstance(tool, str):
                name = tool
            elif isinstance(tool, dict):
                fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                name = fn.get("name")
            else:
                name = None
            if isinstance(name, str) and name:
                self.schemas.add(name)

    def _callable(self, name: str) -> bool:
        if not self.schemas:
            return not self.declared_only
        return name in self.schemas

    @property
    def in_think(self) -> bool:
        return self.state == "think"

    def feed(self, text: str = "", final: bool = False, special: str | None = None) -> list[tuple]:
        """Consume text.  `special` names the tokenizer special literal contained in this feed
        chunk (None for ordinary byte-decoded text), so damaged-call recovery can tell a real
        `[TOOL_CALLS]` control token from the same characters written as plain text in JSON."""
        if text:
            text_start = self._stream_pos
            self._stream_pos += len(text)
            if special == CALLS:
                at = text.find(CALLS)
                while at >= 0:
                    self._genuine_calls.append(text_start + at)
                    at = text.find(CALLS, at + len(CALLS))
            self.buf += text
        out: list[tuple] = []
        while self._step(out, final):
            pass
        if final:
            self._flush(out)
        return [ev for ev in out if ev[0] != "content" or ev[1]]

    def finish(self) -> list[tuple]:
        return self.feed("", final=True)

    def _next_genuine_call_in(self, text: str, text_start: int) -> int:
        """Offset in `text` (whose stream start is `text_start`) of the next genuine [TOOL_CALLS] token, or -1."""
        if not text or not self._genuine_calls:
            return -1
        text_end = text_start + len(text)
        while self._genuine_calls and self._genuine_calls[0] < text_start:
            self._genuine_calls.pop(0)
        for pos in self._genuine_calls:
            if pos >= text_end:
                break
            rel = pos - text_start
            if rel >= 0 and pos + len(CALLS) <= text_end and text.startswith(CALLS, rel):
                return rel
        return -1

    def _next_genuine_call(self) -> int:
        """Offset in `self.buf` of the next genuine special [TOOL_CALLS] token, or -1."""
        return self._next_genuine_call_in(self.buf, self._stream_pos - len(self.buf))

    def _abort_unclosed_args(self, out: list[tuple]) -> bool:
        """Return a damaged call as text; resync on the next genuine special [TOOL_CALLS].

        A plain-text literal `[TOOL_CALLS]` inside the broken JSON string is not a boundary.
        Only tokenizer special tokens recorded by `feed(..., special=CALLS)` restart a call.
        """
        rel = self._next_genuine_call()
        if rel > 0:
            self._call_text += self.buf[:rel]
            self.buf = self.buf[rel:]
            self._abort(out)
            return True
        self._call_text += self.buf
        self.buf = ""
        self._abort(out)
        return False

    @staticmethod
    def _hold_or_pass(buf_holder: "OutputParser", tags: tuple[str, ...], kind: str,
                      out: list[tuple], final: bool) -> bool:
        hold = -1 if final else _partial_at(buf_holder.buf, tags)
        end = len(buf_holder.buf) if hold < 0 else hold
        if end:
            out.append((kind, buf_holder.buf[:end]))
            buf_holder.buf = buf_holder.buf[end:]
        return False

    def _step(self, out: list[tuple], final: bool) -> bool:
        state = self.state
        if state == "text":
            i, tag = _earliest(self.buf, (THINK, CALLS))
            if tag is None:
                stray = self.buf.find(THINK_END)
                if stray >= 0:
                    if stray:
                        out.append(("content", self.buf[:stray]))
                    self.buf = self.buf[stray + len(THINK_END):]
                    return True
                return self._hold_or_pass(self, (THINK, CALLS, THINK_END), "content", out, final)
            stray = self.buf.find(THINK_END)
            if 0 <= stray < i:
                out.append(("content", self.buf[:stray]))
                self.buf = self.buf[stray + len(THINK_END):]
                return True
            if i:
                out.append(("content", self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            if tag == THINK:
                self.state = "think"
            else:
                self.state, self.name, self._call_text = "name", "", CALLS
            return True
        if state == "think":
            i = self.buf.find(THINK_END)
            if i < 0:
                return self._hold_or_pass(self, (THINK_END,), "reasoning", out, final)
            if i:
                out.append(("reasoning", self.buf[:i]))
            self.buf = self.buf[i + len(THINK_END):]
            self.state = "text"
            return True
        if state == "name":
            return self._step_name(out, final)
        if state == "args":
            return self._step_args(out, final)
        if state == "args_stream":
            return self._step_args_stream(out, final)
        if state == "array":
            return self._step_array(out, final)
        return False

    def _abort(self, out: list[tuple]) -> None:
        if self._call_text:
            out.append(("content", self._call_text))
        self._call_text, self.name, self.state = "", "", "text"

    def _step_name(self, out: list[tuple], final: bool) -> bool:
        stripped = self.buf.lstrip()
        if not self.name and stripped.startswith("["):
            if _ARRAY_OPEN.match(stripped):
                self.state = "array"
                return True
            if (stripped == "[" or _ARRAY_WAIT.fullmatch(stripped)) and not final:
                return False
        i, tag = _earliest(self.buf, _NAME_STOPS)
        if tag is None:
            if len(self.name) + len(self.buf) > MAX_NAME_CHARS:
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
                return False
            if final:
                self._call_text += self.buf
                self.name += self.buf
                self.buf = ""
                self._abort(out)
                return False
            hold = _partial_at(self.buf, _NAME_STOPS)
            end = len(self.buf) if hold < 0 else hold
            self.name += self.buf[:end]
            self._call_text += self.buf[:end]
            self.buf = self.buf[end:]
            return False
        self.name += self.buf[:i]
        self._call_text += self.buf[:i]
        self.buf = self.buf[i + len(tag):]
        if tag == ARGS:
            if not self.name.strip() or len(self.name) > MAX_NAME_CHARS or any(c in self.name for c in "<>\n"):
                self._call_text += tag
                self._abort(out)
                return True
            self._call_text += tag
            self.state = "args"
            return True
        # Another structural tag before [ARGS]: not a call; that tag is read again as text.
        self.buf = tag + self.buf
        self._abort(out)
        return True

    def _reset_stream(self) -> None:
        self._s_raw, self._s_depth, self._s_in_str, self._s_esc, self._s_sent = "", 0, False, False, 0

    def _step_args(self, out: list[tuple], final: bool) -> bool:
        if self.stream_args and self._callable(self.name.strip()):
            ws = 0
            while ws < len(self.buf) and self.buf[ws].isspace():
                ws += 1
            if ws < len(self.buf) and self.buf[ws] == "{":
                j = ws + 1
                while j < len(self.buf) and self.buf[j].isspace():
                    j += 1
                if j >= len(self.buf):
                    if not final:
                        return False
                elif self.buf[j] == '"':
                    # #10532: `[ARGS]{"...` begins a non-empty JSON object: announce the call and stream its JSON arguments incrementally.
                    self._call_text += self.buf[:ws]
                    self.buf = self.buf[ws:]
                    self._reset_stream()
                    self.state = "args_stream"
                    out.append(("tool_call_start", self.name.strip()))
                    return True
        end = _scan_balanced(self.buf, "{", "}")
        if end == -2:
            stripped = self.buf.lstrip()
            nxt, _tag = _earliest(stripped, (CALLS, THINK, THINK_END))
            if not final and nxt < 0 and any(t.startswith(stripped) for t in (CALLS, THINK, THINK_END)):
                return False
            if not stripped or nxt == 0:
                if not stripped and not final and len(self.buf) <= MAX_GAP_CHARS:
                    return False
                consumed = self.buf[:len(self.buf) - len(stripped)]
                self.buf = stripped
                self._emit(out, "{}", consumed)
                return True
            self._call_text += self.buf[:len(self.buf) - len(stripped)]
            self.buf = stripped
            self._abort(out)
            return True
        if end == -1:
            if not self.buf.strip():
                if final or len(self.buf) > MAX_GAP_CHARS:
                    consumed = self.buf
                    self.buf = ""
                    self._emit(out, "{}", consumed)
                    return True
                return False
            if len(self.buf) > self.max_args_chars or final:
                return self._abort_unclosed_args(out)
            return False
        raw_full, self.buf = self.buf[:end], self.buf[end:]
        raw = raw_full.strip()
        try:
            obj = _strict_json_loads(raw)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            self._call_text += raw
            self._abort(out)
            return True
        self._emit(out, json.dumps(obj, ensure_ascii=False, allow_nan=False), raw_full)
        return True

    def _step_args_stream(self, out: list[tuple], final: bool) -> bool:
        buf = self.buf
        for k, c in enumerate(buf):
            if self._s_in_str:
                if self._s_esc:
                    self._s_esc = False
                elif c == "\\":
                    self._s_esc = True
                elif c == '"':
                    self._s_in_str = False
            elif c == '"':
                self._s_in_str = True
            elif c in "{[":
                self._s_depth += 1
            elif c in "}]":
                self._s_depth -= 1
                if self._s_depth == 0:
                    self._s_raw += buf[:k + 1]
                    self.buf = buf[k + 1:]
                    raw = self._s_raw
                    ok = False
                    if c == "}":
                        try:
                            ok = isinstance(_strict_json_loads(raw), dict)
                        except ValueError:
                            ok = False
                    name = self.name.strip()
                    if ok:
                        tail = raw[self._s_sent:]
                        if tail:
                            out.append(("tool_call_args", tail))
                        out.append(("tool_call_done", name, raw))
                        self.calls += 1
                    else:
                        out.append(("tool_call_abort", self._call_text + raw))
                    self._reset_stream()
                    self.state, self.name, self._call_text = "text", "", ""
                    return True
        self._s_raw += buf
        self.buf = ""
        if len(self._s_raw) > self.max_args_chars or final:
            rel = self._next_genuine_call_in(self._s_raw, self._stream_pos - len(self._s_raw))
            if rel > 0:
                out.append(("tool_call_abort", self._call_text + self._s_raw[:rel]))
                self.buf = self._s_raw[rel:]
                self._reset_stream()
                self.state, self.name, self._call_text = "text", "", ""
                return True
            out.append(("tool_call_abort", self._call_text + self._s_raw))
            self._reset_stream()
            self.state, self.name, self._call_text = "text", "", ""
            return False
        hold = _incomplete_escape_tail(self._s_raw) if self._s_in_str else 0
        safe_end = len(self._s_raw) - hold
        if safe_end > self._s_sent:
            out.append(("tool_call_args", self._s_raw[self._s_sent:safe_end]))
            self._s_sent = safe_end
        return False

    def _emit(self, out: list[tuple], args_json: str, raw_text: str = "") -> None:
        name = self.name.strip()
        if not self._callable(name):
            out.append(("content", self._call_text + raw_text))
            self.state, self.name, self._call_text = "text", "", ""
            return
        out.append(("tool_call", name, args_json))
        self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""

    def _step_array(self, out: list[tuple], final: bool) -> bool:
        end = _scan_balanced(self.buf, "[", "]")
        if end == -2 or (end == -1 and final):
            self._call_text += self.buf
            self.buf = ""
            self._abort(out)
            return False
        if end == -1:
            if len(self.buf) > self.max_args_chars:
                self._call_text += self.buf
                self.buf = ""
                self._abort(out)
            return False
        raw, self.buf = self.buf[:end].strip(), self.buf[end:]
        try:
            items = _strict_json_loads(raw)
        except ValueError:
            items = None
        valid = (
            isinstance(items, list)
            and bool(items)
            and all(
                isinstance(x, dict)
                and isinstance(x.get("name"), str)
                and isinstance(x.get("arguments", {}), (dict, str))
                for x in items
            )
        )
        if not valid:
            self._call_text += raw
            self._abort(out)
            return True
        for item in items:
            name = item["name"].strip()
            raw_args = item.get("arguments", {})
            args = raw_args
            if isinstance(args, str):
                try:
                    args = _strict_json_loads(args)
                except ValueError:
                    args = None
            if (
                not isinstance(args, dict)
                or not name
                or len(name) > MAX_NAME_CHARS
                or any(c in name for c in "<>\n")
                or not self._callable(name)
            ):
                shown = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                out.append(("content", CALLS + item["name"] + ARGS + shown))
                continue
            out.append(("tool_call", name, json.dumps(args, ensure_ascii=False, allow_nan=False)))
            self.calls += 1
        self.state, self.name, self._call_text = "text", "", ""
        return True

    def _flush(self, out: list[tuple]) -> None:
        if self.buf:
            kind = "reasoning" if self.state == "think" else "content"
            out.append((kind, self.buf))
            self.buf = ""
        self.state = "text" if self.state != "think" else "think"


class StopFilter:
    """Cut generated content at the first stop string without leaking a partial match."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if isinstance(s, str) and s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buf = ""
        self.hit: str | None = None

    def feed(self, text: str) -> str:
        if self.hit is not None or not text:
            return ""
        if not self.stops:
            return text
        data = self.buf + text
        earliest = -1
        hit_stop: str | None = None
        for stop in self.stops:
            pos = data.find(stop)
            if pos >= 0 and (earliest < 0 or pos < earliest):
                earliest = pos
                hit_stop = stop
        if earliest >= 0:
            self.hit = hit_stop
            self.buf = ""
            return data[:earliest]
        hold = 0
        for length in range(min(len(data), self.max_len - 1), 0, -1):
            suffix = data[-length:]
            if any(stop.startswith(suffix) for stop in self.stops):
                hold = length
                break
        if hold:
            self.buf = data[-hold:]
            return data[:-hold]
        self.buf = ""
        return data

    def flush(self) -> str:
        if self.hit is not None:
            self.buf = ""
            return ""
        out = self.buf
        self.buf = ""
        return out
