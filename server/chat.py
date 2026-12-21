"""OpenAI message conversion and NemoChonk chat-template rendering/tokenization.

Uses the pack's own `chat_template.jinja` through Jinja2.  Control-token spellings
inside user/assistant/tool text are marked before rendering and restored as plain
tokenizer spans afterwards, so quoted text cannot inject the model's control tokens.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
TEXT_PART_TYPES = (None, "text", "input_text")
IMAGE_PART_TYPES = ("image_url", "input_image", "image")
EFFORT_MAP = {
    "none": None,
    "off": None,
    "false": None,
    "disabled": None,
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "med": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}
MARK_FIRST = 0xF0E10


class ChatError(ValueError):
    """The chat request cannot be converted or rendered by the model's template."""


def _apply_effort_value(state: dict[str, str | bool], value: Any) -> None:
    if value is None or value == "":
        return
    if value is False:
        state.clear()
        state["enable_thinking"] = False
        return
    key = str(value).strip().lower()
    if key not in EFFORT_MAP:
        raise ChatError(f"unknown reasoning effort {value!r}: use none, low, high or max")
    state["reasoning_effort"] = EFFORT_MAP[key] or "none"


def reasoning_effort(req: dict[str, Any], default: str = "high") -> str | None:
    """Map the request's effort fields the same way the upstream NemoChonk server does.

    `reasoning_effort: false` and falsy `chat_template_kwargs.enable_thinking` disable thinking.
    An absent effort uses `default` (high unless the server config says otherwise).
    """
    kwargs = req.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise ChatError("chat_template_kwargs must be an object")
    state: dict[str, str | bool] = {}
    reasoning = req.get("reasoning")
    reasoning = reasoning if isinstance(reasoning, dict) else {}
    given = req.get("reasoning_effort")
    source = given if given is not None and given != "" else reasoning.get("effort")
    _apply_effort_value(state, source)
    for key, value in kwargs.items():
        if key == "enable_thinking" and not value:
            state = {"enable_thinking": False}
        elif key in ("reasoning_effort", "thinking_mode") and "enable_thinking" not in state:
            _apply_effort_value(state, value)
    if kwargs.get("enable_thinking") is False:
        state = {"enable_thinking": False}
    if state.get("enable_thinking") is False:
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = state.get(key)
        if value is None or value == "":
            continue
        return None if value == "none" else str(value)
    if default is None:
        return None
    key = str(default).strip().lower()
    return EFFORT_MAP[key] if key in EFFORT_MAP else "high"


class _CanonicalArguments(str):
    """History arguments already decoded once and serialized by normalize_openai_messages."""


def arguments_json(value: Any) -> str:
    """Serialize an already-decoded history arguments value once (strict RFC 8259)."""
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ChatError(f"tool call arguments cannot be serialized as JSON: {exc}") from exc


def canonical_arguments(arguments: Any) -> str:
    """Tool-call arguments in the canonical string form stored in history.

    Used by the template renderer directly on raw messages: a JSON string is decoded once
    (a JSON string value such as `"42"` stays a string), None/empty is `{}`.
    """
    if arguments is None or arguments == "":
        return "{}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return arguments_json(arguments)


LENIENT_MAX = 1 << 20


class _Lenient:
    """JSON reader for truncated history arguments and common model slips (upstream-compatible)."""

    _WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
    _ESC = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    _TOKEN = re.compile(r"[^\s,\]}:]+")

    def __init__(self, text: str):
        self.s, self.i = text, 0
        self.cut_ok = False
        self.cut = False

    def peek(self) -> str:
        s, n = self.s, len(self.s)
        while self.i < n and s[self.i] in " \t\r\n":
            self.i += 1
        return s[self.i:self.i + 1]

    def string(self) -> str:
        s, q = self.s, self.s[self.i]
        self.i += 1
        out = []
        while self.i < len(s):
            c = s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = s[self.i:self.i + 1]
                if self.cut_ok and (not e or (
                    e == "u" and len(s) - self.i - 1 < 4 and re.fullmatch(r"[0-9a-fA-F]*", s[self.i + 1:])
                )):
                    self.i = len(s)
                    self.cut = True
                    return "".join(out)
                if e == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", s[self.i + 1:self.i + 5]):
                    out.append(chr(int(s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                    continue
                if e not in self._ESC:
                    raise ValueError("bad escape")
                out.append(self._ESC[e])
            else:
                out.append(c)
            self.i += 1
        if self.cut_ok:
            self.cut = True
            return "".join(out)
        raise ValueError("string not closed")

    def value(self, depth: int = 0):
        if depth > 64:
            raise ValueError("too deep")
        c = self.peek()
        if c == "{":
            return self.obj(depth + 1)
        if c == "[":
            return self.arr(depth + 1)
        if c in ('"', "'"):
            return self.string()
        m = self._TOKEN.match(self.s, self.i)
        if not m:
            raise ValueError("no value")
        self.i = m.end()
        if m.group() in self._WORDS:
            return self._WORDS[m.group()]
        return json.loads(m.group())

    def obj(self, depth: int):
        self.i += 1
        out: dict = {}
        while True:
            c = self.peek()
            if not c or c == "}":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            if c not in ('"', "'"):
                raise ValueError("object member")
            key = self.string()
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value(depth)
            elif self.peek() not in (",", "}", ""):
                raise ValueError("object member")

    def arr(self, depth: int):
        self.i += 1
        out: list = []
        while True:
            c = self.peek()
            if not c or c == "]":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            out.append(self.value(depth))
            if self.peek() not in (",", "]", ""):
                raise ValueError("array element")


def cut_arguments(text: str):
    """Recover complete members of a JSON object cut off at the end of the history text."""
    t = text.strip()
    if not t.startswith("{") or len(t) > LENIENT_MAX:
        return None
    r = _Lenient(t)
    r.cut_ok = True
    r.i = 1
    first = r.peek()
    if first and first not in ('"', "'"):
        return None
    out: dict = {}
    while True:
        c = r.peek()
        if not c or c == "}":
            break
        if c == ",":
            r.i += 1
            continue
        if c not in ('"', "'"):
            break
        try:
            key = r.string()
            if r.cut or r.peek() != ":":
                break
            r.i += 1
            value = r.value()
        except (ValueError, RecursionError):
            break
        if r.cut:
            if isinstance(value, str):
                out[key] = value
            break
        if r.i >= len(t) and not isinstance(value, str):
            break
        out[key] = value
    return out


def declared_parameters(tools: Any, name: Any) -> set[str] | None:
    """Parameter names a request declares for tool `name`, or None when the tool is not declared."""
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
        if isinstance(tool.get("tools"), list):
            found = declared_parameters(tool["tools"], name)
            if found is not None:
                return found
        if isinstance(name, str) and name and (
            fn.get("name") == name
            or (isinstance(fn.get("name"), str) and name.endswith("." + fn["name"]))
        ):
            schema = fn.get("parameters") or fn.get("input_schema")
            props = schema.get("properties") if isinstance(schema, dict) else None
            return set(props) if isinstance(props, dict) else set()
    return None


def tool_arguments(raw: Any, declared: set[str] | None = None) -> Any:
    """A call's history arguments in the value form Mistral renders after [ARGS].

    JSON text is decoded (an object, array, number, string or null is kept as that value);
    a JSON object cut short recovers its complete members (not into {"arguments": ...}, which
    is what taught the model to write nested arguments); other text stays a string.
    The history normalizer serializes the returned value exactly once via `arguments_json()`.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            if declared is None or "arguments" not in declared:
                cut = cut_arguments(raw)
                if cut is not None:
                    return cut
            return raw
    return raw


def _validate_tool(tool: Any, index: int) -> dict:
    if not isinstance(tool, dict):
        raise ChatError(f"tools[{index}] must be an object")
    kind = tool.get("type")
    if "function" in tool:
        if kind is not None and kind != "function":
            raise ChatError(f"tools[{index}]: only function tools are supported, got type {kind!r}")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ChatError(f"tools[{index}].function must be an object")
    else:
        if kind is not None and kind != "function":
            raise ChatError(f"tools[{index}]: only function tools are supported, got type {kind!r}")
        fn = tool
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ChatError(f"tools[{index}] has no non-empty function name")
    description = fn.get("description")
    if description is not None and not isinstance(description, str):
        raise ChatError(f"tools[{index}].description must be a string")
    parameters = fn.get("parameters")
    if parameters is not None and not isinstance(parameters, dict):
        raise ChatError(f"tools[{index}].parameters must be a JSON schema object")
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description or "",
            "parameters": parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}},
        },
    }


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict]) -> list[dict]:
    """Return the same tool set in the order first seen, keeping the prompt prefix cacheable.

    Clients can list the same MCP tools in a different order after a reconnect; one swap moves
    the tools block and invalidates the shared conversation prefix.  Duplicates and singletons
    are left untouched.
    """
    if len(tools) < 2:
        return tools
    names = [t["function"]["name"] for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {name: index for index, name in enumerate(order)}
    return sorted(tools, key=lambda tool: pos[tool["function"]["name"]])


def normalize_openai_tools(tools: Any) -> list[dict] | None:
    """Validate OpenAI `tools` and return the canonical wrapped form (None for no tools)."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ChatError("tools must be a list of tool objects")
    if not tools:
        return None
    return _stable_tool_order([_validate_tool(tool, i) for i, tool in enumerate(tools)])


def canonical_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    return [_validate_tool(tool, i) for i, tool in enumerate(tools)]


_REFUSAL = re.compile(
    r"NoSuchTool|rejected before execution|unavailable tool|unknown tool|no such tool|"
    r"tool '?[\w.:-]+'? (?:does not exist|is not available|not found)",
    re.IGNORECASE,
)


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return ""


def _history_call_names(messages: Any) -> list[str]:
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except ValueError:
            return []
    if not isinstance(messages, list):
        return []
    calls: list[tuple[Any, Any]] = []
    results: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                results[call_id] = _result_text(content)
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    use_id = block.get("tool_use_id")
                    if isinstance(use_id, str):
                        results[use_id] = _result_text(block.get("content"))
        if role != "assistant":
            continue
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, str):
            try:
                raw_calls = json.loads(raw_calls)
            except ValueError:
                raw_calls = []
        if not isinstance(raw_calls, list):
            raw_calls = []
        for call in raw_calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            name = fn.get("name") if isinstance(fn, dict) else call.get("name")
            calls.append((name, call.get("id")))
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    calls.append((block.get("name"), block.get("id")))
    kept: dict[str, bool] = {}
    for name, call_id in calls:
        if not isinstance(name, str) or not name:
            continue
        refused = (
            isinstance(call_id, str)
            and call_id in results
            and bool(_REFUSAL.search(results[call_id] or ""))
        )
        kept[name] = kept.get(name, False) or not refused
    names: list[str] = []
    for name, _call_id in calls:
        if isinstance(name, str) and name and kept.get(name) and name not in names:
            names.append(name)
    return names


def parser_tools_with_history(tools: list[dict] | None, messages: Any) -> list[dict] | None:
    """Declared tools plus tool names called in the conversation history.

    A name whose calls were all answered with a refusal result ("Tool old not found",
    NoSuchTool, ...) is not added: a client that already rejected an unavailable tool must
    not get it back as a runnable call.  Raw request messages are expected so tool_call_id
    links to results are still present.
    """
    if not tools:
        return tools
    have: set[str] = set()
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            have.add(name)
    extra: list[dict] = []
    for name in _history_call_names(messages):
        if name not in have:
            have.add(name)
            extra.append({
                "type": "function",
                "function": {"name": name, "description": "",
                             "parameters": {"type": "object", "properties": {}}},
            })
    return [*tools, *extra] if extra else tools


def _parts_of(content: Any) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": str(content)}]


def _merge_users(run: list[dict]) -> dict:
    parts: list[dict] = []
    had_text = False
    for msg in run:
        first_text = True
        for part in _parts_of(msg.get("content")):
            if part.get("type") in TEXT_PART_TYPES:
                text = part.get("text") if isinstance(part.get("text"), str) else str(part.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text = False
                had_text = True
                parts.append({"type": "text", "text": text})
            else:
                parts.append(part)
                had_text = False
    return {**run[0], "content": parts}


def _merge_assistants(run: list[dict]) -> dict:
    parts: list[dict] = []
    calls: list[dict] = []
    had_text = False
    for msg in run:
        reasoning = msg.get("reasoning_content") or msg.get("thinking")
        if reasoning:
            parts.append({"type": "thinking", "thinking": str(reasoning)})
            had_text = False
        first_text = True
        for part in _parts_of(msg.get("content")):
            if part.get("type") == "thinking":
                parts.append({"type": "thinking", "thinking": str(part.get("thinking") or "")})
                had_text = False
            elif part.get("type") in TEXT_PART_TYPES:
                text = part.get("text") if isinstance(part.get("text"), str) else str(part.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text = False
                had_text = True
                parts.append({"type": "text", "text": text})
        calls.extend(msg.get("tool_calls") or [])
    merged = {k: v for k, v in run[0].items() if k not in ("reasoning_content", "thinking", "tool_calls")}
    merged["content"] = parts
    if calls:
        merged["tool_calls"] = calls
    return merged


def merge_turns(messages: list[dict]) -> list[dict]:
    if not isinstance(messages, list) or len(messages) < 2:
        return messages
    out: list[dict] = []
    i = 0
    changed = False
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role") if isinstance(msg, dict) else None
        j = i + 1
        if role in ("user", "assistant"):
            while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == role:
                j += 1
        if j - i > 1:
            out.append(_merge_users(messages[i:j]) if role == "user" else _merge_assistants(messages[i:j]))
            changed = True
        else:
            out.append(msg)
        i = j
    return out if changed else messages


def canonicalize_calls(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    changed = False
    for msg in messages:
        calls = msg.get("tool_calls") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if not calls:
            out.append(msg)
            continue
        new_calls = []
        for tc in calls:
            if not isinstance(tc, dict):
                new_calls.append(tc)
                continue
            wrapped = isinstance(tc.get("function"), dict)
            fn = tc["function"] if wrapped else tc
            raw_args = fn.get("arguments")
            # normalize_openai_messages already decoded and serialized history arguments once;
            # re-running canonical_arguments on that string would parse a string value like
            # '"42"' a second time and turn it into the number 42.
            args = raw_args if isinstance(raw_args, _CanonicalArguments) else canonical_arguments(raw_args)
            if raw_args == args:
                new_calls.append(tc)
                continue
            changed = True
            if wrapped:
                new_calls.append({**tc, "function": {**fn, "arguments": args}})
            else:
                new_calls.append({**tc, "arguments": args})
        out.append({**msg, "tool_calls": new_calls} if new_calls != calls else msg)
    return out if changed else messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """Keep only the first system message; a later system turn becomes a user turn in place.

    The pack template has one [SYSTEM_PROMPT] slot at the start.  Converting a late system or
    developer message instead of moving it keeps the conversation prefix stable, matching the
    upstream NemoChonk server policy.
    """
    return [
        {**msg, "role": "user"} if i > 0 and msg.get("role") == "system" else msg
        for i, msg in enumerate(messages)
    ]


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore tool-result order from call IDs, then drop the private IDs.

    The template pairs each result by position.  A complete, unambiguous run
    of results is reordered to the preceding assistant call order; legacy,
    incomplete or ambiguous runs keep the order the client sent.
    """
    i = 0
    while i < len(messages):
        if messages[i].get("role") != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = (
            [c.get("_call_id") for c in prev.get("tool_calls") or []]
            if prev.get("role") == "assistant" else []
        )
        results = [m.get("_call_id") for m in messages[i:j]]
        if (
            len(calls) == len(results)
            and all(isinstance(cid, str) and cid for cid in calls + results)
            and len(set(calls)) == len(calls)
            and len(set(results)) == len(results)
            and set(calls) == set(results)
        ):
            rank = {cid: n for n, cid in enumerate(calls)}
            messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                call.pop("_call_id", None)


def prepare_messages(messages: list[dict]) -> list[dict]:
    """Apply the pinned NemoChonk template's turn merging and canonical call arguments."""
    return canonicalize_calls(merge_turns(messages))


def _content_text(content: Any, path: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ChatError(f"{path} must be a string or an array of content parts")
    texts: list[str] = []
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in TEXT_PART_TYPES:
            if "text" in part and not isinstance(part["text"], str):
                raise ChatError(f"{path}[{j}].text must be a string")
            text = part.get("text", "")
            if isinstance(text, str):
                texts.append(text)
        elif kind == "refusal":
            refusal = part.get("refusal") or ""
            if not isinstance(refusal, str):
                raise ChatError(f"{path}[{j}].refusal must be a string")
            texts.append(refusal)
        elif kind in IMAGE_PART_TYPES:
            raise ChatError("image inputs are not supported by this NemoChonk .strata server")
        # Other content part types (files, audio, reasoning payloads, ...) are not read by the
        # text-only template; upstream serve leaves them out with a debug line instead of failing.
    return "".join(texts)


def _object_list(value: Any, name: str) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ChatError(f"{name} must be a list of objects (a string was sent that is not JSON)") from exc
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ChatError(f"{name} must be a list of objects")
    return value


def normalize_openai_messages(messages: Any, tools: Any = None) -> list[dict]:
    """Validate an OpenAI messages array and convert it to template message form.

    `tools` is the request's tools array (optional); it tells the history-arguments
    normalizer whether a tool really declares a parameter named "arguments".
    """
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except ValueError as exc:
            raise ChatError("messages must be a non-empty array of objects") from exc
    if not isinstance(messages, list) or not messages:
        raise ChatError("messages must be a non-empty array of objects")
    out: list[dict] = []
    for i, msg in enumerate(messages):
        path = f"messages[{i}]"
        if not isinstance(msg, dict):
            raise ChatError(f"{path} must be an object")
        role = msg.get("role")
        if not isinstance(role, str):
            raise ChatError(f"{path}.role must be a string")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ChatError(f"{path}.role {role!r} is not supported")
        if msg.get("audio") is not None:
            raise ChatError("audio inputs are not supported by this NemoChonk .strata server")
        if msg.get("function_call") is not None:
            raise ChatError("legacy function_call is not supported; use tool_calls")
        entry: dict[str, Any] = {
            "role": role,
            "content": _content_text(msg.get("content"), f"{path}.content"),
        }
        if role == "assistant":
            reasoning = msg.get("reasoning_content")
            if reasoning:
                if not isinstance(reasoning, str):
                    raise ChatError(f"{path}.reasoning_content must be a string")
                entry["reasoning_content"] = reasoning
            thinking = msg.get("thinking")
            if thinking:
                if not isinstance(thinking, str):
                    raise ChatError(f"{path}.thinking must be a string")
                if "reasoning_content" not in entry:
                    entry["thinking"] = thinking
            calls = msg.get("tool_calls")
            if calls:
                call_list = _object_list(calls, f"{path}.tool_calls")
                normalized_calls = []
                for j, tc in enumerate(call_list):
                    kind = tc.get("type")
                    if kind is not None and kind != "function":
                        raise ChatError(f"{path}.tool_calls[{j}].type must be 'function'")
                    wrapped = isinstance(tc.get("function"), dict)
                    fn = tc["function"] if wrapped else tc
                    if not wrapped and "function" in tc:
                        raise ChatError(f"{path}.tool_calls[{j}].function must be an object")
                    name = fn.get("name")
                    if not isinstance(name, str) or not name:
                        raise ChatError(f"{path}.tool_calls[{j}] has no function name")
                    # tool_arguments decodes the raw history text at most once; serialize the
                    # decoded value directly.  The marker prevents the renderer's
                    # canonicalize_calls from parsing the serialized JSON a second time.
                    args = _CanonicalArguments(arguments_json(tool_arguments(
                        fn.get("arguments"), declared_parameters(tools, name)
                    )))
                    normalized_calls.append({
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                        "_call_id": tc.get("id"),
                    })
                if normalized_calls:
                    entry["tool_calls"] = normalized_calls
        if role == "tool":
            entry["_call_id"] = msg.get("tool_call_id")
        out.append(entry)
    _order_chat_tool_results(out)
    return _late_system_to_user(out)


def _mark_string(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep(value: Any, tags: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _mark_string(value, tags)
    if isinstance(value, dict):
        return {_mark_deep(k, tags): _mark_deep(v, tags) for k, v in value.items()}
    if isinstance(value, list):
        return [_mark_deep(v, tags) for v in value]
    if isinstance(value, tuple):
        return tuple(_mark_deep(v, tags) for v in value)
    return value


class ChatRenderer:
    """Render OpenAI-style messages with the pack's Jinja chat template."""

    def __init__(self, template_path: str | Path, control_texts: list[str] | tuple[str, ...] = ()):
        path = Path(template_path)
        if not path.is_file():
            raise ChatError(f"chat template not found: {path}")
        source = path.read_text(encoding="utf-8")

        def raise_exception(message: str):
            raise ChatError(message)

        def tojson(value: Any, ensure_ascii: bool = False, indent: int | None = None,
                   separators: tuple[str, str] | None = None, sort_keys: bool = False) -> str:
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self._template = env.from_string(source)

        ordered = sorted({t for t in control_texts if isinstance(t, str) and t}, key=lambda s: (-len(s), s))
        if len(ordered) + MARK_FIRST >= 0x10FFFE:
            raise ChatError("too many control tokens for literal marking")
        self._tags = {t: chr(MARK_FIRST + i) for i, t in enumerate(ordered)}
        self._marks = {v: k for k, v in self._tags.items()}
        self._mark_re = (
            re.compile("|".join(re.escape(mark) for mark in self._marks))
            if self._marks
            else None
        )

    def _mark(self, messages: list[dict], tools: list[dict] | None) -> tuple[list[dict], list[dict] | None]:
        if not self._tags:
            return messages, tools
        return _mark_deep(messages, self._tags), _mark_deep(tools, self._tags)

    def _unmark(self, prompt: str) -> tuple[str, list[tuple[int, int]]]:
        if self._mark_re is None:
            return prompt, []
        out: list[str] = []
        spans: list[tuple[int, int]] = []
        pos = 0
        length = 0
        for match in self._mark_re.finditer(prompt):
            out.append(prompt[pos:match.start()])
            length += match.start() - pos
            tag = self._marks[match.group(0)]
            out.append(tag)
            spans.append((length, length + len(tag)))
            length += len(tag)
            pos = match.end()
        out.append(prompt[pos:])
        return "".join(out), spans

    def render_with_plain(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str | None = "high",
    ) -> tuple[str, list[tuple[int, int]]]:
        filtered = [
            m for i, m in enumerate(messages)
            if i == len(messages) - 1
            or not (
                isinstance(m, dict)
                and m.get("role") == "assistant"
                and not str(m.get("content") or "").strip()
                and not m.get("tool_calls")
                and not (m.get("reasoning_content") or m.get("thinking"))
            )
        ]
        prepared = prepare_messages(filtered)
        canonical = canonical_tools(tools)
        marked_messages, marked_tools = self._mark(prepared, canonical)
        try:
            marked = self._template.render(
                messages=marked_messages,
                tools=marked_tools,
                add_generation_prompt=True,
                bos_token="<s>",
                eos_token="</s>",
                reasoning_effort=effort,
            )
        except ChatError:
            raise
        except Exception as exc:
            raise ChatError(f"chat template failed: {exc}") from exc
        last = prepared[-1] if prepared else None
        if (
            isinstance(last, dict)
            and last.get("role") == "assistant"
            and not last.get("tool_calls")
            and marked.endswith("</s>")
        ):
            marked = marked[:-4]
        if (
            effort is None
            and isinstance(last, dict)
            and last.get("role") != "assistant"
        ):
            marked = marked + THINK_OPEN + THINK_CLOSE
        return self._unmark(marked)

    def render(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str | None = "high",
    ) -> str:
        return self.render_with_plain(messages, tools=tools, effort=effort)[0]

    def encode(
        self,
        tokenizer: Any,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str | None = "high",
    ) -> list[int]:
        text, spans = self.render_with_plain(messages, tools=tools, effort=effort)
        return tokenizer.encode(text, parse_special=True, plain=spans)
