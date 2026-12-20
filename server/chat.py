"""OpenAI message conversion and NemoChonk chat-template rendering/tokenization.

Uses the pack's own `chat_template.jinja` through Jinja2.  Control-token spellings
inside user/assistant/tool text are marked before rendering and restored as plain
tokenizer spans afterwards, so quoted text cannot inject the model's control tokens.
"""
from __future__ import annotations

import json
import re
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
    "no": None,
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "med": "high",
    "high": "high",
    "on": "high",
    "true": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}
MARK_FIRST = 0xF0E10


class ChatError(ValueError):
    """The chat request cannot be converted or rendered by the model's template."""


def reasoning_effort(req: dict[str, Any], default: str = "high") -> str | None:
    """Map OpenAI reasoning_effort / chat_template_kwargs to low | high | max | None."""
    kwargs = req.get("chat_template_kwargs")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ChatError("chat_template_kwargs must be an object")
    enabled = kwargs.get("enable_thinking")
    if enabled is not None and not isinstance(enabled, bool):
        raise ChatError("chat_template_kwargs.enable_thinking must be a boolean")
    if enabled is False:
        return None
    word: Any = None
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is not None and value != "":
            word = value
            break
    if word is None:
        reasoning = req.get("reasoning")
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                raise ChatError("reasoning must be an object")
            effort = reasoning.get("effort")
            if effort is not None and effort != "":
                word = effort
    if word is None:
        effort = req.get("reasoning_effort")
        if effort is not None and effort != "":
            word = effort
    if word is None:
        return default
    if not isinstance(word, str):
        raise ChatError("reasoning_effort must be a string")
    key = word.strip().lower()
    if key not in EFFORT_MAP:
        raise ChatError("reasoning_effort must be one of none, low, medium, high, max")
    return EFFORT_MAP[key]


def canonical_arguments(arguments: Any) -> str:
    """Tool-call arguments in the canonical string form stored in history."""
    if arguments is None or arguments == "":
        return "{}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ChatError(f"tool call arguments cannot be serialized as JSON: {exc}") from exc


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


def normalize_openai_tools(tools: Any) -> list[dict] | None:
    """Validate OpenAI `tools` and return the canonical wrapped form (None for no tools)."""
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ChatError("tools must be a list of tool objects")
    if not tools:
        return None
    return [_validate_tool(tool, i) for i, tool in enumerate(tools)]


def canonical_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    return [_validate_tool(tool, i) for i, tool in enumerate(tools)]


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
            args = canonical_arguments(fn.get("arguments"))
            if fn.get("arguments") == args:
                new_calls.append(tc)
                continue
            changed = True
            if wrapped:
                new_calls.append({**tc, "function": {**fn, "arguments": args}})
            else:
                new_calls.append({**tc, "arguments": args})
        out.append({**msg, "tool_calls": new_calls} if new_calls != calls else msg)
    return out if changed else messages


def _system_policy(messages: list[dict]) -> list[dict]:
    """Merge leading system/developer turns, then move late ones to user in place.

    The pack template keeps only one system prompt and writes it at the start of
    the prompt.  Leading system/developer messages are therefore joined before
    rendering (all instructions survive), while a system message after the
    first turn becomes a user message in place, so injecting one later does
    not rewrite the prompt prefix that the KV cache already holds.
    """
    if not messages:
        return messages
    lead = 0
    while lead < len(messages) and isinstance(messages[lead], dict):
        msg = messages[lead]
        role = "system" if msg.get("role") == "developer" else msg.get("role")
        if role != "system":
            break
        lead += 1
    out = list(messages)
    changed = False
    if lead > 1:
        texts: list[str] = []
        for msg in out[:lead]:
            content = msg.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.append("".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") in TEXT_PART_TYPES
                ))
            elif content is not None:
                texts.append(str(content))
        merged = {**out[0], "role": "system", "content": "\n\n".join(texts)}
        out = [merged] + out[lead:]
        changed = True
    converted: list[dict] = []
    for i, msg in enumerate(out):
        if isinstance(msg, dict) and msg.get("role") == "system" and i > 0:
            converted.append({**msg, "role": "user"})
            changed = True
        else:
            converted.append(msg)
    return converted if changed else messages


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
    normalized = [
        {**m, "role": "system" if m.get("role") == "developer" else m.get("role")}
        for m in messages
    ]
    normalized = _system_policy(normalized)
    return canonicalize_calls(merge_turns(normalized))


def _content_text(content: Any, path: str) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ChatError(f"{path} must be a string or an array of text parts")
    texts: list[str] = []
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            raise ChatError(f"{path}[{j}] must be an object")
        kind = part.get("type")
        if kind in TEXT_PART_TYPES:
            text = part.get("text")
            if not isinstance(text, str):
                raise ChatError(f"{path}[{j}].text must be a string")
            texts.append(text)
        elif kind == "refusal":
            refusal = part.get("refusal", "")
            if not isinstance(refusal, str):
                raise ChatError(f"{path}[{j}].refusal must be a string")
            texts.append(refusal)
        elif kind in IMAGE_PART_TYPES:
            raise ChatError("image inputs are not supported by this NemoChonk .strata server")
        else:
            raise ChatError(f"{path}[{j}].type {kind!r} is not supported (text parts only)")
    return "".join(texts)


def normalize_openai_messages(messages: Any) -> list[dict]:
    """Validate an OpenAI messages array and convert it to template message form."""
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
            if reasoning is not None:
                if not isinstance(reasoning, str):
                    raise ChatError(f"{path}.reasoning_content must be a string")
                if reasoning:
                    entry["reasoning_content"] = reasoning
            thinking = msg.get("thinking")
            if thinking is not None:
                if not isinstance(thinking, str):
                    raise ChatError(f"{path}.thinking must be a string")
                if thinking and "reasoning_content" not in entry:
                    entry["thinking"] = thinking
            calls = msg.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    raise ChatError(f"{path}.tool_calls must be an array")
                normalized_calls = []
                for j, tc in enumerate(calls):
                    if not isinstance(tc, dict):
                        raise ChatError(f"{path}.tool_calls[{j}] must be an object")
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
                    args = canonical_arguments(fn.get("arguments"))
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
    out = _system_policy(out)
    return out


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

        def tojson(value: Any, **kwargs: Any) -> str:
            return json.dumps(value, ensure_ascii=False)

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
