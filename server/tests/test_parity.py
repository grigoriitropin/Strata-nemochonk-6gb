"""Differential parity tests for the NemoChonk server against Mistral/upstream references.

No model, engine or GPU is needed: rendering, tokenization, prompt-encoder reuse, tool history
normalization, reasoning effort mapping, sampling keys and the output parser run on CPU.
"""
from __future__ import annotations

import copy
import json
import random
import re
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.chat import (  # noqa: E402
    ChatError,
    ChatRenderer,
    canonical_arguments,
    cut_arguments,
    normalize_openai_messages,
    normalize_openai_tools,
    reasoning_effort,
    tool_arguments,
)
from server.engine import NcxServeEngine  # noqa: E402
from server.openai_server import prepare_chat_request  # noqa: E402
from server.output import OutputParser  # noqa: E402
from server.tokenizer import (  # noqa: E402
    PromptEncoder,
    Tokenizer,
    common_prefix_len,
    plain_agree_until,
)

DATA = Path(__file__).resolve().parent / "data" / "nemochonk"
SPECIALS = [
    "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
    "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
    "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
    "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
]


# --------------------------------------------------------------------------- independent reference
def _b2u() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


REF_B2U = _b2u()
REF_CLASSES: dict[tuple[str, ...], str] | None = None


def _ref_class(cats: tuple[str, ...]) -> str:
    global REF_CLASSES
    if REF_CLASSES is None:
        by_cat: dict[str, list[int]] = {}
        for cp in range(sys.maxunicode + 1):
            by_cat.setdefault(unicodedata.category(chr(cp)), []).append(cp)
        REF_CLASSES = {}
        for names in [
            ("Lu", "Ll", "Lt", "Lm", "Lo"), ("Nd", "Nl", "No"), ("Mn", "Mc", "Me"),
            ("Lu",), ("Lt",), ("Lm",), ("Lo",), ("Ll",),
        ]:
            pts = sorted(cp for name in names for cp in by_cat.get(name, ()))
            ranges = []
            start = prev = pts[0]
            for cp in pts[1:]:
                if cp != prev + 1:
                    ranges.append((start, prev))
                    start = cp
                prev = cp
            ranges.append((start, prev))
            body = "".join(
                (chr(a) if a == b else f"{chr(a)}-{chr(b)}")
                for a, b in ranges
            )
            REF_CLASSES[names] = body
    return REF_CLASSES[cats]


def _ref_split_pattern() -> re.Pattern[str]:
    letter = _ref_class(("Lu", "Ll", "Lt", "Lm", "Lo"))
    number = _ref_class(("Nd", "Nl", "No"))
    mark = _ref_class(("Mn", "Mc", "Me"))
    upper = _ref_class(("Lu",))
    title = _ref_class(("Lt",))
    modifier = _ref_class(("Lm",))
    other = _ref_class(("Lo",))
    lower = _ref_class(("Ll",))
    ws = "\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
    pat = (
        rf"[^\r\n{letter}{number}]?[{upper}{title}{modifier}{other}{mark}]*[{lower}{modifier}{other}{mark}]+"
        rf"|[^\r\n{letter}{number}]?[{upper}{title}{modifier}{other}{mark}]+[{lower}{modifier}{other}{mark}]*"
        rf"|[{number}]{{1,3}}(?=(?:[{number}]{{3}})*(?![{number}]))"
        rf"|[{number}]{{1,2}}"
        rf"| ?[^{ws}{letter}{number}]+[\r\n/]*"
        rf"|[{ws}]*[\r\n]+"
        rf"|[{ws}]+(?![^{ws}])"
        rf"|[{ws}]+"
    )
    return re.compile(pat)


REF_SPLIT = _ref_split_pattern()


class ReferenceTokenizer:
    """Independent byte-level BPE reference built from the same tokenizer files."""

    def __init__(self, directory: Path):
        vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        types = json.loads((directory / "token_type.json").read_text(encoding="utf-8"))
        merges = [line for line in (directory / "merges.txt").read_text(encoding="utf-8").splitlines() if line]
        self.ids = vocab
        self.special = {tok: idx for tok, idx in vocab.items() if types[idx] in (3, 4)}
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(merges):
            left, right = line.split(" ")
            self.ranks[(left, right)] = rank

    def encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in REF_SPLIT.findall(text):
            mapped = "".join(REF_B2U[b] for b in piece.encode("utf-8"))
            parts = list(mapped)
            while len(parts) > 1:
                best = None
                best_rank = None
                for i in range(len(parts) - 1):
                    rank = self.ranks.get((parts[i], parts[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best, best_rank = i, rank
                if best is None:
                    break
                parts[best:best + 2] = [parts[best] + parts[best + 1]]
            out.extend(self.ids[part] for part in parts)
        return out


def _token_name(raw: bytes) -> str:
    return "".join(REF_B2U[b] for b in raw)


def make_merged_tokenizer(directory: Path, template: Path | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {}
    types: list[int] = []
    for special in SPECIALS:
        vocab[special] = len(vocab)
        types.append(3)
    for byte in range(256):
        raw = bytes([byte])
        vocab[_token_name(raw)] = len(vocab)
        types.append(1)
    known = {bytes([byte]) for byte in range(256)}
    merges: list[str] = []
    for word in (
        b"hello", b"hello world", b" world", b"tool", b"tools", b"system", b"user",
        b"assistant", b"Paris", b"caf\xc3\xa9", b"\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82",
        b'{"', b'":', b'"}', b'{"a": ', b'{"city": ', b'{"nested": ',
    ):
        cur = b""
        for byte in word:
            nxt = cur + bytes([byte])
            if nxt not in known:
                left = _token_name(cur)
                right = _token_name(bytes([byte]))
                merges.append(f"{left} {right}")
                vocab[_token_name(nxt)] = len(vocab)
                types.append(1)
                known.add(nxt)
            cur = nxt
    (directory / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (directory / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (directory / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (directory / "tokenizer.json").write_text(
        json.dumps({"pre": "nemochonk", "n_merges": len(merges)}), encoding="utf-8"
    )
    if template is not None:
        (directory / "chat_template.jinja").write_text(
            template.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return directory


# --------------------------------------------------------------------------- reference prompt/token IDs
def _ref_content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in (None, "text", "input_text"):
                out.append(part.get("text") or "")
            elif part.get("type") == "refusal":
                out.append(part.get("refusal") or "")
        return "".join(out)
    return ""


def _ref_canonical_args(raw) -> str:
    if raw is None or raw == "":
        return "{}"
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            pass
    return json.dumps(raw, ensure_ascii=False)


def _ref_order_tools(messages: list[dict]) -> None:
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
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
            call.pop("_call_id", None)


def _ref_parts(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [p if isinstance(p, dict) else {"type": "text", "text": str(p)} for p in content]
    return [{"type": "text", "text": str(content)}]


def _ref_merge_users(run: list[dict]) -> dict:
    parts, had_text = [], False
    for msg in run:
        first_text = True
        for part in _ref_parts(msg.get("content")):
            if part.get("type") in (None, "text", "input_text"):
                text = part.get("text") if isinstance(part.get("text"), str) else str(part.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
            else:
                parts.append(part)
                had_text = False
    return {**run[0], "content": parts}


def _ref_merge_assistants(run: list[dict]) -> dict:
    parts, calls, had_text = [], [], False
    for msg in run:
        reasoning = msg.get("reasoning_content") or msg.get("thinking")
        if reasoning:
            parts.append({"type": "thinking", "thinking": str(reasoning)})
            had_text = False
        first_text = True
        for part in _ref_parts(msg.get("content")):
            if part.get("type") == "thinking":
                parts.append({"type": "thinking", "thinking": str(part.get("thinking") or "")})
                had_text = False
            elif part.get("type") in (None, "text", "input_text"):
                text = part.get("text") if isinstance(part.get("text"), str) else str(part.get("text") or "")
                if not text:
                    continue
                if first_text and had_text:
                    text = "\n\n" + text
                first_text, had_text = False, True
                parts.append({"type": "text", "text": text})
        calls.extend(msg.get("tool_calls") or [])
    merged = {k: v for k, v in run[0].items() if k not in ("reasoning_content", "thinking", "tool_calls")}
    merged["content"] = parts
    if calls:
        merged["tool_calls"] = calls
    return merged


_REF_EFFORT = {
    "none": None, "off": None, "false": None, "disabled": None, "minimal": "low",
    "low": "low", "medium": "high", "med": "high", "high": "high",
    "xhigh": "max", "max": "max", "maximum": "max",
}


def _ref_effort(req: dict) -> str | None:
    ctk = req.get("chat_template_kwargs") or {}
    state: dict[str, str | bool] = {}

    def apply(value) -> None:
        if value is None or value == "":
            return
        if value is False:
            state.clear()
            state["enable_thinking"] = False
            return
        key = str(value).strip().lower()
        if key not in _REF_EFFORT:
            raise ValueError(f"unknown effort {value!r}")
        state["reasoning_effort"] = _REF_EFFORT[key] or "none"

    reasoning = req.get("reasoning")
    reasoning = reasoning if isinstance(reasoning, dict) else {}
    given = req.get("reasoning_effort")
    apply(given if given is not None and given != "" else reasoning.get("effort"))
    for key, value in ctk.items():
        if key == "enable_thinking" and not value:
            state = {"enable_thinking": False}
        elif key in ("reasoning_effort", "thinking_mode") and "enable_thinking" not in state:
            apply(value)
    if ctk.get("enable_thinking") is False:
        state = {"enable_thinking": False}
    if state.get("enable_thinking") is False:
        return None
    for key in ("reasoning_effort", "thinking_mode"):
        value = state.get(key)
        if value is None or value == "":
            continue
        return None if value == "none" else str(value)
    return "high"


def _ref_tools(raw_tools) -> list[dict] | None:
    if not raw_tools:
        return None
    out = []
    for tool in raw_tools:
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
        params = fn.get("parameters")
        out.append({
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "description": fn.get("description") or "",
                "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
            },
        })
    return out


def _ref_prepare(req: dict) -> tuple[list[dict], list[dict] | None, str | None]:
    messages: list[dict] = []
    raw_tools = req.get("tools")
    for msg in req["messages"]:
        role = "system" if msg.get("role") == "developer" else msg["role"]
        content = _ref_content_text(msg.get("content"))
        entry: dict = {"role": role, "content": content}
        if role == "assistant":
            if msg.get("reasoning_content"):
                entry["reasoning_content"] = msg["reasoning_content"]
            elif msg.get("thinking"):
                entry["thinking"] = msg["thinking"]
            calls = msg.get("tool_calls")
            if calls:
                out_calls = []
                for call in calls:
                    fn = call["function"] if isinstance(call.get("function"), dict) else call
                    name = fn["name"]
                    out_calls.append({
                        "type": "function",
                        "function": {"name": name, "arguments": _ref_canonical_args(fn.get("arguments"))},
                        "_call_id": call.get("id"),
                    })
                entry["tool_calls"] = out_calls
        if role == "tool":
            entry["_call_id"] = msg.get("tool_call_id")
        messages.append(entry)
    _ref_order_tools(messages)
    for i, message in enumerate(messages):
        if i > 0 and message["role"] == "system":
            message["role"] = "user"
    filtered = [
        m for i, m in enumerate(messages)
        if i == len(messages) - 1 or not (
            m["role"] == "assistant" and not str(m.get("content") or "").strip()
            and not m.get("tool_calls") and not (m.get("reasoning_content") or m.get("thinking"))
        )
    ]
    tools = _ref_tools(raw_tools)
    effort = _ref_effort(req)
    out: list[dict] = []
    i = 0
    while i < len(filtered):
        role = filtered[i]["role"]
        j = i + 1
        if role in ("user", "assistant"):
            while j < len(filtered) and filtered[j]["role"] == role:
                j += 1
        if j - i > 1:
            out.append(_ref_merge_users(filtered[i:j]) if role == "user" else _ref_merge_assistants(filtered[i:j]))
        else:
            out.append(filtered[i])
        i = j
    return out, tools, effort


def reference_prompt_ids(ref_tok: ReferenceTokenizer, req: dict) -> list[int]:
    messages, tools, effort = _ref_prepare(req)
    ids: list[int] = []

    def special(tag: str) -> None:
        ids.append(ref_tok.special[tag])

    def raw(text: str) -> None:
        ids.extend(ref_tok.encode_plain(text))

    special("<s>")
    system_messages = [m for m in messages if m["role"] == "system"]
    if system_messages:
        special("[SYSTEM_PROMPT]")
        raw(system_messages[0]["content"])
        special("[/SYSTEM_PROMPT]")
    if tools:
        special("[AVAILABLE_TOOLS]")
        raw(json.dumps(tools, ensure_ascii=False))
        special("[/AVAILABLE_TOOLS]")
    if effort is not None:
        special("[MODEL_SETTINGS]")
        raw(f'{{"reasoning_effort": "{effort}"}}')
        special("[/MODEL_SETTINGS]")
    last = messages[-1] if messages else None
    for msg in messages:
        role = msg["role"]
        if role == "system":
            continue
        if role == "user":
            special("[INST]")
            content = msg["content"]
            if isinstance(content, str):
                raw(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") in (None, "text", "input_text"):
                        raw(part.get("text") or "")
            special("[/INST]")
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or msg.get("thinking")
            if reasoning:
                special("[THINK]")
                raw(str(reasoning))
                special("[/THINK]")
            content = msg.get("content")
            if isinstance(content, str):
                raw(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "thinking":
                        special("[THINK]")
                        raw(str(part.get("thinking") or ""))
                        special("[/THINK]")
                    elif part.get("type") in (None, "text", "input_text"):
                        raw(part.get("text") or "")
            calls = msg.get("tool_calls") or []
            for call in calls:
                fn = call["function"] if isinstance(call.get("function"), dict) else call
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                special("[TOOL_CALLS]")
                raw(fn["name"])
                special("[ARGS]")
                raw(args)
            is_prefill = msg is last and not calls
            if not is_prefill:
                special("</s>")
        elif role == "tool":
            special("[TOOL_RESULTS]")
            content = msg["content"]
            raw(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
            special("[/TOOL_RESULTS]")
    if effort is None and last is not None and last["role"] != "assistant":
        special("[THINK]")
        special("[/THINK]")
    return ids


# --------------------------------------------------------------------------- golden Mistral tests
class MistralGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.renderer = ChatRenderer(DATA / "chat_template.jinja", [])

    def test_render_golden_texts(self) -> None:
        golden = json.loads((DATA / "mistral_common_render.json").read_text(encoding="utf-8"))
        for name, case in golden.items():
            effort = case["effort"] if case["effort"] is not None else "high"
            with self.subTest(name=name):
                self.assertEqual(
                    self.renderer.render(case["messages"], tools=case["tools"], effort=effort),
                    case["text"],
                )

    def test_render2_tool_definition_texts(self) -> None:
        golden = json.loads((DATA / "mistral_common_render2.json").read_text(encoding="utf-8"))
        for name, case in golden.items():
            if case.get("response_format"):
                continue
            with self.subTest(name=name):
                self.assertEqual(
                    self.renderer.render(case["messages"], tools=case["tools"], effort=case["effort"]),
                    case["text"],
                )

    def test_render3_turns_against_mistral_common(self) -> None:
        golden = json.loads((DATA / "mistral_common_render3.json").read_text(encoding="utf-8"))
        serve_policy = {"system_after_user", "two_systems", "system_between_assistant", "assistant_first"}
        compared = 0
        for name, case in golden.items():
            if "text" not in case or name in serve_policy:
                continue
            with self.subTest(name=name):
                got = self.renderer.render(case["messages"], tools=case.get("tools"), effort=case["effort"])
                self.assertEqual(got, case["text"])
                compared += 1
        self.assertGreaterEqual(compared, 19)

    def test_history_arguments_golden_tails(self) -> None:
        golden = json.loads((DATA / "mistral_common_tool_args.json").read_text(encoding="utf-8"))
        tools = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        for name, case in golden.items():
            messages = [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "aaaaaaaaa", "type": "function",
                    "function": {"name": "f", "arguments": case["arguments"]},
                }]},
                {"role": "tool", "tool_call_id": "aaaaaaaaa", "name": "f", "content": "r"},
            ]
            with self.subTest(name=name):
                text = self.renderer.render(messages, tools=tools, effort="high")
                self.assertEqual(text.split("[/INST]", 1)[1], case["tail"])

    def test_history_arguments_golden_through_http_normalization(self) -> None:
        golden = json.loads((DATA / "mistral_common_tool_args.json").read_text(encoding="utf-8"))
        tools = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        for name, case in golden.items():
            request = {
                "messages": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "aaaaaaaaa", "type": "function",
                        "function": {"name": "f", "arguments": case["arguments"]},
                    }]},
                    {"role": "tool", "tool_call_id": "aaaaaaaaa", "name": "f", "content": "r"},
                ],
                "tools": tools,
            }
            prepared = prepare_chat_request(request)
            text = self.renderer.render(prepared.messages, tools=prepared.tools, effort=prepared.effort)
            with self.subTest(name=name):
                self.assertEqual(text.split("[/INST]", 1)[1], case["tail"])


# --------------------------------------------------------------------------- differential dialogues
class DifferentialDialogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.tok_dir = make_merged_tokenizer(Path(cls.tmp.name) / "tok", DATA / "chat_template.jinja")
        cls.tok = Tokenizer(cls.tok_dir)
        cls.ref = ReferenceTokenizer(cls.tok_dir)
        cls.renderer = ChatRenderer(cls.tok_dir / "chat_template.jinja", list(cls.tok.special_tokens))

    def _server_ids(self, encoder: PromptEncoder, req: dict) -> list[int]:
        prepared = prepare_chat_request(req)
        text, spans = self.renderer.render_with_plain(
            prepared.messages, tools=prepared.tools, effort=prepared.effort
        )
        incremental = encoder.encode(text, spans)
        full = self.tok.encode(text, parse_special=True, plain=spans)
        self.assertEqual(incremental, full)
        return incremental

    def _assert_dialogue(self, reqs: list[dict], label: str) -> None:
        encoder = PromptEncoder(self.tok, keep=4)
        for turn, req in enumerate(reqs):
            with self.subTest(label=label, turn=turn):
                want = reference_prompt_ids(self.ref, req)
                got = self._server_ids(encoder, req)
                self.assertEqual(got, want)

    def _tools(self, tag: str) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": f"get_weather_{tag}",
                    "description": "Weather lookup; literal [TOOL_CALLS] and [/THINK] in text",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "options": {
                                "type": "object",
                                "properties": {"unit": {"type": "string"}},
                            },
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "name": f"calc_{tag}",
                "description": "Compute numbers",
                "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
            },
        ]

    def test_consecutive_tool_calls_prefix_reuse(self) -> None:
        tag = "seq"
        tools = self._tools(tag)
        base = [
            {"role": "system", "content": "You are terse. Quote [INST] and [/s] literally."},
            {"role": "user", "content": "Weather in Paris? Привет café 😀"},
        ]
        requests = [{"messages": base, "tools": tools}]
        call = {
            "id": "call_a", "type": "function",
            "function": {"name": f"get_weather_{tag}", "arguments": '{"city":"Paris","days":2}'},
        }
        requests.append({"messages": base + [
            {"role": "assistant", "content": "", "reasoning_content": "check [THINK] weather", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_a", "content": "sunny [TOOL_CALLS] 21C"},
        ], "tools": tools})
        requests.append({"messages": requests[-1]["messages"] + [
            {"role": "assistant", "content": "Checking Rome.", "tool_calls": [{
                "id": "call_b", "type": "function",
                "function": {"name": f"get_weather_{tag}", "arguments": {"city": "Rome", "options": {"unit": "C"}}},
            }]},
            {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "rain"}]},
            {"role": "user", "content": "thanks [/INST]"},
        ], "tools": tools})
        self._assert_dialogue(requests, "sequential_tools")
        encoder = PromptEncoder(self.tok, keep=4)
        for index, req in enumerate(requests):
            self._server_ids(encoder, req)
            if index:
                self.assertGreater(encoder.last_reused, 0)

    def test_parallel_nested_calls_and_tool_result_reordering(self) -> None:
        tag = "par"
        tools = self._tools(tag)
        calls = [
            {"id": f"p{i}", "type": "function", "function": {
                "name": f"get_weather_{tag}" if i % 2 == 0 else f"calc_{tag}",
                "arguments": json.dumps({
                    "city": f"City-{i} [TOOL_CALLS]",
                    "options": {"unit": "C", "nested": [1, 2, {"x": "[/THINK]"}]},
                }, ensure_ascii=False) if i % 2 == 0 else '{"expr":"1+2"}',
            }}
            for i in range(4)
        ]
        msgs = [
            {"role": "developer", "content": "Developer instructions"},
            {"role": "user", "content": "run all"},
            {"role": "assistant", "content": "", "reasoning_content": "parallel [ARGS]", "tool_calls": calls},
        ] + [
            {"role": "tool", "tool_call_id": call["id"], "content": f"result-{call['id']} [INST]"}
            for call in reversed(calls)
        ] + [
            {"role": "assistant", "content": "done [THINK]", "reasoning_content": "final"},
            {"role": "user", "content": "next"},
        ]
        req = {"messages": msgs, "tools": tools}
        self._assert_dialogue([req], "parallel_reordered")

    def test_system_policy_and_developer_merging(self) -> None:
        req = {
            "messages": [
                {"role": "system", "content": "S1"},
                {"role": "developer", "content": "D1"},
                {"role": "system", "content": "S2"},
                {"role": "user", "content": "U1"},
                {"role": "developer", "content": "late"},
                {"role": "user", "content": "U2"},
                {"role": "assistant", "content": "", "thinking": "think [INST]"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "end"},
            ],
            "tools": self._tools("sys"),
        }
        self._assert_dialogue([req], "system_policy")

    def test_prefill_and_effort_levels(self) -> None:
        tools = self._tools("eff")
        for effort in (None, "low", "high", "max", "medium", "xhigh", False):
            req = {
                "messages": [
                    {"role": "system", "content": "S"},
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "The answer is"},
                ],
                "tools": tools,
                **({} if effort is None else {"reasoning_effort": effort}),
            }
            with self.subTest(effort=effort):
                self._assert_dialogue([req], f"prefill_{effort}")

    def test_random_realistic_multi_turn_dialogues(self) -> None:
        rng = random.Random(20261221)
        pieces = [
            "hello ", " world", "é你", "😀", "Привет", "1234567", "\n\n", "  ", "\t",
            "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
            "[/THINK][TOOL_CALLS]", "</s>", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]",
            "[TOOL_RESULTS]", "Paris", "café", "x" * 9, '{"a": 1}', ": ",
        ]

        def text() -> str:
            return "".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))

        for conv in range(18):
            tag = f"r{conv}"
            tools = self._tools(tag)
            use_system = rng.random() < 0.8
            messages: list[dict] = []
            if use_system:
                messages.append({"role": "system" if rng.random() < 0.5 else "developer", "content": text()})
            messages.append({"role": "user", "content": text()})
            encoder = PromptEncoder(self.tok, keep=4)
            for turn in range(4):
                if rng.random() < 0.25 and turn:
                    messages.append({"role": "user", "content": text()})
                elif rng.random() < 0.25 and turn:
                    messages.append({"role": "system", "content": text()})
                req = {"messages": messages, "tools": tools}
                if rng.random() < 0.3:
                    req["reasoning_effort"] = rng.choice(["low", "medium", "high", "max", "none", False])
                with self.subTest(conv=conv, turn=turn):
                    want = reference_prompt_ids(self.ref, req)
                    got = self._server_ids(encoder, req)
                    self.assertEqual(got, want)
                # Continue the conversation with an assistant turn (maybe parallel calls) and results.
                calls = []
                for n in range(rng.randint(0, 2)):
                    name = f"get_weather_{tag}" if n % 2 == 0 else f"calc_{tag}"
                    args = (
                        json.dumps({"city": text(), "options": {"unit": "C"}}, ensure_ascii=False)
                        if n % 2 == 0 else json.dumps({"expr": text()}, ensure_ascii=False)
                    )
                    calls.append({"id": f"c{conv}_{turn}_{n}", "type": "function",
                                  "function": {"name": name, "arguments": args}})
                assistant: dict = {"role": "assistant", "content": text() if rng.random() < 0.7 else ""}
                if rng.random() < 0.6:
                    assistant["reasoning_content"] = text()
                if calls:
                    assistant["tool_calls"] = calls
                messages.append(assistant)
                for call in calls:
                    messages.append({
                        "role": "tool", "tool_call_id": call["id"],
                        "content": [{"type": "text", "text": text()}, {"type": "text", "text": text()}]
                        if rng.random() < 0.4 else text(),
                    })
                if rng.random() < 0.2 and len(messages) > 3:
                    messages = messages[:-rng.randint(1, 2)] + [{"role": "user", "content": text()}]


# --------------------------------------------------------------------------- PromptEncoder
class PromptEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.tok_dir = make_merged_tokenizer(Path(cls.tmp.name) / "tok")
        cls.tok = Tokenizer(cls.tok_dir)

    def test_plain_agree_until(self) -> None:
        self.assertEqual(plain_agree_until((), (), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 13),), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), (), 50), 5)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 9),), 50), 9)
        self.assertEqual(plain_agree_until(((60, 70),), (), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13), (20, 28)), ((5, 13),), 50), 20)
        self.assertEqual(common_prefix_len("abc", "abd"), 2)
        self.assertEqual(common_prefix_len("a" * 10000, "a" * 9999 + "b"), 9999)

    def _spans(self, text: str, rng: random.Random) -> tuple[tuple[int, int], ...]:
        pat = re.compile("|".join(re.escape(tag) for tag in SPECIALS))
        return tuple((m.start(), m.end()) for m in pat.finditer(text) if rng.random() < 0.5)

    def test_same_ids_as_full_encode(self) -> None:
        rng = random.Random(7)
        pieces = SPECIALS + ["hello ", " world", "é你", "😀", "x" * 7, "[TOOL_CALLS]", "[/thi", "1234", "\n\n"]
        for conv in range(30):
            enc = PromptEncoder(self.tok)
            text, plain = "", ()
            for turn in range(5):
                text += "".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))
                if rng.random() < 0.6:
                    plain = self._spans(text, rng)
                with self.subTest(conv=conv, turn=turn):
                    want = self.tok.encode(text, parse_special=True, plain=plain)
                    self.assertEqual(enc.encode(text, plain), want)
                if rng.random() < 0.25 and len(text) > 10:
                    cut = rng.randrange(len(text))
                    text = text[:cut]
                    plain = tuple((a, b) for a, b in plain if b <= cut)

    def test_a_turn_reuses_previous_prefix(self) -> None:
        enc = PromptEncoder(self.tok)
        base = (
            "[INST]" + "quoted [/THINK] here " * 100 + "[/INST][THINK]" +
            "reasoning [TOOL_CALLS] literal" * 50 + "</s>[INST]assistant reply"
        )
        plain = tuple((i, i + len("[/THINK]")) for i in range(len(base)) if base.startswith("[/THINK]", i))
        enc.encode(base, plain)
        more = base + " that goes on[/THINK]tail</s>"
        self.assertEqual(enc.encode(more, plain), self.tok.encode(more, True, plain))
        self.assertGreater(enc.last_reused, len(base) // 2)
        self.assertEqual(enc.encode(more, ()), self.tok.encode(more, True, ()))
        self.assertLessEqual(enc.last_reused, plain[0][0])

    def test_keep_and_forget(self) -> None:
        enc = PromptEncoder(self.tok, keep=2)
        first = "[INST]" + "kept prompt " * 40 + "[/INST][THINK]"
        first_ids = enc.encode(first)
        unrelated = "[INST]" + "unrelated prompt " * 40 + "[/INST]"
        enc.encode(unrelated)
        next_first = first + "continued"
        self.assertEqual(enc.encode(next_first), self.tok.encode(next_first, True))
        self.assertEqual(len(enc.entries), 2)
        self.assertGreater(enc.last_reused, 0)
        enc.forget(first_ids)
        self.assertNotIn(first_ids, [entry[2] for entry in enc.entries])


# --------------------------------------------------------------------------- tool arguments / reasoning / sampling
class ToolAndSamplingParityTests(unittest.TestCase):
    def test_tool_arguments_history_recovery(self) -> None:
        self.assertEqual(tool_arguments(None), {})
        self.assertEqual(tool_arguments("   "), {})
        self.assertEqual(tool_arguments('{"a":1}'), {"a": 1})
        self.assertEqual(tool_arguments('{"a": "hello", "b": 12'), {"a": "hello"})
        self.assertEqual(tool_arguments("not json"), "not json")
        self.assertEqual(tool_arguments("[1,2]"), [1, 2])
        self.assertEqual(tool_arguments([1, 2]), [1, 2])
        self.assertEqual(tool_arguments('{"a": "hello"', {"arguments"}), '{"a": "hello"')
        self.assertEqual(cut_arguments("{cut"), None)
        self.assertEqual(cut_arguments('{"a": "cut'), {"a": "cut"})
        self.assertEqual(canonical_arguments({"é": "你"}), '{"é": "你"}')

    def test_history_tool_refusal_filtering(self) -> None:
        tools = [{"type": "function", "function": {
            "name": "calc", "description": "", "parameters": {"type": "object", "properties": {}},
        }}]
        base = {
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "c-old", "type": "function",
                    "function": {"name": "old", "arguments": "{}"},
                }]},
                {"role": "tool", "tool_call_id": "c-old", "content": "Tool old not found"},
            ],
            "tools": tools,
        }
        prepared = prepare_chat_request(base)
        names = [tool["function"]["name"] for tool in prepared.parser_tools]
        self.assertEqual(names, ["calc"])
        self.assertNotIn("old", names)
        parser = OutputParser(tools=prepared.parser_tools, declared_only=True)
        events = parser.feed("[TOOL_CALLS]old[ARGS]{}", final=True)
        self.assertEqual([event[0] for event in events], ["content"])
        self.assertEqual(events[0][1], "[TOOL_CALLS]old[ARGS]{}")
        ok = copy.deepcopy(base)
        ok["messages"][-1]["content"] = "result: sunny"
        names = [tool["function"]["name"] for tool in prepare_chat_request(ok).parser_tools]
        self.assertEqual(names, ["calc", "old"])
        # A name called once refused and once successfully is kept.
        mixed = copy.deepcopy(base)
        mixed["messages"] += [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c-ok", "type": "function",
                "function": {"name": "old", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "c-ok", "content": "ok"},
        ]
        names = [tool["function"]["name"] for tool in prepare_chat_request(mixed).parser_tools]
        self.assertEqual(names, ["calc", "old"])
        no_tools = copy.deepcopy(base)
        no_tools["tools"] = None
        self.assertIsNone(prepare_chat_request(no_tools).parser_tools)

    def test_history_arguments_are_not_parsed_twice(self) -> None:
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        for raw, expected in (
            ('"42"', '"42"'),
            ('"true"', '"true"'),
            ('"null"', '"null"'),
            ("null", "null"),
            ("true", "true"),
            ("42", "42"),
            ('"[1,2]"', '"[1,2]"'),
            (None, "{}"),
            ("", "{}"),
        ):
            with self.subTest(raw=raw):
                messages = normalize_openai_messages([
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "f", "arguments": raw}},
                    ]},
                ], tools)
                self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], expected)
                renderer = ChatRenderer(DATA / "chat_template.jinja", [])
                text = renderer.render(messages, tools=tools, effort="high")
                self.assertTrue(text.endswith(f"[ARGS]{expected}</s>"), text)

    def test_normalization_uses_history_arguments_recovery(self) -> None:
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        messages = normalize_openai_messages([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"a": "hello", "b": 12'}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "r"},
        ], tools)
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], '{"a": "hello"}')
        messages = normalize_openai_messages([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "not json"}},
            ]},
        ], tools)
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], '"not json"')

    def test_system_and_content_normalization(self) -> None:
        messages = normalize_openai_messages([
            {"role": "system", "content": "S"},
            {"role": "developer", "content": "D"},
            {"role": "user", "content": [
                {"type": "file", "file": {}},
                {"type": "text", "text": "A"},
                {"type": "text"},
                {"type": "refusal", "refusal": "B"},
            ]},
        ])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "user"])
        self.assertEqual(messages[1]["content"], "D")
        self.assertEqual(messages[2]["content"], "AB")

    def test_reasoning_effort_matches_upstream(self) -> None:
        for given, want in (
            ({"reasoning_effort": "low"}, "low"),
            ({"reasoning_effort": "medium"}, "high"),
            ({"reasoning_effort": "max"}, "max"),
            ({"reasoning_effort": "xhigh"}, "max"),
            ({"reasoning_effort": "minimal"}, "low"),
            ({"reasoning_effort": "none"}, None),
            ({"reasoning_effort": "off"}, None),
            ({"reasoning_effort": False}, None),
            ({"reasoning": {"effort": "low"}}, "low"),
            ({"chat_template_kwargs": {"enable_thinking": False}}, None),
            ({"chat_template_kwargs": {"enable_thinking": 0}}, None),
            ({"chat_template_kwargs": {"reasoning_effort": "low"}}, "low"),
            ({"chat_template_kwargs": {"reasoning_effort": "max"}, "reasoning_effort": "low"}, "max"),
        ):
            with self.subTest(given=given):
                self.assertEqual(reasoning_effort(given), want)
        for bad in ({"reasoning_effort": "ludicrous"}, {"reasoning_effort": True},
                    {"reasoning_effort": 5}, {"chat_template_kwargs": {"reasoning_effort": "on"}}):
            with self.subTest(bad=bad):
                with self.assertRaises(ChatError):
                    reasoning_effort(bad)

    def test_sampling_defaults_and_gen_keys(self) -> None:
        prepared = prepare_chat_request({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(prepared.sampling, {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
        self.assertEqual(
            " ".join(NcxServeEngine._sampling_keys(prepared.sampling)),
            "temperature=1.0 min_p=0.005",
        )
        self.assertEqual(
            prepare_chat_request({"messages": [{"role": "user", "content": "hi"}],
                                  "stop": "STOP", "stop_sequences": ["END"]}).stops,
            ["STOP"],
        )
        self.assertEqual(
            prepare_chat_request({"messages": [{"role": "user", "content": "hi"}],
                                  "stop_sequences": ["END", ""]}).stops,
            ["END"],
        )
        for requested, expected in (
            ({"temperature": 0}, ["min_p=0.005"]),
            ({"temperature": 0.2, "top_p": 0.5, "top_k": 7, "min_p": 0, "seed": 9},
             ["temperature=0.2", "top_p=0.5", "top_k=7", "min_p=0.0", "seed=9"]),
            ({"min_p": 0.0}, ["temperature=1.0", "min_p=0.0"]),
            ({"seed": 0}, ["temperature=1.0", "min_p=0.005"]),
            ({"top_p": 1.0, "top_k": 0}, ["temperature=1.0", "min_p=0.005"]),
        ):
            with self.subTest(requested=requested):
                prepared = prepare_chat_request({
                    "messages": [{"role": "user", "content": "hi"}], **requested,
                })
                self.assertEqual(NcxServeEngine._sampling_keys(prepared.sampling), expected)

    def test_stable_tool_order_for_prefix_reuse(self) -> None:
        a = {"type": "function", "function": {"name": "stable_a", "parameters": {"type": "object"}}}
        b = {"type": "function", "function": {"name": "stable_b", "parameters": {"type": "object"}}}
        first = normalize_openai_tools([a, b])
        second = normalize_openai_tools([b, a])
        self.assertEqual([t["function"]["name"] for t in first], ["stable_a", "stable_b"])
        self.assertEqual([t["function"]["name"] for t in second], ["stable_a", "stable_b"])


# --------------------------------------------------------------------------- output parser parity
class OutputParserParityTests(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
             {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}}]

    def parse(self, text: str, *, tools: list[dict] | None = None, declared_only: bool = True):
        parser = OutputParser(tools=self.TOOLS if tools is None else tools, declared_only=declared_only)
        events = []
        for piece in text:
            events.extend(parser.feed(piece))
        events.extend(parser.finish())
        merged = []
        for event in events:
            if merged and event[0] == merged[-1][0] and event[0] in ("reasoning", "content"):
                merged[-1] = (event[0], merged[-1][1] + event[1])
            elif event[0] in ("reasoning", "content") and not event[1]:
                continue
            else:
                merged.append(event)
        return merged

    def test_dialect_valid_cases(self) -> None:
        cases = {
            "[THINK]plan it[/THINK]The answer.": [("reasoning", "plan it"), ("content", "The answer.")],
            '[THINK]r[/THINK][TOOL_CALLS]f[ARGS]{"a": "123", "b": 2}': [
                ("reasoning", "r"), ("tool_call", "f", '{"a": "123", "b": 2}'),
            ],
            '[TOOL_CALLS]f[ARGS]{"x": 1}[TOOL_CALLS]g[ARGS]{"y": {"z": [1, 2]}} tail': [
                ("tool_call", "f", '{"x": 1}'), ("tool_call", "g", '{"y": {"z": [1, 2]}}'),
                ("content", " tail"),
            ],
            '[TOOL_CALLS][{"name": "f", "arguments": {"p": 1}}, {"name": "g", "arguments": "{\\"q\\": 2}"}]': [
                ("tool_call", "f", '{"p": 1}'), ("tool_call", "g", '{"q": 2}'),
            ],
            '[THINK]I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no[/THINK]Final.': [
                ("reasoning", 'I could write [TOOL_CALLS]f[ARGS]{"a": 1} but no'),
                ("content", "Final."),
            ],
            "[TOOL_CALLS]f[ARGS]": [("tool_call", "f", "{}")],
            "[TOOL_CALLS]f[ARGS]   [TOOL_CALLS]g[ARGS]{}": [
                ("tool_call", "f", "{}"), ("tool_call", "g", "{}"),
            ],
            "[TOOL_CALLS]f[ARGS][THINK]more[/THINK]x": [
                ("tool_call", "f", "{}"), ("reasoning", "more"), ("content", "x"),
            ],
            '[TOOL_CALLS]f[ARGS]{"note": "<think>keep</think>"}': [
                ("tool_call", "f", '{"note": "<think>keep</think>"}'),
            ],
            '[TOOL_CALLS]f[ARGS]{"a": "</tool_call> </arguments>"}': [
                ("tool_call", "f", '{"a": "</tool_call> </arguments>"}'),
            ],
            "hello[/THINK]world": [("content", "helloworld")],
            "[TOOL_CALLS]f[TOOL_CALLS]g[ARGS]{\"k\": 1}": [
                ("content", "[TOOL_CALLS]f"), ("tool_call", "g", '{"k": 1}'),
            ],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), expected)

    def test_damaged_calls_are_text_not_repaired_json(self) -> None:
        cases = [
            '[TOOL_CALLS]f[ARGS]{"a": "par',
            "[TOOL_CALLS]f[ARGS]{'a': 1}",
            '[TOOL_CALLS]f[ARGS]{"a": "x[TOOL_CALLS]g[ARGS]{}',
            "[TOOL_CALLS]f[ARGS]not json at all",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), [("content", text)])

    def test_strict_json_rejects_nonstandard_numbers(self) -> None:
        for payload in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e999}'):
            text = "[TOOL_CALLS]f[ARGS]" + payload
            with self.subTest(payload=payload):
                self.assertEqual(self.parse(text), [("content", text)])
        array = '[TOOL_CALLS][{"name": "f", "arguments": {"x": NaN}}]'
        self.assertEqual(self.parse(array), [("content", array)])
        string_array = '[TOOL_CALLS][{"name": "f", "arguments": "{\\"x\\": NaN}"}]'
        self.assertEqual(self.parse(string_array)[0][0], "content")
        valid = '[TOOL_CALLS]f[ARGS]{"x": 1.5}'
        self.assertEqual(self.parse(valid), [("tool_call", "f", '{"x": 1.5}')])

    def test_undeclared_tool_stays_raw_text(self) -> None:
        call = '[TOOL_CALLS]other[ARGS]{"a": 1}'
        self.assertEqual(self.parse(call, tools=[]), [("content", call)])


class TokenAwareRecoveryTests(unittest.TestCase):
    """Damaged-call resync only at genuine special [TOOL_CALLS] token IDs, never text literals."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        tok_dir = make_merged_tokenizer(Path(cls.tmp.name) / "tok")
        cls.tok = Tokenizer(tok_dir)

    def _token_ids(self, pieces: list[tuple[str, bool]]) -> list[int]:
        ids: list[int] = []
        for text, special in pieces:
            if special:
                ids.append(self.tok.ids[text])
            else:
                ids.extend(self.tok.encode(text, parse_special=False))
        return ids

    def _feed(self, pieces: list[tuple[str, bool]]) -> list[tuple]:
        parser = OutputParser()
        detok = self.tok.detokenizer()
        events: list[tuple] = []
        for tid in self._token_ids(pieces):
            text = detok.feed(tid)
            if text:
                events.extend(parser.feed(text, special=self.tok.special_token_text(tid)))
        tail = detok.finish()
        if tail:
            events.extend(parser.feed(tail))
        events.extend(parser.finish())
        merged: list[tuple] = []
        for event in events:
            if merged and event[0] == merged[-1][0] and event[0] in ("reasoning", "content"):
                merged[-1] = (event[0], merged[-1][1] + event[1])
            elif event[0] in ("reasoning", "content") and not event[1]:
                continue
            else:
                merged.append(event)
        return merged

    def test_damaged_first_call_resyncs_on_real_special_tokens(self) -> None:
        pieces = [
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True),
            ('{"request[ARGS]{"tool": "render-unified-package-source-content", '
             '"package": "publish-generation-configuration-through-content-store", '
             '"route": "1.header"}}', False),
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True),
            ('{"request": {"tool": "render-unified-package-source-content", '
             '"package": "unified-content-addressed-storage-backend", "route": "header"}}', False),
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True),
            ('{"request": {"tool": "render-unified-package-source-content", '
             '"package": "unified-storage-admit-object-payload", "route": "header"}}', False),
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True),
            ('{"request": {"tool": "render-unified-package-source-content", '
             '"package": "materialize-runtime-object-through-unified-content-store", "route": "0.header"}}', False),
        ]
        events = self._feed(pieces)
        self.assertEqual(events[0][0], "content")
        self.assertIn('[TOOL_CALLS]vehir_shell[ARGS]{"request[ARGS]', events[0][1])
        calls = [event for event in events if event[0] == "tool_call"]
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call[1] == "vehir_shell" for call in calls))
        self.assertIn("unified-content-addressed-storage-backend", calls[0][2])
        self.assertIn("unified-storage-admit-object-payload", calls[1][2])
        self.assertIn("materialize-runtime-object-through-unified-content-store", calls[2][2])

    def test_plain_literal_call_text_does_not_resync(self) -> None:
        broken = [
            ("[TOOL_CALLS]", True), ("f", False), ("[ARGS]", True),
            ('{"a": "plain [TOOL_CALLS]g[ARGS]{} text', False),
        ]
        events = self._feed(broken)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "content")
        self.assertIn("[TOOL_CALLS]g[ARGS]{}", events[0][1])
        with_genuine = broken + [
            ("[TOOL_CALLS]", True), ("g", False), ("[ARGS]", True), ("{}", False),
        ]
        events = self._feed(with_genuine)
        self.assertEqual(events[0][0], "content")
        self.assertIn("plain [TOOL_CALLS]g[ARGS]{} text", events[0][1])
        self.assertEqual(events[1], ("tool_call", "g", "{}"))


if __name__ == "__main__":
    unittest.main()
