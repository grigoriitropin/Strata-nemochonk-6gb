"""Tests for the minimal NemoChonk .strata OpenAI endpoint."""
from __future__ import annotations

import http.client
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.chat import (  # noqa: E402
    ChatError,
    ChatRenderer,
    normalize_openai_messages,
    normalize_openai_tools,
    reasoning_effort,
)
from server.engine import NcxServeEngine  # noqa: E402
from server.completion import CompletionInfo  # noqa: E402
from server.output import OutputParser, StopFilter  # noqa: E402
from server.progress import ProgressReporter  # noqa: E402
from server.openai_server import ConfigError, prepare_chat_request, resolve_model_path  # noqa: E402
from server.tokenizer import BYTE_TO_UNICODE, Tokenizer, TokenizerError  # noqa: E402

SPECIALS = [
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[THINK]",
    "[/THINK]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
]

NATIVE_SYSTEM_TEMPLATE = textwrap.dedent("""\
{{- bos_token -}}
{%- set ns = namespace(system_prompt="") -%}
{%- for msg in messages -%}
  {%- if msg["role"] == "system" -%}
    {%- if msg["content"] is string -%}
      {%- set ns.system_prompt = msg["content"] -%}
    {%- else -%}
      {%- for part in msg["content"] -%}
        {%- if part["type"] == "text" -%}{%- set ns.system_prompt = ns.system_prompt + part["text"] -%}{%- endif -%}
      {%- endfor -%}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}
{%- if ns.system_prompt != "" -%}{{- "[SYSTEM_PROMPT]" + ns.system_prompt + "[/SYSTEM_PROMPT]" -}}{%- endif -%}
{%- for msg in messages -%}
  {%- if msg["role"] == "system" -%}
  {%- elif msg["role"] == "user" -%}
    {{- "[INST]" -}}
    {%- if msg["content"] is string -%}{{- msg["content"] -}}
    {%- else -%}{%- for part in msg["content"] -%}{%- if part["type"] == "text" -%}{{- part["text"] -}}{%- endif -%}{%- endfor -%}{%- endif -%}
    {{- "[/INST]" -}}
  {%- elif msg["role"] == "assistant" -%}
    {%- if msg.get("reasoning_content") -%}{{- "[THINK]" + msg["reasoning_content"] + "[/THINK]" -}}{%- endif -%}
    {{- msg["content"] -}}
    {%- for tc in msg.get("tool_calls") or [] -%}{%- set fn = tc["function"] -%}{{- "[TOOL_CALLS]" + fn["name"] + "[ARGS]" + fn["arguments"] -}}{%- endfor -%}
    {{- eos_token -}}
  {%- elif msg["role"] == "tool" -%}{{- "[TOOL_RESULTS]" + msg["content"] + "[/TOOL_RESULTS]" -}}
  {%- endif -%}
{%- endfor -%}
""")

TEMPLATE = textwrap.dedent("""\
{{- bos_token -}}
{%- if tools is defined and tools is not none and tools | length > 0 -%}
    {{- "[AVAILABLE_TOOLS]" + (tools | tojson) + "[/AVAILABLE_TOOLS]" -}}
{%- endif -%}
{%- if reasoning_effort is not none -%}
    {{- '[MODEL_SETTINGS]{"reasoning_effort": "' + reasoning_effort + '"}[/MODEL_SETTINGS]' -}}
{%- endif -%}
{%- for msg in messages -%}
    {%- if msg["role"] == "system" -%}
        {{- "[SYSTEM_PROMPT]" -}}
        {%- if msg["content"] is string -%}{{- msg["content"] -}}
        {%- else -%}{%- for part in msg["content"] -%}{%- if part["type"] == "text" -%}{{- part["text"] -}}{%- endif -%}{%- endfor -%}{%- endif -%}
        {{- "[/SYSTEM_PROMPT]" -}}
    {%- elif msg["role"] == "user" -%}
        {{- "[INST]" -}}
        {%- if msg["content"] is string -%}{{- msg["content"] -}}
        {%- else -%}{%- for part in msg["content"] -%}{%- if part["type"] == "text" -%}{{- part["text"] -}}{%- endif -%}{%- endfor -%}{%- endif -%}
        {{- "[/INST]" -}}
    {%- elif msg["role"] == "assistant" -%}
        {%- if msg.get("reasoning_content") -%}
            {{- "[THINK]" + msg["reasoning_content"] + "[/THINK]" -}}
        {%- endif -%}
        {%- if msg["content"] is string -%}{{- msg["content"] -}}
        {%- else -%}{%- for part in msg["content"] -%}{%- if part["type"] == "thinking" -%}{{- "[THINK]" + part["thinking"] + "[/THINK]" -}}{%- elif part["type"] == "text" -%}{{- part["text"] -}}{%- endif -%}{%- endfor -%}{%- endif -%}
        {%- for tc in msg.get("tool_calls") or [] -%}
            {%- set fn = tc["function"] if "function" in tc else tc -%}
            {%- set args = fn["arguments"] if fn["arguments"] is string else (fn["arguments"] | tojson) -%}
            {{- "[TOOL_CALLS]" + fn["name"] + "[ARGS]" + args -}}
        {%- endfor -%}
        {{- eos_token -}}
    {%- elif msg["role"] == "tool" -%}
        {{- "[TOOL_RESULTS]" + msg["content"] + "[/TOOL_RESULTS]" -}}
    {%- endif -%}
{%- endfor -%}
""")


def make_tokenizer(directory: Path, template: str = TEMPLATE) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {}
    types: list[int] = []
    for byte in range(256):
        vocab[BYTE_TO_UNICODE[byte]] = byte
        types.append(1)
    for special in SPECIALS:
        idx = len(types)
        vocab[special] = idx
        types.append(3)
    (directory / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (directory / "merges.txt").write_text("", encoding="utf-8")
    (directory / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (directory / "tokenizer.json").write_text(json.dumps({"pre": "nemochonk", "n_merges": 0}), encoding="utf-8")
    (directory / "chat_template.jinja").write_text(template, encoding="utf-8")
    return directory


def merge_events(events: list[tuple]) -> list[tuple]:
    out: list[tuple] = []
    for event in events:
        if out and event[0] == out[-1][0] and event[0] in ("content", "reasoning"):
            out[-1] = (event[0], out[-1][1] + event[1])
        elif event[0] == "content" and not event[1]:
            continue
        elif event[0] == "reasoning" and not event[1]:
            continue
        else:
            out.append(event)
    return out


class TokenizerAndChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tok_dir = make_tokenizer(Path(self.tmp.name) / "tokenizer-serve")
        self.tok = Tokenizer(self.tok_dir)
        self.renderer = ChatRenderer(self.tok_dir / "chat_template.jinja", list(self.tok.special_tokens))

    def test_tokenizer_roundtrip_and_specials(self) -> None:
        text = "<s>[INST]hello\n[THINK] мир 123[/THINK]</s>"
        ids = self.tok.encode(text, parse_special=True)
        self.assertEqual(self.tok.decode(ids), text)
        self.assertIn(self.tok.ids["[INST]"], ids)
        self.assertIn(self.tok.ids["[THINK]"], ids)
        plain = self.tok.encode("[INST] literal", parse_special=False)
        self.assertNotIn(self.tok.ids["[INST]"], plain)
        self.assertEqual(self.tok.decode(plain), "[INST] literal")

    def test_tokenizer_missing_or_malformed(self) -> None:
        with self.assertRaises(TokenizerError):
            Tokenizer(Path(self.tmp.name) / "missing")
        bad = make_tokenizer(Path(self.tmp.name) / "bad")
        (bad / "token_type.json").write_text("[]", encoding="utf-8")
        with self.assertRaises(TokenizerError):
            Tokenizer(bad)

    def test_rendering_and_reasoning_effort(self) -> None:
        messages = normalize_openai_messages([{"role": "user", "content": "Hello"}])
        self.assertEqual(
            self.renderer.render(messages, effort="high"),
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST]',
        )
        self.assertEqual(
            self.renderer.render(messages, effort=None),
            "<s>[INST]Hello[/INST][THINK][/THINK]",
        )
        ids = self.renderer.encode(self.tok, messages, effort="high")
        self.assertEqual(self.tok.decode(ids), self.renderer.render(messages, effort="high"))
        self.assertIn(self.tok.ids["[INST]"], ids)
        self.assertEqual(reasoning_effort({"reasoning_effort": "medium"}), "high")
        self.assertEqual(reasoning_effort({"reasoning_effort": "max"}), "max")
        self.assertIsNone(reasoning_effort({"reasoning_effort": "none"}))
        self.assertIsNone(reasoning_effort({"chat_template_kwargs": {"enable_thinking": False}}))
        with self.assertRaises(ChatError):
            reasoning_effort({"reasoning_effort": "ultra"})

    def test_tools_history_and_merging(self) -> None:
        tools = normalize_openai_tools([
            {"type": "function", "function": {
                "name": "foo", "description": "d",
                "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}},
            }}
        ])
        messages = normalize_openai_messages([
            {"role": "developer", "content": "sys"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "", "reasoning_content": "think",
             "tool_calls": [{"type": "function", "function": {"name": "foo", "arguments": '{"a":1}'}}]},
            {"role": "tool", "tool_call_id": "x", "content": "42"},
            {"role": "user", "content": "two"},
        ])
        self.assertEqual(messages[0]["role"], "system")
        text = self.renderer.render(messages, tools=tools, effort="high")
        self.assertIn('[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]', text)
        self.assertIn(
            '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "foo", "description": "d", '
            '"parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]'
            '[/AVAILABLE_TOOLS]',
            text,
        )
        self.assertIn(
            '[INST]one[/INST][THINK]think[/THINK][TOOL_CALLS]foo[ARGS]{"a": 1}</s>'
            '[TOOL_RESULTS]42[/TOOL_RESULTS][INST]two[/INST]',
            text,
        )
        self.assertEqual(text.count("[INST]"), 2)
        # consecutive users merge with a blank line
        merged = normalize_openai_messages([
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ])
        self.assertIn("[INST]a\n\nb[/INST]", self.renderer.render(merged, effort="high"))

    def test_literal_control_tokens_in_messages_stay_text(self) -> None:
        messages = normalize_openai_messages([
            {"role": "user", "content": "quote [INST] [/INST] [THINK] [TOOL_CALLS] [ARGS]"}
        ])
        text, spans = self.renderer.render_with_plain(messages, effort="high")
        self.assertIn("quote [INST] [/INST] [THINK] [TOOL_CALLS] [ARGS]", text)
        ids = self.tok.encode(text, parse_special=True, plain=spans)
        self.assertEqual(self.tok.decode(ids), text)
        # Only the template's own [INST]/[/INST] are special tokens; the quoted ones are plain.
        self.assertEqual(ids.count(self.tok.ids["[INST]"]), 1)
        self.assertEqual(ids.count(self.tok.ids["[/INST]"]), 1)
        self.assertNotIn(self.tok.ids["[THINK]"], ids)
        self.assertNotIn(self.tok.ids["[TOOL_CALLS]"], ids)
        self.assertNotIn(self.tok.ids["[ARGS]"], ids)

    def test_system_and_developer_follow_upstream_late_to_user_policy(self) -> None:
        template_path = Path(self.tmp.name) / "native-system.jinja"
        template_path.write_text(NATIVE_SYSTEM_TEMPLATE, encoding="utf-8")
        renderer = ChatRenderer(template_path, list(self.tok.special_tokens))
        messages = normalize_openai_messages([
            {"role": "system", "content": "S1"},
            {"role": "developer", "content": "D1"},
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "U"},
            {"role": "developer", "content": "late"},
            {"role": "user", "content": "U2"},
        ])
        # Only the first system message keeps the system slot; later system/developer turns
        # become user turns in place, matching upstream NemoChonk serve.
        self.assertEqual(messages[0], {"role": "system", "content": "S1"})
        self.assertEqual([m["role"] for m in messages], ["system", "user", "user", "user", "user", "user"])
        self.assertEqual([m["content"] for m in messages[1:]], ["D1", "S2", "U", "late", "U2"])
        text = renderer.render(messages, effort="high")
        self.assertEqual(
            text,
            "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][INST]D1\n\nS2\n\nU\n\nlate\n\nU2[/INST]",
        )
        # A late system/developer message must not rewrite the initial system prefix.
        base = renderer.render(normalize_openai_messages([
            {"role": "system", "content": "S1"},
            {"role": "user", "content": "U"},
        ]), effort="high")
        with_late = renderer.render(normalize_openai_messages([
            {"role": "system", "content": "S1"},
            {"role": "user", "content": "U"},
            {"role": "system", "content": "late"},
            {"role": "user", "content": "U2"},
        ]), effort="high")
        self.assertTrue(with_late.startswith(base.split("[INST]")[0]), with_late)

    def test_tool_results_follow_call_order_only_for_complete_unambiguous_runs(self) -> None:
        def history():
            return [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_B"},
                {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_A"},
            ]

        ordered = normalize_openai_messages(history())
        self.assertEqual([m["content"] for m in ordered[2:]], ["RESULT_A", "RESULT_B"])
        for message in ordered:
            self.assertNotIn("_call_id", message)
            for call in message.get("tool_calls") or []:
                self.assertNotIn("_call_id", call)
                self.assertNotIn("id", call)
        rendered = self.renderer.render(ordered, effort="high")
        self.assertLess(rendered.index("RESULT_A"), rendered.index("RESULT_B"))

        cases = ("missing_call", "missing_result", "duplicate_call", "duplicate_result",
                 "unknown", "list_call", "list_result", "empty_call", "empty_result", "partial")
        for case in cases:
            with self.subTest(case=case):
                raw = history()
                calls, results = raw[1]["tool_calls"], raw[2:]
                if case == "missing_call":
                    calls[0].pop("id")
                elif case == "missing_result":
                    results[0].pop("tool_call_id")
                elif case == "duplicate_call":
                    calls[1]["id"] = "call_a"
                elif case == "duplicate_result":
                    results[1]["tool_call_id"] = "call_b"
                elif case == "unknown":
                    results[0]["tool_call_id"] = "unknown"
                elif case == "list_call":
                    calls[0]["id"] = []
                elif case == "list_result":
                    results[0]["tool_call_id"] = []
                elif case == "empty_call":
                    calls[0]["id"] = ""
                elif case == "empty_result":
                    results[0]["tool_call_id"] = ""
                else:
                    raw.pop()
                got = normalize_openai_messages(raw)
                tool_messages = [m["content"] for m in got if m["role"] == "tool"]
                self.assertEqual(tool_messages, [m["content"] for m in raw[2:]])

    def test_message_validation_rejects_images_and_unknown(self) -> None:
        with self.assertRaises(ChatError):
            normalize_openai_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
        with self.assertRaises(ChatError):
            normalize_openai_messages([{"role": "wizard", "content": "x"}])
        with self.assertRaises(ChatError):
            normalize_openai_messages([])
        with self.assertRaises(ChatError):
            normalize_openai_tools([{"type": "web_search"}])


class ConfigTests(unittest.TestCase):
    def test_model_path_must_be_strata_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            gguf = tmp / "model.gguf"
            gguf.write_bytes(b"")
            with self.assertRaises(ConfigError):
                resolve_model_path(str(gguf))
            pack = tmp / "model.strata"
            pack.write_bytes(b"")
            self.assertEqual(resolve_model_path(str(pack)), pack.resolve())
            with self.assertRaises(ConfigError):
                resolve_model_path(str(tmp / "missing.strata"))

    def test_kv_idx_defaults_flags_and_env(self) -> None:
        from server.openai_server import build_parser, resolve_kv_idx_env

        # Defaults when neither flag nor env is set.
        env, warnings = resolve_kv_idx_env(None, None, {})
        self.assertEqual(env["NCX_KV_OFFLOAD"], "1")
        self.assertEqual(env["NCX_KV_TYPE"], "q8_0")
        self.assertEqual(env["NCX_IDX_TYPE"], "bf16")
        self.assertEqual(env["NCX_IDX_OFFLOAD"], "0")
        self.assertEqual(warnings, [])

        # Existing env is preserved when flags are omitted.
        env, warnings = resolve_kv_idx_env(
            None, None, {"NCX_KV_OFFLOAD": "0", "NCX_IDX_OFFLOAD": "1"}
        )
        self.assertEqual(env["NCX_KV_OFFLOAD"], "0")
        self.assertEqual(env["NCX_KV_TYPE"], "bf16")
        self.assertEqual(env["NCX_IDX_TYPE"], "bf16")
        self.assertEqual(env["NCX_IDX_OFFLOAD"], "1")
        self.assertEqual(len(warnings), 1)
        self.assertIn("parking", warnings[0])

        # Explicit flags override env.
        base = {
            "NCX_KV_OFFLOAD": "0",
            "NCX_KV_TYPE": "bf16",
            "NCX_IDX_TYPE": "q8_0",
            "NCX_IDX_OFFLOAD": "1",
        }
        env, warnings = resolve_kv_idx_env("q8_0", "bf16-offload", base)
        self.assertEqual(env["NCX_KV_OFFLOAD"], "1")
        self.assertEqual(env["NCX_KV_TYPE"], "q8_0")
        self.assertEqual(env["NCX_IDX_TYPE"], "bf16")
        self.assertEqual(env["NCX_IDX_OFFLOAD"], "1")
        self.assertEqual(warnings, [])

        # --kv vram turns offload off and warns about parking.
        env, warnings = resolve_kv_idx_env("vram", "q8_0", {"NCX_KV_OFFLOAD": "1", "NCX_KV_TYPE": "q8_0"})
        self.assertEqual(env["NCX_KV_OFFLOAD"], "0")
        self.assertEqual(env["NCX_KV_TYPE"], "bf16")
        self.assertEqual(env["NCX_IDX_TYPE"], "q8_0")
        self.assertEqual(env["NCX_IDX_OFFLOAD"], "0")
        self.assertEqual(len(warnings), 1)

        # Help advertises the defaults clearly.
        help_text = build_parser().format_help()
        self.assertIn("--kv {vram,bf16,q8_0}", help_text)
        self.assertIn("default: q8_0", help_text)
        self.assertIn("--idx {bf16,bf16-offload,q8_0}", help_text)
        self.assertIn("default: bf16", help_text)
        self.assertIn("--park-mib", help_text)
        self.assertIn("default: 4096", help_text)
        self.assertIn("--park-min-tokens", help_text)
        self.assertIn("default: 1024", help_text)

        # Parking defaults and overrides parse cleanly.
        parsed = build_parser().parse_args(["--model", "m.strata"])
        self.assertEqual(parsed.park_mib, 4096)
        self.assertEqual(parsed.park_min_tokens, 1024)
        parsed = build_parser().parse_args(
            ["--model", "m.strata", "--park-mib", "0", "--park-min-tokens", "256"]
        )
        self.assertEqual(parsed.park_mib, 0)
        self.assertEqual(parsed.park_min_tokens, 256)

        # --ctx accepts k/m shorthand (1024-based) as well as plain integers.
        self.assertEqual(build_parser().parse_args(["--model", "m.strata", "--ctx", "8k"]).ctx, 8192)
        self.assertEqual(build_parser().parse_args(["--model", "m.strata", "--ctx", "512K"]).ctx, 524288)
        self.assertEqual(build_parser().parse_args(["--model", "m.strata", "--ctx", "1m"]).ctx, 1048576)
        self.assertEqual(build_parser().parse_args(["--model", "m.strata", "--ctx", "32768"]).ctx, 32768)
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--model", "m.strata", "--ctx", "0k"])
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--model", "m.strata", "--ctx", "abc"])


class ProgressReporterTests(unittest.TestCase):
    def test_prefill_decode_and_done_lines(self) -> None:
        now = [100.0]
        logs: list[str] = []
        reporter = ProgressReporter(
            logs.append,
            prompt_tokens=1000,
            max_tokens=100,
            request_id="req-1",
            every=1.0,
            clock=lambda: now[0],
        )
        now[0] = 102.0
        reporter.note_prefill(500, 1000, 42.5)
        self.assertEqual(logs[-1], "[strata] reading the prompt: 500 of 1,000 tokens, 2 s so far (42.5 tok/s)")
        now[0] = 103.0
        reporter.note_token(False)
        self.assertEqual(logs[-1], "[strata] answering: 1 of max 100 tokens, 4.0 tok/s, 3 s")
        reporter.set_phase("thinking")
        now[0] = 104.0
        reporter.note_token(True)
        self.assertEqual(logs[-1], "[strata] thinking: 2 of max 100 tokens, 2.0 tok/s, 4 s")
        reporter.set_phase("writing a tool call: get_weather")
        now[0] = 105.0
        reporter.note_token(True)
        self.assertIn("[strata] writing a tool call: get_weather: 3 of max 100 tokens,", logs[-1])
        info = CompletionInfo(
            finish_reason="stop",
            prompt_tokens=1000,
            completion_tokens=50,
            reasoning_tokens=0,
            reused=100,
            pp_ms=2000.0,
            tg_ms=5000.0,
        )
        reporter.finish(info, info.finish_reason)
        self.assertTrue(logs[-1].startswith(
            "[strata] done: 50 tokens in 5 s (10.0 tok/s) (stop), "
            "prompt 1000 tokens (cached 100, prefill 450.0 tok/s in 2.0 s) [request req-1, "
        ), logs[-1])


class OutputParserTests(unittest.TestCase):
    def parse(self, text: str, by_char: bool = False) -> list[tuple]:
        parser = OutputParser()
        if not by_char:
            return merge_events(parser.feed(text, final=True))
        events: list[tuple] = []
        for ch in text:
            events.extend(parser.feed(ch))
        events.extend(parser.finish())
        return merge_events(events)

    def test_reasoning_content_tool_calls(self) -> None:
        cases = [
            (
                "[THINK]reason[/THINK]answer",
                [("reasoning", "reason"), ("content", "answer")],
            ),
            (
                '[THINK]r[/THINK][TOOL_CALLS]foo[ARGS]{"a": 1}',
                [("reasoning", "r"), ("tool_call", "foo", '{"a": 1}')],
            ),
            (
                '[TOOL_CALLS]foo[ARGS]{"a":1}[TOOL_CALLS]bar[ARGS]{"b":"x"}',
                [("tool_call", "foo", '{"a": 1}'), ("tool_call", "bar", '{"b": "x"}')],
            ),
            (
                '[TOOL_CALLS][{"name": "foo", "arguments": {"a": 2}}]',
                [("tool_call", "foo", '{"a": 2}')],
            ),
            (
                "[THINK]r[TOOL_CALLS]x[ARGS]{}[/THINK]done",
                [("reasoning", "r[TOOL_CALLS]x[ARGS]{}"), ("content", "done")],
            ),
            (
                "hello[/THINK]world",
                [("content", "helloworld")],
            ),
            (
                '[TOOL_CALLS]foo[ARGS]  ',
                [("tool_call", "foo", "{}")],
            ),
            (
                '[TOOL_CALLS]foo[ARGS]{"a": 1}tail',
                [("tool_call", "foo", '{"a": 1}'), ("content", "tail")],
            ),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(self.parse(text), expected)
                self.assertEqual(self.parse(text, by_char=True), expected)

    def test_malformed_args_returns_text(self) -> None:
        events = self.parse('[TOOL_CALLS]foo[ARGS]not json[TOOL_CALLS]bar[ARGS]{}')
        self.assertEqual(events[0][0], "content")
        self.assertIn("[TOOL_CALLS]foo[ARGS]", events[0][1])
        self.assertIn(("tool_call", "bar", "{}"), events)

    def test_malformed_call_with_unclosed_quote_recovers_on_genuine_special_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tok = Tokenizer(make_tokenizer(Path(tmp_s) / "tok"))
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
                 '"package": "materialize-runtime-object-through-unified-content-store", '
                 '"route": "0.header"}}', False),
            ]
            parser = OutputParser()
            detok = tok.detokenizer()
            events = []
            for text, special in pieces:
                ids = [tok.ids[text]] if special else tok.encode(text, parse_special=False)
                for tid in ids:
                    piece = detok.feed(tid)
                    if piece:
                        events.extend(parser.feed(piece, special=tok.special_token_text(tid)))
            tail = detok.finish()
            if tail:
                events.extend(parser.feed(tail))
            events.extend(parser.finish())
        events = merge_events(events)
        self.assertEqual(events[0][0], "content")
        self.assertIn('[TOOL_CALLS]vehir_shell[ARGS]{"request[ARGS]', events[0][1])
        calls = [e for e in events if e[0] == "tool_call"]
        self.assertEqual(len(calls), 3)
        self.assertEqual([c[1] for c in calls], ["vehir_shell", "vehir_shell", "vehir_shell"])
        self.assertIn("unified-content-addressed-storage-backend", calls[0][2])
        self.assertIn("unified-storage-admit-object-payload", calls[1][2])
        self.assertIn("materialize-runtime-object-through-unified-content-store", calls[2][2])

    def test_declared_only_keeps_undeclared_and_unconfigured_calls_as_text(self) -> None:
        call = '[TOOL_CALLS]calc[ARGS]{"x":1}'
        for parser in (OutputParser(declared_only=True), OutputParser(tools=[], declared_only=True)):
            self.assertEqual(merge_events(parser.feed(call, final=True)), [("content", call)])
        truncated = "[TOOL_CALLS]calc[ARGS]"
        for parser in (OutputParser(declared_only=True), OutputParser(tools=[], declared_only=True)):
            self.assertEqual(merge_events(parser.feed(truncated, final=True)), [("content", truncated)])
        declared = OutputParser(tools=[{"type": "function", "function": {"name": "calc"}}],
                                declared_only=True)
        self.assertEqual(
            merge_events(declared.feed(call, final=True)),
            [("tool_call", "calc", '{"x": 1}')],
        )
        mixed = (
            '[TOOL_CALLS]other[ARGS]{"a":1}'
            '[TOOL_CALLS]calc[ARGS]{"x":2}'
            '[TOOL_CALLS]other[ARGS]not json'
        )
        events = merge_events(OutputParser(tools=["calc"], declared_only=True).feed(mixed, final=True))
        self.assertEqual(events[0], ("content", '[TOOL_CALLS]other[ARGS]{"a":1}'))
        self.assertEqual(events[1], ("tool_call", "calc", '{"x": 2}'))
        self.assertEqual(events[2][0], "content")
        self.assertIn("[TOOL_CALLS]other[ARGS]", events[2][1])
        # An unclosed quote leaves the whole tail as text, as upstream does.
        broken = (
            '[TOOL_CALLS]calc[ARGS]{"request[ARGS]{"x": 1}}'
            '[TOOL_CALLS]calc[ARGS]{"x": 2}'
        )
        events = merge_events(OutputParser(tools=["calc"], declared_only=True).feed(broken, final=True))
        self.assertEqual(events, [("content", broken)])

    def test_stream_args_chunkings_and_equivalence(self) -> None:
        sample = (
            '[THINK]plan[/THINK]'
            '[TOOL_CALLS]write_file[ARGS]'
            '{"path":"a\\\\b/c.txt","content":"hello \\"world\\"\\nПривет \\u041f\\u0440\\u0438\\u0432\\u0435\\u0442!\\n",'
            '"meta":{"nested":[1,{"k":"v"}],"ok":true}}'
            '[TOOL_CALLS]noop[ARGS]{}'
            '[TOOL_CALLS]calc[ARGS]{"items":[1,2,3],"note":"\\u0041\\\\u0042"}'
        )
        tools = ["write_file", "noop", "calc"]
        nonstream = [
            ev for ev in OutputParser(tools=tools, declared_only=True, stream_args=False).feed(sample, final=True)
            if ev[0] == "tool_call"
        ]
        self.assertEqual(len(nonstream), 3)

        def collect_stream(chunks: list[str]) -> tuple[list[tuple[str, str]], list[tuple]]:
            p = OutputParser(tools=tools, declared_only=True, stream_args=True)
            events: list[tuple] = []
            for ch in chunks:
                events.extend(p.feed(ch))
            events.extend(p.finish())
            completed: list[tuple[str, str]] = []
            active_name: str | None = None
            active_parts: list[str] = []
            for ev in events:
                if ev[0] == "tool_call_start":
                    self.assertIsNone(active_name)
                    active_name = ev[1]
                    active_parts = []
                elif ev[0] == "tool_call_args":
                    self.assertIsNotNone(active_name)
                    # Ensure an odd backslash escape or \uXXXX is never split mid-sequence.
                    trailing_bs = len(ev[1]) - len(ev[1].rstrip("\\"))
                    self.assertEqual(trailing_bs % 2, 0)
                    active_parts.append(ev[1])
                elif ev[0] == "tool_call_done":
                    self.assertEqual(ev[1], active_name)
                    glued = "".join(active_parts)
                    self.assertEqual(glued, ev[2])
                    completed.append((ev[1], glued))
                    active_name = None
                    active_parts = []
                elif ev[0] == "tool_call_abort":
                    self.fail(f"unexpected abort: {ev}")
                elif ev[0] == "tool_call":
                    completed.append((ev[1], ev[2]))
            self.assertIsNone(active_name)
            return completed, events

        # 1-char, seeded random chunks, and whole string.
        rng = random.Random(10532)
        rand_chunks: list[str] = []
        i = 0
        while i < len(sample):
            step = rng.randint(1, 7)
            rand_chunks.append(sample[i:i + step])
            i += step
        for label, chunks in (("single_char", list(sample)), ("random", rand_chunks), ("whole", [sample])):
            with self.subTest(chunking=label):
                completed, _ = collect_stream(chunks)
                self.assertEqual(len(completed), len(nonstream))
                for (name_s, args_s), (_, name_n, args_n) in zip(completed, nonstream):
                    self.assertEqual(name_s, name_n)
                    self.assertEqual(json.loads(args_s), json.loads(args_n))

        # Verify arguments start streaming before the closing brace arrives.
        p = OutputParser(tools=["write_file"], declared_only=True, stream_args=True)
        ev1 = p.feed('[TOOL_CALLS]write_file[ARGS]{"path":"f.py","content":"' + ("x" * 200))
        self.assertTrue(any(e[0] == "tool_call_start" and e[1] == "write_file" for e in ev1))
        self.assertTrue(any(e[0] == "tool_call_args" for e in ev1))
        self.assertFalse(any(e[0] == "tool_call_done" for e in ev1))
        ev2 = p.feed('"}', final=True)
        self.assertTrue(any(e[0] == "tool_call_done" for e in ev2))

    def test_stream_args_abort_on_truncated_or_broken_json(self) -> None:
        cases = (
            '[TOOL_CALLS]write_file[ARGS]{"path":"a.py","content":"unterminated',
            '[TOOL_CALLS]write_file[ARGS]{"path":"a.py", broken}',
            '[TOOL_CALLS]write_file[ARGS]{"bad": NaN}',
            '[TOOL_CALLS]write_file[ARGS]{"a":[1,2]}',
        )
        for text in cases:
            with self.subTest(text=text):
                p = OutputParser(tools=["write_file"], declared_only=True, stream_args=True)
                events = p.feed(text, final=True)
                if text.endswith("2]}"):
                    self.assertTrue(any(e[0] == "tool_call_done" for e in events))
                    self.assertFalse(any(e[0] == "tool_call_abort" for e in events))
                else:
                    self.assertFalse(any(e[0] == "tool_call_done" for e in events))
                    self.assertFalse(any(e[0] == "tool_call" for e in events))
                    self.assertTrue(any(e[0] == "tool_call_abort" for e in events))

    def test_stream_args_undeclared_tool_stays_text(self) -> None:
        raw = '[TOOL_CALLS]secret[ARGS]{"x":1}'
        p = OutputParser(tools=["calc"], declared_only=True, stream_args=True)
        events = p.feed(raw, final=True)
        self.assertEqual(events, [("content", raw)])

    def test_stream_args_recovers_after_unclosed_quote_on_genuine_special_token(self) -> None:
        p = OutputParser(tools=["calc"], declared_only=True, stream_args=True)
        events: list[tuple] = []
        for text, special in (
            ("[TOOL_CALLS]", "[TOOL_CALLS]"),
            ('calc[ARGS]{"bad[ARGS]{"a":1}}', None),
            ("[TOOL_CALLS]", "[TOOL_CALLS]"),
            ('calc[ARGS]{"ok":2}', None),
        ):
            events.extend(p.feed(text, special=special))
        events.extend(p.finish())
        self.assertTrue(any(e[0] == "tool_call_abort" for e in events))
        done = [e for e in events if e[0] == "tool_call_done"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0][1], "calc")
        self.assertEqual(json.loads(done[0][2]), {"ok": 2})

    def test_stop_filter_holds_partial_match(self) -> None:
        sf = StopFilter(["STOP", "END"])
        pieces = ["hello ST", "OP rest"]
        out = "".join(sf.feed(p) for p in pieces)
        self.assertEqual(out, "hello ")
        self.assertEqual(sf.hit, "STOP")
        self.assertEqual(sf.feed("more"), "")
        self.assertEqual(sf.flush(), "")
        sf2 = StopFilter(["STOP"])
        self.assertEqual(sf2.feed("abc ST"), "abc ")
        self.assertEqual(sf2.flush(), "ST")
        self.assertIsNone(sf2.hit)


FAKE_ENGINE = r'''#!/usr/bin/env python3
import os
import select
import sys


def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


out("INFO engine=fake arch=nemochonk vocab=300 gpus=1")
out("READY %s stop" % os.environ.get("FAKE_CTX", "4096"))

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line in ("QUIT", "EXIT"):
        break
    if line == "STOP":
        continue
    if not line.startswith("GEN "):
        out("ERR bad_command")
        continue
    parts = line.split()
    try:
        max_new = int(parts[1])
    except (IndexError, ValueError):
        out("ERR invalid_max_new")
        continue
    prompt_csv = parts[-1]
    prompt_n = len(prompt_csv.split(",")) if prompt_csv else 0
    err = os.environ.get("FAKE_ERR")
    if err:
        out("ERR " + err)
        continue
    if os.environ.get("FAKE_PP") == "1":
        out("PP %d %d 2.50 100.00" % (prompt_n, prompt_n))
    if os.environ.get("FAKE_RESUME"):
        out("RESUME " + os.environ["FAKE_RESUME"])
    tokens = [int(x) for x in os.environ.get("FAKE_TOKENS", "").split(",") if x != ""]
    if max_new >= 0 and len(tokens) > max_new:
        tokens = tokens[:max_new]
    if os.environ.get("FAKE_WAIT_STOP") == "1":
        emitted = 0
        if tokens:
            out("T %d" % tokens[0])
            emitted = 1
            tokens = tokens[1:]
        stopped = False
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if ready:
                ln = sys.stdin.readline()
                if not ln:
                    break
                if ln.strip() == "STOP":
                    stopped = True
                    break
                if ln.strip() in ("QUIT", "EXIT"):
                    raise SystemExit(0)
        finish = "stopped" if stopped else "stop"
        out("DONE %d %d 2.50 1.00 %s %s 0 0" % (emitted, prompt_n, finish, os.environ.get("FAKE_REUSED", "0")))
        continue
    for tid in tokens:
        out("T %d" % tid)
    finish = os.environ.get("FAKE_FINISH", "stop")
    out("DONE %d %d 2.50 1.00 %s %s 7 11" % (len(tokens), prompt_n, finish, os.environ.get("FAKE_REUSED", "0")))
'''


CONTROLLED_ENGINE = r"""#!/usr/bin/env python3
import json
import os
import queue
import sys
import threading
import time


def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


events_path = os.environ.get("FAKE_EVENTS")


def note(event, **fields):
    if not events_path:
        return
    row = {"event": event, "at": time.monotonic(), **fields}
    with open(events_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


out("INFO engine=fake arch=nemochonk vocab=300 gpus=1")
out("READY %s stop" % os.environ.get("FAKE_CTX", "4096"))
tokens = [int(x) for x in os.environ.get("FAKE_TOKENS", "").split(",") if x != ""]
slow_reqs = {int(x) for x in os.environ.get("FAKE_SLOW_REQUESTS", "1").split(",") if x.strip()}
slow_seconds = float(os.environ.get("FAKE_SLOW_SECONDS", "2.0"))
slow_mode = os.environ.get("FAKE_SLOW_MODE", "decode")
stop = threading.Event()
lines = queue.Queue()


def read_stdin():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "STOP":
            stop.set()
            note("stop")
            continue
        lines.put(line)
    lines.put("QUIT")


threading.Thread(target=read_stdin, daemon=True).start()
request_n = 0
while True:
    line = lines.get()
    if line in ("QUIT", "EXIT"):
        break
    if not line.startswith("GEN "):
        out("ERR bad_command")
        continue
    request_n += 1
    stop.clear()
    parts = line.split()
    try:
        max_new = int(parts[1])
    except (IndexError, ValueError):
        out("ERR invalid_max_new")
        continue
    prompt_csv = parts[-1]
    prompt_tokens = prompt_csv.split(",") if prompt_csv else []
    prompt_n = len(prompt_tokens)
    first_token = prompt_tokens[0] if prompt_tokens else ""
    slow = request_n in slow_reqs
    note("request", n=request_n, prompt=first_token, prompt_n=prompt_n, max_new=max_new, slow=slow)
    emitted = 0
    stopped = False
    if slow and slow_mode == "prefill":
        total = max(1, prompt_n)
        t0 = time.monotonic()
        while time.monotonic() - t0 < slow_seconds:
            elapsed = time.monotonic() - t0
            done = min(total, max(1, int(total * elapsed / slow_seconds)))
            out("PP %d %d %.2f %.2f" % (
                done, total, max(1.0, elapsed * 1000.0), max(0.1, done / max(elapsed, 0.001))))
            left = slow_seconds - (time.monotonic() - t0)
            if left <= 0 or stop.wait(min(0.05, left)):
                stopped = stop.is_set()
                break
        if not stopped:
            for tid in tokens[:max_new]:
                out("T %d" % tid)
                emitted += 1
    elif slow and slow_mode == "decode":
        if tokens[:max_new]:
            out("T %d" % tokens[0])
            emitted = 1
        if stop.wait(slow_seconds):
            stopped = True
        else:
            for tid in tokens[1:max_new]:
                out("T %d" % tid)
                emitted += 1
    else:
        for tid in tokens[:max_new]:
            out("T %d" % tid)
            emitted += 1
    finish = "stopped" if stopped else "stop"
    out("DONE %d %d 2.50 1.00 %s 0 0 0" % (emitted, prompt_n, finish))
    note("done", n=request_n, made=emitted, finish=finish)
"""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class FakeServerHarness:
    def __init__(self, tmp: Path, tokens: list[int], *, env: dict[str, str] | None = None,
                 ctx: int = 4096, script: str = FAKE_ENGINE,
                 extra_args: list[str] | None = None):
        self.tmp = tmp
        self.model = tmp / "Test-NemoChonk.strata"
        self.model.write_bytes(b"")
        self.tok_dir = make_tokenizer(tmp / "tokenizer-serve")
        self.tokenizer = Tokenizer(self.tok_dir)
        self.fake = tmp / "fake-ncx"
        self.fake.write_text(script, encoding="utf-8")
        self.fake.chmod(0o755)
        self.port = free_port()
        self.ctx = ctx
        child_env = os.environ.copy()
        child_env["FAKE_TOKENS"] = ",".join(str(t) for t in tokens)
        child_env["FAKE_CTX"] = str(ctx)
        child_env.update(env or {})
        self.proc = subprocess.Popen(
            [
                sys.executable, "-m", "server",
                "--model", str(self.model),
                "--tokenizer", str(self.tok_dir),
                "--ncx", str(self.fake),
                "--ctx", str(ctx),
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--ready-timeout", "15",
                *(extra_args or []),
            ],
            cwd=ROOT,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def wait_ready(self, timeout: float = 15.0) -> None:
        deadline = time.time() + timeout
        last_error: Exception | None = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                stderr = self.proc.stderr.read() if self.proc.stderr else ""
                raise AssertionError(f"server exited early ({self.proc.returncode}): {stderr}")
            try:
                status, body = self.request("GET", "/health")
                if status == 200 and json.loads(body).get("status") == "ok":
                    return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
            time.sleep(0.05)
        raise AssertionError(f"server did not become ready: {last_error}")

    def request(self, method: str, path: str, payload: object | None = None,
                raw: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            hdrs = {"Connection": "close"}
            if headers:
                hdrs.update(headers)
            body = raw
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
            if body is not None:
                hdrs.setdefault("Content-Length", str(len(body)))
            conn.request(method, path, body=body, headers=hdrs)
            response = conn.getresponse()
            data = response.read()
            return response.status, data
        finally:
            conn.close()

    def chat(self, payload: dict) -> tuple[int, dict]:
        status, data = self.request("POST", "/v1/chat/completions", payload=payload)
        return status, json.loads(data.decode("utf-8"))

    def sse(self, payload: dict) -> tuple[int, list[dict], bool]:
        status, data = self.request("POST", "/v1/chat/completions", payload=payload)
        events: list[dict] = []
        done = False
        for block in data.decode("utf-8").split("\n\n"):
            block = block.strip()
            if not block or block.startswith(":"):
                continue
            for line in block.splitlines():
                if line.startswith("data: "):
                    value = line[6:]
                    if value == "[DONE]":
                        done = True
                    else:
                        events.append(json.loads(value))
        return status, events, done

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for pipe in (self.proc.stdout, self.proc.stderr):
            if pipe is not None:
                pipe.close()


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def wait_events(path: Path, predicate, timeout: float = 8.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = read_events(path)
        if predicate(rows):
            return rows
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for events in {path}: {read_events(path)!r}")


def open_raw_post(port: int, payload: dict) -> socket.socket:
    body = json.dumps(payload).encode("utf-8")
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    request = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body
    sock.sendall(request)
    return sock


def recv_until(sock: socket.socket, needle: bytes, timeout: float = 8.0) -> bytes:
    sock.settimeout(0.2)
    data = b""
    deadline = time.monotonic() + timeout
    while needle not in data and time.monotonic() < deadline:
        try:
            chunk = sock.recv(65536)
        except socket.timeout:
            continue
        if not chunk:
            break
        data += chunk
    return data


class HttpServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_obj.cleanup)
        self.tmp = Path(self.tmp_obj.name)

    def make_harness(self, tokens: list[int], **kwargs: object) -> tuple[FakeServerHarness, Tokenizer]:
        harness = FakeServerHarness(self.tmp, tokens, **kwargs)
        self.addCleanup(harness.close)
        harness.wait_ready()
        return harness, harness.tokenizer

    def make_controlled(self, tokens: list[int], *, slow_mode: str = "decode",
                        slow_seconds: float = 3.0,
                        env: dict[str, str] | None = None) -> tuple[FakeServerHarness, Path]:
        events = self.tmp / f"events-{time.monotonic_ns()}.jsonl"
        child_env = {
            "FAKE_SLOW_REQUESTS": "1",
            "FAKE_SLOW_MODE": slow_mode,
            "FAKE_SLOW_SECONDS": str(slow_seconds),
            "FAKE_EVENTS": str(events),
            **(env or {}),
        }
        harness = FakeServerHarness(self.tmp, tokens, env=child_env, script=CONTROLLED_ENGINE)
        self.addCleanup(harness.close)
        harness.wait_ready()
        return harness, events

    def test_models_health_and_validation(self) -> None:
        harness, _tok = self.make_harness([])
        status, data = harness.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        models = json.loads(data)
        self.assertEqual(models["object"], "list")
        model = models["data"][0]
        self.assertEqual(model["id"], "Test-NemoChonk")
        self.assertEqual(model["context_length"], 4096)
        self.assertEqual(model["status"], {"value": "loaded"})
        self.assertEqual(model["max_model_len"], 4096)
        self.assertEqual(model["max_context_length"], 4096)
        self.assertEqual(model["limit"], {"context": 4096, "output": 4088})
        self.assertEqual(model["meta"], {"n_ctx": 4096, "llamaswap": {"max_output_tokens": 4088}})
        self.assertEqual(model["architecture"], {"input_modalities": ["text"], "output_modalities": ["text"]})
        status, data = harness.request("GET", "/v1/models/Test-NemoChonk")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["id"], "Test-NemoChonk")
        status, data = harness.request("GET", "/v1/status")
        self.assertEqual(status, 200)
        server_status = json.loads(data)
        self.assertEqual(server_status["service"], "strata")
        self.assertEqual(server_status["model"], "Test-NemoChonk")
        self.assertTrue(server_status["loaded"])
        self.assertEqual(server_status["context"], {"native": 4096, "max_positions": 4096})
        self.assertEqual(server_status["cache_max_tokens"], 4096)
        self.assertEqual(server_status["concurrency"], {"serving": 1, "requested": 1})
        status, _ = harness.request("GET", "/v1/models/nope")
        self.assertEqual(status, 404)
        status, _ = harness.request("GET", "/missing")
        self.assertEqual(status, 404)

        base = {"model": "Test-NemoChonk", "messages": [{"role": "user", "content": "hi"}]}
        bad_cases = [
            ({**base, "response_format": {"type": "json_object"}}, "response_format"),
            ({**base, "logprobs": True}, "logprobs"),
            ({**base, "presence_penalty": 1.2}, "presence_penalty"),
            ({**base, "frequency_penalty": 0.5}, "frequency_penalty"),
            ({**base, "repetition_penalty": 1.1}, "repetition_penalty"),
            ({**base, "n": 2}, "n"),
            ({**base, "tools": [{"type": "web_search"}]}, "function tools"),
            ({**base, "tool_choice": "required"}, "tool_choice"),
            ({**base, "parallel_tool_calls": False}, "parallel_tool_calls"),
            ({**base, "unknown_field": 1}, "unsupported request field"),
            ({**base, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "image"),
        ]
        for payload, needle in bad_cases:
            with self.subTest(payload=payload):
                status, body = harness.chat(payload)
                self.assertEqual(status, 400, body)
                if needle is not None:
                    self.assertIn(needle, body["error"]["message"])
        status, body = harness.request("POST", "/v1/chat/completions", raw=b"{not json")
        self.assertEqual(status, 400)
        self.assertIn("invalid JSON", json.loads(body)["error"]["message"])

    def test_request_sampling_defaults_and_validation(self) -> None:
        prepared = prepare_chat_request({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(prepared.sampling["temperature"], 1.0)
        self.assertEqual(prepared.sampling["top_p"], 1.0)
        self.assertEqual(prepared.sampling["min_p"], 0.005)
        prepared = prepare_chat_request({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0, "top_p": 0.5, "min_p": 0, "top_k": 7, "seed": 9,
            "prompt_cache_key": "conv-1", "service_tier": "auto",
        })
        self.assertEqual(prepared.sampling, {
            "temperature": 0.0, "top_p": 0.5, "min_p": 0.0, "top_k": 7, "seed": 9,
        })
        with self.assertRaises(ValueError):
            prepare_chat_request({"messages": [{"role": "user", "content": "hi"}], "service_tier": "gold"})
        with self.assertRaises(ValueError):
            prepare_chat_request({"messages": [{"role": "user", "content": "hi"}], "prompt_cache_key": ["x"]})
        prepared = prepare_chat_request({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 1024,
            "strata_session": "session-1",
            "strata_yield": True,
            "strata_yield_tools": ["subagent"],
            "strata_checkpoint": False,
            "strata_drop": True,
            "strata_prefix": {"messages": 1},
            "strata_priority": 3,
        })
        self.assertEqual(prepared.effort, "high")

    def test_pi_strata_hints_are_accepted(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("ok", parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        status, body = harness.chat({
            "model": "Test-NemoChonk",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low",
            "reasoning_budget_tokens": 1024,
            "strata_session": "session-1",
            "strata_yield": False,
            "strata_yield_tools": ["subagent"],
            "strata_checkpoint": False,
            "strata_drop": True,
            "strata_prefix": {"messages": 1},
            "strata_priority": 3,
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_context_overflow(self) -> None:
        harness, _tok = self.make_harness([], ctx=64)
        payload = {"model": "m", "messages": [{"role": "user", "content": "x" * 200}]}
        status, body = harness.chat(payload)
        self.assertEqual(status, 400)
        self.assertIn("never truncated", body["error"]["message"])

    def test_nonstream_content_reasoning_and_usage(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("[THINK]think[/THINK]answer", parse_special=True)
        harness.close()
        harness, tok = self.make_harness(tokens, env={"FAKE_RESUME": "3", "FAKE_REUSED": "3"})
        status, body = harness.chat({
            "model": "Test-NemoChonk",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200, body)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "answer")
        self.assertEqual(choice["message"]["reasoning_content"], "think")
        self.assertEqual(body["model"], "Test-NemoChonk")
        usage = body["usage"]
        self.assertEqual(usage["completion_tokens"], len(tokens))
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 3)
        self.assertGreater(usage["completion_tokens_details"]["reasoning_tokens"], 0)
        self.assertEqual(usage["service_tier"], "standard")
        self.assertGreater(usage["prompt_tokens"], 0)

    def test_nonstream_tool_call_and_length(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode('[THINK]r[/THINK][TOOL_CALLS]weather[ARGS]{"city":"Paris"}', parse_special=True)
        harness.close()
        harness, tok = self.make_harness(tokens)
        status, body = harness.chat({
            "model": "m",
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200, body)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], None)
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["type"], "function")
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(call["function"]["name"], "weather")
        self.assertEqual(call["function"]["arguments"], '{"city": "Paris"}')
        self.assertEqual(choice["message"]["reasoning_content"], "r")

    def test_eos_token_not_in_output_and_length_finish(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("hello", parse_special=True) + [tok.ids["</s>"]]
        harness.close()
        harness, _tok = self.make_harness(tokens, env={"FAKE_FINISH": "length"})
        status, body = harness.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "hello")
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.assertEqual(body["choices"][0]["message"].get("tool_calls"), None)

    def test_stop_sequence_cuts_content_and_reports_stop(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("hello world end", parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        status, body = harness.chat({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": " world",
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "hello")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

    def test_stop_protocol_sends_stop_to_engine(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("STOPME rest", parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens, env={"FAKE_WAIT_STOP": "1"})
        status, body = harness.chat({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "S",
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

    def test_raw_output_dump_before_parsing(self) -> None:
        probe_dir = make_tokenizer(self.tmp / "probe-tokenizer")
        probe = Tokenizer(probe_dir)
        raw_call = '[TOOL_CALLS]calc[ARGS]{"x": "broken'
        tokens = probe.encode(raw_call, parse_special=True)
        raw_dir = self.tmp / "raw" / "nested"
        harness = FakeServerHarness(
            self.tmp, tokens, extra_args=["--raw-output-dir", str(raw_dir)]
        )
        self.addCleanup(harness.close)
        harness.wait_ready()
        status, body = harness.chat({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], raw_call)
        files = list(raw_dir.glob("chatcmpl-*.json"))
        self.assertEqual(len(files), 1)
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["raw_token_ids"], tokens)
        self.assertEqual(payload["raw_text"], probe.decode(tokens))
        self.assertEqual(payload["finish_reason"], "stop")
        self.assertNotIn("error", payload)

    def test_streaming_chunks_usage_and_tool_calls(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode("[THINK]why[/THINK]hello", parse_special=True) + [tok.ids["</s>"]]
        harness.close()
        harness, _tok = self.make_harness(tokens, env={"FAKE_PP": "1", "FAKE_RESUME": "2", "FAKE_REUSED": "2"})
        status, events, done = harness.sse({
            "model": "Test-NemoChonk",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        self.assertTrue(all("error" not in e for e in events))
        self.assertEqual(events[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        reasoning = "".join(
            e["choices"][0]["delta"].get("reasoning_content", "")
            for e in events if e.get("choices")
        )
        content = "".join(
            e["choices"][0]["delta"].get("content", "")
            for e in events if e.get("choices") and "content" in e["choices"][0]["delta"]
        )
        self.assertEqual(reasoning, "why")
        self.assertEqual(content, "hello")
        finish = [e for e in events if e.get("choices") and e["choices"][0].get("finish_reason")]
        self.assertEqual(len(finish), 1)
        self.assertEqual(finish[0]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("usage", finish[0])
        usage_chunk = [e for e in events if e.get("usage")]
        self.assertEqual(len(usage_chunk), 1)
        self.assertEqual(usage_chunk[0]["choices"], [])
        usage = usage_chunk[0]["usage"]
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 2)
        self.assertGreater(usage["completion_tokens"], 0)

    def test_streaming_without_include_usage_has_usage_on_finish(self) -> None:
        tokens = [ord("o"), ord("k")]
        harness, _tok = self.make_harness(tokens)
        status, events, done = harness.sse({
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        finish = events[-1]
        self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
        self.assertIn("usage", finish)
        content = "".join(
            e["choices"][0]["delta"].get("content", "")
            for e in events if e.get("choices")
        )
        self.assertEqual(content, "ok")

    def test_streaming_tool_call(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode('[TOOL_CALLS]calc[ARGS]{"x":2,"label":"ok"}', parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        status, events, done = harness.sse({
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "calc"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        calls = [
            tc
            for e in events if e.get("choices")
            for tc in e["choices"][0]["delta"].get("tool_calls", [])
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["index"], 0)
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(calls[0]["function"]["name"], "calc")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"x": 2, "label": "ok"})
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_streaming_tool_call_live_args_opt_in(self) -> None:
        harness, tok = self.make_harness([])
        tokens = tok.encode('[TOOL_CALLS]calc[ARGS]{"x":2,"label":"ok"}', parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens, env={"STRATA_STREAM_TOOL_ARGS": "1"})
        status, events, done = harness.sse({
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "calc"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        calls = [
            tc
            for e in events if e.get("choices")
            for tc in e["choices"][0]["delta"].get("tool_calls", [])
        ]
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[0]["index"], 0)
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(calls[0]["function"]["name"], "calc")
        self.assertEqual(calls[0]["function"]["arguments"], "")
        for frag in calls[1:]:
            self.assertEqual(frag["index"], 0)
            self.assertNotIn("id", frag)
            self.assertNotIn("type", frag)
            self.assertNotIn("name", frag["function"])
        glued = "".join(c["function"]["arguments"] for c in calls)
        self.assertEqual(json.loads(glued), {"x": 2, "label": "ok"})
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_streaming_malformed_call_recovers_and_keeps_alive(self) -> None:
        tools = [{"type": "function", "function": {"name": "vehir_shell", "parameters": {"type": "object"}}}]
        good = {"request": {"nested": [1, {"literal": "[TOOL_CALLS]"}], "quoted": 'a"b'}}
        pieces = [
            ("[THINK]", True), ("plan", False), ("[/THINK]", True),
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True), (json.dumps(good), False),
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
        ]
        harness, tok = self.make_harness([])
        tokens: list[int] = []
        for text, is_special in pieces:
            tokens.extend([tok.ids[text]] if is_special else tok.encode(text, parse_special=False))
        harness.close()
        harness, _tok = self.make_harness(tokens)
        req = {"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": tools}
        ns_status, ns_body = harness.chat(req)
        self.assertEqual(ns_status, 200, ns_body)
        ns_calls = [
            (c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in ns_body["choices"][0]["message"]["tool_calls"]
        ]
        self.assertEqual(len(ns_calls), 3)

        st_status, events, done = harness.sse({**req, "stream": True})
        self.assertEqual(st_status, 200)
        self.assertTrue(done)
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        assembled: dict[int, tuple[str, str, str]] = {}
        reasoning = []
        for e in events:
            if not e.get("choices"):
                continue
            delta = e["choices"][0]["delta"]
            reasoning.append(delta.get("reasoning_content", ""))
            for tc in delta.get("tool_calls", []):
                idx = tc["index"]
                if idx not in assembled:
                    self.assertEqual(tc["type"], "function")
                    self.assertTrue(tc["id"])
                    assembled[idx] = (tc["id"], tc["function"]["name"], tc["function"]["arguments"])
                else:
                    self.assertNotIn("id", tc)
                    cid, name, args = assembled[idx]
                    assembled[idx] = (cid, name, args + tc["function"]["arguments"])
        self.assertEqual(list(assembled), [0, 1, 2])
        self.assertEqual(len({v[0] for v in assembled.values()}), 3)
        st_calls = [(v[1], json.loads(v[2])) for v in assembled.values()]
        self.assertEqual(st_calls, ns_calls)
        self.assertEqual("".join(reasoning), "plan")

        # Slow buffered tool call must emit SSE keep-alive comments without breaking JSON.
        slow_script = FAKE_ENGINE.replace(
            "import os\n", "import os\nimport time\n", 1
        ).replace(
            '    for tid in tokens:\n        out("T %d" % tid)',
            '    for tid in tokens:\n        time.sleep(0.02)\n        out("T %d" % tid)',
        )
        slow_pieces = [
            ("[TOOL_CALLS]", True), ("vehir_shell", False), ("[ARGS]", True),
            ('{"request":"' + ("x" * 30) + '"}', False),
        ]
        slow_tokens: list[int] = []
        for text, is_special in slow_pieces:
            slow_tokens.extend([tok.ids[text]] if is_special else tok.encode(text, parse_special=False))
        harness2, _ = self.make_harness(slow_tokens, script=slow_script, env={"STRATA_QUEUE_BEAT_S": "0.2"})
        status, raw = harness2.request("POST", "/v1/chat/completions", payload={**req, "stream": True})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(raw.count(b": keep-alive\n\n"), 1, raw)
        self.assertIn(b"data: [DONE]\n\n", raw)
        data_events = [
            json.loads(line[6:])
            for line in raw.decode("utf-8").splitlines()
            if line.startswith("data: ") and line[6:] != "[DONE]"
        ]
        slow_calls = [
            tc for e in data_events if e.get("choices")
            for tc in e["choices"][0]["delta"].get("tool_calls", [])
        ]
        self.assertEqual(len(slow_calls), 1)
        self.assertEqual(json.loads(slow_calls[0]["function"]["arguments"]), {"request": "x" * 30})
        self.assertEqual(data_events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_streaming_tool_call_matches_nonstream_and_handles_multiple(self) -> None:
        raw = (
            '[TOOL_CALLS]write_file[ARGS]{"path":"a.txt","text":"line1\\nline2 \\u041f"} '
            '[TOOL_CALLS]noop[ARGS]{}'
            '[TOOL_CALLS]calc[ARGS]{"nested":[{"a":1,"b":true}]}'
        )
        tools = [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in ("write_file", "noop", "calc")
        ]
        harness, tok = self.make_harness([])
        tokens = tok.encode(raw, parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        ns_status, ns_body = harness.chat({"model": "m", "messages": [{"role": "user", "content": "go"}], "tools": tools})
        self.assertEqual(ns_status, 200, ns_body)
        ns_calls = ns_body["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(ns_calls), 3)

        st_status, events, done = harness.sse({
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "go"}],
            "tools": tools,
        })
        self.assertEqual(st_status, 200)
        self.assertTrue(done)
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        assembled: dict[int, dict[str, str]] = {}
        for e in events:
            if not e.get("choices"):
                continue
            for tc in e["choices"][0]["delta"].get("tool_calls", []):
                idx = tc["index"]
                if idx not in assembled:
                    self.assertIn("id", tc)
                    self.assertEqual(tc["type"], "function")
                    assembled[idx] = {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                else:
                    self.assertNotIn("id", tc)
                    assembled[idx]["arguments"] += tc["function"]["arguments"]
        self.assertEqual(len(assembled), 3)
        for i, ns in enumerate(ns_calls):
            self.assertEqual(assembled[i]["name"], ns["function"]["name"])
            self.assertEqual(json.loads(assembled[i]["arguments"]), json.loads(ns["function"]["arguments"]))

    def test_streaming_tool_call_aborts_on_truncated_or_broken_json(self) -> None:
        tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]
        for raw in (
            '[TOOL_CALLS]write_file[ARGS]{"path":"a.py","content":"cut off',
            '[TOOL_CALLS]write_file[ARGS]{"path":"a.py", broken}',
        ):
            with self.subTest(raw=raw):
                harness, tok = self.make_harness([])
                tokens = tok.encode(raw, parse_special=True)
                harness.close()
                harness, _tok = self.make_harness(tokens)
                status, events, done = harness.sse({
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "user", "content": "go"}],
                    "tools": tools,
                })
                self.assertEqual(status, 200)
                self.assertTrue(done)
                self.assertNotEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_tool_calls_are_filtered_by_tool_choice_and_declared_tools(self) -> None:
        raw_call = '[TOOL_CALLS]calc[ARGS]{"x":1}'
        harness, tok = self.make_harness([])
        tokens = tok.encode(raw_call, parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        calc_tool = {"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}
        other_tool = {"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}}
        for payload in (
            {"messages": [{"role": "user", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "none", "tools": [calc_tool]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": [other_tool]},
        ):
            with self.subTest(payload=payload):
                status, body = harness.chat(payload)
                self.assertEqual(status, 200, body)
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["content"], raw_call)
                self.assertNotIn("tool_calls", choice["message"])
        status, body = harness.chat({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [calc_tool],
        })
        self.assertEqual(status, 200, body)
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "calc")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["arguments"], '{"x": 1}')

    def test_truncated_args_without_tools_is_text_not_empty_call(self) -> None:
        raw = "[TOOL_CALLS]calc[ARGS]"
        harness, tok = self.make_harness([])
        tokens = tok.encode(raw, parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        for payload in (
            {"messages": [{"role": "user", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "none"},
        ):
            with self.subTest(payload=payload):
                status, body = harness.chat(payload)
                self.assertEqual(status, 200, body)
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["content"], raw)
                self.assertNotIn("tool_calls", choice["message"])

    def test_streaming_filtered_tool_call_is_content(self) -> None:
        raw_call = '[TOOL_CALLS]calc[ARGS]{"x":1}'
        harness, tok = self.make_harness([])
        tokens = tok.encode(raw_call, parse_special=True)
        harness.close()
        harness, _tok = self.make_harness(tokens)
        status, events, done = harness.sse({
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        calls = [
            tc
            for e in events if e.get("choices")
            for tc in e["choices"][0]["delta"].get("tool_calls", [])
        ]
        self.assertEqual(calls, [])
        content = "".join(
            e["choices"][0]["delta"].get("content", "")
            for e in events if e.get("choices")
        )
        self.assertEqual(content, raw_call)
        finishes = [e["choices"][0]["finish_reason"] for e in events
                    if e.get("choices") and e["choices"][0].get("finish_reason")]
        self.assertEqual(finishes, ["stop"])

    def test_disconnect_during_prefill_or_decode_stops_and_drains(self) -> None:
        tokens = [ord(c) for c in "hello"]
        for mode in ("prefill", "decode"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    harness, events = self.make_controlled(tokens, slow_mode=mode, slow_seconds=3.0,
                                                           env={"STRATA_QUEUE_BEAT_S": "0.2"})
                    payload = {
                        "model": "m", "stream": stream, "max_tokens": 10,
                        "messages": [{"role": "user", "content": "first"}],
                    }
                    sock = open_raw_post(harness.port, payload)
                    try:
                        wait_events(events, lambda rows: any(r["event"] == "request" for r in rows))
                        time.sleep(0.1)
                    finally:
                        sock.close()
                    rows = wait_events(events, lambda rs: any(r["event"] == "done" for r in rs))
                    self.assertEqual([r["finish"] for r in rows if r["event"] == "done"], ["stopped"])
                    wait_events(events, lambda rs: any(r["event"] == "stop" for r in rs))
                    status, body = harness.chat({
                        "model": "m", "max_tokens": 10,
                        "messages": [{"role": "user", "content": "second"}],
                    })
                    self.assertEqual(status, 200, body)
                    self.assertEqual(body["choices"][0]["message"]["content"], "hello")
                    self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                    rows = read_events(events)
                    self.assertEqual([r["n"] for r in rows if r["event"] == "request"], [1, 2])
                    self.assertEqual(len([r for r in rows if r["event"] == "stop"]), 1)
                    if stream:
                        # Drain the streamed record too; the cancelled stream has no answer requirement.
                        pass

    def test_cancelled_queued_request_never_starts_or_stops_the_active_one(self) -> None:
        tokens = [ord(c) for c in "hello"]
        for stream in (False, True):
            with self.subTest(stream=stream):
                harness, events = self.make_controlled(tokens, slow_mode="decode", slow_seconds=1.2,
                                                       env={"STRATA_QUEUE_BEAT_S": "0.2"})
                first: dict[str, tuple[int, dict]] = {}

                def run_first() -> None:
                    first["result"] = harness.chat({
                        "model": "m", "max_tokens": 10,
                        "messages": [{"role": "user", "content": "first"}],
                    })

                thread = threading.Thread(target=run_first)
                thread.start()
                try:
                    wait_events(events, lambda rows: any(r["event"] == "request" for r in rows))
                    queued = open_raw_post(harness.port, {
                        "model": "m", "stream": stream, "max_tokens": 10,
                        "messages": [{"role": "user", "content": "queued"}],
                    })
                    if stream:
                        head = recv_until(queued, b'"role":"assistant"', timeout=3.0)
                        self.assertIn(b'"role":"assistant"', head)
                    time.sleep(0.2)
                    queued.close()
                    thread.join(timeout=8.0)
                    self.assertFalse(thread.is_alive())
                    status, body = first["result"]
                    self.assertEqual(status, 200, body)
                    self.assertEqual(body["choices"][0]["message"]["content"], "hello")
                    self.assertEqual(body["choices"][0]["finish_reason"], "stop")
                    time.sleep(0.3)
                    rows = read_events(events)
                    self.assertEqual([r["n"] for r in rows if r["event"] == "request"], [1])
                    self.assertEqual([r for r in rows if r["event"] == "stop"], [])
                    status, body = harness.chat({
                        "model": "m", "max_tokens": 10,
                        "messages": [{"role": "user", "content": "third"}],
                    })
                    self.assertEqual(status, 200, body)
                    self.assertEqual(body["choices"][0]["message"]["content"], "hello")
                    rows = read_events(events)
                    self.assertEqual([r["n"] for r in rows if r["event"] == "request"], [1, 2])
                finally:
                    thread.join(timeout=1.0)

    def test_streamed_request_waiting_in_queue_gets_keepalives(self) -> None:
        tokens = [ord(c) for c in "hello"]
        harness, events = self.make_controlled(tokens, slow_mode="decode", slow_seconds=1.5,
                                               env={"STRATA_QUEUE_BEAT_S": "0.2"})
        first: dict[str, tuple[int, dict]] = {}

        def run_first() -> None:
            first["result"] = harness.chat({
                "model": "m", "max_tokens": 10,
                "messages": [{"role": "user", "content": "first"}],
            })

        thread = threading.Thread(target=run_first)
        thread.start()
        try:
            wait_events(events, lambda rows: any(r["event"] == "request" for r in rows))
            sock = open_raw_post(harness.port, {
                "model": "m", "stream": True, "max_tokens": 10,
                "messages": [{"role": "user", "content": "queued stream"}],
            })
            try:
                sock.settimeout(0.2)
                data = b""
                deadline = time.monotonic() + 5.0
                while data.count(b": keep-alive") < 2 and time.monotonic() < deadline:
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    data += chunk
                self.assertGreaterEqual(data.count(b": keep-alive"), 2, data[-500:])
                data += recv_until(sock, b"data: [DONE]", timeout=8.0)
                self.assertIn(b"data: [DONE]", data)
                content = []
                finishes = []
                for line in data.decode("utf-8").splitlines():
                    if not line.startswith("data: ") or line[6:] == "[DONE]":
                        continue
                    payload = json.loads(line[6:])
                    for choice in payload.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if "content" in delta:
                            content.append(delta["content"])
                        if choice.get("finish_reason"):
                            finishes.append(choice["finish_reason"])
                self.assertEqual("".join(content), "hello")
                self.assertEqual(finishes, ["stop"])
            finally:
                sock.close()
            thread.join(timeout=8.0)
            self.assertFalse(thread.is_alive())
            status, body = first["result"]
            self.assertEqual(status, 200, body)
            self.assertEqual(body["choices"][0]["message"]["content"], "hello")
            rows = read_events(events)
            self.assertEqual([r["n"] for r in rows if r["event"] == "request"], [1, 2])
        finally:
            thread.join(timeout=1.0)

    def test_engine_error_mapping(self) -> None:
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "prompt_exceeds_ctx"})
        status, body = harness.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertEqual(body["error"]["code"], "prompt_exceeds_ctx")
        harness.close()
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "context_memory"})
        status, body = harness.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], "context_memory")
        self.assertIn("VRAM", body["error"]["message"])
        harness.close()
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "nonfinite_logits"})
        status, body = harness.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 502)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], "nonfinite_logits")
        harness.close()
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "boom"})
        status, body = harness.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 502)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertEqual(body["error"]["code"], "boom")

    def test_streaming_engine_error_emits_error_object(self) -> None:
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "boom"})
        status, events, done = harness.sse({
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        errors = [e for e in events if "error" in e]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error"]["type"], "server_error")
        self.assertEqual(errors[0]["error"]["code"], "boom")
        self.assertIn("boom", errors[0]["error"]["message"])
        harness.close()
        harness, _tok = self.make_harness([], env={"FAKE_ERR": "context_memory"})
        status, events, done = harness.sse({
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertTrue(done)
        errors = [e for e in events if "error" in e]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error"]["type"], "server_error")
        self.assertEqual(errors[0]["error"]["code"], "context_memory")
        self.assertIn("VRAM", errors[0]["error"]["message"])


class EngineClientTests(unittest.TestCase):
    def test_engine_protocol_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            fake = tmp / "fake-ncx"
            fake.write_text(FAKE_ENGINE, encoding="utf-8")
            fake.chmod(0o755)
            model = tmp / "m.strata"
            model.write_bytes(b"")
            old = os.environ.get("FAKE_TOKENS")
            old_ctx = os.environ.get("FAKE_CTX")
            os.environ["FAKE_TOKENS"] = "106,105"
            os.environ["FAKE_CTX"] = "256"
            os.environ["FAKE_PP"] = "1"
            def restore() -> None:
                os.environ.pop("FAKE_PP", None)
                for key, value in (("FAKE_TOKENS", old), ("FAKE_CTX", old_ctx)):
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
            self.addCleanup(restore)
            engine = NcxServeEngine(fake, model, 256, ready_timeout=10, log=lambda _line: None)
            try:
                engine.start()
                self.assertEqual(engine.wait_ready(timeout=10), 256)
                self.assertTrue(engine.can_stop)
                events = list(engine.generate([1, 2, 3], 8, {"temperature": 0.7, "top_p": 0.9}, None))
                kinds = [e[0] for e in events]
                self.assertIn("token", kinds)
                self.assertEqual(kinds[-1], "done")
                self.assertEqual(events[-1][1]["finish"], "stop")
                self.assertEqual(events[-1][1]["prompt_tokens"], 3)
            finally:
                engine.close()


class EngineQueueTests(unittest.TestCase):
    def _engine(self, tmp: Path, events: Path, env: dict[str, str]) -> NcxServeEngine:
        script = tmp / "controlled-ncx"
        script.write_text(CONTROLLED_ENGINE, encoding="utf-8")
        script.chmod(0o755)
        model = tmp / "m.strata"
        model.write_bytes(b"")
        full_env = {
            "FAKE_TOKENS": "104,105",
            "FAKE_SLOW_REQUESTS": "1",
            "FAKE_SLOW_SECONDS": "0.8",
            "FAKE_SLOW_MODE": "decode",
            "FAKE_EVENTS": str(events),
            **env,
        }
        with mock.patch.dict(os.environ, full_env):
            engine = NcxServeEngine(script, model, 256, ready_timeout=10,
                                    queue_beat_s=10.0, log=lambda _line: None)
            engine.start()
        self.addCleanup(engine.close)
        engine.wait_ready(timeout=10)
        return engine

    def test_fifo_order_and_cancel_queued_without_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            events = tmp / "events.jsonl"
            engine = self._engine(tmp, events, {})
            results: dict[str, object] = {}
            finished = threading.Event()

            def run(name: str, prompt: int, cancel: threading.Event | None = None) -> None:
                try:
                    info = None
                    for kind, value in engine.generate([prompt], 2, {}, cancel):
                        if kind == "done":
                            info = value
                    results[name] = info["finish"] if info is not None else None
                except Exception as exc:  # noqa: BLE001
                    results[name] = type(exc).__name__
                finally:
                    if name == "4":
                        finished.set()

            t1 = threading.Thread(target=run, args=("1", 1))
            t1.start()
            wait_events(events, lambda rows: any(r["event"] == "request" for r in rows))
            cancel2 = threading.Event()
            t2 = threading.Thread(target=run, args=("2", 2, cancel2))
            t3 = threading.Thread(target=run, args=("3", 3))
            t4 = threading.Thread(target=run, args=("4", 4))
            t2.start()
            self._wait_waiters(engine, 1)
            t3.start()
            self._wait_waiters(engine, 2)
            t4.start()
            self._wait_waiters(engine, 3)
            cancel2.set()
            t2.join(timeout=3.0)
            self.assertEqual(results.get("2"), "EngineRequestCancelled")
            for thread in (t1, t3, t4):
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())
            self.assertTrue(finished.is_set())
            self.assertEqual(results.get("1"), "stop")
            self.assertEqual(results.get("3"), "stop")
            self.assertEqual(results.get("4"), "stop")
            rows = read_events(events)
            self.assertEqual([r["prompt"] for r in rows if r["event"] == "request"], ["1", "3", "4"])
            self.assertEqual([r for r in rows if r["event"] == "stop"], [])

    @staticmethod
    def _wait_waiters(engine: NcxServeEngine, count: int, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with engine._turn_cond:
                if len(engine._turn_waiters) == count:
                    return
            time.sleep(0.01)
        raise AssertionError("queued request did not reach the FIFO in order")


if __name__ == "__main__":
    unittest.main()
