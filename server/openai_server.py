"""Minimal OpenAI-compatible HTTP support for NemoChonk `.strata` packs.

The server owns one `ncx serve` process, renders the pack's own chat template and
tokenizer, and exposes POST /v1/chat/completions (JSON and SSE), GET /v1/models,
GET /v1/status and GET /health.  Unsupported features are rejected explicitly with
HTTP 400; pi-strata's Strata-only request hints are accepted and ignored.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import http.server
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.chat import (
    ChatError,
    ChatRenderer,
    normalize_openai_messages,
    normalize_openai_tools,
    parser_tools_with_history,
    reasoning_effort,
)
from server.completion import CompletionInfo, run_completion
from server.engine import (
    EngineError,
    EngineRequestCancelled,
    EngineRequestError,
    EngineStartupError,
    NcxServeEngine,
)
from server.tokenizer import PromptEncoder, Tokenizer, TokenizerError

MAX_BODY_BYTES = 64 * 1024 * 1024
OPENAI_MAX_STOP = 4
CLIENT_WATCH_S = 0.2
DEFAULT_READY_TIMEOUT_S = 1800.0
SERVICE_TIERS = ("auto", "standard_only", "default", "flex", "priority", "scale")
SERVICE_TIER_REPORTED = "standard"

# pi-strata sends these Strata-only hints with requests (session tracking, checkpoint
# policy, shared-prefix pinning, priority, thinking budget). ncx serve has no
# equivalents, so accept and ignore them while still rejecting unknown fields.
STRATA_HINT_FIELDS = frozenset({
    "reasoning_budget_tokens",
    "strata_session",
    "strata_yield",
    "strata_yield_tools",
    "strata_checkpoint",
    "strata_drop",
    "strata_prefix",
    "strata_priority",
})
ALLOWED_FIELDS = STRATA_HINT_FIELDS | frozenset({
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "stop_sequences",
    "n",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "repeat_penalty",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "reasoning",
    "chat_template_kwargs",
    "response_format",
    "user",
    "metadata",
    "store",
    "service_tier",
    "prompt_cache_key",
    "safety_identifier",
    "modalities",
    "audio",
    "prediction",
    "web_search_options",
    "functions",
    "function_call",
})
CLIENT_ENGINE_ERRORS = {
    "invalid_max_new": 400,
    "bad_token": 400,
    "empty_prompt": 400,
    "images_not_enabled": 400,
    "prompt_exceeds_ctx": 400,
}
SERVER_ENGINE_ERRORS = {
    "context_memory": (503, "insufficient VRAM for KV context memory"),
}
FORGET_PROMPT_ENGINE_ERRORS = frozenset({
    "prompt_exceeds_ctx",
    "context_memory",
})


class RequestError(ValueError):
    """A chat request that is valid JSON but unsupported or malformed (HTTP 400)."""


class ConfigError(ValueError):
    """Invalid server command-line configuration."""


@dataclasses.dataclass
class ChatRequest:
    messages: list[dict]
    tools: list[dict] | None
    effort: str | None
    sampling: dict[str, Any]
    token_cap: int | None
    stops: list[str]
    stream: bool
    include_usage: bool
    parser_tools: list[dict] | None = None


@dataclasses.dataclass
class ServerState:
    model_path: Path
    tokenizer_dir: Path
    model_id: str
    ctx: int
    tokenizer: Tokenizer
    renderer: ChatRenderer
    engine: NcxServeEngine
    created: int
    log: Any
    requests_served: int = 0
    requests_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    prompt_encoder: PromptEncoder | None = None
    raw_output_dir: Path | None = None

    def note_request(self) -> None:
        with self.requests_lock:
            self.requests_served += 1

    def encode_prompt(self, messages: list[dict], tools: list[dict] | None, effort: str | None) -> list[int]:
        text, spans = self.renderer.render_with_plain(messages, tools=tools, effort=effort)
        if self.prompt_encoder is not None:
            return self.prompt_encoder.encode(text, plain=spans, store=True)
        return self.tokenizer.encode(text, parse_special=True, plain=spans)

    def forget_prompt(self, ids: list[int]) -> None:
        if self.prompt_encoder is not None:
            self.prompt_encoder.forget(ids)


def _log_to_stderr(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def resolve_model_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.suffix.lower() != ".strata":
        raise ConfigError(
            f"--model must name a NemoChonk .strata pack (got {str(path)!r}); "
            "this server supports .strata only (no GGUF)"
        )
    if not path.is_file():
        raise ConfigError(f"--model file not found: {path}")
    return path.resolve()


def resolve_tokenizer_dir(model_path: Path, override: str | None) -> Path:
    if override is not None:
        path = Path(override).expanduser()
        if not path.is_dir():
            raise ConfigError(f"--tokenizer directory not found: {path}")
        return path.resolve()
    for name in ("tokenizer-serve", "tokenizer"):
        candidate = model_path.parent / name
        if candidate.is_dir():
            return candidate.resolve()
    raise ConfigError(
        f"no tokenizer-serve/ or tokenizer/ directory next to {model_path}; "
        "pass --tokenizer DIR with vocab.json, merges.txt, token_type.json and chat_template.jinja"
    )


def resolve_ncx_path(override: str | None) -> Path:
    if override is not None:
        path = Path(override).expanduser()
        if not path.is_file():
            raise ConfigError(f"--ncx executable not found: {path}")
        return path.resolve()
    env_path = os.environ.get("STRATA_NCX")
    if env_path:
        path = Path(env_path).expanduser()
        if not path.is_file():
            raise ConfigError(f"STRATA_NCX executable not found: {path}")
        return path.resolve()
    found = shutil.which("ncx")
    if found:
        return Path(found).resolve()
    repo_default = Path(__file__).resolve().parent.parent / "build-nemochonk" / "ncx"
    if repo_default.is_file():
        return repo_default.resolve()
    raise ConfigError(
        "ncx executable not found; pass --ncx PATH, set STRATA_NCX, "
        "put ncx in PATH, or build ./build-nemochonk/ncx"
    )


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise RequestError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise RequestError(f"{name} must be an integer")
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*[+-]?[0-9]+\s*", value):
        return int(value)
    raise RequestError(f"{name} must be an integer")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise RequestError(f"{name} must be a number")
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str):
        try:
            out = float(value)
        except ValueError as exc:
            raise RequestError(f"{name} must be a number") from exc
    else:
        raise RequestError(f"{name} must be a number")
    if not math.isfinite(out):
        raise RequestError(f"{name} must be a finite number")
    return out


def _token_limit(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RequestError(f"{name} must be a whole number, 1 or more, or -1 or 0 for no cap")
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        value = int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise RequestError(f"{name} must be a whole number, 1 or more, or -1 or 0 for no cap")
        value = int(value)
    if not isinstance(value, int) or value < -1:
        raise RequestError(f"{name} must be a whole number, 1 or more, or -1 or 0 for no cap")
    return value


def _stop_strings(req: dict[str, Any]) -> list[str]:
    stop = req.get("stop")
    if stop is not None:
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise RequestError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise RequestError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req.get("stop_sequences")
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise RequestError("stop_sequences must be a list of strings")
    else:
        return []
    return [s for s in stop if s]


def prepare_chat_request(req: Any) -> ChatRequest:
    if not isinstance(req, dict):
        raise RequestError("request body must be a JSON object")
    unknown = sorted(k for k in req if k not in ALLOWED_FIELDS)
    if unknown:
        raise RequestError(f"unsupported request field(s): {', '.join(unknown)}")

    model = req.get("model")
    if model is not None and not isinstance(model, str):
        raise RequestError("model must be a string")
    if req.get("functions") is not None:
        raise RequestError("legacy functions are not supported; use tools")
    if req.get("function_call") is not None:
        raise RequestError("legacy function_call is not supported; use tool_choice")
    if req.get("prediction") is not None:
        raise RequestError("prediction is not supported by this NemoChonk .strata endpoint")
    if req.get("web_search_options") is not None:
        raise RequestError("web_search_options is not supported by this endpoint")
    if req.get("audio") is not None:
        raise RequestError("audio output is not supported by this endpoint")
    service_tier = req.get("service_tier")
    if service_tier is not None:
        if not isinstance(service_tier, str) or service_tier not in SERVICE_TIERS:
            raise RequestError("service_tier must be one of: " + ", ".join(SERVICE_TIERS))
    prompt_cache_key = req.get("prompt_cache_key")
    if prompt_cache_key is not None:
        if not isinstance(prompt_cache_key, str) or len(prompt_cache_key) > 1024:
            raise RequestError("prompt_cache_key must be a string of at most 1024 characters")
    modalities = req.get("modalities")
    if modalities is not None:
        if not isinstance(modalities, list) or not all(isinstance(m, str) for m in modalities):
            raise RequestError("modalities must be an array of strings")
        if any(m != "text" for m in modalities):
            raise RequestError("only text output is supported (modalities must be [\"text\"])")

    try:
        messages = normalize_openai_messages(req.get("messages"), req.get("tools"))
        tools = normalize_openai_tools(req.get("tools"))
        effort = reasoning_effort(req, default="high")
    except ChatError as exc:
        raise RequestError(str(exc)) from exc

    tool_choice = req.get("tool_choice")
    if tool_choice is None or tool_choice == "auto":
        pass
    elif tool_choice == "none":
        tools = None
    elif isinstance(tool_choice, dict) and tool_choice.get("type") in ("auto", "none"):
        if tool_choice.get("type") == "none":
            tools = None
    else:
        raise RequestError('tool_choice is not supported here; use "auto" or "none"')
    parallel = req.get("parallel_tool_calls")
    if parallel is not None:
        if not isinstance(parallel, bool):
            raise RequestError("parallel_tool_calls must be a boolean")
        if not parallel:
            raise RequestError("parallel_tool_calls=false is not supported by this endpoint")

    response_format = req.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict):
            raise RequestError("response_format must be an object")
        kind = response_format.get("type")
        if kind != "text":
            raise RequestError(
                "response_format is supported only with type \"text\" by this .strata endpoint"
            )

    frequency = req.get("frequency_penalty")
    if frequency is not None:
        if _number(frequency, "frequency_penalty") != 0.0:
            raise RequestError("frequency_penalty is not supported by NemoChonk .strata")
    presence = req.get("presence_penalty")
    if presence is not None:
        if _number(presence, "presence_penalty") != 0.0:
            raise RequestError("presence_penalty is not supported by NemoChonk .strata")
    for key in ("repetition_penalty", "repeat_penalty"):
        value = req.get(key)
        if value is not None:
            if _number(value, key) != 1.0:
                raise RequestError(f"{key} is not supported by NemoChonk .strata")
    if req.get("logprobs") is not None:
        if not isinstance(req["logprobs"], bool):
            raise RequestError("logprobs must be a boolean")
        if req["logprobs"]:
            raise RequestError("logprobs is not supported by the ncx .strata serve protocol")
    top_logprobs = req.get("top_logprobs")
    if top_logprobs is not None:
        if isinstance(top_logprobs, bool) or not isinstance(top_logprobs, int) or not 0 <= top_logprobs <= 20:
            raise RequestError("top_logprobs must be an integer between 0 and 20")
        if top_logprobs > 0:
            raise RequestError("top_logprobs is not supported by the ncx .strata serve protocol")
    logit_bias = req.get("logit_bias")
    if logit_bias is not None:
        if not isinstance(logit_bias, dict):
            raise RequestError("logit_bias must be an object")
        if logit_bias:
            raise RequestError("logit_bias is not supported by NemoChonk .strata")
    n = req.get("n")
    if n is not None:
        if _integer(n, "n") != 1:
            raise RequestError("n: only n=1 is supported")

    temperature = req.get("temperature")
    temperature = 1.0 if temperature is None else _number(temperature, "temperature")
    if not 0.0 <= temperature <= 2.0:
        raise RequestError("temperature must be between 0 and 2")
    top_p = req.get("top_p")
    top_p = 1.0 if top_p is None else _number(top_p, "top_p")
    if not 0.0 <= top_p <= 1.0:
        raise RequestError("top_p must be between 0 and 1")
    sampling: dict[str, Any] = {"temperature": temperature, "top_p": top_p}
    min_p = req.get("min_p")
    min_p_value = 0.005 if min_p is None else _number(min_p, "min_p")
    if not 0.0 <= min_p_value <= 1.0:
        raise RequestError("min_p must be between 0 and 1")
    sampling["min_p"] = min_p_value
    top_k = req.get("top_k")
    if top_k is not None:
        top_k_value = _integer(top_k, "top_k")
        if top_k_value < 0:
            raise RequestError("top_k must be a non-negative integer")
        sampling["top_k"] = top_k_value
    seed = req.get("seed")
    if seed is not None:
        seed_value = _integer(seed, "seed")
        if not 0 <= seed_value < 2 ** 64:
            raise RequestError("seed must be an unsigned 64-bit integer")
        sampling["seed"] = seed_value

    limit_new = _token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
    limit_old = _token_limit(req.get("max_tokens"), "max_tokens")
    chosen = limit_new if limit_new is not None else limit_old
    token_cap = chosen if chosen is not None and chosen > 0 else None

    stops = _stop_strings(req)
    stream = req.get("stream", False)
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise RequestError("stream must be a boolean")
    stream_options = req.get("stream_options")
    include_usage = False
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise RequestError("stream_options must be an object")
        if "include_usage" in stream_options and stream_options["include_usage"] is not None:
            if not isinstance(stream_options["include_usage"], bool):
                raise RequestError("stream_options.include_usage must be a boolean")
            include_usage = stream_options["include_usage"]

    return ChatRequest(
        messages=messages,
        tools=tools,
        effort=effort,
        sampling=sampling,
        token_cap=token_cap,
        stops=stops,
        stream=stream,
        include_usage=include_usage,
        parser_tools=parser_tools_with_history(tools, req.get("messages")),
    )


def _stream_tool_args_enabled() -> bool:
    return os.environ.get("STRATA_STREAM_TOOL_ARGS", "").strip().lower() in ("1", "true", "yes", "on")


def _usage_payload(info: CompletionInfo) -> dict[str, Any]:
    return {
        "prompt_tokens": info.prompt_tokens,
        "completion_tokens": info.completion_tokens,
        "total_tokens": info.prompt_tokens + info.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": max(0, info.reused)},
        "completion_tokens_details": {"reasoning_tokens": max(0, info.reasoning_tokens)},
        "service_tier": SERVICE_TIER_REPORTED,
    }


def _check_context(prompt_len: int, context: int, cap: int | None) -> int:
    if prompt_len >= context:
        raise RequestError(
            f"prompt is {prompt_len} tokens; context is {context}; requests are never truncated"
        )
    room = context - prompt_len
    max_new = room if cap is None else min(cap, room)
    if max_new <= 0:
        raise RequestError(f"prompt is {prompt_len} tokens; context is {context}; no room left for a reply")
    return max_new


class OpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "strata-nemochonk-strata-openai/1.0"

    @property
    def state(self) -> ServerState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        self.state.log(f"[http] {self.address_string()} - {fmt % args}")

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.close_connection = True
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.state.log("[http] client disconnected while receiving JSON response")
            self.close_connection = True

    def _send_error(self, status: int, message: str, kind: str = "invalid_request_error",
                    param: str | None = None, code: str | None = None) -> None:
        self._send_json(status, {
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": code,
            }
        })

    def _new_raw_ids(self) -> list[int] | None:
        return [] if self.state.raw_output_dir is not None else None

    def _save_raw_output(self, completion_id: str, raw_ids: list[int] | None,
                         finish_reason: str | None, error: str | None = None) -> None:
        """Atomically save raw generated tokens and decoded text before output parsing."""
        if raw_ids is None or self.state.raw_output_dir is None:
            return
        if not raw_ids and error is None:
            return
        try:
            raw_text = self.state.tokenizer.decode(raw_ids)
        except Exception as exc:  # noqa: BLE001
            raw_text = ""
            detail = f"decode failed: {type(exc).__name__}: {exc}"
            error = detail if error is None else f"{error}; {detail}"
        payload: dict[str, Any] = {
            "request_id": completion_id,
            "created": time.time(),
            "raw_token_ids": raw_ids,
            "raw_text": raw_text,
        }
        if finish_reason is not None:
            payload["finish_reason"] = finish_reason
        if error is not None:
            payload["error"] = error
        path = self.state.raw_output_dir / f"{completion_id}.json"
        tmp = self.state.raw_output_dir / f".{completion_id}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False))
            os.replace(tmp, path)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            self.state.log(f"[http] raw output write failed for {completion_id}: {exc}")

    def _read_json_body(self) -> Any:
        transfer = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer:
            raise RequestError("Transfer-Encoding: chunked is not supported; send Content-Length")
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise RequestError("Content-Length header is required")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise RequestError("Content-Length must be an integer") from exc
        if length < 0:
            raise RequestError("Content-Length must not be negative")
        if length > MAX_BODY_BYTES:
            raise RequestError(f"request body exceeds {MAX_BODY_BYTES} bytes")
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestError("request body was truncated")
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RequestError(f"request body is not UTF-8: {exc}") from exc

        def reject_constant(value: str) -> None:
            raise ValueError(f"non-standard JSON constant {value}")

        try:
            return json.loads(text, parse_constant=reject_constant)
        except ValueError as exc:
            raise RequestError(f"invalid JSON body: {exc}") from exc

    @contextlib.contextmanager
    def _watch_client(self):
        """Cancel `cancel` when this request's client closes its connection.

        The request body has been read and the connection is HTTP/1.1
        `Connection: close`, so a readable socket that peeks EOF is a hang-up.
        """
        cancel = threading.Event()
        done = threading.Event()
        sock = self.connection

        def watch() -> None:
            while not done.is_set() and not cancel.is_set():
                try:
                    readable, _, _ = select.select([sock], [], [], 0)
                    gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                except (ConnectionError, TimeoutError):
                    gone = True
                except (OSError, ValueError):
                    return
                if gone and not done.is_set():
                    if not cancel.is_set():
                        self.state.log("[http] client disconnected; cancelling request")
                        cancel.set()
                    return
                done.wait(CLIENT_WATCH_S)

        thread = threading.Thread(target=watch, name="strata-openai-client-watch", daemon=True)
        thread.start()
        try:
            yield cancel
        finally:
            done.set()
            thread.join(timeout=1.0)

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(204)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
        if path in ("/health", "/v1/health"):
            st = self.state.engine.state
            alive = self.state.engine.alive()
            if st == "ready" and alive:
                status, http_status = "ok", 200
            elif st in ("starting", "not_started"):
                status, http_status = "loading", 200
            elif st == "ready" and not alive:
                status, http_status = "error", 503
            else:
                status, http_status = "error", 503
            payload: dict[str, Any] = {
                "status": status,
                "arch": "nemochonk",
                "model": self.state.model_id,
                "max_ctx": self._context_window(),
                "requests_served": self.state.requests_served,
                "engine_state": st,
            }
            if status == "error":
                payload["error"] = self.state.engine.failure or self.state.engine.stderr_tail()[-800:]
            self._send_json(http_status, payload)
            return
        if path == "/v1/status":
            st = self.state.engine.state
            ctx = self._context_window()
            self._send_json(200, {
                "service": "strata",
                "model": self.state.model_id,
                "loaded": st == "ready",
                "engine": "strata-nemochonk",
                "engine_state": st,
                "context": {"native": ctx, "max_positions": ctx},
                "cache_max_tokens": ctx,
                "concurrency": {"serving": 1, "requested": 1},
                "dialects": ["/v1/chat/completions"],
                "vision": {"enabled": False, "available": False, "error": None},
                "activity": {"requests": self.state.requests_served},
            })
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [self._model_object()],
            })
            return
        if path.startswith("/v1/models/") or path.startswith("/models/"):
            prefix = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
            asked = urllib.parse.unquote(path[len(prefix):])
            if asked == self.state.model_id:
                self._send_json(200, self._model_object())
            else:
                self._send_error(404, f"model {asked!r} not found", "not_found", param="model")
            return
        self._send_error(404, "not found", "not_found")

    def _context_window(self) -> int:
        return self.state.engine.max_ctx if self.state.engine.state == "ready" else self.state.ctx

    def _model_object(self) -> dict[str, Any]:
        context = self._context_window()
        state = self.state.engine.state
        status = "loaded" if state == "ready" else ("loading" if state == "starting" else "error")
        output_cap = max(0, context - 8)  # advisory: Strata reports context less its 8-token margin
        return {
            "id": self.state.model_id,
            "object": "model",
            "created": self.state.created,
            "owned_by": "strata-nemochonk",
            "context_length": context,
            "status": {"value": status},
            "max_model_len": context,
            "max_context_length": context,
            "limit": {"context": context, "output": output_cap},
            "meta": {"n_ctx": context, "llamaswap": {"max_output_tokens": output_cap}},
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_error(404, "not found", "not_found")
            return
        try:
            raw = self._read_json_body()
            request = prepare_chat_request(raw)
        except RequestError as exc:
            self._send_error(400, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - malformed input must return a JSON 400
            self.state.log(f"[http] request preparation failed: {type(exc).__name__}: {exc}")
            self._send_error(400, f"invalid request: {exc}")
            return

        with self._watch_client() as cancel_event:
            try:
                prompt_ids = self.state.encode_prompt(request.messages, request.tools, request.effort)
            except (ChatError, TokenizerError) as exc:
                self._send_error(400, str(exc))
                return
            except Exception as exc:  # noqa: BLE001
                self.state.log(f"[http] prompt encoding failed: {type(exc).__name__}: {exc}")
                self._send_error(500, f"prompt encoding failed: {exc}", "server_error")
                return
            if not prompt_ids:
                self._send_error(400, "prompt is empty after tokenization")
                return
            try:
                max_new = _check_context(len(prompt_ids), self.state.ctx, request.token_cap)
            except RequestError as exc:
                self.state.forget_prompt(prompt_ids)
                self._send_error(400, str(exc))
                return
            if cancel_event.is_set():
                self.state.forget_prompt(prompt_ids)
                return

            try:
                actual_ctx = self.state.engine.wait_ready(
                    timeout=self.state.engine.ready_timeout,
                    cancel_event=cancel_event,
                )
            except EngineRequestCancelled:
                self.state.forget_prompt(prompt_ids)
                self.state.log("[http] request cancelled while waiting for the engine")
                return
            except EngineStartupError as exc:
                self.state.forget_prompt(prompt_ids)
                self._send_error(503, str(exc), "server_error", code="engine_startup_error")
                return
            except EngineError as exc:
                self.state.forget_prompt(prompt_ids)
                self._send_error(503, str(exc), "server_error", code="engine_error")
                return
            if cancel_event.is_set():
                self.state.forget_prompt(prompt_ids)
                return
            try:
                max_new = _check_context(len(prompt_ids), actual_ctx, request.token_cap)
            except RequestError as exc:
                self.state.forget_prompt(prompt_ids)
                self._send_error(400, str(exc))
                return

            self.state.note_request()
            if request.stream:
                self._handle_stream(request, prompt_ids, max_new, cancel_event)
            else:
                self._handle_nonstream(request, prompt_ids, max_new, cancel_event)

    def _engine_exception_status(self, exc: EngineRequestError) -> tuple[int, str]:
        if exc.code in CLIENT_ENGINE_ERRORS:
            return CLIENT_ENGINE_ERRORS[exc.code], str(exc)
        if exc.code in SERVER_ENGINE_ERRORS:
            status, default_message = SERVER_ENGINE_ERRORS[exc.code]
            detail = str(exc).strip()
            if detail and detail != exc.code:
                return status, f"{default_message}: {detail}"
            return status, default_message
        return 502, f"engine request failed ({exc.code}): {exc}"

    def _handle_nonstream(
        self,
        request: ChatRequest,
        prompt_ids: list[int],
        max_new: int,
        cancel_event: threading.Event,
    ) -> None:
        completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        info: CompletionInfo | None = None
        raw_ids = self._new_raw_ids()
        raw_finish: str | None = None
        raw_error: str | None = None
        stream = run_completion(
            self.state.engine,
            self.state.tokenizer,
            prompt_ids,
            max_new,
            request.sampling,
            request.stops,
            progress_log=self.state.log,
            request_id=completion_id,
            cancel_event=cancel_event,
            tools=request.parser_tools if request.parser_tools is not None else request.tools,
            declared_only=True,
            raw_ids=raw_ids,
        )
        try:
            for item in stream:
                if cancel_event.is_set():
                    continue
                kind = item[0]
                if kind == "ping":
                    continue
                if kind == "content":
                    content_parts.append(item[1])
                elif kind == "reasoning":
                    reasoning_parts.append(item[1])
                elif kind == "tool_call":
                    _, index, call_id, name, arguments = item
                    tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    })
                elif kind == "finish":
                    info = item[1]
                    raw_finish = info.finish_reason if info is not None else None
        except EngineRequestCancelled as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            self.state.log("[http] request cancelled while waiting for the engine")
            return
        except EngineRequestError as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            if exc.code in FORGET_PROMPT_ENGINE_ERRORS:
                self.state.forget_prompt(prompt_ids)
            if cancel_event.is_set():
                self.state.log(f"[http] request cancelled after engine error: {exc}")
                return
            status, message = self._engine_exception_status(exc)
            kind = "invalid_request_error" if status == 400 else "server_error"
            self._send_error(status, message, kind, code=exc.code)
            return
        except EngineError as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            if cancel_event.is_set():
                self.state.log(f"[http] request cancelled while the engine stopped: {exc}")
                return
            self._send_error(503, str(exc), "server_error", code="engine_error")
            return
        except Exception as exc:  # noqa: BLE001 - report server failures as JSON, never truncate silently
            raw_error = f"{type(exc).__name__}: {exc}"
            self.state.log(f"[http] completion failed: {traceback.format_exc()}")
            if not cancel_event.is_set():
                self._send_error(500, f"completion failed: {exc}", "server_error")
            return
        finally:
            try:
                stream.close()
            except Exception as exc:  # noqa: BLE001
                self.state.log(f"[http] closing completion failed: {type(exc).__name__}: {exc}")
            self._save_raw_output(completion_id, raw_ids, raw_finish, raw_error)
        if cancel_event.is_set():
            return
        if info is None:
            self._send_error(500, "the engine ended without a finish line", "server_error")
            return
        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content if content else (None if tool_calls else ""),
        }
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = tool_calls
        response = {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.state.model_id,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": info.finish_reason,
            }],
            "usage": _usage_payload(info),
        }
        self._send_json(200, response)

    def _send_sse_headers(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()
        self.close_connection = True

    def _write_sse_raw(self, text: str) -> None:
        self.wfile.write(text.encode("utf-8"))
        self.wfile.flush()

    def _write_sse_json(self, payload: Any) -> None:
        line = "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"
        self._write_sse_raw(line)

    def _handle_stream(
        self,
        request: ChatRequest,
        prompt_ids: list[int],
        max_new: int,
        cancel_event: threading.Event,
    ) -> None:
        completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        model = self.state.model_id

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }],
            }

        if cancel_event.is_set():
            return
        try:
            self._send_sse_headers()
        except OSError as exc:
            cancel_event.set()
            self.state.log(f"[http] client disconnected before SSE headers: {type(exc).__name__}: {exc}")
            return
        if cancel_event.is_set():
            return
        info: CompletionInfo | None = None
        raw_ids = self._new_raw_ids()
        raw_finish: str | None = None
        raw_error: str | None = None
        stream = run_completion(
            self.state.engine,
            self.state.tokenizer,
            prompt_ids,
            max_new,
            request.sampling,
            request.stops,
            progress_log=self.state.log,
            request_id=completion_id,
            cancel_event=cancel_event,
            tools=request.parser_tools if request.parser_tools is not None else request.tools,
            declared_only=True,
            stream_tools=_stream_tool_args_enabled(),
            raw_ids=raw_ids,
        )
        sending = True
        try:
            self._write_sse_json(chunk({"role": "assistant", "content": ""}))
            for item in stream:
                if cancel_event.is_set():
                    continue
                kind = item[0]
                if kind == "ping":
                    self._write_sse_raw(": keep-alive\n\n")
                elif kind == "reasoning":
                    self._write_sse_json(chunk({"reasoning_content": item[1]}))
                elif kind == "content":
                    self._write_sse_json(chunk({"content": item[1]}))
                elif kind == "tool_call_start":
                    _, index, call_id, name = item
                    self._write_sse_json(chunk({
                        "tool_calls": [{
                            "index": index,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": ""},
                        }]
                    }))
                elif kind == "tool_call_args":
                    _, index, delta = item
                    self._write_sse_json(chunk({
                        "tool_calls": [{
                            "index": index,
                            "function": {"arguments": delta},
                        }]
                    }))
                elif kind == "tool_call_done":
                    continue
                elif kind == "tool_call":
                    _, index, call_id, name, arguments = item
                    self._write_sse_json(chunk({
                        "tool_calls": [{
                            "index": index,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }]
                    }))
                elif kind == "finish":
                    info = item[1]
                    if info is None:
                        raise RuntimeError("completion finished without completion info")
                    raw_finish = info.finish_reason
                    usage = _usage_payload(info)
                    final = chunk({}, info.finish_reason)
                    if request.include_usage:
                        self._write_sse_json(final)
                        self._write_sse_json({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": usage,
                        })
                    else:
                        final["usage"] = usage
                        self._write_sse_json(final)
                    self._write_sse_raw("data: [DONE]\n\n")
                    sending = False
                    break
            if info is None and not cancel_event.is_set():
                raise RuntimeError("the engine stream ended without a finish line")
        except EngineRequestCancelled as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            cancel_event.set()
            sending = False
            self.state.log("[http] stream cancelled while waiting for the engine")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            cancel_event.set()
            self.state.log(f"[http] client disconnected during SSE: {type(exc).__name__}: {exc}")
            sending = False
        except EngineRequestError as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            if exc.code in FORGET_PROMPT_ENGINE_ERRORS:
                self.state.forget_prompt(prompt_ids)
            status, message = self._engine_exception_status(exc)
            error = {"message": message, "type": "invalid_request_error" if status == 400 else "server_error",
                     "code": exc.code}
            self.state.log(f"[http] engine request error during SSE: {message}")
            if cancel_event.is_set():
                sending = False
            elif sending:
                try:
                    self._write_sse_json({"error": error})
                    self._write_sse_raw("data: [DONE]\n\n")
                except OSError:
                    cancel_event.set()
                sending = False
        except EngineError as exc:
            raw_error = f"{type(exc).__name__}: {exc}"
            self.state.log(f"[http] engine error during SSE: {exc}")
            if cancel_event.is_set():
                sending = False
            elif sending:
                try:
                    self._write_sse_json({"error": {"message": str(exc), "type": "server_error"}})
                    self._write_sse_raw("data: [DONE]\n\n")
                except OSError:
                    cancel_event.set()
                sending = False
        except Exception as exc:  # noqa: BLE001
            raw_error = f"{type(exc).__name__}: {exc}"
            self.state.log(f"[http] stream failed: {traceback.format_exc()}")
            if not cancel_event.is_set() and sending:
                try:
                    self._write_sse_json({"error": {"message": f"stream failed: {exc}", "type": "server_error"}})
                    self._write_sse_raw("data: [DONE]\n\n")
                except OSError:
                    cancel_event.set()
            sending = False
        finally:
            try:
                stream.close()
            except Exception as exc:  # noqa: BLE001
                self.state.log(f"[http] closing stream failed: {type(exc).__name__}: {exc}")
            self._save_raw_output(completion_id, raw_ids, raw_finish, raw_error)
        if cancel_event.is_set():
            return

class OpenAIHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: ServerState):
        self.state = state
        super().__init__(address, OpenAIHandler)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _parse_ctx(value: str) -> int:
    s = value.strip().lower()
    mult = 1
    if s.endswith("k"):
        mult = 1024
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1024 * 1024
        s = s[:-1]
    try:
        parsed = int(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be a positive integer or shorthand like 8k, 512k, 1m"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed * mult


def _env_flag_enabled(value: str | None) -> bool:
    if value is None:
        return False
    s = value.lstrip()
    sign = 1
    if s[:1] in ("+", "-"):
        sign = -1 if s[0] == "-" else 1
        s = s[1:]
    digits = []
    for ch in s:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if not digits:
        return False
    return sign * int("".join(digits)) != 0


def resolve_kv_idx_env(
    kv: str | None,
    idx: str | None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    env = dict(os.environ if base_env is None else base_env)
    warnings: list[str] = []

    if kv == "q8_0":
        env["NCX_KV_OFFLOAD"] = "1"
        env["NCX_KV_TYPE"] = "q8_0"
    elif kv == "bf16":
        env["NCX_KV_OFFLOAD"] = "1"
        env["NCX_KV_TYPE"] = "bf16"
    elif kv == "vram":
        env["NCX_KV_OFFLOAD"] = "0"
        env["NCX_KV_TYPE"] = "bf16"
    elif kv is None:
        if "NCX_KV_OFFLOAD" not in env:
            env["NCX_KV_OFFLOAD"] = "1"
        if "NCX_KV_TYPE" not in env:
            env["NCX_KV_TYPE"] = "q8_0" if _env_flag_enabled(env["NCX_KV_OFFLOAD"]) else "bf16"
    else:
        raise ConfigError(f"unsupported --kv value: {kv!r} (expected vram, bf16, or q8_0)")

    if idx == "bf16":
        env["NCX_IDX_TYPE"] = "bf16"
        env["NCX_IDX_OFFLOAD"] = "0"
    elif idx == "bf16-offload":
        env["NCX_IDX_TYPE"] = "bf16"
        env["NCX_IDX_OFFLOAD"] = "1"
    elif idx == "q8_0":
        env["NCX_IDX_TYPE"] = "q8_0"
        env["NCX_IDX_OFFLOAD"] = "0"
    elif idx is None:
        if "NCX_IDX_TYPE" not in env:
            env["NCX_IDX_TYPE"] = "bf16"
        if "NCX_IDX_OFFLOAD" not in env:
            env["NCX_IDX_OFFLOAD"] = "0"
    else:
        raise ConfigError(f"unsupported --idx value: {idx!r} (expected bf16, bf16-offload, or q8_0)")

    if not _env_flag_enabled(env.get("NCX_KV_OFFLOAD")):
        warnings.append(
            "conversation parking is disabled when KV cache is in VRAM "
            "(requires KV offload: --kv q8_0 or --kv bf16)"
        )
    return env, warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m server",
        description=(
            "Minimal OpenAI-compatible HTTP endpoint for NemoChonk .strata packs "
            "(launches and wraps ncx serve)"
        ),
        epilog=(
            "Examples:\n"
            "  512K (defaults: --ctx 524288 --kv q8_0 --idx bf16 --park-mib 4096):\n"
            "    python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Speed.strata\n\n"
            "  1M on 6 GiB VRAM (BF16 indexer offloaded to RAM+VRAM ring):\n"
            "    python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Speed.strata "
            "--ctx 1m --idx bf16-offload --tmax 1024\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g_model = parser.add_argument_group("model & context")
    g_model.add_argument("--model", required=True, help="path to a NemoChonk .strata pack")
    g_model.add_argument("--ctx", type=_parse_ctx, default=524288,
                         help="context window for ncx serve; accepts 8k, 512k, 1m (default: 524288 / 512k)")
    g_model.add_argument("--tokenizer", default=None, help="tokenizer-serve directory (default: sibling of the pack)")
    g_model.add_argument("--model-id", default=None, help="model id reported by /v1/models (default: pack file stem)")

    g_mem = parser.add_argument_group("KV cache & indexer")
    g_mem.add_argument("--kv", choices=("vram", "bf16", "q8_0"), default=None,
                       help="KV cache mode: q8_0 (RAM offload, Q8_0), bf16 (RAM offload, BF16), "
                            "or vram (no offload; disables parking) (default: q8_0; respects NCX_KV_* if unset)")
    g_mem.add_argument("--idx", choices=("bf16", "bf16-offload", "q8_0"), default=None,
                       help="DSA indexer key cache mode: bf16 (VRAM), bf16-offload (RAM+VRAM ring), "
                            "or q8_0 (VRAM, lossy) (default: bf16; respects NCX_IDX_* if unset)")

    g_park = parser.add_argument_group("conversation parking")
    g_park.add_argument("--park-mib", type=_nonnegative_int, default=4096,
                        help="host RAM budget in MiB for parked conversations; 0 disables (default: 4096)")
    g_park.add_argument("--park-min-tokens", type=_nonnegative_int, default=1024,
                        help="minimum conversation length in tokens before parking (default: 1024)")

    g_eng = parser.add_argument_group("engine")
    g_eng.add_argument("--ncx", default=None,
                       help="path to the ncx executable (default: STRATA_NCX, PATH, or ./build-nemochonk/ncx)")
    g_eng.add_argument("--tmax", type=_positive_int, default=None,
                       help="prefill chunk maximum (ncx --tmax; default: 512 on <10 GiB GPUs)")
    g_eng.add_argument("--cpu-experts", type=_positive_int, default=None,
                       help="CPU expert worker count (ncx --cpu-experts)")
    g_eng.add_argument("--ready-timeout", type=_positive_float, default=DEFAULT_READY_TIMEOUT_S,
                       help="seconds to wait for the engine READY line (default: 1800)")
    g_eng.add_argument("--ncx-arg", action="append", default=[], metavar="ARG",
                       help="extra argument forwarded verbatim to ncx serve (repeatable; use --ncx-arg=--flag)")

    g_http = parser.add_argument_group("HTTP & debug")
    g_http.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    g_http.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    g_http.add_argument("--raw-output-dir", default=None, metavar="DIR",
                        help="write each request's raw generated token ids and decoded text "
                             "(before output parsing) to DIR/<request-id>.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        sys.stderr.write("server: error: --port must be between 1 and 65535\n")
        return 2
    log = _log_to_stderr
    raw_output_dir: Path | None = None
    if args.raw_output_dir:
        raw_output_dir = Path(args.raw_output_dir).expanduser()
        try:
            raw_output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            sys.stderr.write(f"server: error: --raw-output-dir cannot be created: {exc}\n")
            return 2
        if not raw_output_dir.is_dir():
            sys.stderr.write(f"server: error: --raw-output-dir is not a directory: {raw_output_dir}\n")
            return 2
        raw_output_dir = raw_output_dir.resolve()
    try:
        model_path = resolve_model_path(args.model)
        tokenizer_dir = resolve_tokenizer_dir(model_path, args.tokenizer)
        ncx_path = resolve_ncx_path(args.ncx)
        engine_env, env_warnings = resolve_kv_idx_env(args.kv, args.idx)
        tokenizer = Tokenizer(tokenizer_dir)
        renderer = ChatRenderer(
            tokenizer_dir / "chat_template.jinja",
            list(tokenizer.special_tokens.keys()),
        )
    except (ConfigError, TokenizerError, ChatError) as exc:
        sys.stderr.write(f"server: error: {exc}\n")
        return 2
    for warning in env_warnings:
        if args.park_mib == 0 and "parking" in warning:
            continue
        log(f"[strata-openai] warning: {warning}")
    model_id = args.model_id or model_path.stem
    ncx_extra_args = [
        "--park-mib", str(args.park_mib),
        "--park-min-tokens", str(args.park_min_tokens),
        *args.ncx_arg,
    ]
    engine = NcxServeEngine(
        ncx_path,
        model_path,
        args.ctx,
        tmax=args.tmax,
        cpu_experts=args.cpu_experts,
        extra_args=ncx_extra_args,
        env=engine_env,
        ready_timeout=args.ready_timeout,
        log=log,
    )
    try:
        engine.start()
    except EngineStartupError as exc:
        sys.stderr.write(f"server: error: {exc}\n")
        return 1
    state = ServerState(
        model_path=model_path,
        tokenizer_dir=tokenizer_dir,
        model_id=model_id,
        ctx=args.ctx,
        tokenizer=tokenizer,
        renderer=renderer,
        engine=engine,
        created=int(time.time()),
        log=log,
        prompt_encoder=PromptEncoder(tokenizer),
        raw_output_dir=raw_output_dir,
    )
    try:
        server = OpenAIHTTPServer((args.host, args.port), state)
    except OSError as exc:
        sys.stderr.write(f"server: error: cannot bind {args.host}:{args.port}: {exc}\n")
        engine.close()
        return 1
    log(
        f"[strata-openai] listening on http://{args.host}:{args.port} "
        f"model_id={model_id} model={model_path}"
    )

    def stop_requested(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous_term = signal.signal(signal.SIGTERM, stop_requested)
    previous_int = signal.signal(signal.SIGINT, stop_requested)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
