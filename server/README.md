# Minimal OpenAI-compatible server for NemoChonk `.strata` packs

This folder is a small HTTP/SSE layer over the native `ncx serve` line protocol. It
supports NemoChonk `.strata` packs only (no GGUF, no full Strata app/Anthropic/
Responses endpoints). It renders the pack's own `chat_template.jinja` and tokenizes
with the sibling tokenizer directory.

## Requirements

- Python 3.10+ with `jinja2`
- A built `ncx` executable (`--ncx PATH`, `STRATA_NCX`, or `ncx` in `PATH`)

## Run

```sh
python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Native-S6.strata \
  --ncx /path/to/ncx --ctx 8192 --host 127.0.0.1 --port 8080
```

By default the tokenizer directory is taken from `tokenizer-serve/` (or
`tokenizer/`) next to the `.strata` pack; override it with `--tokenizer DIR`.
The model id defaults to the pack's file stem; override it with `--model-id ID`.

The engine starts loading immediately. `GET /health` answers `{"status":"loading"}`
while it loads, `{"status":"ok"}` once `ncx serve` printed `READY`, and HTTP 503
with `{"status":"error"}` if it exited. A chat request waits for `READY` and then
runs (one request at a time, serialized on the engine's line protocol).

## 1M context on a 6 GiB card (RTX 4050 Laptop)

A 1M-token context needs the INT8 indexer plus KV offload to host RAM; the
default BF16 KV path puts 10 GiB in VRAM and does not fit. Set the ncx modes in
the server's environment and give ncx the 1024-token prefill chunk:

```sh
NCX_KV_OFFLOAD=1 NCX_IDX_TYPE=q8_0 NCX_KV_TYPE=q8_0 \
python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Native-S6.strata \
  --ncx ./build-nemochonk/ncx --ctx 1048576 --tmax 1024 --port 8080
```

Verified plan on the RTX 4050 Laptop: `state 1.099 GiB`, `scratch 0.711 GiB`,
`pinned 0.096 GiB`, `experts 0.294 GiB / 94 slots`, `planned_used 5.609 / 5.69 GiB`
and about 51 GiB RSS during serving.

## Endpoints

- `POST /v1/chat/completions` — OpenAI Chat Completions, non-streaming JSON and
  SSE (`stream: true`, `stream_options.include_usage`).
- `GET /v1/models` and `GET /v1/models/{id}` — includes the Strata/llama.cpp
  metadata fields (`meta.n_ctx`, `max_model_len`, `context_length`,
  `max_context_length`, `limit`, `architecture`), so clients such as `pi-strata`
  discover the model and its window.
- `GET /v1/status`, `GET /health` and `GET /v1/health` — `/v1/status` reports
  `service: "strata"`, the model window, loaded state and serial concurrency.

Supported request features:

- `messages`: roles `system`, `developer`, `user`, `assistant`, `tool`; text
  content (string or text-part list), assistant `reasoning_content`/`thinking`
  and `tool_calls`, tool results.
- `tools` (function tools) and `tool_choice: "auto" | "none"`.
- `reasoning_effort` (`none`/`low`/`medium`/`high`/`max`, plus
  `chat_template_kwargs.enable_thinking: false`), `reasoning: {"effort": ...}`.
- Sampling: `temperature` (default 1.0), `top_p` (default 1.0), `min_p`
  (default 0.005), `top_k`, `seed`; `temperature: 0` is greedy.
- `max_tokens` / `max_completion_tokens`, `stop`, `stream`, `stream_options`,
  `n: 1`, `prompt_cache_key`, `service_tier`.

Unsupported features are rejected explicitly with HTTP 400 (rather than
silently ignored): images/audio, `.gguf` paths, non-text `response_format`,
`logprobs`/`top_logprobs`, penalties, `logit_bias`, `n != 1`, forced/named
`tool_choice`, `parallel_tool_calls: false`, predictions, built-in web search,
legacy functions, and unknown request fields. The Strata-only hints sent by
`pi-strata` (`reasoning_budget_tokens`, `strata_session`, `strata_yield`,
`strata_yield_tools`, `strata_checkpoint`, `strata_drop`, `strata_prefix`,
`strata_priority`) are accepted and ignored because `ncx serve` has no
equivalent session, priority, pinning or thinking-budget controls.

## Test

```sh
python3 -m unittest server.tests.test_openai_server -v
```

The tests use a synthetic tokenizer and a scripted fake engine to cover the
tokenizer/chat template/output parser, the `ncx serve` protocol wrapper, and the
HTTP/SSE endpoints. They do not need the 53 GB pack.
