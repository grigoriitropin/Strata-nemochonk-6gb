# Minimal OpenAI-compatible server for NemoChonk `.strata` packs

This folder is a small HTTP/SSE layer over the native `ncx serve` line protocol. It
supports NemoChonk `.strata` packs only (no GGUF, no full Strata app/Anthropic/
Responses endpoints). It renders the pack's own `chat_template.jinja` and tokenizes
with the sibling tokenizer directory.

## Requirements

- Python 3.10+ with `jinja2`
- A built `ncx` executable (`--ncx PATH`, `STRATA_NCX`, `ncx` in `PATH`, or `./build-nemochonk/ncx`)

## Download packs

Pre-built `.strata` packs and `tokenizer-serve/` are published on Hugging Face:
[`DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb`](https://huggingface.co/DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb).

```sh
hf download DewDgiP/NemoChonk-Nano-95B-A7B-Preview-Strata-6gb \
  --include "NemoChonk-Nano-95B-A7B-Speed.strata" \
  --include "SHA256SUMS.txt" \
  --include "tokenizer-serve/*" \
  --local-dir models
```

## Run

Defaults are tuned for 6 GiB VRAM serving: `--ctx 524288` (`512k`), `--kv q8_0`,
`--idx bf16`, `--park-mib 4096`, `--park-min-tokens 1024`, `--host 127.0.0.1`,
`--port 8080`. The `ncx` binary is looked up via `--ncx`, `STRATA_NCX`, `PATH`,
and finally `./build-nemochonk/ncx`.

```sh
python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Speed.strata
```

By default the tokenizer directory is taken from `tokenizer-serve/` (or
`tokenizer/`) next to the `.strata` pack; override it with `--tokenizer DIR`.
The model id defaults to the pack's file stem; override it with `--model-id ID`.
`--ctx` accepts plain integers or `k`/`m` shorthand (`8k`, `512k`, `1m`).

If you omit `--kv` / `--idx`, existing `NCX_KV_*` / `NCX_IDX_*` environment
variables are preserved. Explicit flags always override env. Setting `--kv vram`
turns KV offload off and disables conversation parking (with a warning unless
`--park-mib 0`).

The engine starts loading immediately. `GET /health` answers `{"status":"loading"}`
while it loads, `{"status":"ok"}` once `ncx serve` printed `READY`, and HTTP 503
with `{"status":"error"}` if it exited. A chat request waits for `READY` and then
runs (one request at a time, serialized on the engine's line protocol).

## 1M context on a 6 GiB card (RTX 4050 Laptop)

On 6 GiB VRAM, a 1M-token context needs KV offload (`--kv q8_0`, the default)
plus offloading the BF16 indexer keys to host RAM + a VRAM ring
(`--idx bf16-offload`). For `Quality` at `1m`, also pass `--park-mib 2048` on
64 GB RAM to keep all remaining experts in RAM without SSD spillover:

```sh
python3 -m server --model /path/to/NemoChonk-Nano-95B-A7B-Speed.strata \
  --ctx 1m --idx bf16-offload --tmax 1024
```

`--idx q8_0` is available as an explicit opt-in speed fallback (keeps indexer
keys in VRAM without offload), but is never the default because it degrades
retrieval/KLD on deep context.

## Endpoints

- `POST /v1/chat/completions` — OpenAI Chat Completions, non-streaming JSON and
  SSE (`stream: true`, `stream_options.include_usage`). When `stream: true`,
  tool calls are buffered until their JSON arguments validate (emitting
  `: keep-alive` SSE comments during long buffered calls) so malformed calls
  fall back cleanly to text and subsequent calls recover identically to
  non-streaming. Set `STRATA_STREAM_TOOL_ARGS=1` to opt into live incremental
  streaming of `delta.tool_calls[index].function.arguments`.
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
HTTP/SSE endpoints. They do not need a `.strata` pack.
