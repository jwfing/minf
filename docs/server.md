# HTTP server

```
minf serve --models inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw [--port 8080] [--ctx 32768] [--cache-gb 8] [--dspark <draft gguf>] [--dspine <dspine mtw dir>]
```

- The server listens on 127.0.0.1 only. The default port is 8080 and the default context is 32768 tokens.
- `--cache-gb` is the memory budget of the prompt cache (default 8 GB; 0 turns it off).
- `--dspark` loads the DSpark draft (Inkling's MTP head as a Q8_0 GGUF) with every Inkling model and decodes Inkling speculatively, draft length 2. It is off by default: with sampling at temperature 1 it is slower than plain decoding ([inkling.md](inkling.md#dspark-speculative-decoding)).
- `--dspine` loads the DSpine block draft (converted with `minf convert`) with every Qwen model whose `lm_head` it was converted against; a model it does not fit logs this and keeps MTP. With the draft loaded, all requests to that model decode with DSpine instead of MTP. It is off by default: in the AIPerf benchmark it decodes 8–9% slower than MTP ([qwen.md](qwen.md#when-to-use-dspine)).
- SIGPIPE is ignored; a failed send is treated as a client disconnect.
- It loads the first model in `--models` at startup.
- One model is resident at a time. When a request names a different model, the server frees the current one, then loads and warms up the new one.
- Requests are handled one at a time. Each connection is closed after its response.

## Endpoints

| Method and path | Response |
|---|---|
| `GET /health` | `{"status":"ok","model":<current model>}` |
| `GET /v1/models` | The names given in `--models` |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion |

Any other route returns 404.

## Chat completions

**Request fields:**

- `model`. If missing, the current model is used.
- `messages`: `role` is `system`, `user`, `assistant` or `tool`. `content` is a string or an array of text parts. Assistant messages may carry `reasoning_content` and `tool_calls`. Tool messages may carry `tool_call_id` and `name`.
- `tools` (OpenAI format), `stream`, `stream_options.include_usage`.
- `max_tokens` or `max_completion_tokens` (default 2048).
- `ignore_eos`: when true, generation continues past end-of-sequence tokens until `max_tokens` (for benchmarks with a fixed output length).
- Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty`, `seed`.
- `reasoning_effort`. For Inkling: none, minimal, low, medium, high, xhigh or max (0.9 when not given). For Qwen: `none` turns thinking off; low, medium and xhigh pass through; high or not given maps to xhigh.

**Default sampling:**

| Model | Defaults |
|---|---|
| Inkling | temperature 1, top_p 1 |
| Qwen, thinking | temperature 1.0, top_p 0.95, top_k 20 |
| Qwen, no thinking | temperature 0.7, top_p 0.8, top_k 20, presence 1.5 |

**Response.** `choices[0].message.content` and `reasoning_content` are separate. `finish_reason` is `stop` (EOS), `length` or `tool_calls`. `usage` holds the prompt, completion and total token counts.

**Thinking and content split.** Special tokens decide which field text goes to:

- Qwen: `<think>` / `</think>`. The template ends with `<think>\n`, so generation starts in reasoning when thinking is on.
- Inkling: `<|content_thinking|>` / `<|content_text|>`.

Other special tokens (`<|message_model|>`, `<|end_message|>` and so on) are not output. Leading newlines of the content are stripped.

**Streaming** (`stream: true`). The server sends SSE chunks: first the `role`, then `reasoning_content`, `content` or `tool_calls` deltas, then a final chunk with `finish_reason`, then `data: [DONE]`. With `stream_options.include_usage`, one extra chunk with empty `choices` and `usage` comes before `[DONE]`. Joined together, the streamed deltas match the non-streaming result exactly.

- If sending fails because the client disconnected, generation stops and the log records `finish client disconnected`.
- If generation stops in the middle of a multi-byte UTF-8 character, the incomplete bytes are dropped (and logged), so the JSON stays valid.

## Tool calls

`tools`, assistant `tool_calls` and `role: "tool"` messages are rendered with each model's own template. `arguments` arrives as a JSON string and is parsed by the server; invalid JSON returns 400.

- **Qwen.** Tool definitions go into `<tools>` in the system section. Calls render as `<tool_call><function=name><parameter=p>value</parameter></function></tool_call>`. Consecutive tool results are merged into one user turn inside `<tool_response>` tags.
- **Inkling.** A `tool_declare` system message carries compact JSON with sorted keys. Calls render as `<|content_invoke_tool_json|>{"name":...,"args":{...}}`. Tool results use `<|message_tool|>` with the function name.

Rendering matches transformers `apply_chat_template(tools=...)` exactly (`tests/check_tokenizer.py`).

When parsing output, Qwen parameters declared as `string` in the tool schema stay strings, and other parameters are parsed as JSON. The reply sets `message.tool_calls` (`id`, `type: function`, `function.name`, `function.arguments` as a JSON string). `content` is null when the reply has calls but no text, and `finish_reason` is `tool_calls`.

Calls are parsed while they are generated:

- A call starts once its name is known (Inkling: `{"name":"...","args":`; Qwen: `<function=...>`). When streaming, the server then sends a `tool_calls` delta with `index`, `id`, `type`, `function.name` and empty `arguments`.
- Argument text follows in `function.arguments` deltas as it is generated. Inkling arguments are the generated JSON object, holding back only the closing brace of the call. Qwen string parameters stream character by character, JSON-escaped; other parameters are sent when their `</parameter>` arrives.
- Streamed and non-streamed replies build `arguments` the same way, so the joined deltas equal the non-stream `arguments`.
- An Inkling call in another JSON layout (for example with spaces) is parsed when it ends and sent as one delta. Other text that does not parse as a call is logged and returned as content, never dropped. A call whose arguments turn out malformed (invalid JSON, or cut off by `max_tokens`) is logged and returned with the arguments as generated.

## Prompt cache

The server keeps model states in memory so a request that extends an earlier prompt only prefills the new tokens. Agent clients such as pi resend the whole conversation each turn, so most turns hit.

- After prefilling the prompt minus its last token, the server snapshots the model state (the same layout as `minf run --prompt-cache`) and stores it with its tokens.
- A request restores the longest stored entry whose tokens are a prefix of its prompt, then prefills the rest. A full hit prefills nothing.
- A new entry replaces stored entries that are prefixes of it. When the budget is exceeded, the least recently used entries are dropped. Switching models clears the cache.
- Qwen always prefills its MTP layer when the model has one, so entries serve both greedy MTP and other paths. With `--dspine` the entries hold the DSpine draft's KV rows instead of MTP state.
- Each request logs the prompt length, the cached token count, prefill time and the cache size.

Measured with pi on Inkling (ctx 65536): a 22,717-token prompt with 22,432 tokens cached prefilled in 0.63 s instead of about 25 s; restoring took 30–70 ms. A 22K-token Inkling state takes about 0.9 GB. Outputs equal a cold prefill (`tests/check_server.py`).

## Generation paths

The prompt, minus its last token, is batch-prefilled (after restoring a cached prefix, if any). Generation then depends on the model and the sampling settings:

| Case | Path |
|---|---|
| Qwen, greedy, no penalties, model converted with an MTP head | MTP speculative decoding. The first round drafts 2 tokens; later rounds start with 2 and extend up to 7 when cumulative draft confidence is ≥ 0.7, and the verify length is chosen to maximize expected tokens per unit time. Prefill also fills the MTP layer's KV cache. Output matches plain greedy decoding |
| Qwen, greedy otherwise | GPU argmax in batches of 16 tokens, penalties applied on the GPU |
| Qwen, sampling, model with an MTP head | MTP speculative sampling: the CPU accepts or resamples drafts from the verify logits (`Sampler::speculate`), with the same adaptive draft length as greedy MTP. Same output distribution as plain sampling. pi coding task: decode 15.8 → 33.0 tok/s |
| Qwen, sampling otherwise | CPU sampling from the full logits |
| Inkling, greedy | GPU argmax per token, penalties applied on the GPU |
| Inkling, sampling | CPU sampling from the full logits; no sort with the default top_k 0 / top_p 1 (decode 49 tok/s short, 38.7 tok/s at 35K context, the same as greedy) |

With `--dspark`, Inkling greedy requests without penalties compare drafts with the GPU argmax, and all other requests use CPU speculative sampling over the verified rows; the log reports tokens per round. Without it Inkling decodes one token per step.

With `--dspine`, Qwen greedy requests without penalties compare drafts with the GPU argmax and all other requests use CPU speculative sampling over the verified rows, with draft blocks of up to 16 tokens; the log line `serve: dspine N verify rounds, D drafts verified and T tokens emitted per round` reports each request.

Without `--dspine`, Qwen sampling requests use MTP speculative sampling with sampled drafts ([qwen.md](qwen.md#sampling-mode)); the log line `serve: mtp N verify rounds, D drafts and T tokens per round` reports the average draft length and tokens per verify round.

## Errors

Errors during request parsing and validation return HTTP 400 with `{"error":{"message":...,"type":"invalid_request_error"}}`, and the server keeps running. These include:

- bad JSON, an unknown role, unsupported content parts, an unknown model
- a prompt plus `max_tokens` that does not fit in the context (a small margin is reserved for speculative drafts)
- `max_tokens` outside 1..context
- `seed` that is not a non-negative integer
- `temperature` that is negative or between 0 and 0.001
- `top_p` outside (0, 1], `min_p` outside [0, 1), `top_k` < 0, `repetition_penalty` ≤ 0

The mechanism: during parsing the thread-local flag `minf_throw` is set, so `MINF_FAIL` throws `MinfError` instead of exiting ([architecture.md](architecture.md#error-policy)). Errors while loading a model, prefilling or generating print a reason and exit the process. Each request logs one stderr line with the model, prompt tokens, generated tokens, time and finish reason.

## Measured behaviour

`tests/check_server.py` starts the server with both models on port 18081. It covers listing, 400 cases, UTF-8 truncation, client disconnect, streaming vs non-streaming equality, tool calls for both models, and model switching. Switching inkling → qwen → inkling → qwen:

| Metric | Result |
|---|---|
| Load or switch time (warm file cache) | 0.37–0.50 s |
| GPU memory after load (ctx 8192) | Inkling 18.08–18.10 GB, Qwen 16.71–16.72 GB |

Each switch leaves about 0.01 GB more allocated. The cause is not identified; device-level pipeline caches are suspected.

## Limits

- One resident model and one request at a time; no concurrent requests.
- Text only: non-text content parts are rejected.
- DSpark in the server uses a fixed draft length of 2 and does not pay off for sampling at temperature 1.
- Local only: it binds to 127.0.0.1 and has no authentication.
