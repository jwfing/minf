# Architecture

mINF is one C++20 / Objective-C++ binary (`build/minf`) plus one Metal library (`build/minf.metallib`). It uses no third-party runtime libraries, only Metal, Foundation, Accelerate and IOKit. This page is for contributors. Model-specific details are in [qwen.md](qwen.md) and [inkling.md](inkling.md), and contribution rules are in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Process layout

One process and one thread do the work. The CPU handles the control path:

- tokenization (byte-level BPE; the pre-tokenizer regex runs through `NSRegularExpression`)
- chat template rendering (C++ ports of each model's `chat_template.jinja`)
- sampling when a request needs the full distribution
- scheduling: encoding command buffers, submitting them and waiting

The GPU does all model math: embedding, projections, attention, recurrent state, MoE routing and experts, the LM head, greedy argmax and top-k.

Generation is synchronous: encode, commit, wait, read back a few bytes. Greedy decoding never reads logits back. Inkling uses one command buffer per token. Qwen greedy uses one command buffer per 16 tokens, and each step's argmax feeds the next step's embedding on the GPU. Each run measures submit and sync overhead (`minf bench`): about 0.2% for Qwen and 1.6% for Inkling.

## Metal 4 runtime (`src/gpu.mm`)

`Gpu` wraps the Metal 4 objects. The header exposes only C++ types; Metal objects are held as `void *`.

- **Setup.** Creates the default device, an `MTL4CommandQueue`, one command allocator, one command buffer, one argument table (16 buffer bindings), a residency set attached to the queue, a shared event, the metallib and a 32 MB constants buffer.
- **Device profile.** `Device` records the GPU family (Apple7–10), neural accelerators (family ≥ 10), the core count from the IO registry, physical memory and the recommended working set. Metal 4 support is required. See [chips.md](chips.md).
- **Buffers.** `alloc_buffer` creates shared-storage buffers and adds them to the residency set. It is a fatal error to allocate after `begin()`, so every model allocates all buffers at load time. The residency set is committed at the next `begin()`.
- **Weights.** `map_weights` wraps the mmapped weight files as no-copy `MTLBuffer`s, splitting a file into overlapping windows if it exceeds the maximum buffer length. Each tensor resolves to a GPU address (`addr(tensor)`).
- **Binding by GPU address.** `dispatch(kernel, groups_x, groups_y, threads, {addresses...}, &params, size)` writes the addresses into argument-table slots 0..n-1. It copies `params` into the constants buffer (256-byte aligned) and binds it in the next slot. Kernels never see `MTLBuffer` objects.
- **Pipelines.** Pipelines are created on first use by kernel name and cached. `has_pipeline` probes whether a kernel (for example a `matmul2d` kernel) can be built at all; the result drives the tensor-kernel fallback.
- **Barriers.** All dispatches go into one compute encoder per command buffer. `barrier()` is a dispatch-to-dispatch barrier with device visibility, placed explicitly between dependent dispatches.
- **Completion.** `end_and_wait` commits with a feedback handler, signals and waits on the shared event (60 s timeout), and accumulates GPU time. GPU errors are fatal.
- **Autorelease pools.** Every method runs inside `@autoreleasepool`. Without that, objects autoreleased inside Metal piled up and leaked about 1.9 GB per model reload in the server.
- **Budget.** `check_budget` compares `currentAllocatedSize` with the working set and exits with a clear message when it is exceeded.

## Source map

| File | Purpose |
|---|---|
| `src/main.cpp` | CLI: `info`, `device`, `tune`, `run`, `bench`, `convert`, `serve` |
| `src/gpu.h`, `src/gpu.mm` | Metal 4 runtime and device profile |
| `src/weights.h`, `src/weights.cpp` | mmap and parse GGUF v3, safetensors (single or sharded) and mtw |
| `src/convert.h`, `src/convert.cpp` | `minf convert`: MLX 4-bit, GGUF + HF config, and native Inkling to mtw |
| `src/dequant.h`, `src/dequant.cpp` | CPU dequantization of GGUF types, MLX affine 4-bit, NVFP4 / MXFP8 expert rows |
| `src/quant_tables.h` | GGUF lookup tables shared by C++ and MSL (from ggml, MIT) |
| `src/cpu_ops.h` | Accelerate-based CPU helpers for the reference paths |
| `src/tokenizer.h`, `src/tokenizer.mm` | Byte-level BPE tokenizer from `tokenizer.json`, special tokens, UTF-8 completion |
| `src/chat.h`, `src/chat.cpp` | Qwen and Inkling chat templates, including tools and reasoning effort |
| `src/json.h`, `src/json.cpp` | JSON parser and `json_dump` (matches Python `json.dumps(ensure_ascii=False)`) |
| `src/sampler.h`, `src/sampler.cpp` | CPU sampler and speculative acceptance rule |
| `src/qwen_ref.h`, `src/qwen_ref.cpp` | Qwen CPU fp32 reference (tests only) |
| `src/qwen4_ref.h`, `src/qwen4_ref.cpp` | Qwen4-35B-A3B config, PLE n-gram hashing and CPU fp32 reference (tests only) |
| `src/qwen4_gpu.h`, `src/qwen4_gpu.cpp` | `Qwen4Gpu`: Qwen4-35B-A3B decode, QSA indexer, greedy and sampled generation |
| `src/qwen4_prefill.cpp` | `Qwen4Gpu` batched prefill on tensor units |
| `src/qwen4_params.h` | Qwen4 kernel parameter structs shared with the host |
| `src/qwen_gpu.h`, `src/qwen_gpu.cpp` | `QwenGpu`: decode, batched prefill, MTP speculative decoding, prompt cache |
| `src/inkling_ref.h`, `src/inkling_ref.cpp` | `InklingRef`: Inkling CPU fp32 reference; reads native, GGUF or mtw |
| `src/inkling_gpu.h`, `src/inkling_gpu.cpp` | `InklingGpu`: decode, batched prefill, `InkTune`, memory budget, prompt cache |
| `src/dspark_gpu.h`, `src/dspark_gpu.cpp` | `DsparkGpu`: DSpark draft (Inkling's MTP head) for greedy and sampled speculative decoding |
| `src/dspine_gpu.h`, `src/dspine_gpu.cpp` | `DspineGpu`: DSpine block draft for Qwen (greedy and sampled), fed by hidden states captured from 5 Qwen layers |
| `src/tune.h`, `src/tune.cpp` | `minf tune`: measures Inkling prefill parameters and writes the tune file |
| `src/server.h`, `src/server.cpp` | `minf serve`: OpenAI-compatible HTTP server |
| `src/log.h` | `MINF_LOG`, `MINF_FAIL`, `MinfError` |

| Kernel file | Purpose |
|---|---|
| `gemv.metal` | Qwen 4-bit decode GEMV with fused RMSNorm input, residual add, SwiGLU |
| `gemv_batch.metal` | Qwen batched 4-bit GEMV for 2–8 rows (short verification, non-tensor prefill) |
| `gemv_gguf.metal` | Per-type GEMV for GGUF weights (BF16, Q8_0, Q2_K, Q4_K, IQ1_M–IQ4_XS) and GGUF embedding |
| `gemm.metal` | Qwen prefill GEMM: int8 activations × 4-bit weights with `matmul2d`; `quant_act` |
| `verify.metal` | Qwen batched verification: weights decoded to half, `matmul2d` over the full K |
| `embed.metal` | Qwen 4-bit embedding lookup |
| `attention.metal` | Qwen full attention: decode (partial + combine) and `matmul2d` prefill; Qwen4 variants masked by the QSA selection |
| `deltanet.metal` | Qwen DeltaNet: fused convolution and recurrence |
| `mtp.metal` | Qwen MTP head input preparation |
| `sample.metal` | GPU top-k / argmax with penalties; log-sum-exp and draft confidence |
| `inkling.metal` | Inkling decode: block mix, message gates, fused Q8_0 projections, norm, copy |
| `inkling_attn.metal` | Inkling decode attention: prep (clip, conv, KV write), partial, combine |
| `inkling_prefill.metal` | Inkling batched prefill: Q8_0 GEMV / `matmul2d`, gate matmuls, batched attention, convolution and residual, expert grouping |
| `moe.metal` | Inkling MoE: routing / top-8, NVFP4 / MXFP8 expert GEMV, grouped GEMV, `matmul2d` experts |
| `dspark.metal` | DSpark draft: context mix, QKV + RoPE, attention, Markov head |
| `dspine.metal` | DSpine draft: hidden-state capture, head norm + RoPE, sliding-window block attention, code bridge |
| `qwen4.metal`, `qwen4.h` | Qwen4 decode: hyper-connections, PLE, GEMV with stream injection, routed and shared expert GEMV; shared sums and router top-k |
| `qwen4_prefill.metal` | Qwen4 batched prefill: half-activation `matmul2d` GEMMs, fused hyper-connection mix, grouped expert GEMMs, staged DeltaNet scan |
| `qwen4_indexer.metal` | Qwen4 QSA indexer: query prep, pooled block keys, block scores, per-query top-block bitmap |
| `conv.h` | Shared short-convolution helper |

Kernels are compiled ahead of time with `xcrun metal -std=metal4.1 -O3` into `build/minf.metallib` (`-mmacosx-version-min=26.0`). The binary has no runtime shader compilation; `minf_metallib()` loads the library from the directory of the resolved executable path. Host code targets `-mcpu=apple-m1` and macOS 26, so one build runs on every Apple Silicon Mac with Metal 4.

## Weight loading (`src/weights.cpp`)

`load_weights(path)` accepts:

- a directory with `model.mtw`
- a directory with `model.safetensors.index.json` (sharded safetensors)
- a `.gguf` file (version 3)
- a `.safetensors` file

Files are mmapped read-only. Tensor metadata (name, dtype, shape, bytes, pointer) is checked against the file size and the dtype's block layout. Nothing is copied: the GPU paths map the same pages as no-copy buffers. Supported dtypes are F32, F16, BF16, U32, U8, I64, F8_E4M3, Q8_0, Q2_K, Q4_K, Q6_K, IQ1_M, IQ2_XXS / XS / S, IQ3_XXS / S, IQ4_NL and IQ4_XS.

## Conversion (`src/convert.cpp`)

```
minf convert <mlx_model_dir> <out_dir> [mlx_mtp_dir]   # Qwen MLX 4-bit, optional MTP head
minf convert <qwen4_mlx_dir> <out_dir>                 # Qwen4-35B-A3B MLX 4-bit, text only
minf convert <dspine_dir> <out_dir> <qwen_mtw_dir>     # DSpine draft for that Qwen mtw
minf convert <model.gguf> <out_dir> <hf_config_dir>    # Qwen GGUF; config and tokenizer from HF
minf convert <inkling_dir> <out_dir>                   # Inkling native safetensors
```

The converter dispatches on `model_type` (`qwen3_5`, `qwen4_moe` or `inkling2_loop`), or on the `DSpineDraftModel` architecture. For GGUF it checks the hyperparameters and the full vocabulary against the HF directory. It writes `model.mtw` and copies `config.json`, `generation_config.json`, `tokenizer.json` and `chat_template.jinja`.

## mtw format

`model.mtw` ("Metal tensor weights") uses safetensors framing: an 8-byte little-endian header length, then a JSON header, then tensor data.

- The `__metadata__` object holds `format: mtw` and `model` (`qwen3_5`, `qwen4_moe` or `inkling2_loop`). Qwen files also record `q4: xor8` and `v_heads` (`grouped` or `tiled` DeltaNet head order).
- The header is padded so data starts on a 256-byte boundary. Every tensor starts 256-byte aligned.
- Tensors are stored in the layout the kernels read, so loading is only mmap:
  - **Qwen MLX 4-bit**: packed U32 weights with each nibble XOR 0x88, plus a `.sb` tensor that interleaves BF16 scale and bias per group of 64. Matrices with a shared input are concatenated: q/k/v, gate/up, and the DeltaNet input projections. `A_log` is stored as −exp(A_log). An optional MTP head is stored under `mtp.*`.
  - **Qwen4 MLX 4-bit**: the same 4-bit layout. Experts are stored expert by expert, each with its gate rows then its up rows; the indexer projection is fused into `attn_in`, PLE key and value into `ple_kv`; the router stays BF16; the vision tower is dropped. The n-gram hash constants are rebuilt from the config at load time.
  - **Qwen GGUF**: quantized tensors keep their original bytes; small tensors become F32.
  - **Inkling**: dense matrices as concatenated Q8_0, experts as native NVFP4 / MXFP8 bytes with contiguous rows per expert, everything else F32 ([inkling.md](inkling.md#conversion)).

`minf info <path>` prints the metadata and tensor table of any supported file.

## Sampling (`src/sampler.cpp`, `sample.metal`)

- **Greedy** (`temperature 0`): `topk_partial` (128 threadgroups) and `argmax_final` run on the GPU. Presence and repetition penalties are applied there to tokens already generated. The CPU reads one token id.
- **Qwen top-k ≤ 32** (`minf run`): the GPU returns top-k candidates and the CPU finishes the distribution.
- **Otherwise**: the CPU samples from the full logits. With top_k 0 and top_p 1 (Inkling's defaults) it skips sorting: one pass over the vocabulary in id order, min_p as a logit threshold. The distribution is the same as the sorted path (`tests/check_sampler.py`); a given seed draws different tokens. With top_k ≤ 1024 a partial sort keeps the top k. With a larger top_k (or 0) and top_p < 1, `nth_element` selects the top-k set, the softmax sum runs over it once, and only the prefix that top_p and min_p can keep is sorted, growing 64 → 512 → … until the cut is inside it. MTP speculative sampling uses the same paths per verified position (8 positions with top_k 0: 131 → 6 ms).
- **CPU order** (HF / vLLM style): penalties, temperature, top-k, top-p on the renormalized distribution, min-p relative to the top probability. Penalties apply only to generated tokens, not to the prompt.
- **Speculative sampling.** When sampling, Qwen MTP drafts are sampled on the GPU (`sample_draft`, top_k ≤ 32), which records the draft distribution q. `Sampler::speculate` accepts each draft with probability min(1, p/q) and resamples from max(p − q, 0) on rejection (`minf run` and `minf serve`). Greedy MTP draft confidence comes from `lse_partial` / `conf_final`.

## Prompt cache

`minf run --prompt-cache FILE` works for both models. At the end of prefill the model copies its state into memory, and the file is written after generation, so saving does not delay the first token.

- Qwen state: DeltaNet states, the KV cache, and the MTP KV when speculation is on.
- Inkling state: convolution histories and KV rows ([inkling.md](inkling.md#prompt-cache)).

On load, a missing file is a miss. A cached token sequence that is not a prefix of the prompt is also a miss. A layout or size mismatch is a fatal error. Outputs with and without the cache are identical (`tests/check_prompt_cache.py`). The server keeps the same snapshots in memory instead of a file ([server.md](server.md#prompt-cache)).

## Server

`minf serve` is a small blocking HTTP/1.1 server on 127.0.0.1. It handles `/health`, `/v1/models` and the OpenAI-compatible `/v1/chat/completions` (streaming, reasoning field, tool calls streamed as they are generated). One model is resident, requests are handled one at a time, and an in-memory prompt cache reuses earlier prefixes. See [server.md](server.md).

## Error policy

- Failures print a reason and exit. Code uses `MINF_FAIL(fmt, ...)`, which prints `[minf] error: ...` to stderr and calls `exit(1)`. Errors are never swallowed.
- All logs go to stderr with the `[minf]` prefix.
- In the server, request parsing and validation set the thread-local flag `minf_throw`. While it is set, `MINF_FAIL` throws `MinfError` instead of exiting, and the server answers HTTP 400 with `{"error":{"message":...}}`. This covers JSON, roles, model name, context length and sampling parameters.
- Model loading, prefill, generation and GPU errors still exit the process.

## Tests and tools

`tests/` holds C++ tests (kernel checks against CPU references, layer dumps, GPU-vs-reference comparisons) and Python scripts. Run the scripts with `.venv/bin/python`. They compare against mlx-lm, transformers, gguf-py or a locally built llama.cpp. `bench/` holds micro-benchmarks and the regression script. See [bench/README.md](../bench/README.md) and [performance.md](performance.md).
