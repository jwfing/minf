# Performance

All numbers are from one machine: Mac mini, Apple M5 Pro, 16-core GPU, 48 GB unified memory. Other Metal 4 chips run the same kernels but have not been measured (see [chips.md](./chips.md)). Implementation details are in [qwen.md](./qwen.md) and [inkling.md](./inkling.md). The benchmark tools are listed in [bench/README.md](../bench/README.md).

## Hardware characteristics

Measured with the tools in `bench/` (`gpu_bw`, `cpu_bw`, `dispatch_bench`, `gemm_bench`):

| Item | Value |
|---|---|
| GPU read bandwidth, peak | 303.3 GB/s (about 99% of the nominal 307 GB/s); most configurations 285–300 GB/s |
| CPU read bandwidth | about 240 GB/s (saturates at 4–6 threads); single thread about 86 GB/s |
| GPU + CPU reading together | total capped at about 290 GB/s; every GB/s the CPU reads is taken from the GPU |
| Submit + wait round trip | about 110 µs (Metal 4), about 120 µs (legacy API) |
| Dependent small dispatch | about 1.13 µs wall time each |
| `matmul2d` fp16 / bf16 | about 26 TFLOP/s |
| `matmul2d` int8 × int8 | 48–50 TOPS |
| `matmul2d` int8 × int4 | 41–45 TOPS |
| `simdgroup_matrix` fp16 | 5.9 TFLOP/s (`matmul2d` is about 4.4× faster) |
| Recommended max working set | 40.20 GB |
| Threadgroup memory | 32 KB |

Consequences for the design: decode is bound by weight bandwidth, so the CPU does no weight reads during decode, and each token waits on the GPU only once. With an fp16 left operand, int8, int4 or fp4 right operands are no faster than fp16 × fp16. Only int8 left operands (int8 × int8, int8 × int4) run faster, which is why Qwen prefill quantizes activations to int8. Small M (for example 128-row expert matrices) reaches only 60–70% of peak.

## Regression benchmark

`python bench/regression.py`, run on 2026-11-27. The llama.cpp column is from `llama-bench` (commit `abca692`, `-fa 1`). The MLX column is the best trial of mlx-lm 0.32.2 / MLX 0.32.4. "Ratio" divides by the faster of llama.cpp and MLX.

| Model | Metric | mINF | llama.cpp | MLX | Ratio |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit (MLX) | pp512 | 457.64 tok/s | 308.91 | 391.60 | 1.17 |
| | pp2048 | 448.06 tok/s | 306.92 | 411.20 | 1.09 |
| | tg128 | 17.29 tok/s | 16.06 | 18.36 | 0.94 |
| | tg_spec_code (MTP, adaptive ≤ 7) | 44.69 tok/s | | | 2.43 |
| | decode bandwidth | 253.6 GB/s | | | |
| | submit overhead | 0.18% | | | |
| Inkling 2 Mini | pp512 | 1018.02 tok/s | 435.26 | | 2.34 |
| | pp2048 | 1119.36 tok/s | 372.62 | | 3.00 |
| | tg128 | 49.30 tok/s | 35.33 | | 1.40 |
| | tg_spec_code (DSpark, draft 2) | 57.14 tok/s | | | 1.62 |
| | decode bandwidth | 185.3 GB/s | | | |
| | submit overhead | 1.58% | | | |

Notes:

- llama.cpp files: Qwen 4-bit rows compare against lmstudio Q4_K_M (mINF reads the MLX 4-bit weights); Inkling rows use ggml-org IQ4_NL. mlx-lm does not support Inkling.
- `tg_spec_code` uses a code prompt ("Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests."), greedy, 256 tokens. It is compared with the fastest token-by-token decode.
- Inkling short-prompt prefill: pp16 169 tok/s, pp48 346 tok/s.
- The regression script flags a throughput drop over 5% or an overhead rise over 1 percentage point.

### Baselines

| Engine | Model / file | Size | pp512 | pp2048 | tg128 |
|---|---|---|---|---|---|
| llama.cpp | Qwen3.8-27B lmstudio Q4_K_M | 15.65 GiB | 308.91 | 306.92 | 16.06 |
| llama.cpp | Inkling 2 Mini ggml-org IQ4_NL | 16.41 GiB | 435.26 | 372.62 | 35.33 |
| MLX | Qwen3.8-27B `mlx-community/Qwen3.8-27B-4bit` | 14.97 GiB | 391.6 (max) | 411.2 (max) | 18.36 (max) |

MLX varied between sessions by about 4% in decode and 8% in pp2048, so the maximum over all trials is used. Weight bytes read per decoded token: MLX 4-bit 14.418 GB, Q4_K_M 15.822 GB.

## End-to-end comparison with oMLX and ollama

The current serving comparison (AIPerf, coding prompts up to 32K input tokens, sampling) is in [bench/aiperf.md](../bench/aiperf.md). The tables below are an earlier single-client greedy comparison.

### Method

- One client for all engines: streaming OpenAI-compatible `/v1/chat/completions`, `temperature=0`, `seed=42`, `max_tokens=256`. Only one engine runs at a time.
- Short prompt: "Why does ice float?". Long prompt: a document of about 3300–3500 tokens plus "Summarize the document above in detail.". Warm-up with "Hi", then 2 runs per prompt.
- Timing is client-side. Decode rate = (generated tokens − 1) ÷ (time from first to last text delta). Time to first token (TTFT) is for the long prompt.
- mINF: `minf serve`. oMLX 0.8.3 with `--no-cache` (full prefill every run). ollama 0.40.17 in a separate instance; its second run hits its prompt cache, so only its first TTFT is listed.

### Qwen3.8-27B (2026-11-28)

| Engine (speculation) | Weights | Short decode (tok/s) | Long decode (tok/s) | Long TTFT (s) |
|---|---|---|---|---|
| mINF (MTP, adaptive ≤ 7) | mtw, MLX 4-bit relaid, 15.4 GB | 29.2 / 29.2 | 31.5 / 31.5 | 8.29 / 8.30 |
| mINF (none)¹ | same | 16.9 | 17.3 | 9.8 |
| oMLX (none) | MLX 4-bit, 15 GB | 17.3 / 17.3 | 17.1 / 17.1 | 9.35 / 9.56 |
| oMLX (MTP, same MTP head) | same | 29.6 / 29.6 | 27.8 / 27.7 | 9.27 / 9.74 |
| ollama `qwen3.8:27b` (MTP, adaptive ≤ 7) | nvfp4 (MLX runner), 18.2 GB | 33.6 / 35.8 | 37.5 / 35.3 | 9.77 |

¹ From an earlier run on 2026-11-27, after the attention prefill change but before the GEMM rewrite. Its TTFT is from `minf run --spec 0`.

- mINF has the lowest TTFT.
- With speculation, mINF matches oMLX MTP on the short prompt and is 13% faster on the long prompt.
- ollama is 1.19× (short) and 1.16× (long) faster than mINF in decode. Its long-prompt numbers vary a lot between runs (35.3–47.0 tok/s across sessions) because its adaptive draft depth changes from run to run.

### Inkling 2 Mini (2026-11-27)

| Engine (speculation) | Weights | Short decode (tok/s) | Long decode (tok/s) | Long TTFT (s) |
|---|---|---|---|---|
| mINF (none) | dense Q8_0 + native NVFP4 / MXFP8 experts, 17.5 GB | 51.2 | 48.4 | 3.2 |
| mINF (DSpark, draft 2)² | same | 44.8 | 52.0 | 3.2 |
| oMLX (MTP) | dense bf16 + native experts, 19 GB | 33.0 | 35.0 | 3.4 |
| ollama (MTP) | nvfp4, 20.2 GB | 24.4 | 42.0 | 6.9 |

Averages of 2 runs. ² Measured with `minf run --temp 0 -n 256 --dspark ... --spec 2` from log timing.

- mINF is fastest on every column: 1.55× oMLX and 2.1× ollama on the short prompt without speculation, and 1.24× ollama and 1.49× oMLX on the long prompt with DSpark.
- On the short prompt DSpark yields 1.88 tokens per step, which is slower than plain decode.

### Qwen4-35B-A3B (2026-12-06)

`bench/e2e_chat.py --long-words 1200 --runs 3` (greedy, `--effort off`, 256 tokens; the long prompt is 1674 tokens), both engines measured back to back in one session. mINF: `minf serve --cache-gb 0`. oMLX 0.8.5 with `--no-cache`, plain decode (no MTP).

| Engine | Weights | Short decode (tok/s) | Long decode (tok/s) | Short TTFT (s) | Long TTFT (s) |
|---|---|---|---|---|---|
| mINF | mtw, MLX 4-bit relaid | 96.9–102.8 | 99.2–99.4 | 0.083–0.084 | 0.694–0.696 |
| oMLX 0.8.5 | MLX, bf16 activations | 97.1–98.0 | 95.3–96.2 | 0.121–0.122 | 0.626–0.634 |

- Decode matches or beats oMLX (3–4% faster on the long prompt) and short-prompt TTFT is 32% lower; long-prompt TTFT is 10% behind. mINF takes the first greedy token from the prefill's last row. The first long request after start-up is slower (0.93 s) and is left out.
- `minf bench -p 1674`: pp1673 2465 tok/s (0.68 s). The GPU time splits into dense GEMMs at about the `matmul2d` peak (230 ms), routed-expert GEMMs (235 ms, about 14 TFLOPS), the DeltaNet scan (60 ms), and memory-bound hyper-connection and norm kernels.

### Caveats

- The weight formats differ (see the Weights column). Only speed is compared, not output quality.
- ollama uses its own chat template (15 prompt tokens for the short prompt versus 57 for mINF and oMLX), so its outputs and acceptance rates differ.
- Speculative speed depends on the generated text and acceptance rate, and each engine drafts differently.
- oMLX sends tokens in batches (about 30–90 stream events per request), which inflates its decode rate slightly.

## Targets and status

Targets come from the PRD (section 6; revised targets in 6.1, see [PRD.md](./PRD.md)). "Current" is the latest measurement. Rows marked † are from the final verification run on 2026-11-25; that run measured Qwen tg128 at 17.62 tok/s and decode bandwidth at 258.3 GB/s (85.2%).

### Qwen3.8-27B

| Metric | Original target | Revised target | Current | Status |
|---|---|---|---|---|
| Decode, 4-bit | ≥ 18.4 tok/s | ≥ 17.4 tok/s | 17.29 tok/s (earlier runs 17.44–17.83) | At the revised line; latest run 0.6% below |
| Speculative decode, code | ≥ 25.8 tok/s | – | 44.69 tok/s | Met |
| Prefill, 2K–4K prompts | ≥ 520 tok/s | ≥ 315 tok/s | pp2048 448 tok/s | Met revised |
| Decode bandwidth | ≥ 90% of peak | ≥ 84% | 253.6 GB/s, 83.6% | At the revised line; latest run slightly below |
| Prefill matmul throughput | ≥ 80% of `matmul2d` peak | ≥ 55% | 62% | Met revised |
| Submit and sync overhead | < 3% | – | 0.18% | Met |
| Load to ready (warm cache) | ≤ 3 s | – | 0.49 s † | Met |
| Greedy output vs mlx-lm | first 256 tokens | – | 256/256 † | Met |
| GPU memory (context 32768) | ≤ 24 GB | – | 18.44 GB † | Met |
| TTFT, prompt cache hit | ≤ 200 ms | ≤ 200 ms for ≤ 8 new tokens; ≤ 400 ms for 9–32 | 1725-token prompt: full hit 85 ms, 4 new 177 ms, 31 new 217 ms; 3698-token prompt: 4 new 194–218 ms | near the line on long prompts |

### Inkling 2 Mini

| Metric | Original target | Revised target | Current | Status |
|---|---|---|---|---|
| Decode | ≥ 65 tok/s | ≥ 49 tok/s | 49.30 tok/s | Met revised |
| Decode vs fastest existing | ≥ 1.3× | – | 1.40× | Met |
| Speculative decode, code | ≥ 90 tok/s | ≥ 55 tok/s | 57.14 tok/s | Met revised |
| Prefill, 2K–4K prompts | ≥ 2000 tok/s | ≥ 285 tok/s | pp2048 1119 tok/s | Met revised |
| Submit and sync overhead | < 10% | – | 1.58% | Met |
| Load to ready (warm cache) | ≤ 3 s | – | 0.54 s † | Met |
| Greedy output vs reference | first 256 tokens | divergence only at near-ties (< 0.1) | 280/282 positions agree; both divergences at near-ties † | Met revised |
| GPU memory (context 32768) | ≤ 24 GB | – | about 21.2 GB | Met |
| TTFT, prompt cache hit | ≤ 200 ms | – | full hit 53 ms, 4 new tokens 150 ms † | Met |

## Reproduce

Build first (`cmake -S . -B build && cmake --build build -j`), then convert the models as described in the [README](../README.md).

Regression table (writes `bench/regression.md` and `bench/regression.json`, and exits with 1 on a regression against the previous JSON):

```
python bench/regression.py            # llama.cpp column from the baseline section above
python bench/regression.py --llama    # also rerun llama-bench (needs third_party/llama.cpp built)
```

Single model:

```
build/minf bench -m models/qwen3.8-27b-mtw -p 513 -n 128     # Qwen prefills N-1 tokens, so pass N+1
build/minf bench -m models/inkling-2-mini-mtw -p 2048 -n 16
build/minf run -m models/qwen3.8-27b-mtw -p "<code prompt>" --temp 0 --no-think -n 256 --spec 7
```

`minf bench` prints `ppN`, `tgN`, effective bandwidth and submit/sync overhead. The bandwidth percentage assumes this machine's 303.3 GB/s peak.

Kernel and component benchmarks: `build/gemv_bench`, `build/verify_bench`, `build/gemm_q4_bench`, `build/mtp_accept` (see [bench/README.md](../bench/README.md)).

End to end: start `build/minf serve --models qwen=models/qwen3.8-27b-mtw --port 8080` and send streaming `/v1/chat/completions` requests with `temperature=0`, `seed=42`, `max_tokens=256`. Time the first and last content deltas on the client and compute (tokens − 1) ÷ (last − first). Warm up once, run each prompt at least twice, and run one engine at a time. The comparison client used for the tables above is not part of this repository.
