# mINF task checklist

Derived from [PRD.md](PRD.md). Workflow per task: implement, review, tick, commit, push.

Status: `[ ]` open, `[x]` done, `[!]` tried and not adopted or not achieved (reason given on the line).

## Decisions

- Shaders are compiled offline at build time with `xcrun metal`; no runtime compilation.
- Qwen primary weights are MLX 4-bit (`mlx-community/Qwen3.8-27B-4bit`, 14.42 GB per token); GGUF Q4_K_M is slower than the MLX baseline and is used only as a llama.cpp baseline.
- Qwen 3.5 bpw preset uses the per-tensor mixed IQ3_S GGUF from ISTA-DASLab; quantized tensor bytes are kept as-is in mtw.
- Inkling experts keep their native NVFP4 / MXFP8 bytes and are decoded in-kernel; dense matrices are requantized to Q8_0.
- References: mlx-lm (Qwen MLX path), llama.cpp built in `third_party/` (GGUF paths), transformers in a project-local `.venv` (native Inkling, layer by layer, since a full bf16 forward needs about 52 GB).
- Models, third-party sources, venv and temporary files live in `models/`, `third_party/`, `.venv/`, `.tmp/` and are gitignored.
- Sampling: penalties apply to generated tokens only; order is penalties, temperature, top-k, top-p, min-p (HF/vLLM order). Defaults follow the Qwen model card.
- The CPU does no weight-reading work (drafting, LM head, top-k): CPU and GPU share bandwidth.
- Per-token dispatch counts are accepted through the submit-overhead metric, not a per-layer dispatch limit.
- Qwen prefill uses in-kernel sequential DeltaNet recurrence; the chunked parallel form was measured slower.
- Qwen prefill uses int8 activations (logits within about 1% of the fp32 per-token path); greedy-consistency checks use `--prefill-chunk 0`.
- DSpark is greedy only (`--temp 0`, no penalties, no prompt cache); default draft length 2.
- Multi-chip: choose by capability, not model name; same defaults on every chip, fallback only when `matmul2d` pipelines cannot be built; per-device tuning files in the model directory.

## M0 Hardware probing and baselines

- [x] T0.1 CPU bandwidth and GPU property tools.
- [x] T0.2 CMake skeleton, offline metallib build, minimal `matmul2d` kernels for fp16, int8, int4, fp4 checked against the CPU.
- [x] T0.3 `matmul2d` throughput per element type on real model shapes.
- [x] T0.4 Tensor API behaviour: stride alignment, slice offsets, irregular tiles, `execution_simdgroups<N>`.
- [x] T0.5 Peak GPU read bandwidth (about 303 GB/s).
- [x] T0.6 Combined CPU + GPU bandwidth (caps at about 290 GB/s; CPU stays off weight reads).
- [x] T0.7 Command submit and dispatch overhead.
- [x] T0.8 Model download script (`tools/download_models.sh`).
- [x] T0.9 llama.cpp and MLX baselines on this machine; BaseRT could not run here.

## M1 Skeleton and Qwen reference path

- [x] T1.1 GGUF and safetensors readers, `minf info`.
- [x] T1.2 CPU dequantization for all used GGUF types and MLX affine 4-bit, bit-exact with gguf-py / `mx.dequantize`.
- [x] T1.3 Qwen tokenizer and chat template, matching mlx-lm.
- [x] T1.4 Qwen CPU float reference forward (`QwenRef`), greedy 256 tokens matching mlx-lm.
- [x] T1.5 Metal 4 runtime: command buffers, residency sets, argument tables, zero-copy weight buffers.
- [x] T1.6 Kernel test harness and per-layer activation comparison.
- [x] T1.7 Sampler and CLI (`minf run`, `minf bench`).

## M2 Qwen decode

- [x] T2.1 mtw weight format and `minf convert`.
- [x] T2.2 4-bit GEMV kernel.
- [x] T2.3 Fused FFN kernel (gate/up in one read, SiLU on the accumulator).
- [x] T2.4 DeltaNet decode kernel.
- [x] T2.5 Full-attention decode kernel and KV cache.
- [x] T2.6 GPU decode forward (`QwenGpu`) with RMSNorm, residual and conv fused into neighbours.
- [x] T2.7 LM head with GPU argmax / top-k; multi-step greedy without readback.
- [x] T2.8 Zero-allocation decode loop; submit overhead about 0.2%. Original 18.4 tok/s target not reached (about 17.3–17.8): remaining time is dependency bubbles and DeltaNet state traffic.
- [x] T2.9 IQ3_S speed preset (about 16 tok/s). Original 23 tok/s target not reached: removing every barrier only gives 18.3.

## M3 Qwen speculative decoding

- [x] T3.1 MTP head forward and acceptance table.
- [x] T3.2 Small-batch verification (k tokens in one forward).
- [x] T3.3 Rejection rollback (DeltaNet state, KV truncation); greedy output identical to non-speculative.
- [x] T3.4 Acceptance rule for sampling mode.
- [x] T3.5 DFlash draft compared against MTP; MTP kept.

## M4 Qwen prefill

- [x] T4.1 int8 activation x 4-bit weight `matmul2d` GEMM. Original 80%-of-peak target not reached: per-group (64) scales and biases force a partial-sum readback every 64 K.
- [x] T4.2 Full-attention prefill with online softmax.
- [!] T4.3 Chunked parallel DeltaNet prefill: implemented and measured slower than in-kernel sequential recurrence; removed.
- [x] T4.4 Prefill chunk sweep. Original 520 tok/s target not reached (now about 450 tok/s at pp512–pp2048).
- [x] T4.5 Qwen prompt cache and state snapshots.
- [x] T4.6 Re-check of MTP draft length and DFlash with the existing verifier.

## M5 Inkling 2 Mini correctness

- [x] T5.1 Structure notes from transformers and llama.cpp (`docs/inkling.md`).
- [x] T5.2 NVFP4 / MXFP8 safetensors layout and expert decoding.
- [x] T5.3 Inkling tokenizer and chat template.
- [x] T5.4 Inkling CPU reference forward (`InklingRef`), matching transformers layer classes.
- [x] T5.5 Loop mechanism (48 layer visits, message gates). Token-for-token agreement with llama.cpp is not achievable: MoE routing near-ties amplify numeric differences; accepted against `InklingRef` with divergence only at near-ties.
- [x] T5.6 GGUF (IQ4_NL) path for the CPU reference.

## M6 Inkling 2 Mini performance

- [x] T6.1 Expert weights decoded from native bytes in-kernel; dense weights Q8_0.
- [x] T6.2 mtw support for Inkling with per-expert contiguous gate/up and down.
- [x] T6.3 MoE decode kernels with routing on the GPU, no readback.
- [x] T6.4 Sliding-window attention with ring KV cache; full attention with relative position bias and sinks.
- [x] T6.5 Fused loop dispatch; decode about 49–50 tok/s (1.4x llama.cpp). Original 65 tok/s and 4-dispatches-per-visit targets not reached: removing every in-visit barrier only gives 66.
- [x] T6.6 MoE prefill grouped by expert, `matmul2d` dense and expert projections, GEMV path for short chunks. Original 2000 tok/s target not reached (now about 1100 tok/s at pp2048).
- [x] T6.7 DSpark speculative decoding (`DsparkGpu`), output identical to per-token greedy. Original 90 tok/s target not reached: verification is close to the expert-read lower bound.
- [x] T6.8 Inkling prompt cache and state snapshots (48 KV and conv caches).

## M7 Server and release

- [x] T7.1 OpenAI-compatible `/v1/chat/completions`, streaming, separate reasoning content.
- [x] T7.2 Single resident model with switching under 3 s.
- [x] T7.3 Tool-call format.
- [x] T7.4 Regression benchmark script (`bench/regression.py`).
- [x] T7.5 README.
- [x] T7.6 Acceptance run of all PRD targets.

## M8 Redesign explorations (closed, not part of acceptance)

- [!] T8.1 Fold Inkling `ink_mix` into neighbouring kernels: one variant gave no gain, the other was slower; reverted.
- [!] T8.2 Qwen DFlash draft with matrix-unit verification: int8 GEMM verification cannot guarantee identical output and the fp16 variant was estimated no faster than MTP; not implemented. (Matrix-unit verification later landed in T10.6.)

## M9 Multi-chip support

- [x] T9.1 Device profile, logged at startup and printed by `minf device`; `MINF_WORKING_SET_GB` for testing.
- [x] T9.2 Memory budget check before loading; Inkling prefill chunk length picked to fit.
- [x] T9.3 Runtime prefill parameters (`MINF_INK_TUNE`) and automatic non-tensor fallback (`MINF_NO_TENSOR=1`).
- [x] T9.4 `minf tune` writes a per-device tuning file read at load time.
- [x] T9.5 Docs for supported chips and tuning; no regression on this machine.

## M10 Optimizations after comparing with ollama and oMLX

- [x] T10.1 Qwen full-attention prefill on `matmul2d`.
- [!] T10.2 Adaptive MTP draft length by last-round acceptance and first batch-verify kernels: no gain over fixed k = 2; superseded by T10.6 and T10.7.
- [x] T10.3 Prompt-cache hits produce output identical to uncached runs.
- [x] T10.4 Qwen prefill GEMM restructured after MLX PR #4802 (26.5 TOPS).
- [!] T10.5 ANE for batch verification: int4 blocks do not run on the ANE and per-token cost is about 1.4x the GPU; not adopted.
- [x] T10.6 Batch verification on matrix units (half weights in threadgroup memory, `matmul2d` across full K) for nb >= 4.
- [x] T10.7 Confidence-adaptive MTP draft length (code prompt 44.7 tok/s).

## M11 Documentation

- [x] T11.1 Restructure the README around models, per-model benchmark charts, source installation, use, and contribution paths.

## M12 Agent clients

- [x] T12.1 Server prompt cache: in-memory state snapshots, longest-prefix restore, LRU under `--cache-gb`.
- [x] T12.2 Stream tool-call arguments as they are generated; ignore SIGPIPE in the server.
- [x] T12.3 Unsorted CPU sampling for top_k 0 / top_p 1: Inkling temperature 1 decode 28.4 → 49 tok/s.
- [x] T12.4 MTP speculative sampling in the server for Qwen: pi snake task 188 → 123 s, decode 15.8 → 33.0 tok/s.
- [x] T12.5 AIPerf serving benchmark (`bench/aiperf.sh`, `bench/aiperf.md`) and the `ignore_eos` request field.
- [x] T12.6 Qwen batched verify attention reads the KV cache once per batch (`attn_partial_mm`): 8-token verify at 32K context 233 → 122 ms; AIPerf 32K decode 14.5 → 18.3 tok/s.
- [x] T12.7 CPU sampling without a full vocabulary sort for top_k 0 with top_p < 1, and the unsorted path in speculative sampling (8 positions 131 → 6 ms).
- [x] T12.8 MTP draft-length cost model includes context-dependent attention cost.
- [x] T12.9 DSpark (Inkling MTP head) in the server with speculative sampling, draft KV in the prompt cache, softcapped verify logits; opt-in with `--dspark` because temperature-1 sampling is slower than plain decoding (37.5 vs 47.8 tok/s at 1K).

## M13 AIPerf comparison with ollama and oMLX

- [x] T13.1 Qwen MTP drafts sampled from the MTP distribution (`sample_draft`), standard speculative sampling with the draft distribution, request-level acceptance rate for the draft length.
- [x] T13.2 Batched verify GEMV: vectorized fp32 for nb = 2, half2 for nb = 3–5 (nb = 4: 86 → 61 ms).
- [x] T13.3 Decode attention reads 8 positions per step; batched verify attention in 16-row blocks (32K, nb = 8: 122 → 107 ms).
- [x] T13.4 Prefill attention: 16 rows × 128 positions, half Q (Qwen pp32767 333 → 390 tok/s); Inkling prefill attention with half Q.
- [x] T13.5 AIPerf sets presence_penalty 0 for every engine.
- [x] T13.6 Full AIPerf matrix (bench/aiperf.md): Qwen ahead of ollama in TTFT and request latency at every length and in decode up to 16K (32K decode 31.3 vs 34.4 tok/s); Inkling ahead of oMLX in every metric.
- [ ] T13.7 Qwen decode at 32K context: close the gap to ollama.

## M14 Binary release

- [x] T14.1 Relocatable build: `minf.metallib` is loaded next to the executable; host code targets `-mcpu=apple-m1` and macOS 26; `scripts/release.sh` packages `minf-macos-arm64.tar.gz` for GitHub releases.

## M15 DSpine drafts for Qwen

- [x] T15.1 Batched verify up to 16 tokens on the `matmul2d` path (nb = 16 at position 64: 100 ms vs 90 ms for nb = 8).
- [x] T15.2 `DspineGpu` greedy drafts in `minf run --dspine`: mtw conversion with refinement tables, hidden-state capture from layers 1/16/31/46/61, 4-bit draft forward, code bridge, CPU refinement tail (code prompt 52.7 → 89.7 tok/s at block 16).
- [x] T15.3 DSpine verify length from calibrated draft confidence and cost tables, block 16 by default (10-prompt mean 38.4 tok/s with MTP → 46.8).
- [x] T15.4 DSpine sampled drafts (draft distribution over the 16 refined candidates, CPU acceptance) and `minf serve --dspine` with draft state in the prompt cache (sampled 10-prompt mean, two seeds and two settings: MTP 39.4 tok/s → DSpine 43.5).
- [x] T15.5 DSpine adaptive block size: 5 while recent acceptance is below 2 drafts per round, else the full block (greedy 10-prompt mean 45.1 → 45.8 tok/s, sampled 45.8 → 47.1; Chinese 25.0 → 27.1).

## M16 Qwen4-35B-A3B (MLX 4-bit, text only)

Model: `qwen4_moe`, 40 layers (30 DeltaNet, 10 indexed attention), 4 hyper-connection streams, 256 experts top 8 plus a gated shared expert, PLE n-gram embeddings at layer index 1, QSA indexer (budget 2048 tokens, 4-token blocks). Reference: transformers `qwen4_exp`, run layer by layer on dequantized MLX weights.

- [x] T16.1 Reference logits: `tests/qwen4_reference.py` runs the transformers layers one at a time on the dequantized MLX weights and writes logits for fixed prompts.
- [x] T16.2 Conversion: `minf convert` for `qwen4_moe` to mtw (xor8 4-bit, fused projections, experts per layer, PLE tables, no vision tower).
- [x] T16.3 CPU reference `Qwen4Ref` matching T16.1 logits, context up to the indexer budget (streams within 1.8e-6 relative, logits within 3e-4).
- [x] T16.4 GPU decode: hyper-connections, MoE router and expert GEMV, PLE, DeltaNet with sigmoid output gate, attention; argmax identical to the reference on the 38-token prompt (`tests/check_qwen4.py gpu`), 98 tok/s.
- [x] T16.5 QSA indexer for contexts past 2048 tokens: pooled block keys per layer, per-query top blocks as a bitmap that masks decode and prefill attention; checked with a 16-token budget (`tests/check_qwen4.py indexer`).
- [x] T16.6 Batched prefill: half-activation tensor-unit GEMMs, grouped expert GEMMs, staged DeltaNet scan (`tests/check_qwen4.py prefill`), 2065 tok/s at 1673 tokens.
- [x] T16.7 `minf serve` and chat template.

## Later

- Vision input.
- Research variant of Inkling with a variable loop count.
- Concurrent multi-request serving.
- CPU SME2 path (only if the CPU can help without slowing the GPU).
- Per-chip fine tuning and per-chip speculative draft length (needs real devices or user `minf tune` data).
- Qwen prefill tuning per chip (only Inkling is tunable today).
- `minf bench` bandwidth percentage uses this machine's 303.3 GB/s peak; other chips should use a measured peak.
