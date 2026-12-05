# Qwen3.8-27B in mINF

This page describes how mINF runs Qwen3.8-27B on the GPU: the weight layout, the decode, verify and prefill paths, MTP speculative decoding, prompt caching, and known limits. Numbers are from a Mac mini M5 Pro (16-core GPU, 48 GB). Full benchmark tables are in [performance.md](./performance.md). The overall engine design is in [architecture.md](./architecture.md).

Source: `src/qwen_gpu.cpp`, `src/qwen_gpu.h`, kernels in `src/kernels/`. The CPU float reference `src/qwen_ref.cpp` is used only by the comparison tests.

## Model structure

| Item | Value |
|---|---|
| Layers | 64: 48 Gated DeltaNet (linear attention) layers and 16 full attention layers (every 4th layer) |
| Hidden size / FFN size | 5120 / 17408 (SwiGLU) |
| Full attention | 24 query heads, 4 KV heads, head dim 256, partial RoPE (25% of dims), sigmoid output gate |
| Gated DeltaNet | 16 key heads, 48 value heads, head dim 128, causal conv kernel 4, fp32 recurrent state |
| Vocabulary | 248320 |
| MTP head | 1 full attention layer + FFN, an `fc` projection and 3 norms; shares the embedding and `lm_head` with the main model |

The MTP head comes from a separate checkpoint (`mlx-community/Qwen3.8-27B-MTP-4bit`) and is merged at conversion time.

## Weights: the mtw format

`minf convert` writes a directory with `config.json`, the tokenizer, the chat template and one `model.mtw` file. Tensors are laid out the way the GPU kernels read them and 256-byte aligned, so loading is a plain memory map.

### MLX 4-bit (main path)

Source: `mlx-community/Qwen3.8-27B-4bit` (affine 4-bit, group 64, one scale and bias per group).

- Projections that read the same input are fused into one matrix: `lin_in` (DeltaNet qkv, z, b, a: 16480 rows), `attn_in` (q with gate, k, v: 14336 rows), `gate_up` (34816 rows).
- Scale and bias are stored interleaved per group as bf16 (`.sb` tensors).
- Every 4-bit nibble is stored XOR 8 (that is, q − 8, a signed int4). This is the signed int4 that `matmul2d` expects, so prefill can feed weights to the tensor units without conversion. Decode and batched GEMV undo it with `v ^ 0x88888888` when they read a word, at no measurable cost. The file records `q4: xor8`. Older files without it are rejected at load time.
- Per token, decode reads 14.418 GB of weights (input embedding rows and the MTP layer are not counted).

### IQ3_S GGUF (3.5 bpw path)

Source: the IQ3_S file from `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`. It is a per-tensor mix of 10 quantization types (IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, BF16).

- `minf convert <gguf> <out> <hf_dir>` keeps each quantized tensor's bytes unchanged. Config and tokenizer come from the HF directory of the same model; the converter checks the GGUF hyperparameters and vocabulary against it.
- llama.cpp stores DeltaNet value heads in tiled order, `ssm_a` as −exp(A_log), and norm weights with the +1 folded in. The mtw metadata `v_heads` records the head order, small tensors are stored as F32, and both paths share the same DeltaNet and attention kernels.
- Decode uses per-type GEMV kernels (`gemv_gguf.metal`). There is no batched prefill for this path: prompts are processed token by token.
- Per token, decode reads 11.353 GB.

The IQ formats and their dequantization tables follow llama.cpp / ggml (MIT, see [licenses/ggml-MIT.txt](../licenses/ggml-MIT.txt)).

## Decode

One token runs as one GPU command sequence with no CPU readback inside the token. In greedy mode the GPU does argmax and runs 16 to 256 steps per command buffer.

- **4-bit GEMV** (`gemv.metal`): each SIMD group computes 4 rows; each lane reads 16 bytes (32 weights) of a row per iteration and computes `s·Σq·x + b·Σx`, then `simd_sum`. 64 threads per threadgroup. In isolation the GEMV reaches 286–294 GB/s on all Qwen shapes, 94–97% of the measured 303.3 GB/s peak.
- **Fusion**: the input RMSNorm is folded into the GEMV (Σx² accumulated in the main loop, result scaled by 1/rms); the residual add is folded into the output (`y += Wx`); gate and up are read together and `silu(g)·u` is computed in registers (`gemv_q4_swiglu_norm`), so only 17408 values are written.
- **DeltaNet** (`deltanet.metal`, `deltanet_fused`): conv and recurrence in one kernel, 512 threads per head; the state is read into registers once and written once per call. About 302 MB of DeltaNet state is read and written per token.
- **Attention** (`attention.metal`): `attn_prep` does q/k RMSNorm, RoPE and writes the fp16 KV cache; `attn_partial` / `attn_combine` split the context across threadgroups.
- **Sampling** (`sample.metal`): `topk_partial` applies presence and repetition penalties while reading logits; `argmax_final` finishes greedy selection on the GPU.

Result: 17.3–17.8 tok/s (tg128) at an effective 254–257 GB/s, 84–85% of peak. Submit, encode and sync overhead is 0.18–0.19% of decode wall time. GPU busy time equals token time, so decode is GPU bound.

Profile of one token: with all GEMVs removed a token takes 1.68 ms; DeltaNet is about 1.5 ms; short-context attention and sampling about 0.1 ms each. Individual GEMV dependency chains take the same time as MLX's `quantized_matmul` chains (for example `down` 191 µs vs 187.5 µs). Each token has 353 dependent dispatches, and a barrier adds 10–20 µs of GPU idle time, about 3 ms per token in total. The remaining gap to MLX, about 1.8 ms per token, is these dependency bubbles plus the DeltaNet state traffic. Tried without gain: 2 or 8 rows per SIMD group, persistent-grid GEMV, 8 SIMD groups per threadgroup, interleaved gate/up rows, overlapping DeltaNet with the input projection, 1024 threads per DeltaNet head, barriers without cache flush.

IQ3_S decode runs at 16.0 tok/s (181 GB/s), versus 18.2 tok/s for llama.cpp on the same file. Per-type GEMV throughput ranges from 79 GB/s (Q2_K) to 288 GB/s (IQ4_XS). With all barriers removed (wrong results, timing only) it reaches 18.3 tok/s, so barriers and dependency bubbles cost about 6.6 ms per token on this path.

## Batched verify

`QwenGpu::verify` runs nb ≤ 16 tokens (≤ 8 without `matmul2d`) in one forward pass and reads the weights once. MTP drafts use at most 8. The weight matrices use three kernels:

- **nb = 2: fp32 batched GEMV** (`gemv_batch.metal`, `gemv_q4b2_*`). Same access pattern as the single-token GEMV: each lane reads 16 bytes (32 weights) of a row per step and decodes them once for both tokens.
- **nb = 3–5: half2 batched GEMV** (`verify.metal`, `gemv_h4b{NB}_*`). `half_rows` converts the inputs to half (after RMSNorm when the matrix has one) in the order that matches the nibble decode. Each 4-bit pair is decoded with the `0x6400` exponent trick and dequantized with one half2 FMA, then multiplied by every token's inputs in half2; 8 products are summed in half and the rest in fp32. fp32 batched GEMV is compute bound from nb = 3 (each weight costs a decode plus nb FMAs); half2 halves the instruction count, and the dequantized weights are small, so the half products do not overflow. It needs no `matmul2d`.
- **nb = 6–16: half weights in threadgroup memory + `matmul2d`** (`verify_h4`). 32 rows per threadgroup, K in steps of 64: each thread decodes two 4-bit weights per half2 operation, applies scale and bias, and writes them into double-buffered threadgroup memory; `matmul2d` (16 × 32 × 64) accumulates across the whole K. Without `matmul2d` these sizes use the older fp32 batched GEMV.

DeltaNet runs the nb tokens sequentially inside `deltanet_fused` with the state in registers. Attention reads the KV cache once for the whole batch: `attn_prep` writes q grouped by kv head, so the 6 q heads of a kv head times nb tokens form one matrix of at most 48 rows. `attn_partial_mm` gives each threadgroup one kv head, one 256-position chunk and one block of 16 of those rows, computes QKᵀ and PV with `matmul2d` (16 × 64 blocks, causal mask per token), and writes the same partials as `attn_partial`; `attn_combine` merges them per token. Without `matmul2d`, `attn_partial` covers the whole batch in one dispatch. Argmax uses the single-token kernels, one dispatch per token.

Decode attention (`attn_partial`) reads 8 consecutive positions per SIMD group step: 8 K/V rows are in flight and the online softmax rescales once per step. At position 32768 this cut attention from about 17 to 10 ms per token.

Cost per forward (`build/verify_bench models/qwen3.8-27b-mtw 64 4096 32768`, best of 12, ms):

| Position | nb = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 56 | 59 | 59 | 62 | 68 | 88 | 89 | 90 | 92 | 94 | 97 | 100 |
| 4096 | 58 | 61 | 61 | 63 | 70 | 90 | 91 | 92 | 94 | 97 | 101 | 103 |
| 32768 | 66 | 70 | 71 | 74 | 80 | 104 | 106 | 107 | 114 | 120 | 127 | 131 |

From 8 to 16 tokens each extra token costs about 1.2 ms at position 64 and 3 ms at 32768: the GEMVs already use 16-row `matmul2d` tiles, so only DeltaNet steps and attention grow.

Before these kernels the same table read 56 / 65 / 79 / 86 / 87 / 88 / 89 / 91 at position 64 and 73 / 99 / … / 233 at position 32768 (one attention dispatch per token).

## Prefill

`QwenGpu::prefill` processes the prompt in chunks (`--prefill-chunk`, default 512, maximum 1024). Each layer per chunk:

1. `quant_act`: optional RMSNorm, then symmetric int8 quantization per 64-element group, storing the scale and the scaled group sum.
2. `gemm_q4` input projection (int8 activations × 4-bit weights).
3. DeltaNet layers: `deltanet_fused` over the whole chunk. Attention layers: `attn_prep` (writes the chunk's KV) and `attn_prefill`.
4. Output projection added to the residual, then FFN: `gemm_q4` gate_up, `quant_act` in SwiGLU mode, `gemm_q4` down added to the residual.
5. With MTP, the MTP head is brought up to date in the same chunk through the same GEMM path.

### GEMM

The 64-row kernel (`gemm_q4`) follows the structure of the int8 NAX GEMM in MLX PR #4802:

- 4 SIMD groups each own 16 rows × 64 columns and run independent 16 × 64 × 32 int8 × int8 `matmul2d` operations with int32 accumulation.
- Each thread holds its activation fragment in registers (MLX `BaseNAXFrag` layout) and prefetches the next block from device memory. `quant_act` writes x in the matching order.
- All threads read 4-bit weight words and decode them to int8 in threadgroup memory (double-buffered, one barrier per group of 64).
- Per group the tail applies `acc += P·(s_w·s_x) + (8·s_w + b_w)·Σx`. MLX scales and biases change every 64 elements of K, so partial sums must be read out per group; this keeps tensor and vector work partly serialized.

Throughput is 26.5–26.7 TOPS on the FFN up shape, 62% of the 42.8 TOPS int8 × int4 `matmul2d` peak. Chunks of ≤ 16 rows use `gemm_q4_16`, which reads int4 directly in `matmul2d`: the decode-to-threadgroup structure does not amortize with few rows. Both kernels give the same per-row values, so results do not depend on how a prompt is split.

### Attention

`attn_prefill` processes 16 query rows per threadgroup per query head and walks K/V in blocks of 128 positions. The rows of Q are converted to half in threadgroup memory first. QKᵀ (16 × 128, K = 256) and P·V (16 × 256) run on `matmul2d` (fp16 inputs, fp32 accumulate); the causal mask and online softmax run in threadgroup memory. Fewer rows and longer K/V blocks mean more threadgroups in flight and a quarter of the barriers: pp32767 rose from 333 to 390 tok/s (32 rows × 32 positions before; 32 × 64 gave 353, 8 × 128 334).

### DeltaNet

Prefill uses the same sequential in-kernel recurrence as decode: the state stays in registers for the whole chunk. It costs about 0.20 ms per token over 48 layers (2.09 ms per layer at 512 tokens, 8.58 ms at 2048).

The chunked parallel form (WY representation, chunk 64, fp32 `simdgroup_matrix`) was implemented and measured. It matched the recurrence to 1.8e-6 but was slower: 2.59 / 9.32 ms per layer at 512 / 2048 tokens, against 2.26 / 8.55 ms for the recurrence in the same run. The 64-step forward substitution inside each chunk and the chunk-to-chunk scan are both sequential and carry barriers, so they do not beat one register-resident step per token. DeltaNet is under 10% of prefill time, so even a 2× faster chunked kernel would add little. The kernel was removed.

### Result

pp512 458 tok/s and pp2048 448 tok/s, against 392 / 411 for MLX and 309 / 307 for llama.cpp (Q4_K_M).

## MTP speculative decoding

### Draft

The MTP input at position q is the embedding of token x(q+1) and the main model's final normalized hidden state h(q): `fc(concat(enorm(e), hnorm(h)))`, then one attention layer with its own KV cache, an FFN, the MTP norm and the shared `lm_head`. RoPE uses position q, as in vLLM. Draft step j uses the MTP's own normalized output as h. One draft step costs 3.45 ms, most of it reading the shared `lm_head`.

### Verify and rollback (greedy)

Each step verifies [last, d1..dk] in one batched forward, compares the drafts against the main model's argmax, accepts the first a, and emits d1..da plus the main model's token at position a.

- **KV cache**: the position counter moves back to P + a + 1; rejected positions are overwritten later.
- **DeltaNet**: recurrent and conv states are double-buffered (kernels read the old slot and write the new one). The batched forward stores each layer's input projections in a history buffer. When a < k, each of the 48 linear layers replays the first a + 1 tokens from the old slot into the new one; the layers are independent, so no barriers are needed.
- **MTP**: the accepted a + 1 positions are fed to the MTP with the main model's hidden states in one batch, and the next drafts are chained from the last one.

Greedy speculative output is tested token-for-token against non-speculative greedy output (`tests/check_spec.py`, draft limits 2, 4 and 7, 128 and 256 tokens). Verify logits differ from the single-token path by up to 1.6e-3 (half activations for nb ≥ 4), so a near-tie could in principle resolve differently.

### Sampling mode

Drafts are sampled from the MTP distribution, as in ollama's MLX runner. While drafting, `topk_partial` and `sample_draft` take the MTP logits' top k (the request's top_k, at most 32), apply temperature, top_p and min_p, sample with a uniform number prepared on the CPU, and record the draft distribution q. Verification is standard speculative sampling (`Sampler::speculate`): draft d is accepted with probability min(1, p(d)/q(d)), where p is the target distribution after penalties, temperature, top_k, top_p and min_p; on rejection the token is sampled from max(p − q, 0) renormalized; if all drafts pass, one more token is sampled from p. Penalties include drafts already accepted in the step. With top_k 0 or above 32 the draft is the MTP argmax (q is one-hot), which gives the same rule. `build/spec_sampler_test` checks the output distributions for one-hot and sampled drafts, and `build/draft_sample_test` checks that the GPU's draft frequencies match the q it records.

Sampled drafts accept far more often than argmax drafts at temperature 1: in the AIPerf coding workload a verify round went from 2.0 to about 3 tokens, and the conditional acceptance per draft position was 0.65–0.80 at every depth (draft length forced to 7).

### Adaptive draft length

**Sampling.** `adapt_drafts` keeps one acceptance rate α for the request, from decayed counts (factor 0.95) of accepted drafts and rejections, with a prior of 0.7. It drafts and verifies the r that maximizes `(1 + α + … + α^r) / ((3.45 ms + a_d·L) × r + T_v(r + 1) + a_v·L)`, where T_v is the verify cost table above (the fp32 table without `matmul2d`), L the context in thousands of tokens, a_d = 0.02 ms the MTP layer's attention and a_v = 0.5 ms the batched verify attention (0.31 ms per token without `matmul2d`). Per-position rates were tried first; positions beyond the current length were never observed, so the estimate stayed short.

**Greedy.** The draft length is chosen per step from draft confidence, following the confidence-based truncation ("D-cut") idea from nanoattention. While drafting, `lse_partial` and `conf_final` compute the vocabulary log-sum-exp and output the draft token's probability c. Measured acceptance by confidence (three prompts, draft limit 7, counting only positions whose earlier drafts were all accepted):

| c | ≥ 0.99 | 0.95–0.99 | 0.90–0.95 | 0.80–0.90 | 0.70–0.80 | 0.50–0.70 | < 0.50 |
|---|---|---|---|---|---|---|---|
| Acceptance | 0.99 | 0.96 | 0.81 | 0.73 | 0.62 | 0.44 | ≈ 0.28 |

Policy: draft 2 tokens; if the cumulative probability P₂ = c₁·c₂ ≥ 0.7, draft up to the limit (`--spec`, default 7) in one more command buffer; verify the r that maximizes the same ratio with P_i = c₁⋯c_i in place of α^i. The first step after the prompt always drafts 2. Parameter sweep (tok/s on short / long / code prompts):

| First stage | Threshold | Short | Long | Code |
|---|---|---|---|---|
| Fixed 4 | – | 29.3 | 28.9 | 39.8 |
| 2 | 0.5 | 28.5 | 31.8 | 45.4 |
| 2 | 0.6 | 28.4 | 32.2 | 46.0 |
| 2 | 0.7 (used) | 29.3 | 31.9 | 45.7 |
| 2 | 0.8 | 28.7 | 31.0 | 45.8 |
| 3 | 0.6 | 28.0 | 31.0 | 45.3 |
| 4 | 0.7 | 29.1 | 31.4 | 44.8 |

Result: 44.7 tok/s on the regression code prompt (2.43× the fastest non-speculative baseline).

## DSpine block drafts

[DSpine](https://github.com/Tencent/DSpine) (`tencent/Qwen3.8-27B-DSpine-b16`) is a 5-layer draft model that proposes a whole block of tokens in one forward pass. `minf run --dspine <dir> --spec B` drafts up to B − 1 tokens per round (B from 2 to 16, default 16; see Adaptive block size) and verifies the prefix that the cost model picks (see Adaptive verify length). It works with greedy decoding and with sampling. `minf serve --dspine <dir>` uses it for every request to a Qwen model whose `lm_head` matches the draft; that model then does not use MTP.

### When to use DSpine

DSpine is optional and MTP stays the default. It is faster on short prompts whose output is predictable: code, step-by-step math and document summaries (see Performance). It is slower on Chinese, free prose and the AIPerf serving benchmark. AIPerf, same setup as [bench/aiperf.md](../bench/aiperf.md) (coding corpus, temperature 1.0, top_p 0.95, top_k 20, 3 trials × 3 requests), decode tok/s:

| Input × output tokens | MTP | DSpine |
|---|---|---|
| 1024 × 256 | **37.3 ± 4.4** | 34.4 ± 6.4 |
| 4096 × 512 | **34.7 ± 1.3** | 31.9 ± 1.4 |
| 16384 × 1024 | **34.0 ± 0.8** | 31.6 ± 1.6 |
| 32768 × 1024 | **31.4 ± 2.3** | 28.5 ± 2.1 |

Time to first token is the same for both. The cause was not measured. At 1024 input tokens the whole context fits in the draft's 8192-token window, so the window is not the only reason; the corpus mixes code fragments, shell output, JSON and tracebacks that the draft predicts poorly, as with the Chinese prompt.

Source: `src/dspine_gpu.cpp`, kernels in `src/kernels/dspine.metal`.

### Conversion

`minf convert models/tencent__Qwen3.8-27B-DSpine-b16 models/qwen3.8-27b-dspine-mtw models/qwen3.8-27b-mtw` writes a 2.36 GB mtw file in about 2 s:

- fc, attention and FFN matrices are quantized to MLX affine 4-bit (group 64) with the same layout as the main model. The k and v projections of all 5 layers are also stored fused as `ctx_kv` for context rows.
- The code bridge (read and write projections, packed gate weights, codebook) stays BF16.
- The refinement tables `tg` = (lm_head ⊙ norm) · W_write and `tsv` = √C · codebook · [G_pred; A]ᵀ are computed from the target's 4-bit `lm_head` with Accelerate. The file records an identifier of that `lm_head`; loading with a different target is an error.

### Draft

- **Context.** During prefill and verify the main model copies its residual stream after layers 1, 16, 31, 46 and 61 into a capture buffer. For every committed token the draft computes `hidden_norm(fc(concat))` and appends k and v (k-norm, RoPE θ = 10⁷) to its own KV cache in each of its 5 layers.
- **Block.** The block is [anchor, mask × (B − 1)] at positions after the context. Each layer runs the main model's batched GEMV kernels (norm, q/k/v, o, SwiGLU, down) and `spn_attn`, a `matmul2d` attention over the 8192-token sliding window with causal masking inside the block.
- **Code bridge.** After each layer, each row's normalized state is read into a 1024-dim code, row 0 takes the anchor's codebook row, and row t receives a gated message from row t − 1 (`spn_mm` BF16 matmuls, `spn_code`, `spn_msg`, `spn_write`).
- **Tail.** The final rows go through the shared `lm_head`; `topk_partial` gives 16 candidates per row. The CPU then walks the rows: each candidate's score is its logit from the pre-write state plus rms · m · tg[candidate], where m depends on the previous draft token through `tsv`. Greedy decoding takes the best score. With sampling the CPU applies the request's penalties, temperature, top-k and top-p to the 16 scores, draws the draft from that distribution q and keeps q for the acceptance test. This takes 0.15–0.5 ms.

### Verify and rollback

The same as MTP: verify [anchor, d1..d(B−1)], accept the leading matches, emit them plus the main model's token at the first mismatch. DeltaNet layers replay the accepted tokens from the history buffer; the accepted rows' captured hidden states become draft context at the start of the next round.

Greedy decoding without penalties picks the main model's tokens on the GPU. Sampling, and greedy decoding with presence or repetition penalties, read the verify logits on the CPU: `Sampler::speculate` accepts each draft x with probability min(1, p(x) / q(x)) and samples the residual max(p − q, 0) at the first rejection, so the output follows the main model's distribution. This costs 0.17 ms per round with top-k 20 and 1.5 ms with top-k 0.

### Adaptive verify length

Drafting fewer tokens saves little (7.8 ms for B = 2, 14.9 ms for B = 16), so the block stays long while drafts are accepted and the verify length decides how many to check. `lse_partial` gives each row's log-sum-exp, so each draft token has a confidence c (its probability under the draft logits). Measured acceptance by confidence (851 rounds over 10 prompts, B = 16, counting only positions whose earlier drafts were all accepted):

| c | ≥ 0.99 | 0.95–0.99 | 0.90–0.95 | 0.80–0.90 | 0.70–0.80 | 0.50–0.70 | < 0.50 |
|---|---|---|---|---|---|---|---|
| Acceptance | 0.985 | 0.935 | 0.856 | 0.779 | 0.684 | 0.572 | 0.43 |

With P_i the product of the first i acceptances, `verify_len` verifies the n = r + 1 tokens that maximize `(1 + P_1 + … + P_r) / (D(B) + T_v(n) + L × (0.3 + 0.04 n))`, where D is the draft cost table, T_v the batched verify table above and L the context in thousands of tokens. An offline replay of the 851 rounds compared policies (mean tok/s over the 10 prompts): fixed B = 5: 40.6, fixed B = 16: 39.3, B = 16 with this verify length: 46.9.

Sampling uses the same table. Under sampling the measured acceptance is lower below c = 0.95 (0.77 at 0.90–0.95, 0.28 below 0.30, 4350 drafts), but a table fitted to those numbers verifies shorter prefixes and was not faster: over two seeds and two sampling settings the means were within run-to-run noise (±3 tok/s).

### Adaptive block size

On text where few drafts are accepted (Chinese, stories), most of a 16-token block is wasted draft work. `step` keeps `recent`, a decayed mean of drafts accepted per round (weight 0.3 for the latest round, 16 at the start of each generation). While `recent` is below 2 the block is 5 (4 drafts, 9.9 ms instead of 14.9 ms); a block of 5 accepted in full counts as 16, so the next round drafts the full block again. The threshold and decay were chosen by replaying the 851 calibration rounds (B = 5 thresholds 1.5–3 and decays 0.5–0.85 all gave 47.0–47.3 vs 46.9 for B = 16 only).

Decode tok/s, `--no-think -n 512 --spec 16`, best of 2 runs, before and after (sampled: `--temp 0.7 --top-p 0.8 --presence 1.5 --seed 1`):

| Prompt | Greedy, B = 16 | Greedy, adaptive | Sampled, B = 16 | Sampled, adaptive |
|---|---|---|---|---|
| Short question about hash maps | 38.6 | 40.6 | 36.2 | 37.4 |
| Document summary | 61.5 | 61.4 | 72.4 | 72.1 |
| Python ISO 8601 parser with tests | 73.2 | 72.5 | 60.8 | 62.6 |
| Refrigerator for a ten-year-old | 32.8 | 34.0 | 30.4 | 31.5 |
| Shanghai history (Chinese) | 25.0 | 27.1 | 23.2 | 25.1 |
| Average speed, step by step | 68.1 | 67.6 | 60.3 | 60.4 |
| Bash: 10 largest files | 50.2 | 51.0 | 70.3 | 69.4 |
| Lighthouse short story | 28.4 | 30.1 | 23.4 | 26.5 |
| English to French sentence | 34.7 | 34.9 | 34.6 | 34.7 |
| C++ thread-safe LRU cache | 38.7 | 39.4 | 46.9 | 51.1 |
| Mean | 45.1 | **45.8** | 45.8 | **47.1** |

The low-acceptance prompts gain 4–13%; the others stay within run-to-run noise. On the Chinese prompt MTP is still faster, because its drafts are accepted more often, not because DSpine drafts cost more.

### Performance

`tests/check_dspine.py` checks that the output is identical to non-speculative greedy output for block sizes 2, 5, 8 and 16, including a 9937-token prompt that exceeds the draft window. Tokens per round match the MLX reference implementation (`dspine_mlx` with a 4-bit draft): 6.56 vs 6.71 (long prompt, B = 16), 10.20 vs 10.2 (code, B = 16), 4.64 vs 4.64 (code, B = 5).

Decode tok/s, `--temp 0 --presence 0 --no-think -n 256` (MTP with `--spec 7`, DSpine with a fixed B = 16 or B = 5 and adaptive verify length, before the adaptive block size):

| Prompt | MTP | DSpine | DSpine, B = 5 |
|---|---|---|---|
| Short question about hash maps | 36.1 | 41.2 | **42.7** |
| Document summary (1743 tokens) | 46.0 | **63.5** | 51.3 |
| Python ISO 8601 parser with tests | 52.5 | **87.5** | 59.8 |
| Refrigerator for a ten-year-old | 34.4 | 33.1 | **35.5** |
| Shanghai history (Chinese) | **31.0** | 25.8 | 27.8 |
| Average speed, step by step | 47.6 | **65.5** | 54.4 |
| Bash: 10 largest files | 38.0 | **50.2** | 47.2 |
| Lighthouse short story | 29.8 | 28.3 | **30.4** |
| English to French sentence | 34.1 | 34.5 | **37.0** |
| C++ thread-safe LRU cache | 34.3 | **38.8** | 38.3 |
| Mean | 38.4 | **46.8** | 42.4 |

On these short prompts DSpine is 22% faster than MTP on average and up to 1.67× on code. On free prose and Chinese its drafts are accepted less often (about 2 tokens per round on the Chinese prompt) and MTP is faster.

Sampled decode tok/s before the adaptive block size, `--no-think -n 256 --seed 1`, A = `--temp 0.7 --top-p 0.8 --presence 1.5` (the non-thinking defaults), B = `--temp 1.0 --top-p 0.95 --presence 0`. Each run samples a different text, so single prompts vary by several tok/s:

| Prompt | MTP, A | DSpine, A | MTP, B | DSpine, B |
|---|---|---|---|---|
| Short question about hash maps | 37.4 | 37.1 | 40.0 | 36.4 |
| Document summary (1743 tokens) | 44.8 | 64.6 | 46.9 | 55.7 |
| Python ISO 8601 parser with tests | 48.1 | 79.2 | 46.9 | 72.8 |
| Refrigerator for a ten-year-old | 33.7 | 29.9 | 36.1 | 29.2 |
| Shanghai history (Chinese) | 26.4 | 23.4 | 27.6 | 23.4 |
| Average speed, step by step | 51.3 | 57.1 | 52.4 | 60.2 |
| Bash: 10 largest files | 39.8 | 62.5 | 43.4 | 40.0 |
| Lighthouse short story | 29.8 | 22.8 | 30.4 | 25.3 |
| English to French sentence | 39.5 | 35.1 | 35.6 | 34.9 |
| C++ thread-safe LRU cache | 38.5 | 46.2 | 39.4 | 36.6 |
| Mean, seed 1 | 38.9 | **45.8** | 39.9 | **41.5** |
| Mean, seed 2 | 38.4 | **42.0** | 40.5 | **44.7** |

On these prompts with sampling DSpine is about 10% faster than MTP on average (14% for A, 7% for B over both seeds); fewer drafts are accepted than with greedy decoding.

### Server

`minf serve --dspine <dir>` loads the draft next to each Qwen model it fits and logs drafts verified and tokens emitted per request. The prompt cache stores the draft's KV rows (20 KB per token) with the main model's state and no MTP state. `tests/check_serve_dspine.py` checks greedy replies against the MTP server, prompt-cache hits, seeded sampling and sampling with top-k 0 and penalties.

## Prompt cache and state snapshots

`minf run --prompt-cache FILE` saves and restores the full model state.

- **Snapshot**: header (magic, position, token count, MTP flag, model file size), the token sequence, then for each DeltaNet layer the current slot with its conv and recurrent state, and for each attention layer (including MTP) the K/V for positions [0, pos). Buffers are CPU-visible shared memory, so this is a plain copy. The host buffer is allocated and pre-faulted on another thread during prefill.
- **Restore**: a mismatch in magic, sizes, slots or model size is an error. A missing file, a token sequence that is not a prefix of the prompt, or a missing MTP state counts as a miss. DeltaNet state cannot be truncated, so only a whole stored prefix can be reused.
- **Same output**: with `matmul2d`, every prefill chunk goes through the int8 GEMM (≤ 16 rows via `gemm_q4_16`), and per-row values do not depend on chunk size. A cache hit therefore produces the same output as an uncached run. `tests/check_prompt_cache.py` checks this for all cases below.

`tests/check_prompt_cache.py` (the first 6000 characters of docs/PRD.md plus a question, 1725 tokens, greedy, 32 tokens):

| Case | Restored tokens | First token | Output vs uncached |
|---|---|---|---|
| Miss (writes file) | 0 | 4006 ms | Same |
| Full hit | 1725 | 85 ms | Same |
| Prefix hit, 4 new tokens | 1725 | 177 ms | Same |
| Longer prefix, full hit | 1728 | 84 ms | Same |
| No longer a prefix (miss) | 0 | 3994 ms | Same |
| Prefix hit, 31 new tokens | 1725 | 217 ms | Same |

With a 3698-token document the 4-new-token case measured 194–218 ms, so it can exceed 200 ms on long prompts; most of the variation is in reading the cache file (about 24–46 ms). Under a chat template, appending text after a user message changes the template tokens at the end, so only earlier complete turns form a reusable prefix.

## Precision

| Path | Activations | Difference from fp32 single-token path |
|---|---|---|
| Decode | fp32 | Reference. Greedy output matches mlx-lm (fp32) for 256/256 tokens. |
| Verify, nb ≤ 3 | fp32 | Logits max abs diff ≤ 1.9e-4 |
| Verify, nb ≥ 4 | half (clamped to ±65504) | Logits max abs diff 1.0e-3–1.6e-3 |
| Prefill | int8, per 64-element group | Logits differ by about 1% (max abs diff 0.113 on a logit range of 12.2) |

Because of int8 prefill, greedy output after a prompt can diverge from an fp32 token-by-token prompt within 256 tokens on some prompts. `--prefill-chunk 0` processes the prompt token by token in fp32. Half verify activations are clamped to the half range; int8 prefill scales per group and has no such limit.

## Known limits

- Token-by-token decode (17.3–17.8 tok/s) is about 3–6% slower than MLX (18.4 tok/s). The remaining gap is dependency barriers and DeltaNet state traffic.
- IQ3_S decode is about 12% slower than llama.cpp on the same file, and IQ3_S has no batched prefill (about 16 tok/s prompt processing).
- Prefill GEMM reaches 62% of the int8 × int4 `matmul2d` peak. The per-group MLX scales and biases force a readout every 64 elements of K.
- Batched verify is limited to 16 tokens (8 without `matmul2d`); MTP drafts are limited to 7.
- DSpine does not support `--prompt-cache` in `minf run`. On Chinese and free prose it is slower than MTP.
- Greedy decoding with penalties under DSpine picks tokens from batched verify logits, which can differ from token-by-token logits at near ties: the Chinese prompt with presence 1.5 diverges after 183 tokens at a top-2 logit gap of 3 × 10⁻⁴.
- Prompt cache reuse needs an exact token prefix. With 4 new tokens the first token takes about 0.2 s, and dozens of new tokens about 0.28 s.
- No vision input and no concurrent requests.
