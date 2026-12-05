#pragma once
#include "qwen_gpu.h"
#include "sampler.h"

#include <random>
#include <string>
#include <vector>

// DSpine block draft for Qwen3.8-27B: reads target hidden states from 5 layers, drafts a whole block in one forward.
struct DspineGpu {
    struct Layer {
        QwenGpu::QMat attn_in, attn_out, gate_up, down;
        const Tensor *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        GpuBuf kc, vc;
    };
    QwenGpu &t;
    WeightFile wf;
    std::vector<Layer> layers;
    QwenGpu::QMat fc, ctx_kv;
    const Tensor *hidden_norm = nullptr, *norm = nullptr, *read = nullptr, *packed = nullptr, *gate_bias = nullptr, *write_w = nullptr;
    const Tensor *codebook = nullptr, *tg = nullptr, *tsv = nullptr;
    uint32_t max_block = 0, window = 0, mask_token = 0, cache_ctx = 0, ctx_len = 0;
    float theta = 0, eps = 0, bridge_eps = 0;
    GpuBuf tok, xr, qkv, qb, att, ffn, rms, raw, proj, codes, pk, msg, delta, ctxh, kvo, logits, top, lse, no_seen;
    uint64_t rounds = 0, accepted = 0, verified = 0;

    DspineGpu(QwenGpu &target, const std::string &dir);
    // True when dir is a DSpine draft converted against this target's lm_head.
    static bool fits(const QwenGpu &target, const std::string &dir);
    // Appends n tokens to the target and draft contexts.
    void prefill(const int32_t *toks, uint32_t n);
    // Forwards the last prompt token and returns the first generated token: GPU argmax when s is null, else sampled by s.
    int32_t first(int32_t last, Sampler *s);
    // One round: drafts a block of up to max_T tokens (the anchor plus drafts; 5 while recent acceptance is low), verifies the prefix chosen by verify_len, returns the emitted tokens.
    const std::vector<int32_t> &step(uint32_t max_T, Sampler *s);
    void snapshot(uint32_t n, std::vector<uint8_t> &out) const;
    void restore(const std::vector<uint8_t> &s, uint32_t n);

  private:
    int32_t anchor = -1;
    uint32_t pending = 0;
    float recent = 16.0f;  // decayed accepted drafts per round; picks the block size
    std::vector<int32_t> emitted;
    std::vector<float> norm_w, gate_b, conf;
    std::vector<std::vector<Candidate>> q;
    std::mt19937_64 rng;
    void sync();
    void encode_append(uint32_t rows);
    void encode_draft(uint32_t T);
    void encode_bridge(uint32_t l, uint32_t T);
    void mm(uint64_t a, uint32_t lda, uint64_t b, uint64_t c, uint32_t ldc, uint32_t rows, uint32_t n, uint32_t k);
    std::vector<int32_t> tail(uint32_t T, const Sampler *s);
    uint32_t verify_len(uint32_t T) const;
};
