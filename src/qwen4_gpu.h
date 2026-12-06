#pragma once
#include "gpu.h"
#include "qwen4_ref.h"
#include "sampler.h"

#include <string>
#include <vector>

struct Qwen4Gpu {
    Qwen4Config cfg;
    WeightFile wf;
    Gpu gpu;
    uint32_t max_ctx;
    struct QMat {
        const Tensor *w = nullptr, *sb = nullptr;
        uint32_t rows = 0, k = 0;
    };
    struct HyperConn {
        const Tensor *norm = nullptr;
        QMat down, up;
    };
    struct Layer {
        bool linear = false;
        int ple = -1;
        HyperConn attn_hc, mlp_hc;
        QMat proj_in, proj_out;
        const Tensor *conv = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
        const Tensor *q_norm = nullptr, *k_norm = nullptr, *router = nullptr;
        QMat experts_gate_up, experts_down, shared_gate_up, shared_down, shared_gate;
        std::vector<QMat> ple_tables;
        QMat ple_kv;
        const Tensor *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr;
        GpuBuf conv_state[2], ssm[2], kcache, vcache, ple_ring, ple_hist;
        uint32_t cur = 0;
    };
    std::vector<Layer> layers;
    HyperConn mix;
    QMat embed, lm_head;
    GpuBuf streams, normed, down, up, mixed, inject, proj, lin_y, q, part, att, y, y2, gate, router, sel, sel_w, moe_h, ffn;
    GpuBuf ple_rows, emb, ple_kv, logits, tokens, seen, top;
    uint32_t pos = 0;

    Qwen4Gpu(const std::string &mtw_dir, uint32_t max_ctx);
    // Logits for the next token; layer_out gets the streams after the embedding and after each layer.
    const float *forward(int32_t token, std::vector<float> *layer_out = nullptr);
    // Runs the tokens through the model without reading logits.
    void prefill(const int32_t *toks, uint32_t n);
    const std::vector<int32_t> &greedy(int32_t token, uint32_t n, float presence, float repetition);
    const std::vector<Candidate> &forward_top(int32_t token, uint32_t k, float presence, float repetition);
    void mark_seen(int32_t token);
    void reset();

private:
    std::vector<int32_t> greedy_out;
    std::vector<Candidate> top_out;
    void gemv(const char *kernel, const QMat &m, uint64_t in, uint64_t out, uint32_t rows = 0);
    void encode_hyper(const HyperConn &hc, bool inject);
    void encode_inject(bool shared);
    void encode_ple(Layer &L, uint32_t slot);
    void encode_moe(Layer &L);
    void encode_layer(Layer &L, uint32_t slot);
    void encode_step(uint32_t slot, std::vector<float> *layer_out);
    void encode_top(uint32_t k, float presence, float repetition);
};
