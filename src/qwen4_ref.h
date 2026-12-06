#pragma once
#include "qwen_ref.h"
#include "weights.h"

#include <cstdint>
#include <string>
#include <vector>

struct Qwen4Config {
    int hidden = 0, layers = 0, vocab = 0;
    int heads = 0, kv_heads = 0, head_dim = 0, rope_dims = 0;
    int lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_kernel = 0;
    int experts = 0, top_k = 0, moe_ffn = 0, shared_ffn = 0;
    int hc = 0, hc_lowrank = 0;
    int idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;
    int ngram = 0, heads_per_ngram = 0, ple_dim = 0, ple_kernel = 0;
    int32_t eos = 0;
    float eps = 0, rope_theta = 0;
    std::vector<bool> linear;
    // 0-based layer indexes that add a PLE block, with each one's hash multipliers and per-head table sizes.
    std::vector<int> ple_layers;
    std::vector<std::vector<uint64_t>> ple_mults, ple_sizes;

    int ngram_heads() const { return (ngram - 1) * heads_per_ngram; }
    int ple_index(int layer) const;
};

Qwen4Config load_qwen4_config(const std::string &model_dir);

// Table rows for the token history hist (oldest first, ends at the current token) of PLE block pi.
void qwen4_ngram_rows(const Qwen4Config &c, int pi, const int32_t *hist, uint64_t *rows);

// CPU fp32 reference for Qwen4 on the MLX 4-bit source weights (tests only).
struct Qwen4Ref {
    Qwen4Config cfg;
    WeightFile wf;
    struct HyperConn {
        const Tensor *norm = nullptr;
        QLinear down, up;
    };
    struct Layer {
        bool linear = false;
        int ple = -1;
        HyperConn attn_hc, mlp_hc;
        QLinear qkv, z, a, b, out;
        const Tensor *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
        QLinear q, k, v, o;
        const Tensor *q_norm = nullptr, *k_norm = nullptr, *router = nullptr;
        QLinear expert_gate, expert_up, expert_down, shared_gate, shared_up, shared_down, shared_scale;
        std::vector<QLinear> ple_tables;
        QLinear ple_key, ple_value;
        const Tensor *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr;
        std::vector<float> conv_state, ssm_state, kcache, vcache, ple_state;
    };
    std::vector<Layer> layers;
    HyperConn mix;
    QLinear embed, lm_head;
    std::vector<int32_t> hist;
    int pos = 0;

    explicit Qwen4Ref(const std::string &model_dir);
    // Logits for the next token; layer_out gets the hyper-connection streams after the embedding and after each layer.
    std::vector<float> forward(int32_t token, std::vector<float> *layer_out = nullptr);

private:
    void hyper_conn(const HyperConn &hc, const std::vector<float> &streams, std::vector<float> &mixed, std::vector<float> *inject);
    void ple_step(Layer &L, std::vector<float> &streams);
    void moe_step(Layer &L, const std::vector<float> &x, std::vector<float> &y);
};
