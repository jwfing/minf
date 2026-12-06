#pragma once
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
