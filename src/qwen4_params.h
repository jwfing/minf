#pragma once
#include <cstdint>

// Kernel parameter blocks shared by the Qwen4 decode and prefill encoders; layouts match the Metal structs.
namespace qwen4_params {

struct GemvParams {
    uint32_t rows, k;
    float eps;
};

struct HcParams {
    uint32_t h, hc;
};

struct HcGemvParams {
    uint32_t rows, k, h, hc, lowrank;
    float eps;
};

struct MoeFusedParams {
    uint32_t experts, top_k, k, rows, h, hc, lowrank;
};

struct PleRowsParams {
    uint64_t mults[4];
    uint64_t sizes[32];
    uint32_t ngram, heads_per_ngram, eos, slot;
};

struct PleParams {
    uint32_t h, hc, pos, taps, dilation;
    float eps;
};

struct DeltaNetParams {
    uint32_t channels, hk, hv, z_off, b_off, a_off, tiled;
    float eps;
    uint32_t nb, stride, write_y, sigmoid_gate;
};

struct AttnParams {
    uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint32_t stride, rows, group;
};

struct IdxParams {
    uint32_t rows, pos, stride, q_off, heads, dim, rope_dims, max_ctx, ratio, top;
    float eps, theta;
};

struct EmbedParams {
    uint32_t k, slot;
};

struct SampleParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

struct PfParams {
    uint32_t rows, h, hc, lowrank, dn_stride, top_k, experts;
    float eps;
};

struct Q4MoeMmParams {
    uint32_t rows, k, expert_rows;
};

struct Q4MmParams {
    uint32_t rows, n, k, stride, swiglu;
};

struct DnPfParams {
    uint32_t rows, stride, channels, hk, hv, z_off, b_off, a_off;
    float eps;
};

struct PlePfParams {
    uint64_t mults[4];
    uint64_t sizes[32];
    uint32_t ngram, heads_per_ngram, eos, rows, h, hc, pos, taps, dilation, head, dim, ple_dim;
    float eps;
};

}
