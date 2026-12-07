#pragma once
#include <metal_stdlib>
using namespace metal;

static inline float silu(float x) { return x / (1.0f + exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Sum of v over the threadgroup; red holds one value per SIMD group.
static inline float tg_sum(float v, threadgroup float *red, uint t, uint tn) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t % 32 == 0) red[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < tn / 32; i++) s += red[i];
    return s;
}

// Top-k of at most 256 router logits within one SIMD group (lower index wins ties): lane k < top_k gets the k-th expert and its softmax weight.
static inline void route_topk(device const float *logits, uint experts, uint top_k, uint lane, thread uint &sel, thread float &wt) {
    float v[8];
    for (uint j = 0; j < 8; j++) v[j] = lane * 8 + j < experts ? logits[lane * 8 + j] : -INFINITY;
    float top = 0;
    for (uint k = 0; k < top_k; k++) {
        float best = v[0];
        uint bj = 0;
        for (uint j = 1; j < 8; j++)
            if (v[j] > best) best = v[j], bj = j;
        const float mx = simd_max(best);
        const uint id = simd_min(best == mx ? lane * 8 + bj : 0xFFFFFFFFu);
        for (uint j = 0; j < 8; j++)
            if (lane * 8 + j == id) v[j] = -INFINITY;
        if (k == 0) top = mx;
        if (lane == k) sel = id, wt = mx;
    }
    const float e = lane < top_k ? exp(wt - top) : 0.0f;
    wt = e / simd_sum(e);
}
