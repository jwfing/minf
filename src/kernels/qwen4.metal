#include <metal_stdlib>
#include "q4.h"
using namespace metal;

struct HcParams {
    uint h, hc, lowrank;
    float eps;
    uint inject, shared;
};

struct MoeParams {
    uint experts, top_k, k, rows;
};

struct PleRowsParams {
    ulong mults[4];
    ulong sizes[32];
    uint ngram, heads_per_ngram, eos, slot;
};

struct PleParams {
    uint h, hc, pos, taps, dilation;
    float eps;
};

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

// RMS norm of each hyper-connection stream (one threadgroup per stream).
kernel void hc_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]], device float *out [[buffer(2)]],
                    constant HcParams &p [[buffer(3)]], uint s [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint tn [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const ulong o = (ulong)s * p.h;
    float ss = 0;
    for (uint i = t; i < p.h; i += tn) ss += x[o + i] * x[o + i];
    const float inv = rsqrt(tg_sum(ss, red, t, tn) / float(p.h) + p.eps);
    for (uint i = t; i < p.h; i += tn) out[o + i] = x[o + i] * inv * w[o + i];
}

kernel void hc_act(device float *down [[buffer(0)]], constant HcParams &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.lowrank) down[i] = silu(down[i] / float(p.hc));
}

// mixed = mean over streams of sigmoid(up) * normed; inject[s] = 2 sigmoid(down[lowrank + s] / hc).
kernel void hc_mix(device const float *up [[buffer(0)]], device const float *normed [[buffer(1)]], device const float *down [[buffer(2)]],
                   device float *mixed [[buffer(3)]], device float *inject [[buffer(4)]], constant HcParams &p [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.h) return;
    float acc = 0;
    for (uint s = 0; s < p.hc; s++) acc += sigmoid(up[s * p.h + i]) * normed[s * p.h + i];
    mixed[i] = acc / float(p.hc);
    if (p.inject && i < p.hc) inject[i] = 2.0f * sigmoid(down[p.lowrank + i] / float(p.hc));
}

// streams[s] += inject[s] * (y + sigmoid(gate) * y2), the second term only for the MoE shared expert.
kernel void hc_inject(device float *streams [[buffer(0)]], device const float *y [[buffer(1)]], device const float *inject [[buffer(2)]],
                      device const float *y2 [[buffer(3)]], device const float *gate [[buffer(4)]], constant HcParams &p [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.h * p.hc) return;
    const uint j = i % p.h;
    float v = y[j];
    if (p.shared) v += sigmoid(gate[0]) * y2[j];
    streams[i] += inject[i / p.h] * v;
}

kernel void hc_tile(device float *streams [[buffer(0)]], constant HcParams &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.h * (p.hc - 1)) streams[p.h + i] = streams[i % p.h];
}

// Top-k experts by router logit (lower index wins ties) and the softmax of their logits.
kernel void q4moe_route(device const float *logits [[buffer(0)]], device uint *sel [[buffer(1)]], device float *weights [[buffer(2)]],
                      constant MoeParams &p [[buffer(3)]], uint i [[thread_index_in_threadgroup]]) {
    if (i < p.experts) {
        const float v = logits[i];
        uint rank = 0;
        for (uint j = 0; j < p.experts; j++) rank += logits[j] > v || (logits[j] == v && j < i);
        if (rank < p.top_k) sel[rank] = i;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (i != 0) return;
    const float mx = logits[sel[0]];
    float sum = 0;
    for (uint k = 0; k < p.top_k; k++) sum += exp(logits[sel[k]] - mx);
    for (uint k = 0; k < p.top_k; k++) weights[k] = exp(logits[sel[k]] - mx) / sum;
}

// Gate and up of the selected experts with SwiGLU: grid y is the expert slot, rows are 4 per SIMD group.
kernel void q4moe_gate_up(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float4 *x [[buffer(2)]],
                        device float *h [[buffer(3)]], device const uint *sel [[buffer(4)]], constant MoeParams &p [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint n = min(4u, p.rows - row0), base = sel[tg.y] * 2 * p.rows;
    uint rows[8];
    for (uint r = 0; r < 4; r++) {
        rows[r] = base + row0 + min(r, n - 1);
        rows[4 + r] = rows[r] + p.rows;
    }
    float out[8];
    gemv_q4_acc<8, false>(w, sb, x, nullptr, p.k, rows, 8, lane, out);
    if (lane < n) h[tg.y * p.rows + row0 + lane] = silu(out[lane]) * out[4 + lane];
}

// Down projections of the selected experts, weighted and summed.
kernel void q4moe_down(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float *h [[buffer(2)]],
                     device float *y [[buffer(3)]], device const uint *sel [[buffer(4)]], device const float *weights [[buffer(5)]],
                     constant MoeParams &p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint n = min(4u, p.rows - row0);
    float total[4] = {0, 0, 0, 0};
    for (uint e = 0; e < p.top_k; e++) {
        uint rows[4];
        for (uint r = 0; r < 4; r++) rows[r] = sel[e] * p.rows + row0 + min(r, n - 1);
        float out[4];
        gemv_q4_acc<4, false>(w, sb, (device const float4 *)(h + e * p.k), nullptr, p.k, rows, n, lane, out);
        for (uint r = 0; r < 4; r++) total[r] += weights[e] * out[r];
    }
    if (lane < n) y[row0 + lane] = total[lane];
}

// N-gram table rows of the current token for each head; hist keeps the previous ngram - 1 tokens, oldest first.
kernel void ple_rows(device const uint *tokens [[buffer(0)]], device uint *hist [[buffer(1)]], device ulong *rows [[buffer(2)]],
                     constant PleRowsParams &p [[buffer(3)]], uint t [[thread_index_in_threadgroup]]) {
    if (t != 0) return;
    uint prev = tokens[p.slot];
    ulong mixed = (ulong)prev * p.mults[0];
    for (uint s = 1; s < p.ngram; s++) {
        const uint tok = s >= 2 && prev == p.eos ? p.eos : hist[p.ngram - 1 - s];
        mixed ^= (ulong)tok * p.mults[s];
        prev = tok;
        for (uint j = 0; j < p.heads_per_ngram; j++) {
            const uint head = (s - 1) * p.heads_per_ngram + j;
            rows[head] = mixed % p.sizes[head];
        }
    }
    for (uint s = 0; s + 2 < p.ngram; s++) hist[s] = hist[s + 1];
    hist[p.ngram - 2] = tokens[p.slot];
}

kernel void ple_embed(device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const ulong *rows [[buffer(2)]],
                      device float *emb [[buffer(3)]], constant uint2 &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint head = p.x, dim = p.y;
    if (i >= dim / 8) return;
    const ulong row = rows[head];
    const uint v = w[row * (dim / 8) + i] ^ 0x88888888u;
    const float2 s = float2(sb[row * (dim / 64) + i / 8]);
    for (uint j = 0; j < 8; j++) emb[head * dim + i * 8 + j] = s.x * float((v >> (4 * j)) & 15) + s.y;
}

// PLE for one stream per threadgroup: key-query gate on the value, then the dilated short conv over the normalized result.
kernel void ple_mix(device float *streams [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *norm_key [[buffer(2)]],
                    device const float *norm_query [[buffer(3)]], device const float *norm_conv [[buffer(4)]], device const float *cw [[buffer(5)]],
                    device float *ring [[buffer(6)]], constant PleParams &p [[buffer(7)]], uint s [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint tn [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const uint H = p.h, N = H * p.hc, R = (p.taps - 1) * p.dilation;
    device const float *key = kv + (ulong)s * H, *value = kv + N;
    device float *x = streams + (ulong)s * H;
    float kk = 0, xx = 0, vv = 0;
    for (uint i = t; i < H; i += tn) kk += key[i] * key[i], xx += x[i] * x[i], vv += value[i] * value[i];
    const float ik = rsqrt(tg_sum(kk, red, t, tn) / float(H) + p.eps), ix = rsqrt(tg_sum(xx, red, t, tn) / float(H) + p.eps);
    const float vrms = tg_sum(vv, red, t, tn) / float(H);
    float d = 0;
    for (uint i = t; i < H; i += tn) d += key[i] * ik * norm_key[s * H + i] * x[i] * ix * norm_query[s * H + i];
    float g = tg_sum(d, red, t, tn) / sqrt(float(H));
    g = sqrt(max(fabs(g), 1e-6f)) * sign(g);
    const float gate = sigmoid(g), ig = rsqrt(gate * gate * vrms + p.eps);
    for (uint i = t; i < H; i += tn) {
        const uint ch = s * H + i;
        const float gated = gate * value[i], gn = gated * ig * norm_conv[ch];
        float acc = cw[ch * p.taps + p.taps - 1] * gn;
        for (uint k = 0; k + 1 < p.taps; k++) acc += cw[ch * p.taps + k] * ring[(ulong)((p.pos + k * p.dilation) % R) * N + ch];
        ring[(ulong)(p.pos % R) * N + ch] = gn;
        x[i] += gated + silu(acc);
    }
}
