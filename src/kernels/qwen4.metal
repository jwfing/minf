#include <metal_stdlib>
#include "q4.h"
using namespace metal;

struct HcParams {
    uint h, hc;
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

kernel void hc_tile(device float *streams [[buffer(0)]], constant HcParams &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.h * (p.hc - 1)) streams[p.h + i] = streams[i % p.h];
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

constant constexpr uint kHcDownRows = 4;

struct HcGemvParams {
    uint rows, k, h, hc, lowrank;
    float eps;
};

// Hyper-connection down projection with the per-stream RMS norm folded in: x is the streams, nw the norm weight; inv gets 1/rms per stream.
kernel void hc_down(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float4 *x [[buffer(2)]],
                    device float *y [[buffer(3)]], device const float4 *nw [[buffer(4)]], device float *inv [[buffer(5)]],
                    constant HcGemvParams &p [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = kHcDownRows;
    threadgroup float red[32][R * 4 + 4];
    const uint row0 = tg * R, n = min(R, p.rows - row0), words4 = p.k / 32, groups = p.k / 64, per_stream = p.h / 32;
    float acc[R][4] = {{0}}, sq[4] = {0};
    for (uint c = sg * 32 + lane; c < words4; c += nsg * 32) {
        const uint s = c / per_stream;
        float4 xv[8];
        float xs = 0;
        for (uint i = 0; i < 8; i++) {
            const float4 v = x[c * 8 + i];
            sq[s] += dot(v, v);
            xv[i] = v * nw[c * 8 + i];
            xs += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
        }
        for (uint r = 0; r < n; r++) {
            const ulong row = row0 + r;
            const uint4 q = w[row * words4 + c];
            const float2 sc = float2(sb[row * groups + c / 2]);
            float d = 0;
            for (uint j = 0; j < 4; j++) {
                const uint v = q[j] ^ 0x88888888u;
                const float4 a = xv[2 * j], b = xv[2 * j + 1];
                d += a.x * float(v & 15) + a.y * float((v >> 4) & 15) + a.z * float((v >> 8) & 15) + a.w * float((v >> 12) & 15) +
                     b.x * float((v >> 16) & 15) + b.y * float((v >> 20) & 15) + b.z * float((v >> 24) & 15) + b.w * float(v >> 28);
            }
            acc[r][s] += sc.x * d + sc.y * xs;
        }
    }
    for (uint s = 0; s < 4; s++) {
        const float t = simd_sum(sq[s]);
        for (uint r = 0; r < R; r++) acc[r][s] = simd_sum(acc[r][s]);
        if (lane == 0) {
            red[sg][R * 4 + s] = t;
            for (uint r = 0; r < R; r++) red[sg][r * 4 + s] = acc[r][s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    // Lane v < R * 4 + 4 sums one (row, stream) partial or one stream's squares over the SIMD groups.
    float v = 0;
    if (lane < R * 4 + 4)
        for (uint g = 0; g < nsg; g++) v += red[g][lane];
    const uint s = lane % 4;
    const float iv = s < p.hc ? rsqrt(simd_shuffle(v, R * 4 + s) / float(p.h) + p.eps) : 0.0f;
    float o = lane < R * 4 ? v * iv : 0.0f;
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    if (lane < R * 4 && s == 0 && lane / 4 < n) y[row0 + lane / 4] = o;
    if (tg == 0 && lane < p.hc) inv[lane] = iv;
}

// Hyper-connection up projection and mix: one SIMD group per hidden index, lane = stream * 8 + 32-wide chunk of the 256 low-rank inputs.
kernel void hc_up_mix(device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float *down [[buffer(2)]],
                      device const float *streams [[buffer(3)]], device const float *nw [[buffer(4)]], device const float *inv [[buffer(5)]],
                      device float *mixed [[buffer(6)]], constant HcGemvParams &p [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup float act[256];
    for (uint i = t; i < p.lowrank; i += nsg * 32) act[i] = silu(down[i] / float(p.hc));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tg * nsg + sg, s = lane / 8, c = lane % 8;
    if (i >= p.h) return;
    float v = 0;
    if (s < p.hc) {
        const ulong row = (ulong)s * p.h + i;
        device const uint *q = w + row * (p.lowrank / 8) + c * 4;
        const float2 sc = float2(sb[row * (p.lowrank / 64) + c / 2]);
        float d = 0, xs = 0;
        for (uint j = 0; j < 4; j++) {
            const uint u = q[j] ^ 0x88888888u;
            for (uint b = 0; b < 8; b++) {
                const float a = act[c * 32 + j * 8 + b];
                d += a * float((u >> (4 * b)) & 15);
                xs += a;
            }
        }
        v = sc.x * d + sc.y * xs;
    }
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    float m = 0;
    if (c == 0 && s < p.hc) {
        const ulong idx = (ulong)s * p.h + i;
        m = sigmoid(v) * streams[idx] * inv[s] * nw[idx];
    }
    m += simd_shuffle_xor(m, 8);
    m += simd_shuffle_xor(m, 16);
    if (lane == 0) mixed[i] = m / float(p.hc);
}

// y = W x added to every stream with its inject weight 2 sigmoid(down[lowrank + s] / hc).
kernel void gemv_q4_inject(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float4 *x [[buffer(2)]],
                           device float *streams [[buffer(3)]], device const float *down [[buffer(4)]], constant HcGemvParams &p [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint n = min(4u, p.rows - row0);
    uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
    for (uint r = n; r < 4; r++) rows[r] = row0;
    float out[4];
    gemv_q4_acc<4, false>(w, sb, x, nullptr, p.k, rows, n, lane, out);
    if (lane < n)
        for (uint s = 0; s < p.hc; s++) streams[(ulong)s * p.h + row0 + lane] += 2.0f * sigmoid(down[p.lowrank + s] / float(p.hc)) * out[lane];
}

struct MoeFusedParams {
    uint experts, top_k, k, rows, h, hc, lowrank;
};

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

// Routes, then gate and up of the expert in slot tg.y with SwiGLU; one SIMD group of the first threadgroup stores the selection.
kernel void q4moe_route_gate_up(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float4 *x [[buffer(2)]],
                                device float *h [[buffer(3)]], device const float *logits [[buffer(4)]], device uint *sel_out [[buffer(5)]],
                                device float *w_out [[buffer(6)]], constant MoeFusedParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint sel = 0;
    float wt = 0;
    route_topk(logits, p.experts, p.top_k, lane, sel, wt);
    if (tg.x == 0 && tg.y == 0 && sg == 0 && lane < p.top_k) sel_out[lane] = sel, w_out[lane] = wt;
    const uint expert = simd_shuffle(sel, tg.y);
    const uint row0 = (tg.x * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint n = min(4u, p.rows - row0), base = expert * 2 * p.rows;
    uint rows[8];
    for (uint r = 0; r < 4; r++) {
        rows[r] = base + row0 + min(r, n - 1);
        rows[4 + r] = rows[r] + p.rows;
    }
    float out[8];
    gemv_q4_acc<8, false>(w, sb, x, nullptr, p.k, rows, 8, lane, out);
    if (lane < n) h[tg.y * p.rows + row0 + lane] = silu(out[lane]) * out[4 + lane];
}

// Weighted down projections of the selected experts plus the gated shared expert (slot top_k, one slot per half SIMD group), injected into every stream.
kernel void q4moe_down_inject(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const float *h [[buffer(2)]],
                              device const uint4 *ws [[buffer(3)]], device const bfloat2 *sbs [[buffer(4)]], device const float *hs [[buffer(5)]],
                              device const float *gate [[buffer(6)]], device const uint *sel [[buffer(7)]], device const float *weights [[buffer(8)]],
                              device float *streams [[buffer(9)]], device const float *down [[buffer(10)]], constant MoeFusedParams &p [[buffer(11)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    const uint n = min(4u, p.rows - row0), slot0 = lane / 16, words4 = p.k / 32, groups = p.k / 64;
    float acc[4] = {0, 0, 0, 0};
    for (uint e = slot0; e <= p.top_k; e += 2) {
        const bool shared = e == p.top_k;
        device const uint4 *we = shared ? ws : w;
        device const bfloat2 *sbe = shared ? sbs : sb;
        device const float4 *x = (device const float4 *)(shared ? hs : h + e * p.k);
        const ulong base = shared ? 0 : (ulong)sel[e] * p.rows;
        const float wt = shared ? sigmoid(gate[0]) : weights[e];
        for (uint c = lane % 16; c < words4; c += 16) {
            float4 xv[8];
            float xs = 0;
            for (uint i = 0; i < 8; i++) {
                xv[i] = x[c * 8 + i] * wt;
                xs += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
            }
            for (uint r = 0; r < n; r++) {
                const ulong row = base + row0 + r;
                const uint4 q = we[row * words4 + c];
                const float2 sc = float2(sbe[row * groups + c / 2]);
                float d = 0;
                for (uint j = 0; j < 4; j++) {
                    const uint v = q[j] ^ 0x88888888u;
                    const float4 a = xv[2 * j], b = xv[2 * j + 1];
                    d += a.x * float(v & 15) + a.y * float((v >> 4) & 15) + a.z * float((v >> 8) & 15) + a.w * float((v >> 12) & 15) +
                         b.x * float((v >> 16) & 15) + b.y * float((v >> 20) & 15) + b.z * float((v >> 24) & 15) + b.w * float(v >> 28);
                }
                acc[r] += sc.x * d + sc.y * xs;
            }
        }
    }
    float out[4];
    for (uint r = 0; r < 4; r++) out[r] = simd_sum(acc[r]);
    if (lane < n)
        for (uint s = 0; s < p.hc; s++) streams[(ulong)s * p.h + row0 + lane] += 2.0f * sigmoid(down[p.lowrank + s] / float(p.hc)) * out[lane];
}
