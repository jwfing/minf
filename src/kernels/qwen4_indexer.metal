#include <metal_stdlib>
using namespace metal;

// Qwen4 QSA indexer: per query, the top-scoring 4-token key blocks; selection rows are [active flag, block bitmap words].
struct IdxParams {
    uint rows, pos, stride, q_off, heads, dim, rope_dims, max_ctx, ratio, top;
    float eps, theta;
};

inline float idx_sum(float v, threadgroup float *red, uint t, uint n) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t % 32 == 0) red[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < n / 32; i++) s += red[i];
    return s;
}

// RMS norm times w, then rope over the first rope_dims dims at position pos; one thread per dim.
inline float idx_norm_rope(float x, device const float *w, uint pos, constant IdxParams &p, threadgroup float *row, threadgroup float *red, uint t) {
    x *= rsqrt(idx_sum(x * x, red, t, p.dim) / float(p.dim) + p.eps) * w[t];
    row[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hr = p.rope_dims / 2;
    if (t < p.rope_dims) {
        const float ang = float(pos) * pow(p.theta, -float(2 * (t % hr)) / float(p.rope_dims)), cs = cos(ang), sn = sin(ang);
        x = t < hr ? row[t] * cs - row[t + hr] * sn : row[t - hr] * sn + row[t] * cs;
    }
    return x;
}

// Grid (heads + 1, rows): normed, roped query heads to q, and each row's raw key to raw at its position.
kernel void qidx_prep(device const float *proj [[buffer(0)]], device const float *qn [[buffer(1)]], device float *q [[buffer(2)]], device float *raw [[buffer(3)]],
                      constant IdxParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float row[128], red[32];
    const uint h = tg.x, r = tg.y, pos = p.pos + r;
    device const float *in = proj + (ulong)r * p.stride + p.q_off;
    if (h == p.heads) {
        raw[(ulong)pos * p.dim + t] = in[h * p.dim + t];
        return;
    }
    q[((ulong)r * p.heads + h) * p.dim + t] = idx_norm_rope(in[h * p.dim + t], qn, pos, p, row, red, t);
}

// One threadgroup per block completed by this call's rows: mean of its raw keys, normed and roped at its first position.
kernel void qidx_blocks(device const float *raw [[buffer(0)]], device const float *kn [[buffer(1)]], device float *blk [[buffer(2)]],
                        constant IdxParams &p [[buffer(3)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float row[128], red[32];
    const uint b = p.pos / p.ratio + g, t0 = b * p.ratio;
    float x = 0;
    for (uint i = 0; i < p.ratio; i++) x += raw[(ulong)(t0 + i) * p.dim + t];
    blk[(ulong)b * p.dim + t] = idx_norm_rope(x / float(p.ratio), kn, t0, p, row, red, t);
}

// Grid (block groups of 128, rows): score of every complete block for rows that select (more complete blocks than top).
kernel void qidx_score(device const float *q [[buffer(0)]], device const float *blk [[buffer(1)]], device float *score [[buffer(2)]],
                       constant IdxParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 qs[4 * 32];
    const uint r = tg.y, nblk = (p.pos + r + 1) / p.ratio, b = tg.x * 128 + t, d4 = p.dim / 4;
    if (nblk <= p.top || tg.x * 128 >= nblk) return;
    for (uint i = t; i < p.heads * d4; i += 128) qs[i] = ((device const float4 *)(q + (ulong)r * p.heads * p.dim))[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= nblk) return;
    device const float4 *k = (device const float4 *)(blk + (ulong)b * p.dim);
    float s = 0;
    for (uint h = 0; h < p.heads; h++) {
        float d = 0;
        for (uint i = 0; i < d4; i++) d += dot(qs[h * d4 + i], k[i]);
        s += max(d, 0.0f);
    }
    score[(ulong)r * (p.max_ctx / p.ratio) + b] = s / sqrt(float(p.dim));
}

inline uint idx_words(uint max_ctx, uint ratio) { return 1 + (max_ctx / ratio + 31) / 32; }

inline uint count_tg(uint v, threadgroup uint *red, uint t) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t % 32 == 0) red[t / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0;
    for (uint i = 0; i < 32; i++) s += red[i];
    return s;
}

// One 1024-thread threadgroup per row: the top blocks by score (ties to the lower block), as a bitmap; inactive rows only clear the flag.
kernel void qidx_select(device const float *score [[buffer(0)]], device uint *sel [[buffer(1)]], constant IdxParams &p [[buffer(2)]],
                        uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint red[32], ties[1024];
    const uint nblk = (p.pos + r + 1) / p.ratio, W = idx_words(p.max_ctx, p.ratio), nw = (nblk + 31) / 32;
    device uint *out = sel + (ulong)r * W;
    if (nblk <= p.top) {
        if (t == 0) out[0] = 0;
        return;
    }
    device const uint *s = (device const uint *)(score + (ulong)r * (p.max_ctx / p.ratio));
    uint lo = 0, hi = 0x7f800000u;
    while (lo < hi) {
        const uint mid = lo + (hi - lo + 1) / 2;
        uint c = 0;
        for (uint b = t; b < nblk; b += 1024) c += s[b] >= mid;
        if (count_tg(c, red, t) >= p.top) lo = mid;
        else hi = mid - 1;
    }
    uint above = 0;
    for (uint b = t; b < nblk; b += 1024) above += s[b] > lo;
    const uint need = p.top - count_tg(above, red, t);
    uint word = 0, tie = 0;
    if (t < nw)
        for (uint i = 0; i < 32 && t * 32 + i < nblk; i++) tie += s[t * 32 + i] == lo;
    ties[t] = tie;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1; d < 1024; d *= 2) {
        const uint v = t >= d ? ties[t - d] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ties[t] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint before = ties[t] - tie;
    if (t < nw) {
        for (uint i = 0; i < 32 && t * 32 + i < nblk; i++) {
            const uint v = s[t * 32 + i];
            if (v > lo || (v == lo && before++ < need)) word |= 1u << i;
        }
        out[1 + t] = word;
    }
    if (t == 0) out[0] = 1;
}
