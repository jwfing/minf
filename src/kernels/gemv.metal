#include <metal_stdlib>
using namespace metal;
#include "q4.h"

struct GemvParams {
    uint rows;
    uint k;
    float eps;
};

enum GemvMode : uint { kStore = 0, kAdd = 1, kSwiglu = 2 };

template <uint MODE, bool NORM>
inline void gemv_q4_impl(device const uint4 *w, device const bfloat2 *sb, device const float4 *x,
                         device const float4 *nw, device float *y, constant GemvParams &p, uint tg, uint sg,
                         uint nsg, uint lane) {
    uint row0 = (tg * nsg + sg) * 4;
    if (row0 >= p.rows) return;
    uint n = min(4u, p.rows - row0);
    if (MODE == kSwiglu) {
        uint rows[8] = {row0, row0 + 1, row0 + 2, row0 + 3, p.rows + row0, p.rows + row0 + 1, p.rows + row0 + 2,
                        p.rows + row0 + 3};
        for (uint r = n; r < 4; r++) rows[r] = rows[4 + r] = rows[0];
        float out[8];
        float sq = gemv_q4_acc<8, NORM>(w, sb, x, nw, p.k, rows, 8, lane, out);
        float scale = NORM ? rsqrt(sq / float(p.k) + p.eps) : 1.0f;
        if (lane < n) {
            float g = out[lane] * scale, u = out[4 + lane] * scale;
            y[row0 + lane] = g / (1.0f + exp(-g)) * u;
        }
    } else {
        uint rows[4] = {row0, row0 + 1, row0 + 2, row0 + 3};
        float out[4];
        float sq = gemv_q4_acc<4, NORM>(w, sb, x, nw, p.k, rows, n, lane, out);
        float scale = NORM ? rsqrt(sq / float(p.k) + p.eps) : 1.0f;
        if (lane < n) {
            float v = out[lane] * scale;
            if (MODE == kAdd) y[row0 + lane] += v;
            else y[row0 + lane] = v;
        }
    }
}

#define GEMV_ARGS                                                                                              \
    device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]],                              \
        device const float4 *x [[buffer(2)]], device float *y [[buffer(3)]]
#define GEMV_IDS                                                                                               \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                     \
        uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void gemv_q4(GEMV_ARGS, constant GemvParams &p [[buffer(4)]], GEMV_IDS) {
    gemv_q4_impl<kStore, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_add(GEMV_ARGS, constant GemvParams &p [[buffer(4)]], GEMV_IDS) {
    gemv_q4_impl<kAdd, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_norm(GEMV_ARGS, device const float4 *nw [[buffer(4)]], constant GemvParams &p [[buffer(5)]],
                         GEMV_IDS) {
    gemv_q4_impl<kStore, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_swiglu_norm(GEMV_ARGS, device const float4 *nw [[buffer(4)]],
                                constant GemvParams &p [[buffer(5)]], GEMV_IDS) {
    gemv_q4_impl<kSwiglu, true>(w, sb, x, nw, y, p, tg, sg, nsg, lane);
}

kernel void gemv_q4_swiglu(GEMV_ARGS, constant GemvParams &p [[buffer(4)]], GEMV_IDS) {
    gemv_q4_impl<kSwiglu, false>(w, sb, x, nullptr, y, p, tg, sg, nsg, lane);
}
