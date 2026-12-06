#pragma once
#include <metal_stdlib>
using namespace metal;

// R rows of an xor8 4-bit matrix (rows[] are row indexes) times x, one SIMD group; NORM also returns the sum of x squared and scales x by nw.
template <uint R, bool NORM>
inline float gemv_q4_acc(device const uint4 *w, device const bfloat2 *sb, device const float4 *x,
                         device const float4 *nw, uint k, thread const uint *rows, uint n_valid, uint lane,
                         thread float *out) {
    const uint words4 = k / 32, groups = k / 64;
    float acc[R] = {0}, sq = 0;
    for (uint c = lane; c < words4; c += 32) {
        float4 xv[8];
        for (uint i = 0; i < 8; i++) {
            xv[i] = x[c * 8 + i];
            if (NORM) {
                sq += dot(xv[i], xv[i]);
                xv[i] *= nw[c * 8 + i];
            }
        }
        float xs = 0;
        for (uint i = 0; i < 8; i++) xs += xv[i].x + xv[i].y + xv[i].z + xv[i].w;
        for (uint r = 0; r < R && r < n_valid; r++) {
            uint4 q = w[(ulong)rows[r] * words4 + c];
            float2 s = float2(sb[(ulong)rows[r] * groups + c / 2]);
            float dot = 0;
            for (uint j = 0; j < 4; j++) {
                uint v = q[j] ^ 0x88888888u;
                float4 a = xv[2 * j], b = xv[2 * j + 1];
                dot += a.x * float(v & 15) + a.y * float((v >> 4) & 15) + a.z * float((v >> 8) & 15) +
                       a.w * float((v >> 12) & 15) + b.x * float((v >> 16) & 15) + b.y * float((v >> 20) & 15) +
                       b.z * float((v >> 24) & 15) + b.w * float(v >> 28);
            }
            acc[r] += s.x * dot + s.y * xs;
        }
    }
    for (uint r = 0; r < R; r++) out[r] = simd_sum(acc[r]);
    return NORM ? simd_sum(sq) : 0.0f;
}
