#include <metal_stdlib>
using namespace metal;

constant uint D = 128;

struct DeltaNetParams {
    uint channels;
    uint hk, hv;
    uint z_off, b_off, a_off, tiled;
    float eps;
    uint nb, stride, write_y, sigmoid_gate;
};

constant uint PARTS = 4;
constant uint SEG = D / PARTS;

kernel void deltanet_fused(device const float *proj [[buffer(0)]], device const float *cw [[buffer(1)]],
                           device const float *conv_in [[buffer(2)]], device float *conv_out [[buffer(3)]],
                           device const float *ssm_a [[buffer(4)]], device const float *dt_bias [[buffer(5)]],
                           device const float *gnorm [[buffer(6)]], device const float *state_in [[buffer(7)]],
                           device float *y [[buffer(8)]], device float *state_out [[buffer(9)]],
                           constant DeltaNetParams &p [[buffer(10)]],
                           uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float qn[D], kn[D], vv[D], red[PARTS][D], scratch[PARTS][D / 32];
    const uint group = p.hv / p.hk, kh = p.tiled ? h % p.hk : h / group, dv = tid % D, part = tid / D;
    const bool qk_owner = p.tiled ? h < p.hk : h % group == 0;
    const uint ch = part == 0 ? kh * D + dv : part == 1 ? p.hk * D + kh * D + dv : 2 * p.hk * D + h * D + dv;
    const bool conv_lane = part < 3, conv_write = part == 2 || (part < 2 && qk_owner);
    float w0 = 0, w1 = 0, w2 = 0, w3 = 0, s0 = 0, s1 = 0, s2 = 0;
    if (conv_lane) {
        w0 = cw[ch * 4];
        w1 = cw[ch * 4 + 1];
        w2 = cw[ch * 4 + 2];
        w3 = cw[ch * 4 + 3];
        s0 = conv_in[ch];
        s1 = conv_in[p.channels + ch];
        s2 = conv_in[2 * p.channels + ch];
    }
    const float A = ssm_a[h], dtb = dt_bias[h], gw = gnorm[dv];
    const ulong so = (ulong)h * D * D + (ulong)part * SEG * D + dv;
    float s[SEG];
    for (uint i = 0; i < SEG; i++) s[i] = state_in[so + i * D];
    for (uint b = 0; b < p.nb; b++) {
        device const float *pr = proj + (ulong)b * p.stride;
        float c = 0;
        if (conv_lane) {
            float xin = pr[ch];
            float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xin;
            s0 = s1;
            s1 = s2;
            s2 = xin;
            c = acc / (1.0f + exp(-acc));
        }
        float sq = simd_sum(c * c);
        if (tid % 32 == 0) scratch[part][dv / 32] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = scratch[part][0] + scratch[part][1] + scratch[part][2] + scratch[part][3];
        if (part == 0) qn[dv] = c * rsqrt(ss / float(D) + 1e-6f / float(D)) / float(D);
        else if (part == 1) kn[dv] = c * rsqrt(ss / float(D) + 1e-6f / float(D)) * rsqrt(float(D));
        else if (part == 2) vv[dv] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float av = pr[p.a_off + h] + dtb;
        float sp = max(av, 0.0f) + log(1.0f + exp(-fabs(av)));
        float g = exp(A * sp), beta = 1.0f / (1.0f + exp(-pr[p.b_off + h]));
        float mem = 0;
        for (uint i = 0; i < SEG; i++) {
            s[i] *= g;
            mem += s[i] * kn[part * SEG + i];
        }
        red[part][dv] = mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float delta = (vv[dv] - (red[0][dv] + red[1][dv] + red[2][dv] + red[3][dv])) * beta, out = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < SEG; i++) {
            s[i] += kn[part * SEG + i] * delta;
            out += s[i] * qn[part * SEG + i];
        }
        red[part][dv] = out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o = red[0][dv] + red[1][dv] + red[2][dv] + red[3][dv];
        float os = simd_sum(o * o);
        if (tid % 32 == 0) scratch[part][dv / 32] = os;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0 && p.write_y) {
            float ys = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
            float z = pr[p.z_off + h * D + dv];
            y[(ulong)b * p.hv * D + h * D + dv] = o * rsqrt(ys / float(D) + p.eps) * gw * (p.sigmoid_gate ? 1.0f : z) / (1.0f + exp(-z));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < SEG; i++) state_out[so + i * D] = s[i];
    if (conv_lane && conv_write) {
        conv_out[ch] = s0;
        conv_out[p.channels + ch] = s1;
        conv_out[2 * p.channels + ch] = s2;
    }
}
