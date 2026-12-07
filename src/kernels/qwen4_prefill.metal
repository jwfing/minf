#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "qwen4.h"
using namespace metal;
using namespace mpp::tensor_ops;

// Batched Qwen4 prefill: row r of every [rows, ...] buffer is one prompt token; streams are [rows, hc, h].
struct PfParams {
    uint rows, h, hc, lowrank, dn_stride, top_k, experts;
    float eps;
};

// 32 xor8 4-bit weights times scale plus bias, as half in order: two nibbles per half2 through the 1024 + n exponent trick.
inline void dq32(uint4 q, float2 s, threadgroup half *dst) {
    const half2 sc = half2(half(s.x)), bi = half2(half(s.y));
    for (uint j = 0; j < 4; j++) {
        const uint v = q[j] ^ 0x88888888u;
        half2 h[4];
        for (uint e = 0; e < 4; e++) h[e] = fma(as_type<half2>(((v >> (4 * e)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        *(threadgroup half4 *)(dst + j * 8) = half4(h[0].x, h[1].x, h[2].x, h[3].x);
        *(threadgroup half4 *)(dst + j * 8 + 4) = half4(h[0].y, h[1].y, h[2].y, h[3].y);
    }
}

kernel void q4pf_tile(device const float *emb [[buffer(0)]], device float *st [[buffer(1)]], constant PfParams &p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y;
    if (i >= p.h) return;
    for (uint s = 0; s < p.hc; s++) st[((ulong)r * p.hc + s) * p.h + i] = emb[(ulong)r * p.h + i];
}

// Per-stream RMS norm of the streams times the hyper-connection norm weight, in fp32 and as half GEMM input; one threadgroup per (stream, row).
kernel void q4pf_hc_norm(device const float *st [[buffer(0)]], device const float *nw [[buffer(1)]], device half *out_h [[buffer(2)]],
                         constant PfParams &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint2 tpg [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const uint tn = tpg.x;
    const ulong o = ((ulong)tg.y * p.hc + tg.x) * p.h;
    float ss = 0;
    for (uint i = t; i < p.h; i += tn) ss += st[o + i] * st[o + i];
    const float inv = rsqrt(tg_sum(ss, red, t, tn) / float(p.h) + p.eps);
    for (uint i = t; i < p.h; i += tn) out_h[o + i] = half(st[o + i] * inv * nw[tg.x * p.h + i]);
}

// act = silu(down / hc) in half for the low-rank part, inject = 2 sigmoid(down / hc) for the rows after it; one threadgroup per row.
kernel void q4pf_hc_act(device const float *dn [[buffer(0)]], device half *act [[buffer(1)]], device float *inj [[buffer(2)]],
                        constant PfParams &p [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint tn [[threads_per_threadgroup]]) {
    device const float *d = dn + (ulong)r * p.dn_stride;
    for (uint i = t; i < p.lowrank; i += tn) act[(ulong)r * p.lowrank + i] = half(silu(d[i] / float(p.hc)));
    if (t < p.hc) inj[r * 4 + t] = 2.0f * sigmoid(d[p.lowrank + t] / float(p.hc));
}

// Weighted routed expert outputs (in rank order) plus the gated shared expert, injected into every stream.
kernel void q4pf_moe_combine(device const half *part [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *sd [[buffer(2)]],
                             device const float *sg [[buffer(3)]], device const float *inj [[buffer(4)]], device float *st [[buffer(5)]],
                             constant PfParams &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y;
    if (i >= p.h) return;
    float v = 0;
    for (uint k = 0; k < p.top_k; k++) v += wts[r * p.top_k + k] * float(part[((ulong)r * p.top_k + k) * p.h + i]);
    v += sigmoid(sg[r]) * sd[(ulong)r * p.h + i];
    for (uint s = 0; s < p.hc; s++) st[((ulong)r * p.hc + s) * p.h + i] += inj[r * 4 + s] * v;
}

// Inject y (COMBINE: weighted half expert outputs plus gated shared expert) into the 4 streams, then their RMS norm times nw as half; 256 threads per row.
template <bool COMBINE>
kernel void q4pf_add_norm(device const void *y [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *sd [[buffer(2)]],
                          device const float *sg [[buffer(3)]], device const float *inj [[buffer(4)]], device float *st [[buffer(5)]],
                          device const float *nw [[buffer(6)]], device half *out_h [[buffer(7)]], constant PfParams &p [[buffer(8)]],
                          uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float red[4][8];
    const uint n = p.h / 256;
    float x[16][4], ss[4] = {0, 0, 0, 0};
    const float4 in = ((device const float4 *)inj)[r];
    for (uint j = 0; j < n; j++) {
        const uint i = t + j * 256;
        float v;
        if (COMBINE) {
            v = 0;
            for (uint k = 0; k < p.top_k; k++) v += wts[r * p.top_k + k] * float(((device const half *)y)[((ulong)r * p.top_k + k) * p.h + i]);
            v += sigmoid(sg[r]) * sd[(ulong)r * p.h + i];
        } else v = ((device const float *)y)[(ulong)r * p.h + i];
        for (uint s = 0; s < 4; s++) {
            const ulong o = ((ulong)r * 4 + s) * p.h + i;
            x[j][s] = st[o] + in[s] * v;
            st[o] = x[j][s];
            ss[s] += x[j][s] * x[j][s];
        }
    }
    for (uint s = 0; s < 4; s++) {
        const float v = simd_sum(ss[s]);
        if (t % 32 == 0) red[s][t / 32] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[4];
    for (uint s = 0; s < 4; s++) {
        float v = 0;
        for (uint g = 0; g < 8; g++) v += red[s][g];
        inv[s] = rsqrt(v / float(p.h) + p.eps);
    }
    for (uint j = 0; j < n; j++) {
        const uint i = t + j * 256;
        for (uint s = 0; s < 4; s++) out_h[((ulong)r * 4 + s) * p.h + i] = half(x[j][s] * inv[s] * nw[s * p.h + i]);
    }
}

#define ADD_NORM_SIG (device const void *, device const float *, device const float *, device const float *, device const float *, device float *, \
                      device const float *, device half *, constant PfParams &, uint, uint)
template [[host_name("q4pf_inject_norm")]] kernel void q4pf_add_norm<false> ADD_NORM_SIG;
template [[host_name("q4pf_combine_norm")]] kernel void q4pf_add_norm<true> ADD_NORM_SIG;

// Router logits [rows, experts] = x W^T for half x and BF16 W (exact in half), 64 experts per threadgroup.
template <int M>
inline void router_mm(device const bfloat4 *w, device half *x, device float *out, constant PfParams &p, uint e0, uint m0, uint t, threadgroup half *ws) {
    using ext = dextents<int32_t, 2>;
    tensor<device half, ext, tensor_inline> A(x, ext(p.h, int(m0 + M)), array<int, 2>{1, int(p.h)});
    tensor<threadgroup half, ext, tensor_inline> W(ws, ext(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(M, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = A.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    for (uint k0 = 0; k0 < p.h; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 64 * 16; i += 128) {
            const uint r = i / 16, c = i % 16;
            ((threadgroup half4 *)ws)[r * 16 + c] = half4(float4(w[(ulong)min(e0 + r, p.experts - 1) * (p.h / 4) + k0 / 4 + c]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = A.slice(k0, m0);
        op.run(ak, W, acc);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint e = e0 + idx[0], tok = m0 + idx[1];
        if (e < p.experts && tok < p.rows) out[(ulong)tok * p.experts + e] = acc[i];
    }
}

kernel void q4pf_router(device const bfloat4 *w [[buffer(0)]], device half *x [[buffer(1)]], device float *out [[buffer(2)]], constant PfParams &p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    const uint m0 = tg.y * 64, e0 = tg.x * 64, n = p.rows - m0;
    if (n <= 16) router_mm<16>(w, x, out, p, e0, m0, t, ws);
    else if (n <= 32) router_mm<32>(w, x, out, p, e0, m0, t, ws);
    else router_mm<64>(w, x, out, p, e0, m0, t, ws);
}

// Top-k routing per row, one SIMD group per row: ids and weights are [rows, top_k] in rank order.
kernel void q4pf_route(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]], device float *wts [[buffer(2)]],
                       constant PfParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r = tg * nsg + sg;
    if (r >= p.rows) return;
    uint sel = 0;
    float wt = 0;
    route_topk(logits + (ulong)r * p.experts, p.experts, p.top_k, lane, sel, wt);
    if (lane < p.top_k) ids[r * p.top_k + lane] = sel, wts[r * p.top_k + lane] = wt;
}

struct Q4MoeMmParams {
    uint rows, k, expert_rows;
};

// Expert GEMM over up to M gathered tokens with weights dequantized to half: GATE writes SwiGLU of gate and up to ag, else down rows to part.
template <bool GATE, int M>
inline void q4_moe_mm(device const uint4 *w, device const bfloat2 *sb, device const uint *list, uint e, uint e0, uint n, device half *xg,
                      device half *ag, device half *part, constant Q4MoeMmParams &p, uint row0, uint t, threadgroup half *ws) {
    using ext = dextents<int32_t, 2>;
    const uint words4 = p.k / 32, groups = p.k / 64;
    tensor<device half, ext, tensor_inline> A(GATE ? xg : ag, ext(p.k, int(e0 + M)), array<int, 2>{1, int(p.k)});
    tensor<threadgroup half, ext, tensor_inline> W(ws, ext(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(M, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = A.slice(0, e0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    for (uint k0 = 0; k0 < p.k; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 128; i += 128) {
            const uint r = i / 2, hpart = i % 2;
            // With GATE, even tile rows are gate rows and odd ones the matching up rows.
            const ulong wrow = (ulong)e * p.expert_rows + (GATE ? (r % 2) * p.rows + row0 + r / 2 : row0 + r);
            const uint4 q = w[wrow * words4 + k0 / 32 + hpart];
            const float2 s = float2(sb[wrow * groups + k0 / 64]);
            threadgroup half *dst = ws + r * 64 + hpart * 32;
            dq32(q, s, dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = A.slice(k0, e0);
        op.run(ak, W, acc);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = idx[0], tok = idx[1];
        if (tok >= n) continue;
        if (GATE) {
            if (r % 2 == 0) ag[(ulong)(e0 + tok) * p.rows + row0 + r / 2] = half(silu(acc[i]) * acc[i + 1]);
        } else part[(ulong)list[e0 + tok] * p.rows + row0 + r] = half(acc[i]);
    }
}

template <bool GATE>
inline void q4_moe_mm_chunk(device const uint4 *w, device const bfloat2 *sb, device const uint *offs, device const uint *list, device const uint *chunks,
                            device half *xg, device half *ag, device half *part, constant Q4MoeMmParams &p, uint2 tg, uint t, threadgroup half *ws) {
    if (tg.y >= chunks[0]) return;
    const uint e = chunks[1 + 2 * tg.y], e0 = chunks[2 + 2 * tg.y], n = min(64u, offs[e + 1] - e0), row0 = tg.x * (GATE ? 32 : 64);
    if (n <= 16) q4_moe_mm<GATE, 16>(w, sb, list, e, e0, n, xg, ag, part, p, row0, t, ws);
    else if (n <= 32) q4_moe_mm<GATE, 32>(w, sb, list, e, e0, n, xg, ag, part, p, row0, t, ws);
    else q4_moe_mm<GATE, 64>(w, sb, list, e, e0, n, xg, ag, part, p, row0, t, ws);
}

kernel void q4pf_moe_gate_up(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const uint *offs [[buffer(2)]],
                             device const uint *list [[buffer(3)]], device half *xg [[buffer(4)]], device half *ag [[buffer(5)]],
                             device const uint *chunks [[buffer(6)]], constant Q4MoeMmParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    q4_moe_mm_chunk<true>(w, sb, offs, list, chunks, xg, ag, nullptr, p, tg, t, ws);
}

kernel void q4pf_moe_down(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const uint *offs [[buffer(2)]],
                          device const uint *list [[buffer(3)]], device half *ag [[buffer(4)]], device half *part [[buffer(5)]],
                          device const uint *chunks [[buffer(6)]], constant Q4MoeMmParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    q4_moe_mm_chunk<false>(w, sb, offs, list, chunks, nullptr, ag, part, p, tg, t, ws);
}

struct Q4MmParams {
    uint rows, n, k, stride, swiglu;
};

// Rows of x (stride apart, SwiGLU of the two halves when swiglu) as half, [rows, k].
kernel void q4pf_half(device const float *x [[buffer(0)]], device half *y [[buffer(1)]], constant Q4MmParams &p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y;
    if (i >= p.k) return;
    device const float *xr = x + (ulong)r * p.stride;
    y[(ulong)r * p.k + i] = half(p.swiglu ? silu(xr[i]) * xr[p.k + i] : xr[i]);
}

// out[rows, n] = x W^T for half x and MLX 4-bit W, 64 weight rows per threadgroup dequantized to half in threadgroup memory.
template <int M>
inline void q4_mm(device const uint4 *w, device const bfloat2 *sb, device half *x, device float *out, constant Q4MmParams &p, uint row0, uint m0, uint t,
                  threadgroup half *ws) {
    using ext = dextents<int32_t, 2>;
    const uint words4 = p.k / 32, groups = p.k / 64;
    tensor<device half, ext, tensor_inline> A(x, ext(p.k, int(m0 + M)), array<int, 2>{1, int(p.k)});
    tensor<threadgroup half, ext, tensor_inline> W(ws, ext(64, 64), array<int, 2>{1, 64});
    constexpr auto desc = matmul2d_descriptor(M, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = A.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    const uint r = t / 2, hpart = t % 2;
    const ulong wrow = min(row0 + r, p.n - 1);
    for (uint k0 = 0; k0 < p.k; k0 += 64) {
        const uint4 q = w[wrow * words4 + k0 / 32 + hpart];
        const float2 s = float2(sb[wrow * groups + k0 / 64]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half *dst = ws + r * 64 + hpart * 32;
        dq32(q, s, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ak = A.slice(k0, m0);
        op.run(ak, W, acc);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint row = row0 + idx[0], tok = m0 + idx[1];
        if (row < p.n && tok < p.rows) out[(ulong)tok * p.n + row] = acc[i];
    }
}

kernel void q4pf_mm(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device half *x [[buffer(2)]], device float *out [[buffer(3)]],
                    constant Q4MmParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[64 * 64];
    const uint m0 = tg.y * 64, row0 = tg.x * 64, n = p.rows - m0;
    if (n <= 16) q4_mm<16>(w, sb, x, out, p, row0, m0, t, ws);
    else if (n <= 32) q4_mm<32>(w, sb, x, out, p, row0, m0, t, ws);
    else q4_mm<64>(w, sb, x, out, p, row0, m0, t, ws);
}

// mixed = mean over streams of sigmoid(act U^T) * normed (U: hc * h rows, p.stride = h), 16 columns of each stream per threadgroup; DEV reads wh.
template <int M, bool DEV>
inline void hc_up_mix(device const uint4 *w, device const bfloat2 *sb, device const half *wh, device half *act, device const half *normed, device half *mixed,
                      constant Q4MmParams &p, uint c0, uint m0, uint t, threadgroup half *ws, threadgroup float *res) {
    using ext = dextents<int32_t, 2>;
    const uint words4 = p.k / 32, groups = p.k / 64, hc = p.n / p.stride;
    tensor<device half, ext, tensor_inline> A(act, ext(p.k, int(m0 + M)), array<int, 2>{1, int(p.k)});
    half nv[M / 8][4];
    for (uint u = 0; u < M / 8; u++) {
        const uint e = t + u * 128, tok = min(m0 + e / 16, p.rows - 1);
        for (uint s = 0; s < 4; s++) nv[u][s] = normed[(ulong)tok * p.n + min(s, hc - 1) * p.stride + c0 + e % 16];
    }
    if constexpr (DEV) {
        tensor<device half, ext, tensor_inline> B((device half *)wh, ext(p.k, p.n), array<int, 2>{1, int(p.k)});
        tensor<threadgroup float, ext, tensor_inline> R(res, ext(64, M), array<int, 2>{1, 64});
        constexpr auto desc = matmul2d_descriptor(M, 64, dynamic_length_v<int>, false, true, false);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto a = A.slice(0, m0);
        auto b = B.slice(0, c0 * hc);
        op.run(a, b, R);
    } else {
        tensor<threadgroup half, ext, tensor_inline> W(ws, ext(64, 64), array<int, 2>{1, 64});
        constexpr auto desc = matmul2d_descriptor(M, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto a0 = A.slice(0, m0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(W), float>();
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0;
        const uint r = t / 2, hpart = t % 2;
        const ulong wrow = min(r / 16, hc - 1) * p.stride + c0 + r % 16;
        for (uint k0 = 0; k0 < p.k; k0 += 64) {
            const uint4 q = w[wrow * words4 + k0 / 32 + hpart];
            const float2 s = float2(sb[wrow * groups + k0 / 64]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dq32(q, s, ws + r * 64 + hpart * 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto ak = A.slice(k0, m0);
            op.run(ak, W, acc);
        }
#pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            res[idx[1] * 64 + idx[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < M / 8; u++) {
        const uint e = t + u * 128, j = e / 16, c = e % 16, tok = m0 + j;
        if (tok >= p.rows) continue;
        float v = 0;
        for (uint s = 0; s < hc; s++) v += sigmoid(res[j * 64 + s * 16 + c]) * float(nv[u][s]);
        mixed[(ulong)tok * p.stride + c0 + c] = half(v / float(hc));
    }
}

template <bool DEV>
kernel void q4pf_hc_up_mix(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const half *wh [[buffer(2)]],
                           device half *act [[buffer(3)]], device const half *normed [[buffer(4)]], device half *mixed [[buffer(5)]],
                           constant Q4MmParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half ws[DEV ? 1 : 64 * 64];
    threadgroup float res[64 * 64];
    const uint m0 = tg.y * 64, c0 = tg.x * 16, n = p.rows - m0;
    if (n <= 16) hc_up_mix<16, DEV>(w, sb, wh, act, normed, mixed, p, c0, m0, t, ws, res);
    else if (n <= 32) hc_up_mix<32, DEV>(w, sb, wh, act, normed, mixed, p, c0, m0, t, ws, res);
    else hc_up_mix<64, DEV>(w, sb, wh, act, normed, mixed, p, c0, m0, t, ws, res);
}
#define UP_MIX_SIG (device const uint4 *, device const bfloat2 *, device const half *, device half *, device const half *, device half *, \
                    constant Q4MmParams &, uint2, uint)
template [[host_name("q4pf_hc_up_mix")]] kernel void q4pf_hc_up_mix<false> UP_MIX_SIG;
template [[host_name("q4pf_hc_up_mix_dev")]] kernel void q4pf_hc_up_mix<true> UP_MIX_SIG;

// MoE input rows in rank order, gathered from the half activations.
kernel void q4pf_gather(device const half4 *x [[buffer(0)]], device const uint *list [[buffer(1)]], device half4 *xg [[buffer(2)]], constant uint3 &p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint q = gid.x, i = gid.y, k4 = p.y / 4;
    if (q >= k4 || i >= p.x) return;
    xg[(ulong)i * k4 + q] = x[(ulong)(list[i] / p.z) * k4 + q];
}

struct PlePfParams {
    ulong mults[4];
    ulong sizes[32];
    uint ngram, heads_per_ngram, eos, rows, h, hc, pos, taps, dilation, head, dim, ple_dim;
    float eps;
};

// N-gram table rows [rows, 32] for every prompt token, then hist becomes the last ngram - 1 tokens; one threadgroup.
kernel void q4pf_ple_rows(device const uint *tokens [[buffer(0)]], device uint *hist [[buffer(1)]], device ulong *rows [[buffer(2)]],
                          constant PlePfParams &p [[buffer(3)]], uint t [[thread_index_in_threadgroup]], uint tn [[threads_per_threadgroup]]) {
    auto tok = [&](int j) { return j >= 0 ? tokens[j] : hist[int(p.ngram) - 1 + j]; };
    for (uint r = t; r < p.rows; r += tn) {
        uint prev = tokens[r];
        ulong mixed = (ulong)prev * p.mults[0];
        for (uint s = 1; s < p.ngram; s++) {
            const uint v = s >= 2 && prev == p.eos ? p.eos : tok(int(r) - int(s));
            mixed ^= (ulong)v * p.mults[s];
            prev = v;
            for (uint j = 0; j < p.heads_per_ngram; j++) {
                const uint head = (s - 1) * p.heads_per_ngram + j;
                rows[(ulong)r * 32 + head] = mixed % p.sizes[head];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (t != 0) return;
    uint last[4];
    for (uint i = 0; i + 1 < p.ngram; i++) last[i] = tok(int(p.rows) - int(p.ngram - 1) + int(i));
    for (uint i = 0; i + 1 < p.ngram; i++) hist[i] = last[i];
}

kernel void q4pf_ple_embed(device const uint *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device const ulong *rows [[buffer(2)]],
                           device float *emb [[buffer(3)]], constant PlePfParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, r = gid.y;
    if (i >= p.dim / 8) return;
    const ulong row = rows[(ulong)r * 32 + p.head];
    const uint v = w[row * (p.dim / 8) + i] ^ 0x88888888u;
    const float2 s = float2(sb[row * (p.dim / 64) + i / 8]);
    device float *out = emb + (ulong)r * p.ple_dim + p.head * p.dim + i * 8;
    for (uint j = 0; j < 8; j++) out[j] = s.x * float((v >> (4 * j)) & 15) + s.y;
}

// Key-query gate of the PLE value for one (stream, row): gated value and its conv-normalized form.
kernel void q4pf_ple_gate(device const float *st [[buffer(0)]], device const float *kv [[buffer(1)]], device const float *norm_key [[buffer(2)]],
                          device const float *norm_query [[buffer(3)]], device const float *norm_conv [[buffer(4)]], device float *gated [[buffer(5)]],
                          device float *gn [[buffer(6)]], constant PlePfParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint2 tpg [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const uint tn = tpg.x, s = tg.x, r = tg.y, H = p.h, N = H * p.hc;
    device const float *row = kv + (ulong)r * (N + H), *key = row + (ulong)s * H, *value = row + N;
    device const float *x = st + (ulong)r * N + (ulong)s * H;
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
        const ulong o = (ulong)r * N + s * H + i;
        const float v = gate * value[i];
        gated[o] = v;
        gn[o] = v * ig * norm_conv[s * H + i];
    }
}

// Dilated causal conv over the conv-normalized values (earlier prompts come from the ring), added with the gated value to the streams.
kernel void q4pf_ple_conv(device float *st [[buffer(0)]], device const float *gated [[buffer(1)]], device const float *gn [[buffer(2)]],
                          device const float *cw [[buffer(3)]], device const float *ring [[buffer(4)]], constant PlePfParams &p [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x, r = gid.y, N = p.h * p.hc, R = (p.taps - 1) * p.dilation;
    if (ch >= N) return;
    float acc = cw[ch * p.taps + p.taps - 1] * gn[(ulong)r * N + ch];
    for (uint k = 0; k + 1 < p.taps; k++) {
        const int j = int(r) - int((p.taps - 1 - k) * p.dilation);
        acc += cw[ch * p.taps + k] * (j >= 0 ? gn[(ulong)j * N + ch] : ring[(ulong)((p.pos + r + k * p.dilation) % R) * N + ch]);
    }
    st[(ulong)r * N + ch] += gated[(ulong)r * N + ch] + silu(acc);
}

kernel void q4pf_ple_ring(device const float *gn [[buffer(0)]], device float *ring [[buffer(1)]], constant PlePfParams &p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x, N = p.h * p.hc, R = (p.taps - 1) * p.dilation, m = min(p.rows, R);
    if (ch >= N || gid.y >= m) return;
    const uint r = p.rows - m + gid.y;
    ring[(ulong)((p.pos + r) % R) * N + ch] = gn[(ulong)r * N + ch];
}

struct DnPfParams {
    uint rows, stride, channels, hk, hv, z_off, b_off, a_off;
    float eps;
};

constant constexpr uint kDn = 128;

// Causal conv and SiLU of the DeltaNet q, k, v channels for one (128-channel head block, row); q and k heads are L2-normalized (q also by 1/sqrt(dk)).
kernel void q4pf_dn_conv(device const float *proj [[buffer(0)]], device const float *cw [[buffer(1)]], device const float *conv_in [[buffer(2)]],
                         device float *qkv [[buffer(3)]], constant DnPfParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    threadgroup float red[32];
    const uint ch = tg.x * kDn + t, r = tg.y;
    float acc = cw[ch * 4 + 3] * proj[(ulong)r * p.stride + ch];
    for (uint j = 1; j < 4; j++) {
        const int src = int(r) - int(j);
        acc += cw[ch * 4 + 3 - j] * (src >= 0 ? proj[(ulong)src * p.stride + ch] : conv_in[(3 + src) * p.channels + ch]);
    }
    float c = silu(acc);
    if (tg.x < 2 * p.hk) {
        const float ss = tg_sum(c * c, red, t, kDn);
        c *= rsqrt(ss / float(kDn) + 1e-6f / float(kDn)) * (tg.x < p.hk ? 1.0f / float(kDn) : rsqrt(float(kDn)));
    }
    qkv[(ulong)r * p.channels + ch] = c;
}

// The last three conv inputs (earlier ones from conv_in) become the next conv state.
kernel void q4pf_dn_conv_state(device const float *proj [[buffer(0)]], device const float *conv_in [[buffer(1)]], device float *conv_out [[buffer(2)]],
                               constant DnPfParams &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x, i = gid.y;
    if (ch >= p.channels) return;
    const int src = int(p.rows) - 3 + int(i);
    conv_out[i * p.channels + ch] = src >= 0 ? proj[(ulong)src * p.stride + ch] : conv_in[(3 + src) * p.channels + ch];
}

// Gated delta rule for 64 value columns of one head (lane = column * 4 + quarter of the key dims), with q, k and gates staged per 16-row block.
kernel void q4pf_dn_scan(device const float *proj [[buffer(0)]], device const float *qkv [[buffer(1)]], device const float *ssm_a [[buffer(2)]],
                         device const float *dt_bias [[buffer(3)]], device const float *state_in [[buffer(4)]], device float *state_out [[buffer(5)]],
                         device float *o [[buffer(6)]], constant DnPfParams &p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SEG = kDn / 4, B = 16;
    threadgroup float4 qs[B][kDn / 4], ks[B][kDn / 4];
    threadgroup float gs[B], bs[B], vs[B][64];
    const uint h = tg.x, col = tg.y * 64 + sg * 8 + lane / 4, part = lane % 4, kh = h / (p.hv / p.hk);
    const float A = ssm_a[h], dtb = dt_bias[h];
    const ulong so = (ulong)h * kDn * kDn + (ulong)part * SEG * kDn + col;
    float s[SEG];
    for (uint i = 0; i < SEG; i++) s[i] = state_in[so + i * kDn];
    // Each thread loads its share of the next 16-row block into registers while the current block runs.
    float4 pq[2], pk[2];
    float pv[4], pa = 0, pb = 0;
    auto fetch = [&](uint r0) {
        const uint n = min(B, p.rows - r0);
        for (uint u = 0; u < 2; u++) {
            const uint i = t + u * 256;
            if (i >= n * kDn / 4) break;
            device const float4 *row = (device const float4 *)(qkv + (ulong)(r0 + i / (kDn / 4)) * p.channels);
            pq[u] = row[kh * kDn / 4 + i % (kDn / 4)];
            pk[u] = row[(p.hk + kh) * kDn / 4 + i % (kDn / 4)];
        }
        for (uint u = 0; u < 4; u++) {
            const uint i = t + u * 256;
            if (i >= n * 64) break;
            pv[u] = qkv[(ulong)(r0 + i / 64) * p.channels + 2 * p.hk * kDn + h * kDn + tg.y * 64 + i % 64];
        }
        if (t < n) {
            device const float *pr = proj + (ulong)(r0 + t) * p.stride;
            pa = pr[p.a_off + h], pb = pr[p.b_off + h];
        }
    };
    fetch(0);
    for (uint r0 = 0; r0 < p.rows; r0 += B) {
        const uint n = min(B, p.rows - r0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0; u < 2; u++) {
            const uint i = t + u * 256;
            if (i >= n * kDn / 4) break;
            qs[i / (kDn / 4)][i % (kDn / 4)] = pq[u];
            ks[i / (kDn / 4)][i % (kDn / 4)] = pk[u];
        }
        for (uint u = 0; u < 4; u++) {
            const uint i = t + u * 256;
            if (i >= n * 64) break;
            vs[i / 64][i % 64] = pv[u];
        }
        if (t < n) {
            const float av = pa + dtb;
            gs[t] = exp(A * (max(av, 0.0f) + log(1.0f + exp(-fabs(av)))));
            bs[t] = sigmoid(pb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 + B < p.rows) fetch(r0 + B);
        for (uint j = 0; j < n; j++) {
            const uint r = r0 + j;
            const float g = gs[j], v = vs[j][col % 64];
            float k[SEG], mem[2] = {0, 0};
            for (uint i = 0; i < SEG / 4; i++) {
                const float4 kk = ks[j][part * SEG / 4 + i];
                k[4 * i] = kk.x, k[4 * i + 1] = kk.y, k[4 * i + 2] = kk.z, k[4 * i + 3] = kk.w;
            }
            // Two 16-dim partial sums per lane, combined pairwise: the summation order of 8 lanes of 16 dims.
            for (uint i = 0; i < SEG; i++) {
                s[i] *= g;
                mem[i / 16] += s[i] * k[i];
            }
            float m = mem[0] + mem[1];
            m += simd_shuffle_xor(m, 1);
            m += simd_shuffle_xor(m, 2);
            const float delta = (v - m) * bs[j];
            float out[2] = {0, 0};
            for (uint i = 0; i < SEG / 4; i++) {
                const float4 q = qs[j][part * SEG / 4 + i];
                for (uint c = 0; c < 4; c++) {
                    s[4 * i + c] += k[4 * i + c] * delta;
                    out[i / 4] += s[4 * i + c] * q[c];
                }
            }
            float ot = out[0] + out[1];
            ot += simd_shuffle_xor(ot, 1);
            ot += simd_shuffle_xor(ot, 2);
            if (part == 0) o[((ulong)r * p.hv + h) * kDn + col] = ot;
        }
    }
    for (uint i = 0; i < SEG; i++) state_out[so + i * kDn] = s[i];
}

// RMS norm of each head's output times the norm weight and sigmoid(z), as the half input of the output projection.
kernel void q4pf_dn_out(device const float *o [[buffer(0)]], device const float *proj [[buffer(1)]], device const float *gnorm [[buffer(2)]],
                        device half *y [[buffer(3)]], constant DnPfParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
    threadgroup float red[32];
    const uint h = tg.x, r = tg.y;
    const ulong i = ((ulong)r * p.hv + h) * kDn + t;
    const float v = o[i], ss = tg_sum(v * v, red, t, kDn);
    y[i] = half(v * rsqrt(ss / float(kDn) + p.eps) * gnorm[t] * sigmoid(proj[(ulong)r * p.stride + p.z_off + h * kDn + t]));
}

// MLX 4-bit W as half [n, k], one thread per 32 weights; PERM (p.stride = h) moves row s * h + j to (j / 16) * 16 * hc + s * 16 + j % 16.
template <bool PERM>
kernel void q4pf_dq(device const uint4 *w [[buffer(0)]], device const bfloat2 *sb [[buffer(1)]], device half *out [[buffer(2)]], constant Q4MmParams &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    const uint words4 = p.k / 32;
    if (i >= p.n * words4) return;
    const uint row = i / words4, c = i % words4;
    const float2 s = float2(sb[row * (p.k / 64) + c / 2]);
    const half2 sc = half2(half(s.x)), bi = half2(half(s.y));
    const uint orow = PERM ? row % p.stride / 16 * (16 * (p.n / p.stride)) + row / p.stride * 16 + row % 16 : row;
    device half *dst = out + (ulong)orow * p.k + c * 32;
    const uint4 q = w[i];
    for (uint j = 0; j < 4; j++) {
        const uint v = q[j] ^ 0x88888888u;
        half2 h[4];
        for (uint e = 0; e < 4; e++) h[e] = fma(as_type<half2>(((v >> (4 * e)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
        *(device half4 *)(dst + j * 8) = half4(h[0].x, h[1].x, h[2].x, h[3].x);
        *(device half4 *)(dst + j * 8 + 4) = half4(h[0].y, h[1].y, h[2].y, h[3].y);
    }
}
#define DQ_SIG (device const uint4 *, device const bfloat2 *, device half *, constant Q4MmParams &, uint)
template [[host_name("q4pf_dq")]] kernel void q4pf_dq<false> DQ_SIG;
template [[host_name("q4pf_dq_hc")]] kernel void q4pf_dq<true> DQ_SIG;

// out[rows, n] = x W^T with x and W both half in device memory: TM tokens by TN weight rows per threadgroup over the whole K.
template <int TM, int TN>
kernel void q4pf_hmm(device half *wh [[buffer(0)]], device half *x [[buffer(1)]], device float *out [[buffer(2)]], constant Q4MmParams &p [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]]) {
    using ext = dextents<int32_t, 2>;
    const uint row0 = tg.x * TN, m0 = tg.y * TM;
    tensor<device half, ext, tensor_inline> A(x, ext(p.k, p.rows), array<int, 2>{1, int(p.k)});
    tensor<device half, ext, tensor_inline> B(wh, ext(p.k, p.n), array<int, 2>{1, int(p.k)});
    tensor<device float, ext, tensor_inline> C(out, ext(p.n, p.rows), array<int, 2>{1, int(p.n)});
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a = A.slice(0, m0);
    auto b = B.slice(0, row0);
    auto c = C.slice(row0, m0);
    op.run(a, b, c);
}
#define HMM_SIG (device half *, device half *, device float *, constant Q4MmParams &, uint2)
template [[host_name("q4pf_hmm")]] kernel void q4pf_hmm<32, 128> HMM_SIG;
template [[host_name("q4pf_hmm_narrow")]] kernel void q4pf_hmm<128, 32> HMM_SIG;
