#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint HD = 256;
constant uint CHUNK = 256;
constant uint QPK = 6;
constant uint NSG = 4;
constant uint TB = 8;

struct AttnParams {
    uint hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint stride, rows, group;
};

// Qwen4 QSA selection row for a query that sees T tokens: [active, bitmap of 4-token blocks]; the incomplete last block is always visible.
inline bool qsa_visible(device const uint *row, uint tok, uint T) {
    return row[0] == 0 || tok >= T / 4 * 4 || ((row[1 + tok / 128] >> (tok / 4 % 32)) & 1);
}

inline uint qsa_words(uint max_ctx) { return 1 + (max_ctx / 4 + 31) / 32; }

kernel void attn_prep(device const float *in [[buffer(0)]], device const float *q_norm [[buffer(1)]],
                      device const float *k_norm [[buffer(2)]], device float *q_out [[buffer(3)]],
                      device half *kcache [[buffer(4)]], device half *vcache [[buffer(5)]],
                      constant AttnParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup float row[HD];
    const uint h = tg.x, pos = p.pos + tg.y;
    in += (ulong)tg.y * p.stride;
    bool is_q = h < p.hq;
    uint kvh = h - p.hq;
    float x = is_q ? in[h * 2 * HD + t] : in[p.hq * 2 * HD + kvh * HD + t];
    float ss = simd_sum(x * x);
    if (t % 32 == 0) scratch[t / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < HD / 32; i++) total += scratch[i];
    x = x * rsqrt(total / float(HD) + p.eps) * (is_q ? q_norm[t] : k_norm[t]);
    row[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_r = p.rope_dims / 2;
    if (t < p.rope_dims) {
        uint i = t % half_r;
        float ang = float(pos) * pow(p.theta, -float(2 * i) / float(p.rope_dims));
        float cs = cos(ang), sn = sin(ang);
        x = t < half_r ? row[t] * cs - row[t + half_r] * sn : row[t - half_r] * sn + row[t] * cs;
    }
    if (is_q) {
        q_out[(p.group ? ((ulong)(h / QPK) * p.group + tg.y) * QPK + h % QPK : (ulong)tg.y * p.hq + h) * HD + t] = x;
    } else {
        ulong base = ((ulong)kvh * p.max_ctx + pos) * HD + t;
        kcache[base] = half(x);
        vcache[base] = half(in[p.hq * 2 * HD + p.hkv * HD + kvh * HD + t]);
    }
}

// One threadgroup per block of G query heads that share a kv head, for one context chunk of C tokens; SEL masks tokens by QSA selection rows.
template <uint G, uint C, bool SEL>
kernel void attn_partial(device const float *q [[buffer(0)]], device const half *kcache [[buffer(1)]],
                         device const half *vcache [[buffer(2)]], device float *part [[buffer(3)]], device const uint *sel [[buffer(4)]],
                         constant AttnParams &p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[NSG][G], sl[NSG][G];
    threadgroup float so[NSG][G][HD];
    const uint nb = max(p.rows, 1u), b = tg.y % nb, h0 = tg.x * G, kvh = h0 / (p.hq / p.hkv), chunk = tg.y / nb, T = p.pos + b + 1;
    q += (ulong)b * p.hq * HD;
    part += (ulong)b * p.hq * p.n_chunks * (HD + 2);
    sel += (ulong)b * qsa_words(p.max_ctx);
    const uint t0 = chunk * C, t1 = min(T, t0 + C);
    float qv[G][8];
    for (uint j = 0; j < G; j++)
        for (uint d = 0; d < 8; d++) qv[j][d] = q[(h0 + j) * HD + lane * 8 + d] * p.scale;
    float m[G], l[G], o[G][8];
    for (uint j = 0; j < G; j++) {
        m[j] = -INFINITY;
        l[j] = 0;
        for (uint d = 0; d < 8; d++) o[j][d] = 0;
    }
    // Each simdgroup handles TB consecutive tokens per step: TB rows in flight and one softmax rescale per step.
    for (uint t = t0 + sg * TB; t < t1; t += NSG * TB) {
        half4 k[TB][2], v[TB][2];
        for (uint i = 0; i < TB; i++) {
            const ulong base = ((ulong)kvh * p.max_ctx + min(t + i, t1 - 1)) * HD + lane * 8;
            k[i][0] = *(device const half4 *)(kcache + base), k[i][1] = *(device const half4 *)(kcache + base + 4);
            v[i][0] = *(device const half4 *)(vcache + base), v[i][1] = *(device const half4 *)(vcache + base + 4);
        }
        for (uint j = 0; j < G; j++) {
            float s[TB], mx = m[j];
            for (uint i = 0; i < TB; i++) {
                const float4 a = float4(k[i][0]), b = float4(k[i][1]);
                s[i] = t + i < t1 && (!SEL || qsa_visible(sel, t + i, T)) ? simd_sum(qv[j][0] * a.x + qv[j][1] * a.y + qv[j][2] * a.z + qv[j][3] * a.w + qv[j][4] * b.x + qv[j][5] * b.y +
                                             qv[j][6] * b.z + qv[j][7] * b.w)
                                  : -INFINITY;
                mx = max(mx, s[i]);
            }
            if (mx == -INFINITY) continue;
            const float corr = exp(m[j] - mx);
            l[j] *= corr;
            for (uint d = 0; d < 8; d++) o[j][d] *= corr;
            for (uint i = 0; i < TB; i++) {
                const float w = exp(s[i] - mx);
                const float4 a = float4(v[i][0]), b = float4(v[i][1]);
                l[j] += w;
                o[j][0] += w * a.x, o[j][1] += w * a.y, o[j][2] += w * a.z, o[j][3] += w * a.w;
                o[j][4] += w * b.x, o[j][5] += w * b.y, o[j][6] += w * b.z, o[j][7] += w * b.w;
            }
            m[j] = mx;
        }
    }
    for (uint j = 0; j < G; j++) {
        if (lane == 0) {
            sm[sg][j] = m[j];
            sl[sg][j] = l[j];
        }
        for (uint d = 0; d < 8; d++) so[sg][j][lane * 8 + d] = o[j][d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < G; j += NSG) {
        float mm = -INFINITY;
        for (uint s = 0; s < NSG; s++) mm = max(mm, sm[s][j]);
        float ll = 0, acc[8] = {0};
        for (uint s = 0; s < NSG; s++) {
            const float c = sm[s][j] == -INFINITY ? 0.0f : exp(sm[s][j] - mm);
            ll += sl[s][j] * c;
            for (uint d = 0; d < 8; d++) acc[d] += so[s][j][lane * 8 + d] * c;
        }
        device float *dst = part + ((ulong)(h0 + j) * p.n_chunks + chunk) * (HD + 2);
        if (lane == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        for (uint d = 0; d < 8; d++) dst[2 + lane * 8 + d] = acc[d];
    }
}

#define PARTIAL_SIG (device const float *, device const half *, device const half *, device float *, device const uint *, constant AttnParams &, uint2, uint, uint)
template [[host_name("attn_partial")]] kernel void attn_partial<QPK, CHUNK, false> PARTIAL_SIG;
template [[host_name("attn_partial_g4_c64")]] kernel void attn_partial<4, 64, false> PARTIAL_SIG;
template [[host_name("attn_partial_g4_c64_sel")]] kernel void attn_partial<4, 64, true> PARTIAL_SIG;

// Split-K decode attention for a batch of tokens: the 6 q heads of a kv head times nb tokens form a matrix (q in grouped layout), cut into BQ-row blocks.
template <uint BQ>
kernel void attn_partial_mm(device const float *q [[buffer(0)]], device const half *kcache [[buffer(1)]],
                            device const half *vcache [[buffer(2)]], device float *part [[buffer(3)]],
                            constant AttnParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BK = 64, TPR = 128 / BQ, CPT = BK / TPR, SS = BK + 1, PS = BK + 8;
    threadgroup float ss[BQ * SS], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * PS];
    const uint R = p.rows * QPK, nblk = (R + BQ - 1) / BQ, kvh = tg.x, chunk = tg.y / nblk, r0 = tg.y % nblk * BQ;
    const uint t0 = chunk * CHUNK, tend = min(p.pos + p.rows, t0 + CHUNK);
    if (tid < BQ) ms[tid] = -1e30f, ls[tid] = 0.0f;
    tensor<device float, ext, tensor_inline> Q((device float *)q + (ulong)kvh * R * HD, ext(HD, int(R)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> K((device half *)kcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> V((device half *)vcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(int(BK), int(BQ)), array<int, 2>{1, int(PS)});
    constexpr auto d1 = matmul2d_descriptor(BQ, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, r0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = t0; kb < tend; kb += BK) {
        auto kt = K.slice(0, kb);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], row = idx[1];
            ss[row * SS + c] = r0 + row >= R || kb + c > p.pos + (r0 + row) / QPK ? -INFINITY : sc[i] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint row = tid / TPR, c0 = tid % TPR * CPT;
            float v[CPT], mx = -INFINITY, sum = 0;
            for (uint j = 0; j < CPT; j++) v[j] = ss[row * SS + c0 + j], mx = max(mx, v[j]);
            for (uint s = 1; s < TPR; s *= 2) mx = max(mx, simd_shuffle_xor(mx, s));
            const float m = ms[row], mn = max(m, mx);
            for (uint j = 0; j < CPT; j++) v[j] = exp(v[j] - mn), sum += v[j];
            for (uint j = 0; j < CPT; j += 4) *(threadgroup half4 *)(ps + row * PS + c0 + j) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
            for (uint s = 1; s < TPR; s *= 2) sum += simd_shuffle_xor(sum, s);
            if (c0 == 0) {
                const float c = exp(m - mn);
                cs[row] = c, ls[row] = ls[row] * c + sum, ms[row] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i)
            if (o.is_valid_element(i)) o[i] *= cs[o.get_multidimensional_index(i)[1]];
        auto vt = V.slice(0, kb);
        op2.run(P, vt, o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong bstride = (ulong)p.hq * p.n_chunks * (HD + 2);
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], row = idx[1], gr = r0 + row;
        if (gr >= R) continue;
        device float *dst = part + (gr / QPK) * bstride + ((ulong)(kvh * QPK + gr % QPK) * p.n_chunks + chunk) * (HD + 2);
        dst[2 + col] = o[i];
        if (col == 0) dst[0] = ms[row], dst[1] = ls[row];
    }
}

#define MM_SIG (device const float *, device const half *, device const half *, device float *, constant AttnParams &, uint2, uint)
template [[host_name("attn_partial_mm")]] kernel void attn_partial_mm<16> MM_SIG;

template <uint C>
kernel void attn_combine(device const float *part [[buffer(0)]], device const float *in [[buffer(1)]],
                         device float *out [[buffer(2)]], constant AttnParams &p [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint used = (p.pos + C) / C;
    device const float *src = part + (ulong)h * p.n_chunks * (HD + 2);
    float mm = -INFINITY;
    for (uint c = 0; c < used; c++) mm = max(mm, src[c * (HD + 2)]);
    float ll = 0, acc = 0;
    for (uint c = 0; c < used; c++) {
        float w = exp(src[c * (HD + 2)] - mm);
        ll += src[c * (HD + 2) + 1] * w;
        acc += src[c * (HD + 2) + 2 + t] * w;
    }
    float gate = in[h * 2 * HD + HD + t];
    out[h * HD + t] = acc / ll / (1.0f + exp(-gate));
}

#define COMBINE_SIG (device const float *, device const float *, device float *, constant AttnParams &, uint, uint)
template [[host_name("attn_combine")]] kernel void attn_combine<CHUNK> COMBINE_SIG;
template [[host_name("attn_combine_c64")]] kernel void attn_combine<64> COMBINE_SIG;

template <bool SEL>
kernel void attn_prefill(device float *q [[buffer(0)]], device half *kcache [[buffer(1)]], device half *vcache [[buffer(2)]],
                         device const float *in [[buffer(3)]], device float *out [[buffer(4)]], device const uint *sel [[buffer(5)]],
                         constant AttnParams &p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using ext = dextents<int32_t, 2>;
    constexpr uint BQ = 16, BK = 128, TPR = 128 / BQ, CPT = BK / TPR, SS = BK + 1, PS = BK + 8;
    threadgroup float ss[BQ * SS], ms[BQ], ls[BQ], cs[BQ];
    threadgroup half ps[BQ * PS], qh[BQ * HD];
    const uint h = tg.x, t0 = tg.y * BQ, kvh = h / (p.hq / p.hkv), n = min(BQ, p.rows - t0), pos_lo = p.pos + t0, pos_hi = pos_lo + n - 1;
    if (tid < BQ) ms[tid] = -1e30f, ls[tid] = 0.0f;
    for (uint i = tid; i < BQ * HD / 4; i += 128) {
        const uint row = i / (HD / 4), c4 = i % (HD / 4);
        ((threadgroup half4 *)qh)[i] = row < n ? half4(((device const float4 *)(q + ((ulong)(t0 + row) * p.hq + h) * HD))[c4]) : half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half, ext, tensor_inline> Q(qh, ext(HD, int(BQ)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> K(kcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<device half, ext, tensor_inline> V(vcache + (ulong)kvh * p.max_ctx * HD, ext(HD, int(p.max_ctx)), array<int, 2>{1, int(HD)});
    tensor<threadgroup half, ext, tensor_inline> P(ps, ext(int(BK), int(BQ)), array<int, 2>{1, int(PS)});
    constexpr auto d1 = matmul2d_descriptor(BQ, BK, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d2 = matmul2d_descriptor(BQ, HD, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d1, execution_simdgroups<4>> op1;
    matmul2d<d2, execution_simdgroups<4>> op2;
    auto qa = Q.slice(0, 0);
    auto v0 = V.slice(0, 0);
    auto o = op2.template get_destination_cooperative_tensor<decltype(P), decltype(v0), float>();
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] = 0;
    for (uint kb = 0; kb <= pos_hi; kb += BK) {
        auto kt = K.slice(0, kb);
        auto sc = op1.template get_destination_cooperative_tensor<decltype(qa), decltype(kt), float>();
        op1.run(qa, kt, sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < sc.get_capacity(); ++i) {
            if (!sc.is_valid_element(i)) continue;
            const auto idx = sc.get_multidimensional_index(i);
            const uint c = idx[0], row = idx[1];
            const bool hide = row >= n || kb + c > pos_lo + row || (SEL && !qsa_visible(sel + (ulong)(t0 + row) * qsa_words(p.max_ctx), kb + c, pos_lo + row + 1));
            ss[row * SS + c] = hide ? -INFINITY : sc[i] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint row = tid / TPR, c0 = tid % TPR * CPT;
            float v[CPT], mx = -INFINITY, sum = 0;
            for (uint j = 0; j < CPT; j++) v[j] = ss[row * SS + c0 + j], mx = max(mx, v[j]);
            for (uint s = 1; s < TPR; s *= 2) mx = max(mx, simd_shuffle_xor(mx, s));
            const float m = ms[row], mn = max(m, mx);
            for (uint j = 0; j < CPT; j++) v[j] = exp(v[j] - mn), sum += v[j];
            for (uint j = 0; j < CPT; j += 4) *(threadgroup half4 *)(ps + row * PS + c0 + j) = half4(v[j], v[j + 1], v[j + 2], v[j + 3]);
            for (uint s = 1; s < TPR; s *= 2) sum += simd_shuffle_xor(sum, s);
            if (c0 == 0) {
                const float c = exp(m - mn);
                cs[row] = c, ls[row] = ls[row] * c + sum, ms[row] = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i)
            if (o.is_valid_element(i)) o[i] *= cs[o.get_multidimensional_index(i)[1]];
        auto vt = V.slice(0, kb);
        op2.run(P, vt, o);
    }
#pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (!o.is_valid_element(i)) continue;
        const auto idx = o.get_multidimensional_index(i);
        const uint col = idx[0], row = idx[1];
        if (row >= n) continue;
        const float g = in[(ulong)(t0 + row) * p.stride + h * 2 * HD + HD + col];
        out[((ulong)(t0 + row) * p.hq + h) * HD + col] = o[i] / ls[row] / (1.0f + exp(-g));
    }
}

#define PREFILL_SIG (device float *, device half *, device half *, device const float *, device float *, device const uint *, constant AttnParams &, uint2, uint)
template [[host_name("attn_prefill")]] kernel void attn_prefill<false> PREFILL_SIG;
template [[host_name("attn_prefill_sel")]] kernel void attn_prefill<true> PREFILL_SIG;
