#include <metal_stdlib>
using namespace metal;

#include "../quant_tables.h"

struct GemvParams {
    uint rows;
    uint k;
    float eps;
};

struct EmbedParams {
    uint k;
    uint slot;
};

typedef device const uchar *blk;

inline float f16(blk b) { return float(*(device const half *)b); }
inline uint u16(blk b) { return *(device const ushort *)b; }
inline float sgn(uint signs, uint j) { return (signs >> j) & 1 ? -1.0f : 1.0f; }
inline float g8(ulong g, uint j) { return float((g >> (8 * j)) & 0xff); }
inline float g4(uint g, uint j) { return float((g >> (8 * j)) & 0xff); }

struct BF16 {
    static constant constexpr uint BYTES = 512;
    static void sub(blk b, uint ib, thread float *v) {
        device const bfloat *p = (device const bfloat *)(b + 64 * ib);
        for (uint j = 0; j < 32; j++) v[j] = float(p[j]);
    }
};

struct Q80 {
    static constant constexpr uint BYTES = 272;
    static void sub(blk b, uint ib, thread float *v) {
        blk q = b + 34 * ib;
        const float d = f16(q);
        for (uint j = 0; j < 32; j++) v[j] = d * float(as_type<char>(q[2 + j]));
    }
};

struct Q2K {
    static constant constexpr uint BYTES = 84;
    static void sub(blk b, uint ib, thread float *v) {
        float d = f16(b + 80), mn = f16(b + 82);
        device const uint *q = (device const uint *)(b + 16 + 32 * (ib / 4));
        uint shift = 2 * (ib % 4);
        uint scs = *(device const ushort *)(b + 2 * ib);
        for (uint h = 0; h < 2; h++) {
            uint sc = (scs >> (8 * h)) & 0xff;
            float dl = d * float(sc & 0xF), ml = mn * float(sc >> 4);
            for (uint w = 0; w < 4; w++) {
                uint qw = q[4 * h + w] >> shift;
                for (uint j = 0; j < 4; j++) v[16 * h + 4 * w + j] = dl * float((qw >> (8 * j)) & 3) - ml;
            }
        }
    }
};

struct Q4K {
    static constant constexpr uint BYTES = 144;
    static void sub(blk b, uint ib, thread float *v) {
        float d = f16(b), mn = f16(b + 2);
        blk s = b + 4;
        uint sc, m;
        if (ib < 4) {
            sc = s[ib] & 63;
            m = s[ib + 4] & 63;
        } else {
            sc = (s[ib + 4] & 0xF) | ((s[ib - 4] >> 6) << 4);
            m = (s[ib + 4] >> 4) | ((s[ib] >> 6) << 4);
        }
        float dl = d * float(sc), ml = mn * float(m);
        device const uint4 *q = (device const uint4 *)(b + 16 + 32 * (ib / 2));
        uint shift = 4 * (ib % 2);
        for (uint h = 0; h < 2; h++) {
            uint4 qv = q[h];
            for (uint w = 0; w < 4; w++)
                for (uint j = 0; j < 4; j++) v[16 * h + 4 * w + j] = dl * float((qv[w] >> (8 * j + shift)) & 0xF) - ml;
        }
    }
};

struct IQ2XXS {
    static constant constexpr uint BYTES = 66;
    static void sub(blk b, uint ib, thread float *v) {
        blk q = b + 2 + 8 * ib;
        uint a1 = u16(q + 4) | (u16(q + 6) << 16);
        float db = f16(b) * (0.5f + float(a1 >> 28)) * 0.25f;
        for (uint l = 0; l < 4; l++) {
            ulong g = iq2xxs_grid[q[l]];
            uint signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            for (uint j = 0; j < 8; j++) v[8 * l + j] = db * g8(g, j) * sgn(signs, j);
        }
    }
};

struct IQ2XS {
    static constant constexpr uint BYTES = 74;
    static void sub(blk b, uint ib, thread float *v) {
        float d = f16(b);
        uint sc = b[66 + ib];
        float db[2] = {d * (0.5f + float(sc & 0xf)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f};
        for (uint l = 0; l < 4; l++) {
            uint q = u16(b + 2 + 2 * (4 * ib + l));
            ulong g = iq2xs_grid[q & 511];
            uint signs = ksigns_iq2xs[q >> 9];
            for (uint j = 0; j < 8; j++) v[8 * l + j] = db[l / 2] * g8(g, j) * sgn(signs, j);
        }
    }
};

struct IQ2S {
    static constant constexpr uint BYTES = 82;
    static void sub(blk b, uint ib, thread float *v) {
        float d = f16(b);
        uint sc = b[74 + ib], qh = b[66 + ib];
        float db[2] = {d * (0.5f + float(sc & 0xf)) * 0.25f, d * (0.5f + float(sc >> 4)) * 0.25f};
        blk qs = b + 2 + 4 * ib, signs = b + 34 + 4 * ib;
        for (uint l = 0; l < 4; l++) {
            ulong g = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
            uint s = signs[l];
            for (uint j = 0; j < 8; j++) v[8 * l + j] = db[l / 2] * g8(g, j) * sgn(s, j);
        }
    }
};

struct IQ3XXS {
    static constant constexpr uint BYTES = 98;
    static void sub(blk b, uint ib, thread float *v) {
        device const ushort *qs = (device const ushort *)(b + 2 + 8 * ib);
        blk ss = b + 66 + 4 * ib;
        uint aux = u16(ss) | (u16(ss + 2) << 16);
        float db = f16(b) * (0.5f + float(aux >> 28)) * 0.5f;
        for (uint l = 0; l < 4; l++) {
            uint signs = ksigns_iq2xs[(aux >> (7 * l)) & 127], q2 = qs[l];
            uint g1 = iq3xxs_grid[q2 & 0xff], g2 = iq3xxs_grid[q2 >> 8];
            for (uint j = 0; j < 4; j++) {
                v[8 * l + j] = db * g4(g1, j) * sgn(signs, j);
                v[8 * l + 4 + j] = db * g4(g2, j) * sgn(signs, j + 4);
            }
        }
    }
};

struct IQ3S {
    static constant constexpr uint BYTES = 110;
    static void sub(blk b, uint ib, thread float *v) {
        float db = f16(b) * float(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 0xf));
        device const ushort *qs = (device const ushort *)(b + 2 + 8 * ib);
        uint sg = u16(b + 74 + 4 * ib) | (u16(b + 76 + 4 * ib) << 16);
        uint qh = b[66 + ib];
        for (uint l = 0; l < 4; l++) {
            uint q2 = qs[l];
            uint g1 = iq3s_grid[(q2 & 0xff) | ((qh << (8 - 2 * l)) & 256)];
            uint g2 = iq3s_grid[(q2 >> 8) | ((qh << (7 - 2 * l)) & 256)];
            uint s = (sg >> (8 * l)) & 0xff;
            for (uint j = 0; j < 4; j++) {
                v[8 * l + j] = db * g4(g1, j) * sgn(s, j);
                v[8 * l + 4 + j] = db * g4(g2, j) * sgn(s, j + 4);
            }
        }
    }
};

struct IQ1M {
    static constant constexpr uint BYTES = 56;
    static void sub(blk b, uint ib, thread float *v) {
        uint sc[4] = {u16(b + 48), u16(b + 50), u16(b + 52), u16(b + 54)};
        ushort s16 = ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        float d = float(as_type<half>(s16));
        float dl1 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1);
        float dl2 = d * float(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        blk qs = b + 4 * ib, qh = b + 32 + 2 * ib;
        uint idx[4] = {qs[0] | ((uint(qh[0]) << 8) & 0x700), qs[1] | ((uint(qh[0]) << 4) & 0x700),
                       qs[2] | ((uint(qh[1]) << 8) & 0x700), qs[3] | ((uint(qh[1]) << 4) & 0x700)};
        float delta[4] = {qh[0] & 0x08 ? -0.125f : 0.125f, qh[0] & 0x80 ? -0.125f : 0.125f,
                          qh[1] & 0x08 ? -0.125f : 0.125f, qh[1] & 0x80 ? -0.125f : 0.125f};
        for (uint l = 0; l < 4; l++) {
            ulong g = iq1s_grid[idx[l]];
            float dl = l < 2 ? dl1 : dl2;
            for (uint j = 0; j < 8; j++) v[8 * l + j] = dl * (float(char((g >> (8 * j)) & 0xff)) + delta[l]);
        }
    }
};

struct IQ4XS {
    static constant constexpr uint BYTES = 136;
    static void sub(blk b, uint ib, thread float *v) {
        uint sh = u16(b + 2);
        int ls = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4));
        float dl = f16(b) * float(ls - 32);
        device const uint2 *qs = (device const uint2 *)(b + 8 + 16 * ib);
        for (uint h = 0; h < 2; h++) {
            uint2 qv = qs[h];
            for (uint j = 0; j < 8; j++) {
                uint q = (qv[j / 4] >> (8 * (j % 4))) & 0xff;
                v[8 * h + j] = dl * float(kvalues_iq4nl[q & 0xf]);
                v[8 * h + j + 16] = dl * float(kvalues_iq4nl[q >> 4]);
            }
        }
    }
};

enum In : uint { kNorm = 0, kPlain = 1 };

template <typename T, uint IN, bool ADD>
inline void gemv_gg(blk w, device const float *x, device const float *nw, device float *y, constant GemvParams &p,
                    uint tg, uint sg, uint nsg, uint lane) {
    const uint R = 4;
    uint row0 = (tg * nsg + sg) * R;
    if (row0 >= p.rows) return;
    uint n = min(R, p.rows - row0);
    const uint nsub = p.k / 32;
    const ulong row_bytes = (ulong)(p.k / 256) * T::BYTES;
    float acc[R] = {0}, sq = 0;
    for (uint s = lane; s < nsub; s += 32) {
        float xv[32];
        device const float4 *x4 = (device const float4 *)(x + s * 32);
        for (uint i = 0; i < 8; i++) {
            float4 v = x4[i];
            if (IN == kNorm) {
                sq += dot(v, v);
                v *= ((device const float4 *)(nw + s * 32))[i];
            }
            xv[4 * i] = v.x;
            xv[4 * i + 1] = v.y;
            xv[4 * i + 2] = v.z;
            xv[4 * i + 3] = v.w;
        }
        for (uint r = 0; r < R; r++) {
            if (r >= n) break;
            float wv[32];
            T::sub(w + (row0 + r) * row_bytes + (s / 8) * T::BYTES, s % 8, wv);
            float d = 0;
            for (uint i = 0; i < 32; i++) d += wv[i] * xv[i];
            acc[r] += d;
        }
    }
    float scale = IN == kNorm ? rsqrt(simd_sum(sq) / float(p.k) + p.eps) : 1.0f;
    for (uint r = 0; r < R; r++) {
        float v = simd_sum(acc[r]) * scale;
        if (lane == r && r < n) {
            if (ADD) y[row0 + r] += v;
            else y[row0 + r] = v;
        }
    }
}

template <typename T>
kernel void gemv_gg_norm(blk w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                         device const float *nw [[buffer(3)]], constant GemvParams &p [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    gemv_gg<T, kNorm, false>(w, x, nw, y, p, tg, sg, nsg, lane);
}

template <typename T>
kernel void gemv_gg_store(blk w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                          constant GemvParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    gemv_gg<T, kPlain, false>(w, x, nullptr, y, p, tg, sg, nsg, lane);
}

template <typename T>
kernel void gemv_gg_add(blk w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                        constant GemvParams &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    gemv_gg<T, kPlain, true>(w, x, nullptr, y, p, tg, sg, nsg, lane);
}

kernel void swiglu(device float *x [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float g = x[i];
    x[i] = g / (1.0f + exp(-g)) * x[n + i];
}

template <typename T>
kernel void embed_gg(blk w [[buffer(0)]], device float *x [[buffer(1)]], device const uint *tokens [[buffer(2)]],
                     constant EmbedParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.k / 32) return;
    float v[32];
    T::sub(w + (ulong)tokens[p.slot] * (p.k / 256) * T::BYTES + (i / 8) * T::BYTES, i % 8, v);
    for (uint j = 0; j < 32; j++) x[i * 32 + j] = v[j];
}

#define GG(T, name)                                                                                            \
    template [[host_name("gemv_" name "_norm")]] kernel void gemv_gg_norm<T>(                                \
        blk, device const float *, device float *, device const float *, constant GemvParams &, uint, uint,   \
        uint, uint);                                                                                           \
    template [[host_name("gemv_" name "_add")]] kernel void gemv_gg_add<T>(                                  \
        blk, device const float *, device float *, constant GemvParams &, uint, uint, uint, uint);           \
    template [[host_name("embed_" name)]] kernel void embed_gg<T>(blk, device float *, device const uint *,  \
                                                                  constant EmbedParams &, uint);

GG(BF16, "bf16")
template [[host_name("gemv_bf16")]] kernel void gemv_gg_store<BF16>(blk, device const float *, device float *, constant GemvParams &, uint,
                                                                   uint, uint, uint);
GG(Q80, "q8_0")
GG(Q2K, "q2_k")
GG(Q4K, "q4_k")
GG(IQ2XXS, "iq2_xxs")
GG(IQ2XS, "iq2_xs")
GG(IQ2S, "iq2_s")
GG(IQ3XXS, "iq3_xxs")
GG(IQ3S, "iq3_s")
GG(IQ1M, "iq1_m")
GG(IQ4XS, "iq4_xs")
