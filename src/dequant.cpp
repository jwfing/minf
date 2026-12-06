#include "dequant.h"

#include "log.h"
#include "quant_tables.h"

#include <cmath>
#include <cstring>

namespace {

const int QK_K = 256;
const float IQ1S_DELTA = 0.125f;

float f16(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float)h;
}

float bf16(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] << 16 | (uint32_t)p[1] << 24;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

float fp8_e4m3(uint8_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    const float mag = e == 0 ? (float)m * 0x1p-9f : (e == 15 && m == 7) ? NAN : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return v & 0x80 ? -mag : mag;
}

const float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

uint32_t u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

void q8_0(const uint8_t *b, float *y) {
    float d = f16(b);
    for (int j = 0; j < 32; j++) y[j] = d * (float)(int8_t)b[2 + j];
}

void q2_k(const uint8_t *b, float *y) {
    const uint8_t *scales = b, *q = b + 16;
    float d = f16(b + 80), mn = f16(b + 82);
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
            sc = scales[is++];
            dl = d * (sc & 0xF);
            ml = mn * (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        q += 32;
    }
}

void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

void q4_k(const uint8_t *b, float *y) {
    float d = f16(b), mn = f16(b + 2);
    const uint8_t *scales = b + 4, *q = b + 16;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < QK_K; j += 64) {
        scale_min_k4(is + 0, scales, &sc, &m);
        float d1 = d * sc, m1 = mn * m;
        scale_min_k4(is + 1, scales, &sc, &m);
        float d2 = d * sc, m2 = mn * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

void iq2_xxs(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        uint32_t a1 = u32(qs + 8 * ib32 + 4);
        const uint8_t *aux8 = qs + 8 * ib32;
        float db = d * (0.5f + (a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
            uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
            for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

void iq2_xs(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2, *scales = b + 66;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        float db[2] = {d * (0.5f + (scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (scales[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            uint16_t q = u16(qs + 2 * (4 * ib32 + l));
            const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
            uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

void iq2_s(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *scales = b + 74, *signs = qs + QK_K / 8;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        float db[2] = {d * (0.5f + (scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (scales[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            float dl = db[l / 2];
            const uint8_t *grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

void iq3_xxs(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2, *ss = b + 2 + QK_K / 4;
    for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
        uint32_t aux = u32(ss + 4 * ib32);
        float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void iq3_s(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
    for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
        float dbs[2] = {d * (1 + 2 * (scales[ib32 / 2] & 0xf)), d * (1 + 2 * (scales[ib32 / 2] >> 4))};
        for (int h = 0; h < 2; h++) {
            for (int l = 0; l < 4; ++l) {
                const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[h] << (8 - 2 * l)) & 256)));
                const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[h] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = dbs[h] * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = dbs[h] * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

void iq1_m(const uint8_t *b, float *y) {
    const uint8_t *qs = b, *qh = b + 32, *scb = b + 48;
    uint16_t sc[4] = {u16(scb), u16(scb + 2), u16(scb + 4), u16(scb + 6)};
    uint16_t s16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    uint8_t sb[2] = {(uint8_t)(s16 & 0xff), (uint8_t)(s16 >> 8)};
    float d = f16(sb);
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        uint16_t idx[4] = {(uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                           (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700))};
        float delta[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                          qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
        for (int l = 0; l < 4; ++l) {
            const int8_t *grid = (const int8_t *)(iq1s_grid + idx[l]);
            float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

void iq4_nl(const uint8_t *b, float *y) {
    float d = f16(b);
    const uint8_t *qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        y[j] = d * kvalues_iq4nl[qs[j] & 0xf];
        y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
    }
}

void iq4_xs(const uint8_t *b, float *y) {
    float d = f16(b);
    uint16_t scales_h = u16(b + 2);
    const uint8_t *scales_l = b + 4, *qs = b + 8;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
        float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

}

int64_t tensor_cols(const Tensor &t) { return t.shape.empty() ? 1 : t.shape.back(); }

int64_t tensor_rows(const Tensor &t) {
    int64_t n = 1;
    for (size_t k = 0; k + 1 < t.shape.size(); k++) n *= t.shape[k];
    return n;
}

void dequant_row(const Tensor &t, int64_t row, float *out) {
    int64_t cols = tensor_cols(t);
    if (row < 0 || row >= tensor_rows(t)) MINF_FAIL("tensor %s: row %lld out of range", t.name.c_str(), (long long)row);
    uint64_t row_bytes = t.bytes / (uint64_t)tensor_rows(t);
    const uint8_t *p = t.data + row_bytes * (uint64_t)row;
    switch (t.dtype) {
    case DType::F32: memcpy(out, p, cols * 4); return;
    case DType::F16: for (int64_t i = 0; i < cols; i++) out[i] = f16(p + 2 * i); return;
    case DType::BF16: for (int64_t i = 0; i < cols; i++) out[i] = bf16(p + 2 * i); return;
    case DType::F8_E4M3: for (int64_t i = 0; i < cols; i++) out[i] = fp8_e4m3(p[i]); return;
    default: break;
    }
    void (*fn)(const uint8_t *, float *) = nullptr;
    int64_t qk = 256, bb = 0;
    switch (t.dtype) {
    case DType::Q8_0: fn = q8_0, qk = 32, bb = 34; break;
    case DType::Q2_K: fn = q2_k, bb = 84; break;
    case DType::Q4_K: fn = q4_k, bb = 144; break;
    case DType::IQ2_XXS: fn = iq2_xxs, bb = 66; break;
    case DType::IQ2_XS: fn = iq2_xs, bb = 74; break;
    case DType::IQ2_S: fn = iq2_s, bb = 82; break;
    case DType::IQ3_XXS: fn = iq3_xxs, bb = 98; break;
    case DType::IQ3_S: fn = iq3_s, bb = 110; break;
    case DType::IQ1_M: fn = iq1_m, bb = 56; break;
    case DType::IQ4_NL: fn = iq4_nl, qk = 32, bb = 18; break;
    case DType::IQ4_XS: fn = iq4_xs, bb = 136; break;
    default: MINF_FAIL("tensor %s: dequant of %s not supported", t.name.c_str(), dtype_name(t.dtype));
    }
    for (int64_t b = 0; b < cols / qk; b++) fn(p + b * bb, out + b * qk);
}

void dequant_mlx_row(const Tensor &w, const Tensor &scales, const Tensor &biases, int64_t row, float *out) {
    if (w.dtype != DType::U32 || scales.dtype != DType::BF16 || biases.dtype != DType::BF16 || w.shape.size() < 2 ||
        scales.shape != biases.shape || scales.shape.size() != w.shape.size() || tensor_rows(scales) != tensor_rows(w))
        MINF_FAIL("tensor %s: not an MLX affine quantized weight", w.name.c_str());
    int64_t groups = scales.shape.back(), words = w.shape.back();
    int64_t in = groups * 64, bits = words * 32 / in;
    if (bits != 4 || words * 32 != in * bits)
        MINF_FAIL("tensor %s: expected 4-bit group-64 MLX weight, got %lld words for %lld groups", w.name.c_str(),
                 (long long)words, (long long)groups);
    if (row < 0 || row >= tensor_rows(w)) MINF_FAIL("tensor %s: row %lld out of range", w.name.c_str(), (long long)row);
    const uint8_t *q = w.data + (uint64_t)row * words * 4;
    const uint8_t *s = scales.data + (uint64_t)row * groups * 2, *bi = biases.data + (uint64_t)row * groups * 2;
    for (int64_t g = 0; g < groups; g++) {
        float sc = bf16(s + 2 * g), bs = bf16(bi + 2 * g);
        for (int64_t k = 0; k < 64; k++) {
            int64_t i = g * 64 + k;
            uint32_t word = u32(q + 4 * (i / 8));
            out[i] = sc * (float)((word >> (4 * (i % 8))) & 0xF) + bs;
        }
    }
}

void dequant_expert_row(const Tensor &w, const Tensor &scale, const float *factor, int64_t row, float *out) {
    const int64_t rows = tensor_rows(w), per_expert = w.shape.size() == 3 ? w.shape[1] : rows;
    if (tensor_rows(scale) != rows) MINF_FAIL("expert %s: scale has %lld rows, weight %lld", w.name.c_str(), (long long)tensor_rows(scale), (long long)rows);
    if (row < 0 || row >= rows) MINF_FAIL("expert %s: row %lld out of range", w.name.c_str(), (long long)row);
    const uint8_t *p = w.data + (uint64_t)row * (w.bytes / (uint64_t)rows), *s = scale.data + (uint64_t)row * (scale.bytes / (uint64_t)rows);
    if (factor) {
        if (w.dtype != DType::U8 || scale.dtype != DType::F8_E4M3 || tensor_cols(scale) * 8 != tensor_cols(w))
            MINF_FAIL("expert %s: not NVFP4 (U8 codes, one F8_E4M3 scale per 16)", w.name.c_str());
        const float f = factor[row / per_expert];
        for (int64_t i = 0; i < tensor_cols(w) * 2; i++) out[i] = kE2M1[(p[i / 2] >> (4 * (i % 2))) & 15] * fp8_e4m3(s[i / 16]) * f;
    } else {
        if (w.dtype != DType::F8_E4M3 || scale.dtype != DType::U8 || tensor_cols(scale) * 32 != tensor_cols(w))
            MINF_FAIL("expert %s: not MXFP8 (F8_E4M3 values, one U8 exponent per 32)", w.name.c_str());
        for (int64_t i = 0; i < tensor_cols(w); i++) out[i] = fp8_e4m3(p[i]) * ldexpf(1.0f, (int)s[i / 32] - 127);
    }
}
