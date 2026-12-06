#include "../src/cpu_ops.h"
#include "../src/dequant.h"
#include "../src/gpu.h"
#include "../src/log.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

float from_bf16(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

double max_rel_err(const float *got, const std::vector<float> &ref) {
    double err = 0, scale = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        err = std::max(err, (double)std::fabs(got[i] - ref[i]));
        scale = std::max(scale, (double)std::fabs(ref[i]));
    }
    return err / std::max(scale, 1e-30);
}

enum GemvKind { kPlain, kAdd, kNorm, kSwigluNorm };

double test_gemv_q4(Gpu &gpu, uint32_t rows, uint32_t k, GemvKind kind, uint32_t nb = 1) {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> u32;
    bool swiglu = kind == kSwigluNorm, norm = kind == kNorm || kind == kSwigluNorm;
    uint32_t out_rows = swiglu ? rows / 2 : rows;
    struct {
        uint32_t rows, k;
        float eps;
    } p{out_rows, k, 1e-6f};
    uint32_t groups = k / 64;
    GpuBuf w = gpu.alloc_buffer((uint64_t)rows * k / 2), sb = gpu.alloc_buffer((uint64_t)rows * groups * 4),
           x = gpu.alloc_buffer((uint64_t)nb * k * 4), y = gpu.alloc_buffer((uint64_t)nb * out_rows * 4),
           nw = gpu.alloc_buffer((uint64_t)k * 4);
    uint32_t *wq = (uint32_t *)w.cpu;
    uint16_t *s = (uint16_t *)sb.cpu;
    float *xf = (float *)x.cpu, *yf = (float *)y.cpu;
    for (uint64_t i = 0; i < (uint64_t)rows * k / 8; i++) wq[i] = u32(rng);
    for (uint64_t i = 0; i < (uint64_t)rows * groups; i++) {
        s[2 * i] = to_bf16(0.02f * nd(rng));
        s[2 * i + 1] = to_bf16(0.1f * nd(rng));
    }
    for (uint32_t i = 0; i < nb * k; i++) xf[i] = 3.0f * nd(rng);
    std::vector<float> nwf(k), ref((size_t)nb * out_rows);
    for (uint32_t i = 0; i < k; i++) nwf[i] = ((float *)nw.cpu)[i] = 1.0f + 0.2f * nd(rng);
    for (uint32_t i = 0; i < nb * out_rows; i++) yf[i] = nd(rng);
    for (uint32_t b = 0; b < nb; b++) {
        std::vector<float> xin(xf + (size_t)b * k, xf + (size_t)(b + 1) * k);
        if (norm) rms_norm(xin.data(), nwf.data(), (int)k, p.eps, xin.data());
        std::vector<float> dots(rows);
        for (uint32_t r = 0; r < rows; r++) {
            double acc = 0;
            for (uint32_t i = 0; i < k; i++) {
                uint64_t g = (uint64_t)r * groups + i / 64;
                uint32_t q = ((wq[((uint64_t)r * k + i) / 8] ^ 0x88888888u) >> (4 * (i % 8))) & 15;
                acc += ((double)from_bf16(s[2 * g]) * q + from_bf16(s[2 * g + 1])) * xin[i];
            }
            dots[r] = (float)acc;
        }
        for (uint32_t r = 0; r < out_rows; r++) {
            double g = dots[r];
            float yo = yf[(size_t)b * out_rows + r];
            ref[(size_t)b * out_rows + r] =
                swiglu ? (float)(g / (1.0 + std::exp(-g)) * dots[r + out_rows]) : kind == kAdd ? yo + dots[r] : dots[r];
        }
    }
    const char *single[] = {"gemv_q4", "gemv_q4_add", "gemv_q4_norm", "gemv_q4_swiglu_norm"};
    const char *modes[] = {"_store", "_add", "_norm", "_swiglu_norm"};
    std::string name = nb == 1 ? single[kind] : "gemv_q4_batch" + std::to_string(nb) + modes[kind];
    uint32_t per_group = nb == 4 ? 4 : 8;
    gpu.begin();
    if (norm)
        gpu.dispatch(name.c_str(), (out_rows + per_group - 1) / per_group, 1, 64, {w.addr, sb.addr, x.addr, y.addr, nw.addr}, &p, sizeof(p));
    else
        gpu.dispatch(name.c_str(), (out_rows + per_group - 1) / per_group, 1, 64, {w.addr, sb.addr, x.addr, y.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    return max_rel_err(yf, ref);
}

enum GgMode { kGgNorm, kGgAdd, kGgEmbed };

struct GgType {
    DType t;
    const char *name;
    uint32_t bytes;
};

void set_f16(uint8_t *p, float v) {
    _Float16 h = (_Float16)v;
    memcpy(p, &h, 2);
}

double test_gemv_gg(Gpu &gpu, GgType ty, uint32_t rows, uint32_t k, GgMode mode) {
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    const uint64_t row_bytes = (uint64_t)(k / 256) * ty.bytes;
    GpuBuf w = gpu.alloc_buffer(rows * row_bytes), x = gpu.alloc_buffer((uint64_t)k * 2 * 4),
           y = gpu.alloc_buffer((uint64_t)std::max(rows, k) * 4), nw = gpu.alloc_buffer((uint64_t)k * 4),
           tokens = gpu.alloc_buffer(16);
    for (uint64_t i = 0; i < w.bytes; i++) w.cpu[i] = (uint8_t)(rng() & 0xff);
    for (uint64_t b = 0; b < rows * (uint64_t)(k / 256); b++) {
        uint8_t *blk = w.cpu + b * ty.bytes;
        float d = 0.002f + 0.01f * std::fabs(nd(rng));
        if (ty.t == DType::BF16) {
            for (int i = 0; i < 256; i++) ((uint16_t *)blk)[i] = to_bf16(0.05f * nd(rng));
        } else if (ty.t == DType::Q2_K) {
            set_f16(blk + 80, d);
            set_f16(blk + 82, d);
        } else if (ty.t == DType::Q4_K) {
            set_f16(blk, d);
            set_f16(blk + 2, d);
        } else if (ty.t == DType::Q8_0) {
            for (int ib = 0; ib < 8; ib++) set_f16(blk + 34 * ib, 0.002f + 0.01f * std::fabs(nd(rng)));
        } else if (ty.t == DType::IQ1_M) {
            _Float16 h = (_Float16)d;
            uint16_t s16;
            memcpy(&s16, &h, 2);
            for (int j = 0; j < 4; j++) {
                uint16_t *sc = (uint16_t *)(blk + 48 + 2 * j);
                *sc = (uint16_t)((*sc & 0x0fff) | (((s16 >> (4 * j)) & 0xf) << 12));
            }
        } else {
            set_f16(blk, d);
        }
    }
    Tensor t{"w", ty.t, {(int64_t)rows, (int64_t)k}, w.cpu, w.bytes};
    std::vector<float> wr((size_t)rows * k);
    for (uint32_t r = 0; r < rows; r++) dequant_row(t, r, wr.data() + (size_t)r * k);
    float *xf = (float *)x.cpu, *yf = (float *)y.cpu;
    for (uint32_t i = 0; i < 2 * k; i++) xf[i] = 2.0f * nd(rng);
    std::vector<float> xin(k), nwf(k);
    for (uint32_t i = 0; i < k; i++) nwf[i] = ((float *)nw.cpu)[i] = 1.0f + 0.2f * nd(rng);
    if (mode == kGgNorm) rms_norm(xf, nwf.data(), (int)k, 1e-6f, xin.data());
    for (uint32_t i = 0; i < k; i++) xin[i] = mode == kGgNorm ? xin[i] : xf[i];
    for (uint32_t i = 0; i < rows; i++) yf[i] = nd(rng);
    std::vector<float> ref(mode == kGgEmbed ? k : rows);
    const uint32_t token = rows / 2;
    ((uint32_t *)tokens.cpu)[2] = token;
    if (mode == kGgEmbed) std::copy(wr.begin() + (size_t)token * k, wr.begin() + (size_t)(token + 1) * k, ref.begin());
    for (uint32_t r = 0; mode != kGgEmbed && r < rows; r++) {
        double acc = 0;
        for (uint32_t i = 0; i < k; i++) acc += (double)wr[(size_t)r * k + i] * xin[i];
        ref[r] = (float)(mode == kGgNorm ? acc : yf[r] + acc);
    }
    struct {
        uint32_t rows, k;
        float eps;
    } p{rows, k, 1e-6f};
    struct {
        uint32_t k, slot;
    } ep{k, 2};
    std::string n = ty.name;
    gpu.begin();
    if (mode == kGgNorm) gpu.dispatch(("gemv_" + n + "_norm").c_str(), (rows + 7) / 8, 1, 64, {w.addr, x.addr, y.addr, nw.addr}, &p, sizeof(p));
    if (mode == kGgAdd) gpu.dispatch(("gemv_" + n + "_add").c_str(), (rows + 7) / 8, 1, 64, {w.addr, x.addr, y.addr}, &p, sizeof(p));
    if (mode == kGgEmbed)
        gpu.dispatch(("embed_" + n).c_str(), (k / 32 + 255) / 256, 1, 256, {w.addr, y.addr, tokens.addr}, &ep, sizeof(ep));
    gpu.end_and_wait();
    return max_rel_err(yf, ref);
}

const GgType kGgTypes[] = {
    {DType::Q8_0, "q8_0", 272},
    {DType::BF16, "bf16", 512},      {DType::Q2_K, "q2_k", 84},       {DType::Q4_K, "q4_k", 144},
    {DType::IQ1_M, "iq1_m", 56},     {DType::IQ2_XXS, "iq2_xxs", 66}, {DType::IQ2_XS, "iq2_xs", 74},
    {DType::IQ2_S, "iq2_s", 82},     {DType::IQ3_XXS, "iq3_xxs", 98}, {DType::IQ3_S, "iq3_s", 110},
    {DType::IQ4_XS, "iq4_xs", 136},
};

double test_swiglu(Gpu &gpu, uint32_t n) {
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 3.f);
    GpuBuf x = gpu.alloc_buffer((uint64_t)n * 2 * 4);
    float *xf = (float *)x.cpu;
    std::vector<float> ref(n);
    for (uint32_t i = 0; i < 2 * n; i++) xf[i] = nd(rng);
    for (uint32_t i = 0; i < n; i++) ref[i] = silu(xf[i]) * xf[n + i];
    gpu.begin();
    gpu.dispatch("swiglu", (n + 255) / 256, 1, 256, {x.addr}, &n, sizeof(n));
    gpu.end_and_wait();
    return max_rel_err(xf, ref);
}

double test_mtp_prep(Gpu &gpu, uint32_t h) {
    std::mt19937 rng(19);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf e = gpu.alloc_buffer(h * 4), x = gpu.alloc_buffer(h * 4), xw = gpu.alloc_buffer(h * 4), en = gpu.alloc_buffer(h * 4),
           hn = gpu.alloc_buffer(h * 4), cat = gpu.alloc_buffer(2 * h * 4);
    std::vector<float> ef(h), xf(h), xwf(h), enf(h), hnf(h), ref(2 * h), tmp(h);
    for (uint32_t i = 0; i < h; i++) {
        ef[i] = ((float *)e.cpu)[i] = 0.05f * nd(rng);
        xf[i] = ((float *)x.cpu)[i] = 3.0f * nd(rng);
        xwf[i] = ((float *)xw.cpu)[i] = 1.0f + 0.2f * nd(rng);
        enf[i] = ((float *)en.cpu)[i] = 1.0f + 0.2f * nd(rng);
        hnf[i] = ((float *)hn.cpu)[i] = 1.0f + 0.2f * nd(rng);
    }
    rms_norm(ef.data(), enf.data(), (int)h, 1e-6f, ref.data());
    rms_norm(xf.data(), xwf.data(), (int)h, 1e-6f, tmp.data());
    rms_norm(tmp.data(), hnf.data(), (int)h, 1e-6f, ref.data() + h);
    struct {
        uint32_t h;
        float eps;
    } p{h, 1e-6f};
    gpu.begin();
    gpu.dispatch("mtp_prep", 1, 1, 1024, {e.addr, x.addr, xw.addr, en.addr, hn.addr, cat.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    return max_rel_err((const float *)cat.cpu, ref);
}

double test_gemm_q4(Gpu &gpu, uint32_t M, uint32_t N, uint32_t K, bool norm, bool add, bool exact) {
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> u32;
    const uint32_t G = K / 64;
    GpuBuf x = gpu.alloc_buffer((uint64_t)M * K * 4), nw = gpu.alloc_buffer((uint64_t)K * 4), a = gpu.alloc_buffer((uint64_t)M * K),
           as = gpu.alloc_buffer((uint64_t)M * G * 8), w = gpu.alloc_buffer((uint64_t)N * K / 2), sb = gpu.alloc_buffer((uint64_t)N * G * 4),
           y = gpu.alloc_buffer((uint64_t)M * N * 4);
    float *xf = (float *)x.cpu, *yf = (float *)y.cpu, *nf = (float *)nw.cpu;
    for (uint64_t i = 0; i < (uint64_t)M * K; i++) xf[i] = 2.0f * nd(rng);
    for (uint32_t i = 0; i < K; i++) nf[i] = 1.0f + 0.2f * nd(rng);
    uint32_t *wq = (uint32_t *)w.cpu;
    uint16_t *s = (uint16_t *)sb.cpu;
    for (uint64_t i = 0; i < (uint64_t)N * K / 8; i++) wq[i] = u32(rng);
    for (uint64_t i = 0; i < (uint64_t)N * G; i++) {
        s[2 * i] = to_bf16(0.02f * nd(rng));
        s[2 * i + 1] = to_bf16(0.1f * nd(rng));
    }
    for (uint64_t i = 0; i < (uint64_t)M * N; i++) yf[i] = nd(rng);
    std::vector<float> y0(yf, yf + (uint64_t)M * N);
    struct {
        uint32_t m, k;
        float eps;
        uint32_t norm, stride, swiglu, perm;
    } qp{M, K, 1e-6f, norm, K, 0, M > 16};
    struct {
        int32_t m, n, k, add;
    } gp{(int32_t)M, (int32_t)N, (int32_t)K, add};
    gpu.begin();
    gpu.dispatch("quant_act", M, 1, 256, {x.addr, nw.addr, a.addr, as.addr}, &qp, sizeof(qp));
    gpu.barrier();
    const uint32_t tm = M <= 16 ? 16 : 64;
    gpu.dispatch(tm == 16 ? "gemm_q4_16" : "gemm_q4", (N + 63) / 64, (M + tm - 1) / tm, 128, {a.addr, as.addr, w.addr, sb.addr, y.addr}, &gp,
                 sizeof(gp));
    gpu.end_and_wait();
    std::vector<float> ref((uint64_t)M * N), xin(K);
    const int8_t *aq = (const int8_t *)a.cpu;
    const float *asf = (const float *)as.cpu;
    for (uint32_t m = 0; m < M; m++) {
        if (exact) {
            for (uint32_t k = 0; k < K; k++) xin[k] = (float)aq[(uint64_t)m * K + (qp.perm ? (k & ~7u) + (k & 1 ? 4 : 0) + (k & 7) / 2 : k)] * asf[2 * ((uint64_t)m * G + k / 64)];
        } else {
            std::copy(xf + (uint64_t)m * K, xf + (uint64_t)(m + 1) * K, xin.begin());
            if (norm) rms_norm(xin.data(), nf, (int)K, 1e-6f, xin.data());
        }
        for (uint32_t n = 0; n < N; n++) {
            double acc = 0;
            for (uint32_t g = 0; g < G; g++) {
                double sc = from_bf16(s[2 * ((uint64_t)n * G + g)]), bi = from_bf16(s[2 * ((uint64_t)n * G + g) + 1]), sq = 0, sx = 0;
                for (uint32_t k = g * 64; k < g * 64 + 64; k++) {
                    uint32_t q = ((wq[((uint64_t)n * K + k) / 8] ^ 0x88888888u) >> (4 * (k % 8))) & 15;
                    sq += (double)q * xin[k];
                    sx += xin[k];
                }
                acc += sc * sq + bi * (exact ? asf[2 * ((uint64_t)m * G + g) + 1] : sx);
            }
            ref[(uint64_t)m * N + n] = (float)acc + (add ? y0[(uint64_t)m * N + n] : 0.0f);
        }
    }
    return max_rel_err(yf, ref);
}

double test_moe(Gpu &gpu, bool mx) {
    const uint32_t E = 16, F = 96, Hd = 256, top = 8;
    std::mt19937 rng(37);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill_codes = [&](GpuBuf &b) {
        for (uint64_t i = 0; i < b.bytes; i++) b.cpu[i] = (uint8_t)(rng() & 0xff);
        if (mx)
            for (uint64_t i = 0; i < b.bytes; i++)
                if ((b.cpu[i] & 0x7f) == 0x7f) b.cpu[i] ^= 1;
    };
    auto fill_scales = [&](GpuBuf &b) {
        for (uint64_t i = 0; i < b.bytes; i++) b.cpu[i] = mx ? (uint8_t)(112 + rng() % 8) : (uint8_t)(0x30 + rng() % 0x18);
    };
    const uint64_t gu_wb = mx ? Hd : Hd / 2, gu_sb = mx ? Hd / 32 : Hd / 16, dn_wb = mx ? F : F / 2, dn_sb = mx ? F / 32 : F / 16;
    GpuBuf w13 = gpu.alloc_buffer((uint64_t)E * 2 * F * gu_wb), s13 = gpu.alloc_buffer((uint64_t)E * 2 * F * gu_sb),
           w2 = gpu.alloc_buffer((uint64_t)E * Hd * dn_wb), s2 = gpu.alloc_buffer((uint64_t)E * Hd * dn_sb), fac = gpu.alloc_buffer(E * 4),
           ids = gpu.alloc_buffer(top * 4), wts = gpu.alloc_buffer(top * 4), x = gpu.alloc_buffer(Hd * 4), act = gpu.alloc_buffer(top * F * 4),
           y = gpu.alloc_buffer(Hd * 4);
    fill_codes(w13);
    fill_codes(w2);
    fill_scales(s13);
    fill_scales(s2);
    std::vector<float> facf(E), wf(top), xf(Hd);
    for (uint32_t e = 0; e < E; e++) facf[e] = ((float *)fac.cpu)[e] = 0.01f * (1.0f + std::fabs(nd(rng)));
    const uint32_t pick[top] = {3, 15, 0, 7, 9, 12, 1, 5};
    for (uint32_t t = 0; t < top; t++) {
        ((uint32_t *)ids.cpu)[t] = pick[t];
        wf[t] = ((float *)wts.cpu)[t] = 0.5f + 0.1f * t;
    }
    for (uint32_t i = 0; i < Hd; i++) xf[i] = ((float *)x.cpu)[i] = nd(rng);
    Tensor t13{"w13", mx ? DType::F8_E4M3 : DType::U8, {E, 2 * F, (int64_t)gu_wb}, w13.cpu, w13.bytes},
        ts13{"s13", mx ? DType::U8 : DType::F8_E4M3, {E, 2 * F, (int64_t)gu_sb}, s13.cpu, s13.bytes},
        t2{"w2", mx ? DType::F8_E4M3 : DType::U8, {E, Hd, (int64_t)dn_wb}, w2.cpu, w2.bytes},
        ts2{"s2", mx ? DType::U8 : DType::F8_E4M3, {E, Hd, (int64_t)dn_sb}, s2.cpu, s2.bytes};
    std::vector<float> ref_act((size_t)top * F), ref_y(Hd, 0.0f), row(std::max(Hd, F));
    auto softcap = [](float v, float c) { return std::tanh(v / c) * c; };
    for (uint32_t t = 0; t < top; t++) {
        const uint32_t e = pick[t];
        for (uint32_t j = 0; j < F; j++) {
            double g = 0, u = 0;
            dequant_expert_row(t13, ts13, mx ? nullptr : facf.data(), (int64_t)e * 2 * F + 2 * j, row.data());
            for (uint32_t i = 0; i < Hd; i++) g += (double)row[i] * xf[i];
            dequant_expert_row(t13, ts13, mx ? nullptr : facf.data(), (int64_t)e * 2 * F + 2 * j + 1, row.data());
            for (uint32_t i = 0; i < Hd; i++) u += (double)row[i] * xf[i];
            ref_act[(size_t)t * F + j] = softcap((float)g, 4.0f) / (1.0f + std::exp(-(float)g)) * softcap((float)u, 25.0f);
        }
    }
    for (uint32_t r = 0; r < Hd; r++) {
        double acc = 0;
        for (uint32_t t = 0; t < top; t++) {
            dequant_expert_row(t2, ts2, mx ? nullptr : facf.data(), (int64_t)pick[t] * Hd + r, row.data());
            double d = 0;
            for (uint32_t i = 0; i < F; i++) d += (double)row[i] * ref_act[(size_t)t * F + i];
            acc += wf[t] * d;
        }
        ref_y[r] = (float)acc;
    }
    struct {
        uint32_t rows, k, top_k, expert_rows;
        float gate_cap, up_cap;
        uint32_t mx, conv;
        float conv_scale;
    } pg{F, Hd, top, 2 * F, 4.0f, 25.0f, mx, 0, 0}, pd{Hd, F, top, Hd, 4.0f, 25.0f, mx, 0, 0};
    gpu.begin();
    gpu.dispatch("moe_gate_up", (F + 3) / 4, top, 64, {w13.addr, s13.addr, fac.addr, ids.addr, x.addr, act.addr}, &pg, sizeof(pg));
    gpu.barrier();
    gpu.dispatch("moe_down", (Hd + 7) / 8, 1, 64, {w2.addr, s2.addr, fac.addr, ids.addr, wts.addr, act.addr, y.addr, y.addr, y.addr}, &pd, sizeof(pd));
    gpu.end_and_wait();
    return std::max(max_rel_err((const float *)act.cpu, ref_act), max_rel_err((const float *)y.cpu, ref_y));
}

double test_moe_route(Gpu &gpu) {
    const uint32_t E = 128, K = 64, top = 8;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf router = gpu.alloc_buffer(E * K * 4), bias = gpu.alloc_buffer(E * 4), x = gpu.alloc_buffer(K * 4), scores = gpu.alloc_buffer(E * 4),
           counter = gpu.alloc_buffer(4), ids = gpu.alloc_buffer(2 * top * 4), wts = gpu.alloc_buffer(2 * top * 4);
    float *r = (float *)router.cpu, *b = (float *)bias.cpu, *xv = (float *)x.cpu;
    for (uint32_t i = 0; i < K; i++) xv[i] = nd(rng);
    for (uint32_t e = 0; e < E; e++) {
        for (uint32_t i = 0; i < K; i++) r[e * K + i] = e % 16 == 9 ? r[(e - 8) * K + i] : 0.3f * nd(rng);
        b[e] = e % 16 == 9 ? b[e - 8] : e % 16 == 1 && e < 32 ? 1.0f : 0.05f * nd(rng);
    }
    std::vector<double> s(E), v(E);
    for (uint32_t e = 0; e < E; e++) {
        float d = 0;
        for (uint32_t i = 0; i < K; i++) d += r[e * K + i] * xv[i];
        s[e] = 1.0f / (1.0f + std::exp(-d));
    }
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int c) { return (float)s[a] + b[a] > (float)s[c] + b[c]; });
    bool tie_in_top = false;
    for (uint32_t t = 0; t + 1 < top; t++) tie_in_top = tie_in_top || ((float)s[order[t]] + b[order[t]] == (float)s[order[t + 1]] + b[order[t + 1]]);
    if (!tie_in_top) MINF_FAIL("moe_route test: no tie among the selected experts; change the seed");
    double wsum = 0;
    for (uint32_t t = 0; t < top; t++) wsum += s[order[t]];
    memset(counter.cpu, 0, 4);
    struct {
        uint32_t experts, k, top_k;
        float scale;
        uint32_t norm;
        float eps;
    } p{E, K, top, 8.0f, 0, 0};
    gpu.begin();
    for (uint32_t rep = 0; rep < 2; rep++) {
        gpu.dispatch("moe_route", E / 8, 1, 256, {router.addr, bias.addr, x.addr, scores.addr, counter.addr, ids.addr + rep * top * 4, wts.addr + rep * top * 4, x.addr, x.addr}, &p,
                     sizeof(p));
        gpu.barrier();
    }
    gpu.end_and_wait();
    double err = 0;
    for (uint32_t rep = 0; rep < 2; rep++)
        for (uint32_t t = 0; t < top; t++) {
            if (((uint32_t *)ids.cpu)[rep * top + t] != (uint32_t)order[t]) return 1.0;
            const double want = s[order[t]] / wsum * 8.0;
            err = std::max(err, std::fabs(((float *)wts.cpu)[rep * top + t] - want) / want);
        }
    return *(uint32_t *)counter.cpu == 0 ? err : 1.0;
}

double test_deltanet(Gpu &gpu, int steps, bool tiled, uint32_t nb = 1) {
    const int C = 10240, K = 4, Hk = 16, Hv = 48, Dk = 128, Dv = 128, P = 16480;
    struct {
        uint32_t channels, hk, hv, z_off, b_off, a_off, tiled;
        float eps;
        uint32_t nb, stride, write_y, sigmoid_gate;
    } p{(uint32_t)C, Hk, Hv, 10240, 16384, 16432, tiled, 1e-6f, nb, (uint32_t)P, 1, 0};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf proj = gpu.alloc_buffer((uint64_t)nb * P * 4), cw = gpu.alloc_buffer(C * K * 4), ssm_a = gpu.alloc_buffer(Hv * 4),
           dtb = gpu.alloc_buffer(Hv * 4), gw = gpu.alloc_buffer(Dv * 4), cs0 = gpu.alloc_buffer(3 * C * 4),
           cs1 = gpu.alloc_buffer(3 * C * 4), sstate = gpu.alloc_buffer((uint64_t)Hv * Dk * Dv * 4),
           y = gpu.alloc_buffer((uint64_t)nb * Hv * Dv * 4);
    std::vector<float> cwf(C * K), ssm_af(Hv), dtbf(Hv), gwf(Dv);
    auto fill = [&](GpuBuf &b, std::vector<float> &f, float mean, float sd) {
        for (size_t i = 0; i < f.size(); i++) f[i] = ((float *)b.cpu)[i] = mean + sd * nd(rng);
    };
    fill(cw, cwf, 0.f, 0.3f);
    fill(ssm_a, ssm_af, 0.5f, 1.f);
    for (int i = 0; i < Hv; i++) ssm_af[i] = ((float *)ssm_a.cpu)[i] = -std::exp(ssm_af[i]);
    fill(dtb, dtbf, 0.f, 1.f);
    fill(gw, gwf, 1.f, 0.1f);
    memset(cs0.cpu, 0, cs0.bytes);
    memset(cs1.cpu, 0x7f, cs1.bytes);
    memset(sstate.cpu, 0, sstate.bytes);
    std::vector<float> ref_cs(3 * C, 0.f), ref_ss((size_t)Hv * Dv * Dk, 0.f), ref_y((size_t)nb * Hv * Dv);
    DeltaNetDims dims{C, K, Hk, Hv, Dk, Dv, p.eps, tiled};
    double worst = 0;
    for (int st = 0; st < steps; st++) {
        float *pf = (float *)proj.cpu;
        for (uint32_t i = 0; i < nb * P; i++) pf[i] = nd(rng);
        for (uint32_t b = 0; b < nb; b++) {
            float *pb = pf + (size_t)b * P;
            deltanet_step(dims, pb, pb + 10240, pb + 16432, pb + 16384, cwf.data(), ssm_af.data(), dtbf.data(), gwf.data(),
                          ref_cs.data(), ref_ss.data(), ref_y.data() + (size_t)b * Hv * Dv);
        }
        const GpuBuf &cin = st % 2 ? cs1 : cs0, &cout = st % 2 ? cs0 : cs1;
        gpu.begin();
        gpu.dispatch("deltanet_fused", Hv, 1, 4 * Dv,
                     {proj.addr, cw.addr, cin.addr, cout.addr, ssm_a.addr, dtb.addr, gw.addr, sstate.addr, y.addr, sstate.addr}, &p,
                     sizeof(p));
        gpu.end_and_wait();
        worst = std::max(worst, max_rel_err((const float *)y.cpu, ref_y));
    }
    std::vector<float> st_t(ref_ss.size());
    const float *gs = (const float *)sstate.cpu;
    for (int h = 0; h < Hv; h++)
        for (int dv = 0; dv < Dv; dv++)
            for (int dk = 0; dk < Dk; dk++) st_t[((size_t)h * Dv + dv) * Dk + dk] = gs[((size_t)h * Dk + dk) * Dv + dv];
    return std::max(worst, max_rel_err(st_t.data(), ref_ss));
}

double test_attention(Gpu &gpu, int steps) {
    const int Hq = 24, Hkv = 4, D = 256, R = 64, IN = Hq * 2 * D + 2 * Hkv * D, MAXC = 512, CH = 256;
    struct {
        uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
        float eps, theta, scale;
        uint32_t stride, rows;
    } p{Hq, Hkv, R, 0, MAXC, MAXC / CH, 1e-6f, 1e7f, 1.0f / 16.0f, 0, 0};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    GpuBuf in = gpu.alloc_buffer(IN * 4), qn = gpu.alloc_buffer(D * 4), kn = gpu.alloc_buffer(D * 4),
           q = gpu.alloc_buffer(Hq * D * 4), kc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
           vc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
           part = gpu.alloc_buffer((uint64_t)Hq * (MAXC / CH) * (D + 2) * 4), out = gpu.alloc_buffer(Hq * D * 4);
    std::vector<float> qnf(D), knf(D), ref(Hq * D), rk, rv;
    for (int i = 0; i < D; i++) {
        qnf[i] = ((float *)qn.cpu)[i] = 1.0f + 0.2f * nd(rng);
        knf[i] = ((float *)kn.cpu)[i] = 1.0f + 0.2f * nd(rng);
    }
    AttnDims dims{Hq, Hkv, D, R, p.eps, p.theta};
    double worst = 0;
    for (int st = 0; st < steps; st++) {
        float *f = (float *)in.cpu;
        for (int i = 0; i < IN; i++) f[i] = 2.0f * nd(rng);
        attention_step(dims, f, qnf.data(), knf.data(), rk, rv, st, ref.data());
        p.pos = (uint32_t)st;
        uint32_t chunks = (uint32_t)(st + CH) / CH;
        gpu.begin();
        gpu.dispatch("attn_prep", Hq + Hkv, 1, D, {in.addr, qn.addr, kn.addr, q.addr, kc.addr, vc.addr}, &p, sizeof(p));
        gpu.barrier();
        gpu.dispatch("attn_partial", Hkv, chunks, 128, {q.addr, kc.addr, vc.addr, part.addr}, &p, sizeof(p));
        gpu.barrier();
        gpu.dispatch("attn_combine", Hq, 1, D, {part.addr, in.addr, out.addr}, &p, sizeof(p));
        gpu.end_and_wait();
        worst = std::max(worst, max_rel_err((const float *)out.cpu, ref));
    }
    return worst;
}

double test_attn_prefill(Gpu &gpu, int prior, uint32_t M) {
    const int Hq = 24, Hkv = 4, D = 256, R = 64, IN = Hq * 2 * D + 2 * Hkv * D, MAXC = 1024, CH = 256;
    struct {
        uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
        float eps, theta, scale;
        uint32_t stride, rows;
    } p{Hq, Hkv, R, 0, MAXC, MAXC / CH, 1e-6f, 1e7f, 1.0f / 16.0f, (uint32_t)IN, M};
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int T = prior + (int)M;
    GpuBuf in = gpu.alloc_buffer((uint64_t)T * IN * 4), qn = gpu.alloc_buffer(D * 4), kn = gpu.alloc_buffer(D * 4),
           q = gpu.alloc_buffer((uint64_t)M * Hq * D * 4), kc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2),
           vc = gpu.alloc_buffer((uint64_t)Hkv * MAXC * D * 2), out = gpu.alloc_buffer((uint64_t)M * Hq * D * 4);
    float *f = (float *)in.cpu;
    for (uint64_t i = 0; i < (uint64_t)T * IN; i++) f[i] = 2.0f * nd(rng);
    std::vector<float> qnf(D), knf(D), ref((size_t)M * Hq * D), rk, rv, tmp((size_t)Hq * D);
    for (int i = 0; i < D; i++) {
        qnf[i] = ((float *)qn.cpu)[i] = 1.0f + 0.2f * nd(rng);
        knf[i] = ((float *)kn.cpu)[i] = 1.0f + 0.2f * nd(rng);
    }
    AttnDims dims{Hq, Hkv, D, R, p.eps, p.theta};
    for (int t = 0; t < T; t++) {
        attention_step(dims, f + (size_t)t * IN, qnf.data(), knf.data(), rk, rv, t, tmp.data());
        if (t >= prior) std::copy(tmp.begin(), tmp.end(), ref.begin() + (size_t)(t - prior) * Hq * D);
    }
    gpu.begin();
    if (prior > 0) {
        p.pos = 0;
        gpu.dispatch("attn_prep", Hq + Hkv, (uint32_t)prior, D, {in.addr, qn.addr, kn.addr, q.addr, kc.addr, vc.addr}, &p, sizeof(p));
        gpu.barrier();
    }
    p.pos = (uint32_t)prior;
    gpu.dispatch("attn_prep", Hq + Hkv, M, D, {in.addr + (uint64_t)prior * IN * 4, qn.addr, kn.addr, q.addr, kc.addr, vc.addr}, &p,
                 sizeof(p));
    gpu.barrier();
    gpu.dispatch("attn_prefill", Hq, (M + 31) / 32, 128, {q.addr, kc.addr, vc.addr, in.addr + (uint64_t)prior * IN * 4, out.addr}, &p,
                 sizeof(p));
    gpu.end_and_wait();
    return max_rel_err((const float *)out.cpu, ref);
}

double test_topk(Gpu &gpu, uint32_t k, float presence, float repetition) {
    const uint32_t V = 248320, G = 128;
    struct {
        uint32_t vocab, k, groups, slot;
        float presence, repetition;
    } p{V, k, G, 3, presence, repetition};
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::uniform_int_distribution<uint32_t> pick(0, V - 1);
    GpuBuf logits = gpu.alloc_buffer(V * 4), seen = gpu.alloc_buffer(V), top = gpu.alloc_buffer(G * 32 * 8),
           tokens = gpu.alloc_buffer(16), seen2 = gpu.alloc_buffer(V);
    float *lf = (float *)logits.cpu;
    std::vector<float> ref(V);
    for (uint32_t i = 0; i < V; i++) ref[i] = lf[i] = std::round(nd(rng) * 8.0f) / 8.0f;
    memset(seen.cpu, 0, V);
    memset(seen2.cpu, 0, V);
    std::vector<uint32_t> top_ids(64);
    for (uint32_t i = 0; i < 64; i++) top_ids[i] = (uint32_t)(std::max_element(ref.begin(), ref.end()) - ref.begin()), ref[top_ids[i]] = -1e30f;
    for (uint32_t i = 0; i < V; i++) ref[i] = lf[i];
    for (uint32_t i = 0; i < 40; i++) seen.cpu[i % 2 ? top_ids[i] : pick(rng)] = 1;
    for (uint32_t i = 0; i < V; i++)
        if (seen.cpu[i]) {
            if (repetition != 1.0f) ref[i] = ref[i] > 0 ? ref[i] / repetition : ref[i] * repetition;
            ref[i] -= presence;
        }
    std::vector<uint32_t> order(V);
    for (uint32_t i = 0; i < V; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return ref[a] > ref[b] || (ref[a] == ref[b] && a < b); });
    gpu.begin();
    gpu.dispatch("topk_partial", G, 1, 128, {logits.addr, seen.addr, top.addr}, &p, sizeof(p));
    gpu.barrier();
    if (k == 1) gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen2.addr}, &p, sizeof(p));
    gpu.end_and_wait();
    std::vector<std::pair<float, uint32_t>> got;
    const float *t = (const float *)top.cpu;
    for (uint32_t i = 0; i < G * k; i++) {
        uint32_t id;
        memcpy(&id, &t[2 * i + 1], 4);
        if (id != 0xFFFFFFFFu) got.push_back({t[2 * i], id});
    }
    std::sort(got.begin(), got.end(), [](auto &a, auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    double bad = got.size() < k ? 1 : 0;
    for (uint32_t i = 0; i < k && !bad; i++) bad += got[i].second != order[i] || got[i].first != ref[order[i]];
    if (k == 1) bad += ((uint32_t *)tokens.cpu)[3] != order[0] || seen2.cpu[order[0]] != 1;
    return bad;
}

struct Case {
    const char *name;
    double tol;
    std::function<double(Gpu &)> run;
};

}

int main(int argc, char **argv) {
    Gpu gpu(minf_metallib());
    std::vector<Case> cases = {
        {"gemv_q4 16480x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 16480, 5120, kPlain); }},
        {"gemv_q4 5120x17408", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 17408, kPlain); }},
        {"gemv_q4 53x6144 (partial tile)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 6144, kPlain); }},
        {"gemv_q4 50x5184 (k lane tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 50, 5184, kPlain); }},
        {"gemv_q4 7x320 (short k)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 7, 320, kPlain); }},
        {"gemv_q4_add 5120x6144", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 6144, kAdd); }},
        {"gemv_q4_add 53x5184 (partial, tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kAdd); }},
        {"gemv_q4_norm 16480x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 16480, 5120, kNorm); }},
        {"gemv_q4_norm 53x5184 (partial, tail)", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kNorm); }},
        {"gemv_q4_swiglu_norm 34816x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 34816, 5120, kSwigluNorm); }},
        {"gemv_q4_swiglu_norm 106x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 106, 5184, kSwigluNorm); }},
        {"deltanet_fused x6 (double-buffered conv state)", 1e-5, [](Gpu &g) { return test_deltanet(g, 6, false); }},
        {"gemv_q4_batch2 store 53x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kPlain, 2); }},
        {"gemv_q4_batch3 add 53x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kAdd, 3); }},
        {"gemv_q4_batch4 norm 53x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 53, 5184, kNorm, 4); }},
        {"gemv_q4_batch5 swiglu_norm 106x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 106, 5184, kSwigluNorm, 5); }},
        {"gemv_q4_batch4 swiglu_norm 106x5184", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 106, 5184, kSwigluNorm, 4); }},
        {"gemv_q4_batch6 add 5120x6144", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 5120, 6144, kAdd, 6); }},
        {"gemv_q4_batch7 norm 37x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 37, 5120, kNorm, 7); }},
        {"gemv_q4_batch8 swiglu_norm 34816x5120", 1e-5, [](Gpu &g) { return test_gemv_q4(g, 34816, 5120, kSwigluNorm, 8); }},
        {"gemm_q4 exact 128x256x512", 1e-5, [](Gpu &g) { return test_gemm_q4(g, 128, 256, 512, false, false, true); }},
        {"gemm_q4 exact norm add 77x200x1024 (ragged)", 1e-5, [](Gpu &g) { return test_gemm_q4(g, 77, 200, 1024, true, true, true); }},
        {"gemm_q4 exact 50x130x576 (9 groups, plain act)", 1e-5, [](Gpu &g) { return test_gemm_q4(g, 50, 130, 576, false, false, true); }},
        {"gemm_q4_16 exact norm add 13x200x1024", 1e-5, [](Gpu &g) { return test_gemm_q4(g, 13, 200, 1024, true, true, true); }},
        {"gemm_q4 vs float act 96x320x5120 norm", 2e-2, [](Gpu &g) { return test_gemm_q4(g, 96, 320, 5120, true, false, false); }},
        {"moe NVFP4 gate_up+down, 8 of 16 experts", 1e-5, [](Gpu &g) { return test_moe(g, false); }},
        {"moe MXFP8 gate_up+down, 8 of 16 experts", 1e-5, [](Gpu &g) { return test_moe(g, true); }},
        {"moe_route 8 of 128 with ties, twice", 1e-6, [](Gpu &g) { return test_moe_route(g); }},
        {"swiglu 17408 (partial group)", 1e-6, [](Gpu &g) { return test_swiglu(g, 17408 + 77); }},
        {"mtp_prep 5120", 1e-5, [](Gpu &g) { return test_mtp_prep(g, 5120); }},
        {"mtp_prep 3000 (strided tail)", 1e-5, [](Gpu &g) { return test_mtp_prep(g, 3000); }},
        {"deltanet_fused 3 tokens/call x4", 1e-5, [](Gpu &g) { return test_deltanet(g, 4, false, 3); }},
        {"deltanet_fused 8 tokens/call x2 tiled", 1e-5, [](Gpu &g) { return test_deltanet(g, 2, true, 8); }},
        {"deltanet_fused 300 tokens/call x2 (prefill chunk)", 1e-5, [](Gpu &g) { return test_deltanet(g, 2, false, 300); }},
        {"deltanet_fused x6 tiled heads", 1e-5, [](Gpu &g) { return test_deltanet(g, 6, true); }},
        {"attention prep+partial+combine x300", 2e-3, [](Gpu &g) { return test_attention(g, 300); }},
        {"attn_prefill 37 rows from position 0", 2e-3, [](Gpu &g) { return test_attn_prefill(g, 0, 37); }},
        {"attn_prefill 300 rows after 290 cached", 2e-3, [](Gpu &g) { return test_attn_prefill(g, 290, 300); }},
        {"penalty+topk k=20 (ties, seen)", 0, [](Gpu &g) { return test_topk(g, 20, 1.5f, 1.1f); }},
        {"penalty+topk k=32 no penalty", 0, [](Gpu &g) { return test_topk(g, 32, 0.0f, 1.0f); }},
        {"penalty+topk+argmax k=1", 0, [](Gpu &g) { return test_topk(g, 1, 1.5f, 1.0f); }},
    };
    std::vector<std::string> gg_names;
    for (const GgType &t : kGgTypes)
        for (const char *m : {"norm 53x5120", "add 37x6144", "add 29x17408", "embed 9x5120"}) gg_names.push_back(std::string("gg ") + t.name + " " + m);
    size_t gi = 0;
    for (const GgType &t : kGgTypes) {
        cases.push_back({gg_names[gi++].c_str(), 1e-5, [t](Gpu &g) { return test_gemv_gg(g, t, 53, 5120, kGgNorm); }});
        cases.push_back({gg_names[gi++].c_str(), 1e-5, [t](Gpu &g) { return test_gemv_gg(g, t, 37, 6144, kGgAdd); }});
        cases.push_back({gg_names[gi++].c_str(), 1e-5, [t](Gpu &g) { return test_gemv_gg(g, t, 29, 17408, kGgAdd); }});
        cases.push_back({gg_names[gi++].c_str(), 0, [t](Gpu &g) { return test_gemv_gg(g, t, 9, 5120, kGgEmbed); }});
    }
    int fails = 0, ran = 0;
    for (const Case &c : cases) {
        if (argc > 1 && strstr(c.name, argv[1]) == nullptr) continue;
        double e = c.run(gpu);
        bool ok = e <= c.tol;
        fails += !ok;
        ran++;
        printf("%s %-28s max_rel_err=%.3g tol=%.1g\n", ok ? "OK  " : "FAIL", c.name, e, c.tol);
    }
    if (ran == 0) MINF_FAIL("no kernel test matches '%s'", argv[1]);
    return fails ? 1 : 0;
}
