#pragma once
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>

inline void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0;
    vDSP_svesq(x, 1, &ss, (vDSP_Length)n);
    float inv = 1.0f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x))); }

struct DeltaNetDims {
    int C, K, Hk, Hv, Dk, Dv;
    float eps;
    bool tiled, sigmoid_gate = false;
};

inline void deltanet_step(const DeltaNetDims &d, const float *qkv, const float *z, const float *a, const float *b,
                          const float *cw, const float *ssm_a, const float *dtb, const float *gw, float *conv_state,
                          float *ssm_state, float *y) {
    std::vector<float> conv((size_t)d.C);
    for (int ch = 0; ch < d.C; ch++) {
        float s = cw[(size_t)ch * d.K + (d.K - 1)] * qkv[ch];
        for (int k = 0; k < d.K - 1; k++) s += cw[(size_t)ch * d.K + k] * conv_state[(size_t)k * d.C + ch];
        conv[ch] = silu(s);
    }
    for (int k = 0; k + 1 < d.K - 1; k++)
        std::copy(conv_state + (size_t)(k + 1) * d.C, conv_state + (size_t)(k + 2) * d.C, conv_state + (size_t)k * d.C);
    std::copy(qkv, qkv + d.C, conv_state + (size_t)(d.K - 2) * d.C);
    float *q = conv.data(), *kk = conv.data() + d.Hk * d.Dk, *v = conv.data() + 2 * d.Hk * d.Dk;
    const float inv2 = 1.0f / (float)d.Dk, inv = 1.0f / std::sqrt((float)d.Dk), eps2 = 1e-6f * inv2;
    for (int hh = 0; hh < d.Hk; hh++) {
        rms_norm(q + hh * d.Dk, nullptr, d.Dk, eps2, q + hh * d.Dk);
        rms_norm(kk + hh * d.Dk, nullptr, d.Dk, eps2, kk + hh * d.Dk);
        for (int i = 0; i < d.Dk; i++) {
            q[hh * d.Dk + i] *= inv2;
            kk[hh * d.Dk + i] *= inv;
        }
    }
    for (int hv = 0; hv < d.Hv; hv++) {
        const int kv = d.tiled ? hv % d.Hk : hv / (d.Hv / d.Hk);
        const float *qh = q + kv * d.Dk, *kh = kk + kv * d.Dk, *vh = v + hv * d.Dv;
        float g = std::exp(ssm_a[hv] * softplus(a[hv] + dtb[hv])), beta = sigmoid(b[hv]);
        float *S = ssm_state + (size_t)hv * d.Dv * d.Dk;
        for (int i = 0; i < d.Dv * d.Dk; i++) S[i] *= g;
        for (int dv = 0; dv < d.Dv; dv++) {
            float mem = 0;
            for (int dk = 0; dk < d.Dk; dk++) mem += S[dv * d.Dk + dk] * kh[dk];
            float delta = (vh[dv] - mem) * beta, yy = 0;
            for (int dk = 0; dk < d.Dk; dk++) {
                S[dv * d.Dk + dk] += kh[dk] * delta;
                yy += S[dv * d.Dk + dk] * qh[dk];
            }
            y[(size_t)hv * d.Dv + dv] = yy;
        }
        rms_norm(y + hv * d.Dv, gw, d.Dv, d.eps, y + hv * d.Dv);
        for (int dv = 0; dv < d.Dv; dv++) {
            const float zz = z[(size_t)hv * d.Dv + dv];
            y[(size_t)hv * d.Dv + dv] *= d.sigmoid_gate ? sigmoid(zz) : silu(zz);
        }
    }
}

struct AttnDims {
    int Hq, Hkv, D, R;
    float eps, theta;
};

inline void attention_step(const AttnDims &d, const float *in, const float *qn_w, const float *kn_w,
                           std::vector<float> &kcache, std::vector<float> &vcache, int pos, float *out) {
    auto rope = [&](float *t) {
        for (int i = 0; i < d.R / 2; i++) {
            float f = (float)pos * std::pow(d.theta, -(float)(2 * i) / (float)d.R);
            float cs = std::cos(f), sn = std::sin(f), x1 = t[i], x2 = t[i + d.R / 2];
            t[i] = x1 * cs - x2 * sn;
            t[i + d.R / 2] = x1 * sn + x2 * cs;
        }
    };
    const float *qg = in, *kin = in + (size_t)d.Hq * 2 * d.D, *vin = kin + (size_t)d.Hkv * d.D;
    std::vector<float> q((size_t)d.Hq * d.D), k(kin, kin + (size_t)d.Hkv * d.D);
    for (int h = 0; h < d.Hq; h++) {
        rms_norm(qg + (size_t)h * 2 * d.D, qn_w, d.D, d.eps, q.data() + (size_t)h * d.D);
        rope(q.data() + (size_t)h * d.D);
    }
    for (int h = 0; h < d.Hkv; h++) {
        rms_norm(k.data() + h * d.D, kn_w, d.D, d.eps, k.data() + h * d.D);
        rope(k.data() + h * d.D);
    }
    const size_t row = (size_t)d.Hkv * d.D;
    kcache.resize((size_t)(pos + 1) * row);
    vcache.resize((size_t)(pos + 1) * row);
    std::copy(k.begin(), k.end(), kcache.begin() + (size_t)pos * row);
    std::copy(vin, vin + row, vcache.begin() + (size_t)pos * row);
    const int T = pos + 1;
    const float scale = 1.0f / std::sqrt((float)d.D);
    for (int h = 0; h < d.Hq; h++) {
        int kvh = h / (d.Hq / d.Hkv);
        std::vector<float> sc(T);
        float mx = -INFINITY;
        for (int t = 0; t < T; t++) {
            float s = 0;
            vDSP_dotpr(q.data() + (size_t)h * d.D, 1, kcache.data() + ((size_t)t * d.Hkv + kvh) * d.D, 1, &s, d.D);
            sc[t] = s * scale;
            mx = std::max(mx, sc[t]);
        }
        float sum = 0;
        for (int t = 0; t < T; t++) sum += sc[t] = std::exp(sc[t] - mx);
        float *o = out + (size_t)h * d.D;
        std::fill(o, o + d.D, 0.0f);
        for (int t = 0; t < T; t++) {
            const float *vv = vcache.data() + ((size_t)t * d.Hkv + kvh) * d.D, w = sc[t] / sum;
            for (int i = 0; i < d.D; i++) o[i] += w * vv[i];
        }
        const float *gate = qg + (size_t)h * 2 * d.D + d.D;
        for (int i = 0; i < d.D; i++) o[i] *= sigmoid(gate[i]);
    }
}
