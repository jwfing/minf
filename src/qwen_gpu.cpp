#include "qwen_gpu.h"

#include "log.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace {

const uint32_t kChunk = 256;
const uint32_t kTopGroups = 128;
const uint32_t kTopMax = 32;
const uint32_t kMaxSteps = 256;
const uint32_t kMaxBatch = 8, kHalfGemvMax = 5, kMaxVerify = 16;
const float kDraftExtend = 0.7f, kDraftMs = 3.45f;
// Attention cost per 1024 context tokens: one decode token, one batched verify (matmul2d path), one MTP draft step.
const float kAttnMsPerK = 0.31f, kVerifyAttnMsPerK = 0.5f, kMtpAttnMsPerK = 0.02f;
const uint32_t kPrefillMax = 1024;

struct QuantParams {
    uint32_t m, k;
    float eps;
    uint32_t norm, stride, swiglu, perm;
};

struct GemmParams {
    int32_t m, n, k, add;
};

struct GemvParams {
    uint32_t rows, k;
    float eps;
};

struct RmsRowsParams {
    uint32_t k;
    float eps;
    uint32_t norm;
};

struct DeltaNetParams {
    uint32_t channels, hk, hv, z_off, b_off, a_off, tiled;
    float eps;
    uint32_t nb, stride, write_y, sigmoid_gate;
};

struct AttnParams {
    uint32_t hq, hkv, rope_dims, pos, max_ctx, n_chunks;
    float eps, theta, scale;
    uint32_t stride, rows, group;
};

struct EmbedParams {
    uint32_t k, slot;
};

struct MtpPrepParams {
    uint32_t h;
    float eps;
};

struct SampleParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

struct DraftParams {
    uint32_t groups, k, slot;
    float temperature, top_p, min_p;
};

const float kAcceptPrior = 0.7f, kAcceptDecay = 0.95f;

}

QwenGpu::QwenGpu(const std::string &dir, uint32_t max_ctx_)
    : cfg(load_qwen_config(dir)), wf(load_weights(dir)), gpu(minf_metallib()), max_ctx(max_ctx_) {
    const QwenConfig &c = cfg;
    if (wf.format != "mtw") MINF_FAIL("qwen gpu: %s is not an mtw directory (run minf convert)", dir.c_str());
    std::string v_heads, q4;
    for (const auto &kv : wf.st_meta) {
        if (kv.first == "v_heads") v_heads = kv.second;
        if (kv.first == "q4") q4 = kv.second;
    }
    if (q4 != "xor8") MINF_FAIL("qwen gpu: %s stores 4-bit weights in an old layout (reconvert with minf convert)", dir.c_str());
    if (v_heads != "grouped" && v_heads != "tiled") MINF_FAIL("qwen gpu: %s has no v_heads layout (reconvert with minf convert)", dir.c_str());
    tiled = v_heads == "tiled";
    if (c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.head_dim != 256 || c.heads != 6 * c.kv_heads ||
        c.conv_kernel != 4 || c.lin_v_heads % c.lin_k_heads != 0 || max_ctx % kChunk != 0 || max_ctx == 0)
        MINF_FAIL("qwen gpu: unsupported dimensions (need 128-dim linear heads, 256-dim attention heads, 6 q heads per "
                 "kv head, conv kernel 4, max_ctx a multiple of %u)",
                 kChunk);
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("qwen gpu: missing tensor %s", n.c_str());
        return it->second;
    };
    auto mat = [&](const std::string &n, uint32_t off = 0) {
        QMat m;
        m.w = get(n + ".weight");
        m.off = off;
        m.rows = (uint32_t)m.w->shape[0];
        if (by.count(n + ".sb")) {
            m.sb = get(n + ".sb");
            m.k = (uint32_t)m.w->shape[1] * 8;
            m.type = "q4";
            return m;
        }
        m.k = (uint32_t)m.w->shape[1];
        m.type = dtype_name(m.w->dtype);
        std::transform(m.type.begin(), m.type.end(), m.type.begin(), ::tolower);
        static const char *kTypes[] = {"bf16", "q2_k", "q4_k", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"};
        if (std::find_if(std::begin(kTypes), std::end(kTypes), [&](const char *t) { return m.type == t; }) == std::end(kTypes) ||
            m.k % 256 != 0)
            MINF_FAIL("qwen gpu: %s has unsupported type %s or width %u", n.c_str(), m.type.c_str(), m.k);
        return m;
    };
    auto stage = [&](const std::vector<std::string> &names) {
        std::vector<QMat> v;
        uint32_t off = 0;
        for (const std::string &n : names) {
            v.push_back(mat(n, off));
            off += v.back().rows;
        }
        return v;
    };
    embed = mat("embed");
    lm_head = mat("lm_head");
    final_norm = get("final_norm");
    const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    layers.resize(c.layers);
    uint32_t max_proj = 0;
    for (int i = 0; i < c.layers; i++) {
        Layer &L = layers[i];
        std::string p = "l" + std::to_string(i) + ".";
        L.linear = (i + 1) % c.full_interval != 0;
        L.in_norm = get(p + "in_norm");
        L.post_norm = get(p + "post_norm");
        bool fused = by.count(p + "gate_up.weight");
        L.ffn_in = stage(fused ? std::vector<std::string>{p + "gate_up"} : std::vector<std::string>{p + "gate", p + "up"});
        L.down = mat(p + "down");
        if (L.linear) {
            L.proj_in = stage(fused ? std::vector<std::string>{p + "lin_in"}
                                    : std::vector<std::string>{p + "qkv", p + "z", p + "beta", p + "alpha"});
            L.proj_out = mat(p + "lin_out");
            L.conv = get(p + "conv");
            L.ssm_a = get(p + "ssm_a");
            L.dt_bias = get(p + "dt_bias");
            L.gnorm = get(p + "gnorm");
        } else {
            L.proj_in = stage(fused ? std::vector<std::string>{p + "attn_in"} : std::vector<std::string>{p + "q", p + "k", p + "v"});
            L.proj_out = mat(p + "attn_out");
            L.q_norm = get(p + "q_norm");
            L.k_norm = get(p + "k_norm");
        }
        uint32_t rows = L.proj_in.back().off + L.proj_in.back().rows;
        uint32_t want = L.linear ? lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + 2 * c.lin_v_heads)
                                 : (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim);
        if (rows != want) MINF_FAIL("qwen gpu: layer %d input projection has %u rows, expected %u", i, rows, want);
        if (L.ffn_in.back().off + L.ffn_in.back().rows != 2 * (uint32_t)c.ffn || L.down.k != (uint32_t)c.ffn)
            MINF_FAIL("qwen gpu: layer %d ffn shapes do not match config", i);
        max_proj = std::max(max_proj, rows);
    }
    has_mtp = by.count("mtp.fc.weight") != 0;
    if (has_mtp) {
        mtp_fc = mat("mtp.fc");
        mtp_enorm = get("mtp.enorm");
        mtp_hnorm = get("mtp.hnorm");
        mtp_norm = get("mtp.norm");
        mtp.in_norm = get("mtp.in_norm");
        mtp.post_norm = get("mtp.post_norm");
        mtp.ffn_in = stage({"mtp.gate_up"});
        mtp.down = mat("mtp.down");
        mtp.proj_in = stage({"mtp.attn_in"});
        mtp.proj_out = mat("mtp.attn_out");
        mtp.q_norm = get("mtp.q_norm");
        mtp.k_norm = get("mtp.k_norm");
        if (mtp_fc.k != 2 * (uint32_t)c.hidden || mtp_fc.rows != (uint32_t)c.hidden ||
            mtp.proj_in[0].rows != (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim))
            MINF_FAIL("qwen gpu: mtp shapes do not match config");
    }
    gpu.map_weights(wf, UINT64_MAX);
    const uint64_t H = (uint64_t)c.hidden;
    const uint64_t B = kMaxVerify;
    x = gpu.alloc_buffer(B * H * 4);
    proj = gpu.alloc_buffer(B * max_proj * 4);
    lin_y = gpu.alloc_buffer(B * c.lin_v_heads * c.lin_v_dim * 4);
    ffn = gpu.alloc_buffer(B * c.ffn * 2 * 4);
    q = gpu.alloc_buffer(B * c.heads * c.head_dim * 4);
    part = gpu.alloc_buffer(B * c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4);
    att = gpu.alloc_buffer(B * c.heads * c.head_dim * 4);
    logits = gpu.alloc_buffer(B * c.vocab * 4);
    tokens = gpu.alloc_buffer((2 * kPrefillMax + 1) * 4);
    const uint64_t S = kPrefillMax, kmax = std::max<uint64_t>(2 * H, (uint64_t)c.ffn);
    pf_x = gpu.alloc_buffer(S * H * 4);
    pf_a = gpu.alloc_buffer(S * kmax);
    pf_as = gpu.alloc_buffer(S * (kmax / 64) * 8);
    pf_proj = gpu.alloc_buffer(S * max_proj * 4);
    pf_y = gpu.alloc_buffer(S * std::max<uint64_t>((uint64_t)c.lin_v_heads * c.lin_v_dim, (uint64_t)c.heads * c.head_dim) * 4);
    pf_q = gpu.alloc_buffer(S * c.heads * c.head_dim * 4);
    pf_ffn = gpu.alloc_buffer(S * 2 * c.ffn * 4);
    seen = gpu.alloc_buffer((uint64_t)c.vocab);
    memset(seen.cpu, 0, seen.bytes);
    scratch_seen = gpu.alloc_buffer((uint64_t)c.vocab);
    top = gpu.alloc_buffer(B * kTopGroups * kTopMax * 8);
    lse = gpu.alloc_buffer(kTopGroups * 8);
    conf = gpu.alloc_buffer((uint64_t)kMaxSteps * 4);
    unif = gpu.alloc_buffer((uint64_t)kMaxSteps * 4);
    qdist = gpu.alloc_buffer((uint64_t)kMaxSteps * kTopMax * 8);
    if (has_mtp) {
        e = gpu.alloc_buffer(std::max<uint64_t>(B, S) * H * 4);
        cat = gpu.alloc_buffer(std::max<uint64_t>(B, S) * 2 * H * 4);
        mtp_x = gpu.alloc_buffer(B * H * 4);
        mtp_logits = gpu.alloc_buffer((uint64_t)c.vocab * 4);
        mtp.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        mtp.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
    }
    for (Layer &L : layers) {
        if (L.linear) {
            for (GpuBuf &b : L.conv_state) {
                b = gpu.alloc_buffer((uint64_t)(c.conv_kernel - 1) * lin_c * 4);
                memset(b.cpu, 0, b.bytes);
            }
            for (GpuBuf &b : L.ssm) {
                b = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * 4);
                memset(b.cpu, 0, b.bytes);
            }
            L.hist = gpu.alloc_buffer(B * (L.proj_in.back().off + L.proj_in.back().rows) * 4);
        } else {
            L.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
            L.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        }
    }
    top_out.reserve((size_t)kTopGroups * kTopMax);
    greedy_out.reserve(kMaxSteps);
    gpu.check_budget("qwen gpu");
    tensor = gpu.device.tensor && gpu.has_pipeline("gemm_q4");
    if (!tensor) MINF_LOG("qwen gpu: matmul2d kernels unavailable, prefill uses batched GEMV in blocks of %u (slower)", kMaxBatch);
    MINF_LOG("qwen gpu: %d layers, max_ctx %u, mtp %s", c.layers, max_ctx, has_mtp ? "yes" : "no");
}

void QwenGpu::reset() {
    pos = 0;
    memset(seen.cpu, 0, seen.bytes);
    for (Layer &L : layers) {
        L.cur = 0;
        if (!L.linear) continue;
        for (GpuBuf &cb : L.conv_state) memset(cb.cpu, 0, cb.bytes);
        for (GpuBuf &sb : L.ssm) memset(sb.cpu, 0, sb.bytes);
    }
}

void QwenGpu::warmup() {
    const auto t0 = std::chrono::steady_clock::now();
    forward(0, nullptr, has_mtp ? 0 : -1);
    reset();
    MINF_LOG("qwen gpu: warmup forward %.0f ms", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
}

void QwenGpu::mark_seen(int32_t token) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", token);
    seen.cpu[token] = 1;
}

void QwenGpu::gemv(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm) {
    std::string kernel = "gemv_" + m.type + (*mode ? std::string("_") + mode : "");
    bool swiglu_norm = !strcmp(mode, "swiglu_norm");
    GemvParams p{swiglu_norm ? m.rows / 2 : m.rows, m.k, cfg.eps};
    uint32_t groups = (p.rows + 7) / 8;
    if (m.sb) {
        if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out, gpu.addr(*norm)}, &p, sizeof(p));
        else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
    } else {
        uint64_t y = out + (uint64_t)m.off * 4;
        if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), in, y, gpu.addr(*norm)}, &p, sizeof(p));
        else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), in, y}, &p, sizeof(p));
    }
}

void QwenGpu::encode_embed(uint32_t slot, uint64_t out) {
    const uint32_t H = (uint32_t)cfg.hidden;
    EmbedParams ep{H, slot};
    if (embed.sb)
        gpu.dispatch("embed_q4", (H / 8 + 255) / 256, 1, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), out, tokens.addr}, &ep,
                     sizeof(ep));
    else
        gpu.dispatch(("embed_" + embed.type).c_str(), (H / 32 + 255) / 256, 1, 256, {gpu.addr(*embed.w), out, tokens.addr}, &ep,
                     sizeof(ep));
    gpu.barrier();
}

void QwenGpu::gemv_batch(const char *mode, const QMat &m, uint64_t in, uint64_t out, const Tensor *norm, uint32_t nb) {
    if (nb == 1) return gemv(mode, m, in, out, norm);
    if (!m.sb) MINF_FAIL("qwen gpu: batched forward needs the MLX 4-bit model (%s is %s)", m.w->name.c_str(), m.type.c_str());
    const bool swiglu = !strcmp(mode, "swiglu_norm"), half_gemv = nb >= 3 && nb <= kHalfGemvMax;
    if (half_gemv || (tensor && nb > kHalfGemvMax)) {
        if (m.k % 64) MINF_FAIL("qwen gpu: batched forward needs k divisible by 64 (%s has %u)", m.w->name.c_str(), m.k);
        RmsRowsParams rp{m.k, cfg.eps, norm != nullptr};
        gpu.dispatch("half_rows", nb, 1, 256, {in, norm ? gpu.addr(*norm) : in, pf_a.addr}, &rp, sizeof(rp));
        gpu.barrier();
        const uint64_t a = pf_a.addr;
        GemmParams vp{(int32_t)nb, (int32_t)m.rows, (int32_t)m.k, !strcmp(mode, "add")};
        if (half_gemv) {
            const std::string kn = "gemv_h4b" + std::to_string(nb) + (swiglu ? "_swiglu" : !strcmp(mode, "add") ? "_add" : "_store");
            const uint32_t per = (swiglu ? 4 : 8) / (nb > 4 ? 2 : 1), rows = swiglu ? m.rows / 2 : m.rows;
            gpu.dispatch(kn.c_str(), (rows + per - 1) / per, 1, 64, {a, gpu.addr(*m.w), gpu.addr(*m.sb), out}, &vp, sizeof(vp));
            return;
        }
        gpu.dispatch("verify_h4", (m.rows + 31) / 32, 1, 128, {a, gpu.addr(*m.w), gpu.addr(*m.sb), swiglu ? pf_ffn.addr : out}, &vp, sizeof(vp));
        if (!swiglu) return;
        gpu.barrier();
        const uint32_t n = m.rows / 2;
        gpu.dispatch("swiglu_rows", (n + 255) / 256, nb, 256, {pf_ffn.addr, out}, &n, sizeof(n));
        return;
    }
    std::string kernel = std::string(nb == 2 ? "gemv_q4b" : "gemv_q4_batch") + std::to_string(nb) + "_" + (*mode ? mode : "store");
    GemvParams p{swiglu ? m.rows / 2 : m.rows, m.k, cfg.eps};
    uint32_t per_group = nb == 2 && swiglu ? 4 : 8, groups = (p.rows + per_group - 1) / per_group;
    if (norm) gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out, gpu.addr(*norm)}, &p, sizeof(p));
    else gpu.dispatch(kernel.c_str(), groups, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
}

void QwenGpu::encode_deltanet(Layer &L, uint64_t pa, uint32_t nb, bool write_y) {
    const QwenConfig &c = cfg;
    const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    const uint32_t stride = L.proj_in.back().off + L.proj_in.back().rows;
    DeltaNetParams dp{lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c,
                      lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim),
                      lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + c.lin_v_heads), tiled, c.eps, nb, stride, write_y, 0};
    const uint32_t in = 1 - L.cur, out = L.cur;
    gpu.dispatch("deltanet_fused", c.lin_v_heads, 1, 4 * c.lin_v_dim,
                 {pa, gpu.addr(*L.conv), L.conv_state[in].addr, L.conv_state[out].addr, gpu.addr(*L.ssm_a), gpu.addr(*L.dt_bias),
                  gpu.addr(*L.gnorm), L.ssm[in].addr, lin_y.addr, L.ssm[out].addr},
                 &dp, sizeof(dp));
}

void QwenGpu::encode_layer(Layer &L, uint64_t xa, uint32_t p, uint32_t nb) {
    const QwenConfig &c = cfg;
    const uint32_t stride = L.proj_in.back().off + L.proj_in.back().rows;
    if (nb > 1 && L.proj_in.size() != 1) MINF_FAIL("qwen gpu: batched forward needs fused input projections");
    const uint64_t pa = L.linear && nb > 1 ? L.hist.addr : proj.addr;
    for (const QMat &m : L.proj_in) gemv_batch("norm", m, xa, pa, L.in_norm, nb);
    gpu.barrier();
    if (L.linear) {
        L.cur ^= 1;
        encode_deltanet(L, pa, nb, true);
        gpu.barrier();
        gemv_batch("add", L.proj_out, lin_y.addr, xa, nullptr, nb);
    } else {
        const uint64_t qs = (uint64_t)c.heads * c.head_dim * 4, ps = (uint64_t)c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4;
        const bool mm = tensor && nb > 1;
        AttnParams pp{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p, max_ctx, max_ctx / kChunk, c.eps,
                      c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), stride, nb, mm ? nb : 0};
        gpu.dispatch("attn_prep", c.heads + c.kv_heads, nb, c.head_dim,
                     {proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr, L.kcache.addr, L.vcache.addr}, &pp, sizeof(pp));
        gpu.barrier();
        if (mm)
            gpu.dispatch("attn_partial_mm", c.kv_heads, (p + nb - 1 + kChunk) / kChunk * ((nb * 6 + 15) / 16), 128,
                         {q.addr, L.kcache.addr, L.vcache.addr, part.addr}, &pp, sizeof(pp));
        if (!mm)
            gpu.dispatch("attn_partial", c.kv_heads, (p + nb - 1 + kChunk) / kChunk * nb, 128, {q.addr, L.kcache.addr, L.vcache.addr, part.addr, 0}, &pp,
                         sizeof(pp));
        gpu.barrier();
        for (uint32_t b = 0; b < nb; b++) {
            AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p + b, max_ctx,
                          max_ctx / kChunk, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), 0, 0, 0};
            gpu.dispatch("attn_combine", c.heads, 1, c.head_dim,
                         {part.addr + b * ps, proj.addr + (uint64_t)b * stride * 4, att.addr + b * qs}, &ap, sizeof(ap));
        }
        gpu.barrier();
        gemv_batch("add", L.proj_out, att.addr, xa, nullptr, nb);
    }
    gpu.barrier();
    if (L.ffn_in.size() == 1) {
        gemv_batch("swiglu_norm", L.ffn_in[0], xa, ffn.addr, L.post_norm, nb);
        gpu.barrier();
    } else {
        if (nb > 1) MINF_FAIL("qwen gpu: batched forward needs a fused gate/up matrix");
        for (const QMat &m : L.ffn_in) gemv("norm", m, xa, ffn.addr, L.post_norm);
        gpu.barrier();
        uint32_t n = (uint32_t)c.ffn;
        gpu.dispatch("swiglu", (n + 255) / 256, 1, 256, {ffn.addr}, &n, sizeof(n));
        gpu.barrier();
    }
    gemv_batch("add", L.down, ffn.addr, xa, nullptr, nb);
    gpu.barrier();
}

void QwenGpu::encode_step(uint32_t slot, std::vector<float> *layer_out) {
    if (pos >= max_ctx) MINF_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    last_base = pos;
    last_nb = 1;
    encode_embed(slot, x.addr);
    for (Layer &L : layers) {
        encode_layer(L, x.addr, pos, 1);
        if (layer_out) {
            gpu.end_and_wait();
            layer_out->insert(layer_out->end(), (const float *)x.cpu, (const float *)x.cpu + cfg.hidden);
            gpu.begin();
        }
    }
    gemv("norm", lm_head, x.addr, logits.addr, final_norm);
    gpu.barrier();
    pos++;
}

void QwenGpu::encode_mtp(uint32_t slot, uint32_t p, uint32_t nb, uint64_t src, const Tensor *src_norm, bool draft) {
    if (p + nb > max_ctx) MINF_FAIL("qwen gpu: mtp context full (%u tokens)", max_ctx);
    const uint64_t H = (uint64_t)cfg.hidden;
    MtpPrepParams mp{(uint32_t)H, cfg.eps};
    for (uint32_t b = 0; b < nb; b++) encode_embed(slot + b, e.addr + b * H * 4);
    for (uint32_t b = 0; b < nb; b++)
        gpu.dispatch("mtp_prep", 1, 1, 1024,
                     {e.addr + b * H * 4, src + b * H * 4, gpu.addr(*src_norm), gpu.addr(*mtp_enorm), gpu.addr(*mtp_hnorm),
                      cat.addr + b * 2 * H * 4},
                     &mp, sizeof(mp));
    gpu.barrier();
    gemv_batch("", mtp_fc, cat.addr, mtp_x.addr, nullptr, nb);
    gpu.barrier();
    encode_layer(mtp, mtp_x.addr, p, nb);
    if (!draft) return;
    gemv("norm", lm_head, mtp_x.addr + (nb - 1) * H * 4, mtp_logits.addr, mtp_norm);
    gpu.barrier();
    SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, slot + nb, 0.0f, 1.0f};
    if (draft_sample) {
        encode_top(mtp_logits.addr, (uint32_t)draft_params.top_k, 0.0f, 1.0f);
        const DraftParams dp{kTopGroups, (uint32_t)draft_params.top_k, slot + nb, draft_params.temperature, draft_params.top_p, draft_params.min_p};
        gpu.dispatch("sample_draft", 1, 1, 32, {top.addr, tokens.addr, unif.addr, qdist.addr}, &dp, sizeof(dp));
    } else {
        encode_top(mtp_logits.addr, 1, 0.0f, 1.0f);
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, scratch_seen.addr}, &sp, sizeof(sp));
    }
    gpu.dispatch("lse_partial", kTopGroups, 1, 128, {mtp_logits.addr, lse.addr}, &sp, sizeof(sp));
    gpu.barrier();
    gpu.dispatch("conf_final", 1, 1, 32, {lse.addr, mtp_logits.addr, tokens.addr, conf.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

void QwenGpu::encode_top(uint64_t logits_addr, uint32_t k, float presence, float repetition) {
    SampleParams sp{(uint32_t)cfg.vocab, k, kTopGroups, 0, presence, repetition};
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits_addr, seen.addr, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

const float *QwenGpu::forward(int32_t token, std::vector<float> *layer_out, int32_t next) {
    if (token < 0 || token >= cfg.vocab || next >= cfg.vocab) MINF_FAIL("qwen gpu: token %d or %d out of range", token, next);
    if (next >= 0 && !has_mtp) MINF_FAIL("qwen gpu: next token given but the model has no mtp weights");
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, layer_out);
    if (next >= 0) {
        ((uint32_t *)tokens.cpu)[1] = (uint32_t)next;
        encode_mtp(1, pos - 1, 1, x.addr, final_norm, false);
    }
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

const std::vector<Candidate> &QwenGpu::forward_top(int32_t token, uint32_t k, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", token);
    if (k == 0 || k > kTopMax) MINF_FAIL("qwen gpu: top-k %u outside 1..%u", k, kTopMax);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(logits.addr, k, presence, repetition);
    gpu.end_and_wait();
    std::vector<Candidate> &c = top_out;
    c.clear();
    const float *t = (const float *)top.cpu;
    for (uint32_t i = 0; i < kTopGroups * k; i++) {
        uint32_t id;
        memcpy(&id, &t[2 * i + 1], 4);
        if (id != 0xFFFFFFFFu) c.push_back({(int32_t)id, t[2 * i]});
    }
    std::sort(c.begin(), c.end(), [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); });
    c.resize(std::min<size_t>(k, c.size()));
    return c;
}

const std::vector<int32_t> &QwenGpu::greedy(int32_t token, uint32_t n, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", token);
    if (n == 0 || n > kMaxSteps) MINF_FAIL("qwen gpu: greedy steps %u outside 1..%u", n, kMaxSteps);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    for (uint32_t s = 0; s < n; s++) {
        encode_step(s, nullptr);
        encode_top(logits.addr, 1, presence, repetition);
        SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, s + 1, presence, repetition};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
        gpu.barrier();
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 1 + n);
    return greedy_out;
}

const std::vector<int32_t> &QwenGpu::greedy_draft(int32_t token, uint32_t k) {
    if (!has_mtp) MINF_FAIL("qwen gpu: model has no mtp weights (convert with the MTP directory)");
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", token);
    if (k == 0 || k + 1 > kMaxBatch) MINF_FAIL("qwen gpu: draft length %u outside 1..%u", k, kMaxBatch - 1);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(logits.addr, 1, 0.0f, 1.0f);
    SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, 1, 0.0f, 1.0f};
    gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
    gpu.barrier();
    for (uint32_t j = 0; j < k; j++) encode_mtp(1 + j, pos - 1 + j, 1, j ? mtp_x.addr : x.addr, j ? mtp_norm : final_norm, true);
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 2 + k);
    return greedy_out;
}

void QwenGpu::adapt_drafts(uint32_t n, uint32_t kmax) {
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    const float *cf = (const float *)conf.cpu;
    static const float tv_mm[7] = {60, 59, 61, 68, 88, 90, 91}, tv_gemv[7] = {60, 59, 61, 68, 148, 197, 235};
    const float *tv = tensor ? tv_mm : tv_gemv, kctx = (float)chain_p0 / 1024.0f, draft_ms = kDraftMs + kMtpAttnMsPerK * kctx;
    auto verify_ms = [&](uint32_t i) { return tv[i] + kctx * (tensor ? kVerifyAttnMsPerK : kAttnMsPerK * (float)(i + 2)); };
    float e = 1.0f, best = 0.0f, p = 1.0f;
    uint32_t r = 1;
    if (draft_sample) {
        // Sampled drafts: the same acceptance rate at every position; draft exactly as many as the cost model verifies.
        const float alpha = (acc_s + 2.0f * kAcceptPrior) / (acc_s + acc_f + 2.0f);
        for (uint32_t i = 0; i < kmax && i < 7; i++) {
            p *= alpha;
            e += p;
            const float v = e / (draft_ms * (float)std::max(i + 1, n) + verify_ms(i));
            if (v > best) best = v, r = i + 1;
        }
        if (r > n) {
            fill_uniforms();
            gpu.begin();
            for (uint32_t j = n; j < r; j++) encode_mtp(chain_s0 + j, chain_p0 + j, 1, mtp_x.addr, mtp_norm, true);
            gpu.end_and_wait();
        }
    } else {
        for (uint32_t i = 0; i < n; i++) p *= cf[chain_s0 + 1 + i];
        if (n < kmax && p >= kDraftExtend) {
            gpu.begin();
            for (uint32_t j = n; j < kmax; j++) encode_mtp(chain_s0 + j, chain_p0 + j, 1, mtp_x.addr, mtp_norm, true);
            gpu.end_and_wait();
            n = kmax;
        }
        p = 1.0f;
        for (uint32_t i = 0; i < n && i < 7; i++) {
            p *= cf[chain_s0 + 1 + i];
            e += p;
            const float v = e / (draft_ms * (float)n + verify_ms(i));
            if (v > best) best = v, r = i + 1;
        }
    }
    spec.drafts.assign(t + chain_s0 + 1, t + chain_s0 + 1 + r);
    spec.q.clear();
    for (uint32_t i = 0; i < r && draft_sample; i++) {
        const float *qd = (const float *)qdist.cpu + (uint64_t)(chain_s0 + 1 + i) * kTopMax * 2;
        std::vector<Candidate> c;
        for (uint32_t j = 0; j < kTopMax && qd[2 * j] > 0; j++) {
            uint32_t id;
            memcpy(&id, &qd[2 * j + 1], 4);
            c.push_back({(int32_t)id, qd[2 * j]});
        }
        spec.q.push_back(std::move(c));
    }
}

bool QwenGpu::set_draft_sampling(const SamplerParams *sp) {
    draft_sample = sp && sp->temperature > 0 && sp->top_k > 0 && sp->top_k <= (int)kTopMax;
    if (!draft_sample) return false;
    draft_params = *sp;
    draft_rng.seed(sp->seed ^ 0x9e3779b97f4a7c15ull);
    acc_s = acc_f = 0.0f;
    return true;
}

void QwenGpu::note_acceptance(uint32_t accepted, uint32_t drafted) {
    acc_s = acc_s * kAcceptDecay + (float)accepted;
    acc_f = acc_f * kAcceptDecay + (accepted < drafted ? 1.0f : 0.0f);
}

void QwenGpu::fill_uniforms() {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float *f = (float *)unif.cpu;
    for (uint32_t i = 0; i < kMaxSteps; i++) f[i] = u(draft_rng);
}

void QwenGpu::encode_rollback(uint32_t a) {
    if (a >= last_nb) MINF_FAIL("qwen gpu: rollback to %u tokens after a forward of %u", a + 1, last_nb);
    if (a + 1 < last_nb)
        for (Layer &L : layers)
            if (L.linear) encode_deltanet(L, L.hist.addr, a + 1, false);
    gpu.barrier();
    pos = last_base + a + 1;
}

void QwenGpu::set_capture(const std::vector<int32_t> &ids) {
    for (int32_t i : ids)
        if (i < 0 || i >= cfg.layers) MINF_FAIL("qwen gpu: capture layer %d outside 0..%d", i, cfg.layers - 1);
    cap_layers = ids;
    cap = gpu.alloc_buffer((uint64_t)kPrefillMax * ids.size() * cfg.hidden * 4);
}

void QwenGpu::encode_capture(size_t layer, uint64_t src, uint32_t rows) {
    for (size_t j = 0; j < cap_layers.size(); j++) {
        if (cap_layers[j] != (int32_t)layer) continue;
        const uint32_t p[3] = {(uint32_t)cfg.hidden, (uint32_t)(cap_layers.size() * cfg.hidden), (uint32_t)j};
        gpu.dispatch("spn_capture", (uint32_t)cfg.hidden / 256, rows, 256, {src, cap.addr}, p, sizeof(p));
        gpu.barrier();
    }
}

uint32_t QwenGpu::max_batch() const { return tensor ? kMaxVerify : kMaxBatch; }

void QwenGpu::encode_batch(const int32_t *toks, uint32_t nb) {
    if (nb == 0 || nb > max_batch()) MINF_FAIL("qwen gpu: batch of %u tokens outside 1..%u", nb, max_batch());
    if (pos + nb > max_ctx) MINF_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    for (uint32_t b = 0; b < nb; b++) {
        if (toks[b] < 0 || toks[b] >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", toks[b]);
        ((uint32_t *)tokens.cpu)[b] = (uint32_t)toks[b];
    }
    const uint64_t H = (uint64_t)cfg.hidden;
    last_base = pos;
    last_nb = nb;
    for (uint32_t b = 0; b < nb; b++) encode_embed(b, x.addr + b * H * 4);
    for (size_t i = 0; i < layers.size(); i++) {
        encode_layer(layers[i], x.addr, pos, nb);
        encode_capture(i, x.addr, nb);
    }
    gemv_batch("norm", lm_head, x.addr, logits.addr, final_norm, nb);
    gpu.barrier();
    pos += nb;
}

const float *QwenGpu::forward_batch(const int32_t *toks, uint32_t nb) {
    gpu.begin();
    encode_batch(toks, nb);
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

const std::vector<int32_t> &QwenGpu::verify(const int32_t *toks, uint32_t nb) {
    gpu.begin();
    encode_batch(toks, nb);
    const uint64_t V = (uint64_t)cfg.vocab, ts = (uint64_t)kTopGroups * kTopMax * 8;
    for (uint32_t b = 0; b < nb; b++) {
        SampleParams sp{(uint32_t)V, 1, kTopGroups, nb + b, 0.0f, 1.0f};
        gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr + b * V * 4, seen.addr, top.addr + b * ts}, &sp, sizeof(sp));
    }
    gpu.barrier();
    for (uint32_t b = 0; b < nb; b++) {
        SampleParams sp{(uint32_t)V, 1, kTopGroups, nb + b, 0.0f, 1.0f};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr + b * ts, tokens.addr, scratch_seen.addr}, &sp, sizeof(sp));
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + nb, t + 2 * nb);
    return greedy_out;
}

const QwenGpu::SpecResult &QwenGpu::spec_step(const std::vector<int32_t> &in, uint32_t kmax) {
    const uint32_t nb = (uint32_t)in.size();
    if (nb < 2 || nb > kMaxBatch) MINF_FAIL("qwen gpu: speculative step with %u tokens outside 2..%u", nb, kMaxBatch);
    std::vector<int32_t> out = verify(in.data(), nb);
    uint32_t a = 0;
    while (a + 1 < nb && in[a + 1] == out[a]) a++;
    std::vector<int32_t> emitted(in.begin() + 1, in.begin() + 1 + a);
    emitted.push_back(out[a]);
    return spec_commit(emitted, kmax);
}

const QwenGpu::SpecResult &QwenGpu::spec_commit(const std::vector<int32_t> &emitted, uint32_t kmax) {
    if (!has_mtp) MINF_FAIL("qwen gpu: speculative decoding needs mtp weights");
    const uint32_t a = (uint32_t)emitted.size() - 1, P = last_base, k = std::min(kmax, kDraftStage);
    if (emitted.empty() || a >= last_nb || k == 0 || kmax + 1 > kMaxBatch || a + kmax + 1 > kMaxSteps)
        MINF_FAIL("qwen gpu: commit of %zu tokens after a forward of %u tokens (k=%u)", emitted.size(), last_nb, kmax);
    if (draft_sample) fill_uniforms();
    gpu.begin();
    encode_rollback(a);
    uint32_t *t = (uint32_t *)tokens.cpu;
    for (uint32_t i = 0; i <= a; i++) {
        if (emitted[i] < 0 || emitted[i] >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", emitted[i]);
        t[i] = (uint32_t)emitted[i];
    }
    const uint64_t H = (uint64_t)cfg.hidden;
    encode_mtp(0, P, a + 1, x.addr, final_norm, true);
    for (uint32_t j = 1; j < k; j++) encode_mtp(a + j, P + a + j, 1, mtp_x.addr + (j == 1 ? a * H * 4 : 0), mtp_norm, true);
    gpu.end_and_wait();
    spec.emitted = emitted;
    chain_s0 = a, chain_p0 = P + a;
    adapt_drafts(k, kmax);
    return spec;
}

void QwenGpu::gemm(const QMat &m, uint64_t in, uint32_t in_stride, const Tensor *norm, bool swiglu, uint64_t out, bool add,
                   uint32_t rows) {
    if (!m.sb) MINF_FAIL("qwen gpu: prefill gemm needs MLX 4-bit weights (%s is %s)", m.w->name.c_str(), m.type.c_str());
    const uint32_t k = m.k;
    if (k % 64) MINF_FAIL("qwen gpu: prefill gemm needs k divisible by 64 (%s has %u)", m.w->name.c_str(), k);
    const uint32_t tm = rows <= 16 ? 16 : 64;
    QuantParams qp{rows, k, cfg.eps, norm != nullptr, in_stride, swiglu, tm == 64};
    gpu.dispatch("quant_act", rows, 1, 256, {in, norm ? gpu.addr(*norm) : in, pf_a.addr, pf_as.addr}, &qp, sizeof(qp));
    gpu.barrier();
    GemmParams gp{(int32_t)rows, (int32_t)m.rows, (int32_t)k, add};
    gpu.dispatch(tm == 16 ? "gemm_q4_16" : "gemm_q4", (m.rows + 63) / 64, (rows + tm - 1) / tm, 128,
                 {pf_a.addr, pf_as.addr, gpu.addr(*m.w), gpu.addr(*m.sb), out}, &gp, sizeof(gp));
    gpu.barrier();
}

void QwenGpu::encode_prefill_layer(Layer &L, uint64_t xa, uint32_t p, uint32_t rows) {
    const QwenConfig &c = cfg;
    const uint32_t H = (uint32_t)c.hidden, stride = L.proj_in[0].rows;
    gemm(L.proj_in[0], xa, H, L.in_norm, false, pf_proj.addr, false, rows);
    if (L.linear) {
        const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
        DeltaNetParams dp{lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c,
                          lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim),
                          lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + c.lin_v_heads), tiled, c.eps, rows, stride, 1, 0};
        L.cur ^= 1;
        const uint32_t in = 1 - L.cur, out = L.cur;
        gpu.dispatch("deltanet_fused", c.lin_v_heads, 1, 4 * c.lin_v_dim,
                     {pf_proj.addr, gpu.addr(*L.conv), L.conv_state[in].addr, L.conv_state[out].addr, gpu.addr(*L.ssm_a),
                      gpu.addr(*L.dt_bias), gpu.addr(*L.gnorm), L.ssm[in].addr, pf_y.addr, L.ssm[out].addr},
                     &dp, sizeof(dp));
        gpu.barrier();
        gemm(L.proj_out, pf_y.addr, (uint32_t)(c.lin_v_heads * c.lin_v_dim), nullptr, false, xa, true, rows);
    } else {
        AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p, max_ctx, max_ctx / kChunk, c.eps,
                      c.rope_theta, 1.0f / std::sqrt((float)c.head_dim), stride, rows, 0};
        gpu.dispatch("attn_prep", c.heads + c.kv_heads, rows, c.head_dim,
                     {pf_proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), pf_q.addr, L.kcache.addr, L.vcache.addr}, &ap, sizeof(ap));
        gpu.barrier();
        gpu.dispatch("attn_prefill", c.heads, (rows + 15) / 16, 128, {pf_q.addr, L.kcache.addr, L.vcache.addr, pf_proj.addr, pf_y.addr, 0}, &ap,
                     sizeof(ap));
        gpu.barrier();
        gemm(L.proj_out, pf_y.addr, (uint32_t)(c.heads * c.head_dim), nullptr, false, xa, true, rows);
    }
    gemm(L.ffn_in[0], xa, H, L.post_norm, false, pf_ffn.addr, false, rows);
    gemm(L.down, pf_ffn.addr, 2 * (uint32_t)c.ffn, nullptr, true, xa, true, rows);
}

void QwenGpu::prefill(const int32_t *toks, uint32_t n, const int32_t *next) {
    if (next && !has_mtp) MINF_FAIL("qwen gpu: next tokens given but the model has no mtp weights");
    if (pos + n > max_ctx) MINF_FAIL("qwen gpu: context full (%u tokens)", max_ctx);
    if (prefill_chunk == 0 || prefill_chunk > kPrefillMax) MINF_FAIL("qwen gpu: prefill chunk %u outside 1..%u", prefill_chunk, kPrefillMax);
    if (!embed.sb || layers[0].proj_in.size() != 1 || layers[0].ffn_in.size() != 1) {
        for (uint32_t i = 0; i < n; i++) forward(toks[i], nullptr, next ? next[i] : -1);
        return;
    }
    const uint64_t H = (uint64_t)cfg.hidden;
    const uint32_t step = tensor ? prefill_chunk : std::min(prefill_chunk, kMaxBatch);
    for (uint32_t s0 = 0; s0 < n; s0 += step) {
        const uint32_t rows = std::min(step, n - s0), P = pos;
        uint32_t *t = (uint32_t *)tokens.cpu;
        for (uint32_t i = 0; i < rows; i++) {
            if (toks[s0 + i] < 0 || toks[s0 + i] >= cfg.vocab) MINF_FAIL("qwen gpu: token %d out of range", toks[s0 + i]);
            if (next && (next[s0 + i] < 0 || next[s0 + i] >= cfg.vocab)) MINF_FAIL("qwen gpu: token %d out of range", next[s0 + i]);
            t[i] = (uint32_t)toks[s0 + i];
            t[kPrefillMax + i] = next ? (uint32_t)next[s0 + i] : 0;
        }
        if (!tensor) {
            for (uint32_t i = 0; i < rows; i++) t[rows + i] = t[kPrefillMax + i];
            gpu.begin();
            for (uint32_t b = 0; b < rows; b++) encode_embed(b, x.addr + b * H * 4);
            for (size_t i = 0; i < layers.size(); i++) {
                encode_layer(layers[i], x.addr, P, rows);
                encode_capture(i, x.addr, rows);
            }
            if (next) encode_mtp(rows, P, rows, x.addr, final_norm, false);
            if (on_prefill_chunk) on_prefill_chunk(P, rows);
            gpu.end_and_wait();
            pos = P + rows;
            continue;
        }
        EmbedParams ep{(uint32_t)H, 0};
        gpu.begin();
        gpu.dispatch("embed_q4", ((uint32_t)H / 8 + 255) / 256, rows, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), pf_x.addr, tokens.addr},
                     &ep, sizeof(ep));
        gpu.barrier();
        for (size_t i = 0; i < layers.size(); i++) {
            encode_prefill_layer(layers[i], pf_x.addr, P, rows);
            encode_capture(i, pf_x.addr, rows);
        }
        if (on_prefill_chunk) on_prefill_chunk(P, rows);
        if (next) {
            EmbedParams en{(uint32_t)H, kPrefillMax};
            gpu.dispatch("embed_q4", ((uint32_t)H / 8 + 255) / 256, rows, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), e.addr, tokens.addr},
                         &en, sizeof(en));
            gpu.barrier();
            MtpPrepParams mp{(uint32_t)H, cfg.eps};
            gpu.dispatch("mtp_prep", rows, 1, 1024,
                         {e.addr, pf_x.addr, gpu.addr(*final_norm), gpu.addr(*mtp_enorm), gpu.addr(*mtp_hnorm), cat.addr}, &mp, sizeof(mp));
            gpu.barrier();
            gemm(mtp_fc, cat.addr, 2 * (uint32_t)H, nullptr, false, pf_x.addr, false, rows);
            encode_prefill_layer(mtp, pf_x.addr, P, rows);
        }
        gpu.end_and_wait();
        pos = P + rows;
    }
}

void QwenGpu::state_segments(bool with_mtp, uint32_t n, const std::function<void(uint8_t *, uint64_t)> &f) {
    const uint64_t row = (uint64_t)cfg.head_dim * 2;
    auto kv = [&](Layer &L) {
        for (int h = 0; h < cfg.kv_heads; h++) {
            f(L.kcache.cpu + (uint64_t)h * max_ctx * row, (uint64_t)n * row);
            f(L.vcache.cpu + (uint64_t)h * max_ctx * row, (uint64_t)n * row);
        }
    };
    for (Layer &L : layers) {
        if (L.linear) {
            f((uint8_t *)&L.cur, sizeof(L.cur));
            f(L.conv_state[L.cur].cpu, L.conv_state[L.cur].bytes);
            f(L.ssm[L.cur].cpu, L.ssm[L.cur].bytes);
        } else {
            kv(L);
        }
    }
    if (with_mtp) kv(mtp);
}

void QwenGpu::snapshot(const std::vector<int32_t> &toks, bool with_mtp) {
    if (toks.size() != pos) MINF_FAIL("qwen gpu: state covers %u tokens but %zu were given", pos, toks.size());
    if (with_mtp && !has_mtp) MINF_FAIL("qwen gpu: cannot save mtp state without mtp weights");
    const uint64_t ident = wf.files[0]->size;
    uint32_t hdr[6] = {0x5345354d, pos, (uint32_t)toks.size(), with_mtp, (uint32_t)ident, (uint32_t)(ident >> 32)};
    snap.resize(snapshot_bytes(pos, with_mtp));
    memcpy(snap.data(), hdr, sizeof(hdr));
    memcpy(snap.data() + sizeof(hdr), toks.data(), toks.size() * 4);
    uint64_t off = sizeof(hdr) + toks.size() * 4;
    state_segments(with_mtp, pos, [&](uint8_t *p, uint64_t n) {
        if (off + n > snap.size()) MINF_FAIL("qwen gpu: snapshot larger than its computed size");
        memcpy(snap.data() + off, p, n), off += n;
    });
    if (off != snap.size()) MINF_FAIL("qwen gpu: snapshot is %llu bytes, computed %zu", (unsigned long long)off, snap.size());
}

uint64_t QwenGpu::snapshot_bytes(uint32_t tokens, bool with_mtp) {
    const uint64_t kv = (uint64_t)cfg.kv_heads * 2 * tokens * cfg.head_dim * 2;
    uint64_t total = 6 * 4 + (uint64_t)tokens * 4 + (with_mtp ? kv : 0);
    for (const Layer &L : layers) total += L.linear ? sizeof(L.cur) + L.conv_state[0].bytes + L.ssm[0].bytes : kv;
    return total;
}

void QwenGpu::prepare_snapshot(uint32_t tokens, bool with_mtp) {
    snap.assign(snapshot_bytes(tokens, with_mtp), 0);
}

void QwenGpu::write_snapshot(const std::string &path) {
    if (snap.empty()) MINF_FAIL("qwen gpu: no snapshot to write");
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) MINF_FAIL("qwen gpu: cannot create %s: %s", path.c_str(), strerror(errno));
    bool ok = fwrite(snap.data(), 1, snap.size(), f) == snap.size();
    if (fclose(f) != 0 || !ok) MINF_FAIL("qwen gpu: write %s failed", path.c_str());
    MINF_LOG("prompt cache: saved %u tokens to %s", ((const uint32_t *)snap.data())[1], path.c_str());
}

uint32_t QwenGpu::load_state(const std::string &path, const std::vector<int32_t> &prompt, bool need_mtp) {
    std::vector<uint8_t> s;
    if (!read_file(path, s)) {
        MINF_LOG("prompt cache: %s not found, miss", path.c_str());
        return 0;
    }
    return restore(s, prompt, need_mtp, path);
}

uint32_t QwenGpu::restore(const std::vector<uint8_t> &s, const std::vector<int32_t> &prompt, bool need_mtp, const std::string &src) {
    uint32_t hdr[6];
    const uint64_t ident = wf.files[0]->size;
    if (s.size() < sizeof(hdr)) MINF_FAIL("qwen gpu: %s is not an minf state", src.c_str());
    memcpy(hdr, s.data(), sizeof(hdr));
    if (hdr[0] != 0x5345354d || hdr[1] != hdr[2] || hdr[1] > max_ctx || s.size() < sizeof(hdr) + (uint64_t)hdr[2] * 4)
        MINF_FAIL("qwen gpu: %s is not an minf state for this context size", src.c_str());
    if (hdr[4] != (uint32_t)ident || hdr[5] != (uint32_t)(ident >> 32)) MINF_FAIL("qwen gpu: %s was saved for a different model file", src.c_str());
    const int32_t *toks = (const int32_t *)(s.data() + sizeof(hdr));
    const bool prefix = hdr[2] <= prompt.size() && std::equal(toks, toks + hdr[2], prompt.begin());
    if (!prefix || (need_mtp && !hdr[3]) || !hdr[2]) {
        MINF_LOG("prompt cache: %s holds %u tokens that are not a usable prefix, miss", src.c_str(), hdr[2]);
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    reset();
    pos = hdr[1];
    uint64_t off = sizeof(hdr) + (uint64_t)hdr[2] * 4;
    bool ok = true;
    state_segments(hdr[3] && has_mtp, pos, [&](uint8_t *p, uint64_t n) {
        ok = ok && off + n <= s.size();
        if (ok) memcpy(p, s.data() + off, n), off += n;
    });
    if (!ok || off != s.size()) MINF_FAIL("qwen gpu: %s does not match this model's state layout", src.c_str());
    for (Layer &L : layers)
        if (L.linear && L.cur > 1) MINF_FAIL("qwen gpu: %s has a bad state slot", src.c_str());
    MINF_LOG("prompt cache: hit, restored %u tokens from %s in %.0f ms", pos, src.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
    return pos;
}
