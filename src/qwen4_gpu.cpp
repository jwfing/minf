#include "qwen4_gpu.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace {

const uint32_t kChunk = 256, kTopGroups = 128, kTopMax = 32, kMaxSteps = 256, kHeadsPerGroup = 8;

struct GemvParams {
    uint32_t rows, k;
    float eps;
};

struct HcParams {
    uint32_t h, hc, lowrank;
    float eps;
    uint32_t inject, shared;
};

struct MoeParams {
    uint32_t experts, top_k, k, rows;
};

struct PleRowsParams {
    uint64_t mults[4];
    uint64_t sizes[32];
    uint32_t ngram, heads_per_ngram, eos, slot;
};

struct PleParams {
    uint32_t h, hc, pos, taps, dilation;
    float eps;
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

struct SampleParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

}

Qwen4Gpu::Qwen4Gpu(const std::string &dir, uint32_t max_ctx_) : cfg(load_qwen4_config(dir)), wf(load_weights(dir)), gpu(minf_metallib()), max_ctx(max_ctx_) {
    const Qwen4Config &c = cfg;
    if (wf.format != "mtw") MINF_FAIL("qwen4 gpu: %s is not an mtw directory (run minf convert)", dir.c_str());
    std::string model, v_heads;
    for (const auto &kv : wf.st_meta) {
        if (kv.first == "model") model = kv.second;
        if (kv.first == "v_heads") v_heads = kv.second;
    }
    if (model != "qwen4_moe" || v_heads != "grouped") MINF_FAIL("qwen4 gpu: %s is not a converted qwen4_moe model", dir.c_str());
    if (c.lin_k_dim != 128 || c.lin_v_dim != 128 || c.head_dim != 256 || c.heads != (int)kHeadsPerGroup * c.kv_heads || c.conv_kernel != 4 ||
        c.lin_v_heads % c.lin_k_heads || c.ngram > 4 || c.ngram_heads() > 32 || c.hidden % 64 || c.moe_ffn % 64 || c.experts > 1024 ||
        max_ctx % kChunk || max_ctx == 0)
        MINF_FAIL("qwen4 gpu: unsupported dimensions (need 128-dim linear heads, 256-dim attention heads, %u q heads per kv head, conv "
                  "kernel 4, max_ctx a multiple of %u)",
                  kHeadsPerGroup, kChunk);
    if ((int)max_ctx > c.idx_budget) MINF_FAIL("qwen4 gpu: context %u is past the %d-token indexer budget (QSA indexer not implemented)", max_ctx, c.idx_budget);
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("qwen4 gpu: missing tensor %s", n.c_str());
        return it->second;
    };
    auto mat = [&](const std::string &n) {
        QMat m{get(n + ".weight"), get(n + ".sb"), 0, 0};
        m.rows = (uint32_t)m.w->shape[0];
        m.k = (uint32_t)m.w->shape[1] * 8;
        return m;
    };
    auto hyper = [&](const std::string &p) { return HyperConn{get(p + "_norm"), mat(p + "_down"), mat(p + "_up")}; };
    const uint32_t H = (uint32_t)c.hidden, N = H * c.hc, lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim);
    embed = mat("embed");
    lm_head = mat("lm_head");
    mix = hyper("mix");
    layers.resize(c.layers);
    uint32_t max_proj = 0;
    for (int i = 0; i < c.layers; i++) {
        Layer &L = layers[i];
        const std::string p = "l" + std::to_string(i) + ".";
        L.linear = c.linear[i];
        L.attn_hc = hyper(p + "attn_hc");
        L.mlp_hc = hyper(p + "mlp_hc");
        if (L.linear) {
            L.proj_in = mat(p + "lin_in");
            L.proj_out = mat(p + "lin_out");
            L.conv = get(p + "conv");
            L.ssm_a = get(p + "ssm_a");
            L.dt_bias = get(p + "dt_bias");
            L.gnorm = get(p + "gnorm");
            if (L.proj_in.rows != lin_c + (uint32_t)(c.lin_v_heads * c.lin_v_dim + 2 * c.lin_v_heads))
                MINF_FAIL("qwen4 gpu: layer %d DeltaNet projection has %u rows", i, L.proj_in.rows);
        } else {
            L.proj_in = mat(p + "attn_in");
            L.proj_out = mat(p + "attn_out");
            L.q_norm = get(p + "q_norm");
            L.k_norm = get(p + "k_norm");
        }
        max_proj = std::max(max_proj, L.proj_in.rows);
        L.router = get(p + "router");
        L.experts_gate_up = mat(p + "experts_gate_up");
        L.experts_down = mat(p + "experts_down");
        L.shared_gate_up = mat(p + "shared_gate_up");
        L.shared_down = mat(p + "shared_down");
        L.shared_gate = mat(p + "shared_gate");
        if (L.experts_gate_up.rows != 2u * c.moe_ffn * c.experts || L.experts_down.rows != H * c.experts || L.experts_down.k != (uint32_t)c.moe_ffn)
            MINF_FAIL("qwen4 gpu: layer %d expert shapes do not match the config", i);
        L.ple = c.ple_index(i);
        if (L.ple < 0) continue;
        for (int h = 0; h < c.ngram_heads(); h++) L.ple_tables.push_back(mat(p + "ple_table" + std::to_string(h)));
        L.ple_kv = mat(p + "ple_kv");
        L.ple_norm_key = get(p + "ple_norm_key");
        L.ple_norm_query = get(p + "ple_norm_query");
        L.ple_norm_conv = get(p + "ple_norm_conv");
        L.ple_conv = get(p + "ple_conv");
    }
    gpu.map_weights(wf, UINT64_MAX);
    streams = gpu.alloc_buffer((uint64_t)N * 4);
    normed = gpu.alloc_buffer((uint64_t)N * 4);
    down = gpu.alloc_buffer((uint64_t)(c.hc_lowrank + c.hc) * 4);
    up = gpu.alloc_buffer((uint64_t)N * 4);
    mixed = gpu.alloc_buffer((uint64_t)H * 4);
    inject = gpu.alloc_buffer((uint64_t)c.hc * 4);
    proj = gpu.alloc_buffer((uint64_t)max_proj * 4);
    lin_y = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_v_dim * 4);
    q = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
    part = gpu.alloc_buffer((uint64_t)c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4);
    att = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
    y = gpu.alloc_buffer((uint64_t)H * 4);
    y2 = gpu.alloc_buffer((uint64_t)H * 4);
    gate = gpu.alloc_buffer(16);
    router = gpu.alloc_buffer((uint64_t)c.experts * 4);
    sel = gpu.alloc_buffer((uint64_t)c.top_k * 4);
    sel_w = gpu.alloc_buffer((uint64_t)c.top_k * 4);
    moe_h = gpu.alloc_buffer((uint64_t)c.top_k * c.moe_ffn * 4);
    ffn = gpu.alloc_buffer((uint64_t)c.shared_ffn * 4);
    ple_rows = gpu.alloc_buffer(32 * 8);
    emb = gpu.alloc_buffer((uint64_t)c.ple_dim * 4);
    ple_kv = gpu.alloc_buffer((uint64_t)(N + H) * 4);
    logits = gpu.alloc_buffer((uint64_t)c.vocab * 4);
    tokens = gpu.alloc_buffer((kMaxSteps + 1) * 4);
    seen = gpu.alloc_buffer((uint64_t)c.vocab);
    top = gpu.alloc_buffer((uint64_t)kTopGroups * kTopMax * 8);
    for (Layer &L : layers) {
        if (L.linear) {
            for (GpuBuf &b : L.conv_state) b = gpu.alloc_buffer((uint64_t)(c.conv_kernel - 1) * lin_c * 4);
            for (GpuBuf &b : L.ssm) b = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_k_dim * c.lin_v_dim * 4);
        } else {
            L.kcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
            L.vcache = gpu.alloc_buffer((uint64_t)c.kv_heads * max_ctx * c.head_dim * 2);
        }
        if (L.ple >= 0) {
            L.ple_ring = gpu.alloc_buffer((uint64_t)(c.ple_kernel - 1) * c.ngram * N * 4);
            L.ple_hist = gpu.alloc_buffer(16);
        }
    }
    greedy_out.reserve(kMaxSteps);
    reset();
    gpu.check_budget("qwen4 gpu");
    MINF_LOG("qwen4 gpu: %d layers, %d experts top %d, max_ctx %u", c.layers, c.experts, c.top_k, max_ctx);
}

void Qwen4Gpu::reset() {
    pos = 0;
    memset(seen.cpu, 0, seen.bytes);
    for (Layer &L : layers) {
        L.cur = 0;
        for (GpuBuf *b : {&L.conv_state[0], &L.conv_state[1], &L.ssm[0], &L.ssm[1], &L.ple_ring})
            if (b->cpu) memset(b->cpu, 0, b->bytes);
        if (L.ple_hist.cpu)
            for (int i = 0; i < cfg.ngram - 1; i++) ((uint32_t *)L.ple_hist.cpu)[i] = (uint32_t)cfg.eos;
    }
}

void Qwen4Gpu::mark_seen(int32_t token) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", token);
    seen.cpu[token] = 1;
}

void Qwen4Gpu::gemv(const char *kernel, const QMat &m, uint64_t in, uint64_t out, uint32_t rows) {
    GemvParams p{rows ? rows : m.rows, m.k, cfg.eps};
    gpu.dispatch(kernel, (p.rows + 7) / 8, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
}

void Qwen4Gpu::encode_hyper(const HyperConn &hc, bool with_inject) {
    const Qwen4Config &c = cfg;
    HcParams hp{(uint32_t)c.hidden, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps, with_inject, 0};
    gpu.dispatch("hc_norm", c.hc, 1, 1024, {streams.addr, gpu.addr(*hc.norm), normed.addr}, &hp, sizeof(hp));
    gpu.barrier();
    gemv("gemv_q4", hc.down, normed.addr, down.addr);
    gpu.barrier();
    gpu.dispatch("hc_act", (c.hc_lowrank + 255) / 256, 1, 256, {down.addr}, &hp, sizeof(hp));
    gpu.barrier();
    gemv("gemv_q4", hc.up, down.addr, up.addr);
    gpu.barrier();
    gpu.dispatch("hc_mix", (c.hidden + 255) / 256, 1, 256, {up.addr, normed.addr, down.addr, mixed.addr, inject.addr}, &hp, sizeof(hp));
    gpu.barrier();
}

void Qwen4Gpu::encode_inject(bool shared) {
    const Qwen4Config &c = cfg;
    HcParams hp{(uint32_t)c.hidden, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps, 1, shared};
    gpu.dispatch("hc_inject", (c.hidden * c.hc + 255) / 256, 1, 256, {streams.addr, y.addr, inject.addr, y2.addr, gate.addr}, &hp, sizeof(hp));
    gpu.barrier();
}

void Qwen4Gpu::encode_ple(Layer &L, uint32_t slot) {
    const Qwen4Config &c = cfg;
    PleRowsParams rp{};
    for (int i = 0; i < c.ngram; i++) rp.mults[i] = c.ple_mults[L.ple][i];
    for (int h = 0; h < c.ngram_heads(); h++) rp.sizes[h] = c.ple_sizes[L.ple][h];
    rp.ngram = (uint32_t)c.ngram;
    rp.heads_per_ngram = (uint32_t)c.heads_per_ngram;
    rp.eos = (uint32_t)c.eos;
    rp.slot = slot;
    gpu.dispatch("ple_rows", 1, 1, 32, {tokens.addr, L.ple_hist.addr, ple_rows.addr}, &rp, sizeof(rp));
    gpu.barrier();
    const uint32_t dim = (uint32_t)(c.ple_dim / c.ngram_heads());
    for (int h = 0; h < c.ngram_heads(); h++) {
        const uint32_t ep[2] = {(uint32_t)h, dim};
        gpu.dispatch("ple_embed", 1, 1, 64, {gpu.addr(*L.ple_tables[h].w), gpu.addr(*L.ple_tables[h].sb), ple_rows.addr, emb.addr}, ep, sizeof(ep));
    }
    gpu.barrier();
    gemv("gemv_q4", L.ple_kv, emb.addr, ple_kv.addr);
    gpu.barrier();
    PleParams pp{(uint32_t)c.hidden, (uint32_t)c.hc, pos, (uint32_t)c.ple_kernel, (uint32_t)c.ngram, c.eps};
    gpu.dispatch("ple_mix", c.hc, 1, 1024,
                 {streams.addr, ple_kv.addr, gpu.addr(*L.ple_norm_key), gpu.addr(*L.ple_norm_query), gpu.addr(*L.ple_norm_conv), gpu.addr(*L.ple_conv),
                  L.ple_ring.addr},
                 &pp, sizeof(pp));
    gpu.barrier();
}

void Qwen4Gpu::encode_moe(Layer &L) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden, F = (uint32_t)c.moe_ffn;
    GemvParams rp{(uint32_t)c.experts, H, c.eps};
    gpu.dispatch("gemv_bf16", (rp.rows + 7) / 8, 1, 64, {gpu.addr(*L.router), mixed.addr, router.addr}, &rp, sizeof(rp));
    gemv("gemv_q4_swiglu", L.shared_gate_up, mixed.addr, ffn.addr, L.shared_gate_up.rows / 2);
    gemv("gemv_q4", L.shared_gate, mixed.addr, gate.addr);
    gpu.barrier();
    MoeParams mp{(uint32_t)c.experts, (uint32_t)c.top_k, H, F};
    gpu.dispatch("q4moe_route", 1, 1, std::max<uint32_t>(32, (mp.experts + 31) / 32 * 32), {router.addr, sel.addr, sel_w.addr}, &mp, sizeof(mp));
    gemv("gemv_q4", L.shared_down, ffn.addr, y2.addr);
    gpu.barrier();
    gpu.dispatch("q4moe_gate_up", (F + 7) / 8, c.top_k, 64, {gpu.addr(*L.experts_gate_up.w), gpu.addr(*L.experts_gate_up.sb), mixed.addr, moe_h.addr, sel.addr},
                 &mp, sizeof(mp));
    gpu.barrier();
    MoeParams dp{(uint32_t)c.experts, (uint32_t)c.top_k, F, H};
    gpu.dispatch("q4moe_down", (H + 7) / 8, 1, 64,
                 {gpu.addr(*L.experts_down.w), gpu.addr(*L.experts_down.sb), moe_h.addr, y.addr, sel.addr, sel_w.addr}, &dp, sizeof(dp));
    gpu.barrier();
}

void Qwen4Gpu::encode_layer(Layer &L, uint32_t slot) {
    const Qwen4Config &c = cfg;
    if (L.ple >= 0) encode_ple(L, slot);
    encode_hyper(L.attn_hc, true);
    gemv("gemv_q4", L.proj_in, mixed.addr, proj.addr);
    gpu.barrier();
    if (L.linear) {
        const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim), vd = (uint32_t)(c.lin_v_heads * c.lin_v_dim);
        DeltaNetParams dp{lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c, lin_c + vd, lin_c + vd + (uint32_t)c.lin_v_heads, 0, c.eps,
                          1, L.proj_in.rows, 1, 1};
        const uint32_t in = L.cur, out = L.cur ^ 1;
        L.cur ^= 1;
        gpu.dispatch("deltanet_fused", c.lin_v_heads, 1, 4 * c.lin_v_dim,
                     {proj.addr, gpu.addr(*L.conv), L.conv_state[in].addr, L.conv_state[out].addr, gpu.addr(*L.ssm_a), gpu.addr(*L.dt_bias),
                      gpu.addr(*L.gnorm), L.ssm[in].addr, lin_y.addr, L.ssm[out].addr},
                     &dp, sizeof(dp));
        gpu.barrier();
        gemv("gemv_q4", L.proj_out, lin_y.addr, y.addr);
    } else {
        AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, pos, max_ctx, max_ctx / kChunk, c.eps, c.rope_theta,
                      1.0f / std::sqrt((float)c.head_dim), L.proj_in.rows, 1, 0};
        gpu.dispatch("attn_prep", c.heads + c.kv_heads, 1, c.head_dim, {proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr, L.kcache.addr, L.vcache.addr},
                     &ap, sizeof(ap));
        gpu.barrier();
        gpu.dispatch("attn_partial_g4", c.heads / 4, (pos + kChunk) / kChunk, 128, {q.addr, L.kcache.addr, L.vcache.addr, part.addr}, &ap,
                     sizeof(ap));
        gpu.barrier();
        gpu.dispatch("attn_combine", c.heads, 1, c.head_dim, {part.addr, proj.addr, att.addr}, &ap, sizeof(ap));
        gpu.barrier();
        gemv("gemv_q4", L.proj_out, att.addr, y.addr);
    }
    gpu.barrier();
    encode_inject(false);
    encode_hyper(L.mlp_hc, true);
    encode_moe(L);
    encode_inject(true);
}

void Qwen4Gpu::encode_step(uint32_t slot, std::vector<float> *layer_out) {
    if (pos >= max_ctx) MINF_FAIL("qwen4 gpu: context full (%u tokens)", max_ctx);
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden;
    EmbedParams ep{H, slot};
    gpu.dispatch("embed_q4", (H / 8 + 255) / 256, 1, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), streams.addr, tokens.addr}, &ep, sizeof(ep));
    gpu.barrier();
    HcParams hp{H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps, 0, 0};
    gpu.dispatch("hc_tile", (H * (c.hc - 1) + 255) / 256, 1, 256, {streams.addr}, &hp, sizeof(hp));
    gpu.barrier();
    auto dump = [&]() {
        if (!layer_out) return;
        gpu.end_and_wait();
        layer_out->insert(layer_out->end(), (const float *)streams.cpu, (const float *)streams.cpu + (size_t)H * c.hc);
        gpu.begin();
    };
    dump();
    for (Layer &L : layers) {
        encode_layer(L, slot);
        dump();
    }
    encode_hyper(mix, false);
    gemv("gemv_q4", lm_head, mixed.addr, logits.addr);
    gpu.barrier();
    pos++;
}

void Qwen4Gpu::encode_top(uint32_t k, float presence, float repetition) {
    SampleParams sp{(uint32_t)cfg.vocab, k, kTopGroups, 0, presence, repetition};
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr, seen.addr, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

const float *Qwen4Gpu::forward(int32_t token, std::vector<float> *layer_out) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", token);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, layer_out);
    gpu.end_and_wait();
    return (const float *)logits.cpu;
}

void Qwen4Gpu::prefill(const int32_t *toks, uint32_t n) {
    for (uint32_t done = 0; done < n;) {
        const uint32_t m = std::min(n - done, kMaxSteps);
        for (uint32_t i = 0; i < m; i++) {
            if (toks[done + i] < 0 || toks[done + i] >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", toks[done + i]);
            ((uint32_t *)tokens.cpu)[i] = (uint32_t)toks[done + i];
        }
        gpu.begin();
        for (uint32_t i = 0; i < m; i++) encode_step(i, nullptr);
        gpu.end_and_wait();
        done += m;
    }
}

const std::vector<int32_t> &Qwen4Gpu::greedy(int32_t token, uint32_t n, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", token);
    if (n == 0 || n > kMaxSteps) MINF_FAIL("qwen4 gpu: greedy steps %u outside 1..%u", n, kMaxSteps);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    for (uint32_t s = 0; s < n; s++) {
        encode_step(s, nullptr);
        encode_top(1, presence, repetition);
        SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, s + 1, presence, repetition};
        gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
        gpu.barrier();
    }
    gpu.end_and_wait();
    const uint32_t *t = (const uint32_t *)tokens.cpu;
    greedy_out.assign(t + 1, t + 1 + n);
    return greedy_out;
}

const std::vector<Candidate> &Qwen4Gpu::forward_top(int32_t token, uint32_t k, float presence, float repetition) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", token);
    if (k == 0 || k > kTopMax) MINF_FAIL("qwen4 gpu: top-k %u outside 1..%u", k, kTopMax);
    ((uint32_t *)tokens.cpu)[0] = (uint32_t)token;
    gpu.begin();
    encode_step(0, nullptr);
    encode_top(k, presence, repetition);
    gpu.end_and_wait();
    top_out.clear();
    const float *t = (const float *)top.cpu;
    for (uint32_t i = 0; i < kTopGroups * k; i++) {
        uint32_t id;
        memcpy(&id, &t[2 * i + 1], 4);
        if (id != 0xFFFFFFFFu) top_out.push_back({(int32_t)id, t[2 * i]});
    }
    std::sort(top_out.begin(), top_out.end(), [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); });
    top_out.resize(std::min<size_t>(k, top_out.size()));
    return top_out;
}
