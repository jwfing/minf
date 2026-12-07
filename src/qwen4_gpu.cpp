#include "qwen4_gpu.h"
#include "qwen4_params.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

using namespace qwen4_params;

namespace {

const uint32_t kChunk = 64, kTopGroups = 128, kTopMax = 32, kMaxSteps = 128, kHeadsPerGroup = 8, kHcDownRows = 4;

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
        c.lin_v_heads % c.lin_k_heads || c.ngram > 4 || c.ngram_heads() > 32 || c.hidden % 256 || c.hidden > 4096 || c.moe_ffn % 64 || c.shared_ffn != c.moe_ffn || c.hc != 4 || c.hc_lowrank != 256 || c.top_k > 16 || c.experts > 256 ||
        max_ctx % kChunk || max_ctx == 0 || c.idx_ratio != 4 || c.idx_dim != 128 || c.idx_heads > 4 || c.rope_dims > c.idx_dim || c.idx_budget % 4 ||
        max_ctx / 4 > 32 * 1024)
        MINF_FAIL("qwen4 gpu: unsupported dimensions (need 4 streams of a hidden size that is a multiple of 256 up to 4096, 128-dim linear heads, 256-dim attention heads, %u q heads per kv head, conv "
                  "kernel 4, equal routed and shared expert widths, 4 x 128 indexer heads over 4-token blocks, max_ctx a multiple of %u up to 131072)",
                  kHeadsPerGroup, kChunk);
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
            L.idx_q_norm = get(p + "idx_q_norm");
            L.idx_k_norm = get(p + "idx_k_norm");
            if (L.proj_in.rows != (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim + (c.idx_heads + 1) * c.idx_dim))
                MINF_FAIL("qwen4 gpu: layer %d attention projection has %u rows", i, L.proj_in.rows);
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
    down = gpu.alloc_buffer((uint64_t)(c.hc_lowrank + c.hc) * 4);
    mixed = gpu.alloc_buffer((uint64_t)H * 4);
    inv = gpu.alloc_buffer(16);
    proj = gpu.alloc_buffer((uint64_t)max_proj * 4);
    lin_y = gpu.alloc_buffer((uint64_t)c.lin_v_heads * c.lin_v_dim * 4);
    q = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
    part = gpu.alloc_buffer((uint64_t)c.heads * (max_ctx / kChunk) * (c.head_dim + 2) * 4);
    att = gpu.alloc_buffer((uint64_t)c.heads * c.head_dim * 4);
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
            L.idx_raw = gpu.alloc_buffer((uint64_t)max_ctx * c.idx_dim * 4);
            L.idx_blk = gpu.alloc_buffer((uint64_t)max_ctx / 4 * c.idx_dim * 4);
        }
        if (L.ple >= 0) {
            L.ple_ring = gpu.alloc_buffer((uint64_t)(c.ple_kernel - 1) * c.ngram * N * 4);
            L.ple_hist = gpu.alloc_buffer(16);
        }
    }
    const uint64_t qrows = gpu.device.tensor ? kPrefillRows : 1, words = 1 + (max_ctx / 4 + 31) / 32;
    idx_q = gpu.alloc_buffer(qrows * c.idx_heads * c.idx_dim * 4);
    idx_score = gpu.alloc_buffer((int)max_ctx > c.idx_budget ? qrows * (max_ctx / 4) * 4 : 4);
    idx_sel = gpu.alloc_buffer(qrows * words * 4);
    if (gpu.device.tensor) alloc_prefill(max_proj);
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

void Qwen4Gpu::warmup() {
    const int32_t t = 0;
    prefill(&t, 1);
    forward(t);
    reset();
}

void Qwen4Gpu::mark_seen(int32_t token) {
    if (token < 0 || token >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", token);
    seen.cpu[token] = 1;
}

void Qwen4Gpu::gemv(const char *kernel, const QMat &m, uint64_t in, uint64_t out, uint32_t rows) {
    GemvParams p{rows ? rows : m.rows, m.k, cfg.eps};
    gpu.dispatch(kernel, (p.rows + 7) / 8, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
}

void Qwen4Gpu::encode_hyper(const HyperConn &hc) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden;
    HcGemvParams dp{hc.down.rows, hc.down.k, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps};
    gpu.dispatch("hc_down", (dp.rows + kHcDownRows - 1) / kHcDownRows, 1, 128, {gpu.addr(*hc.down.w), gpu.addr(*hc.down.sb), streams.addr, down.addr, gpu.addr(*hc.norm), inv.addr},
                 &dp, sizeof(dp));
    gpu.barrier();
    HcGemvParams up{hc.up.rows, hc.up.k, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps};
    gpu.dispatch("hc_up_mix", H / 8, 1, 256,
                 {gpu.addr(*hc.up.w), gpu.addr(*hc.up.sb), down.addr, streams.addr, gpu.addr(*hc.norm), inv.addr, mixed.addr}, &up, sizeof(up));
    gpu.barrier();
}

void Qwen4Gpu::gemv_inject(const QMat &m, uint64_t in) {
    const Qwen4Config &c = cfg;
    HcGemvParams p{m.rows, m.k, (uint32_t)c.hidden, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, c.eps};
    gpu.dispatch("gemv_q4_inject", (p.rows + 7) / 8, 1, 64, {gpu.addr(*m.w), gpu.addr(*m.sb), in, streams.addr, down.addr}, &p, sizeof(p));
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
    MoeFusedParams mp{(uint32_t)c.experts, (uint32_t)c.top_k, H, F, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank};
    gpu.dispatch("q4moe_route_gate_up", (F + 7) / 8, c.top_k, 64,
                 {gpu.addr(*L.experts_gate_up.w), gpu.addr(*L.experts_gate_up.sb), mixed.addr, moe_h.addr, router.addr, sel.addr, sel_w.addr}, &mp, sizeof(mp));
    gpu.barrier();
    MoeFusedParams dp{(uint32_t)c.experts, (uint32_t)c.top_k, F, H, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank};
    gpu.dispatch("q4moe_down_inject", (H + 7) / 8, 1, 64,
                 {gpu.addr(*L.experts_down.w), gpu.addr(*L.experts_down.sb), moe_h.addr, gpu.addr(*L.shared_down.w), gpu.addr(*L.shared_down.sb), ffn.addr,
                  gate.addr, sel.addr, sel_w.addr, streams.addr, down.addr},
                 &dp, sizeof(dp));
    gpu.barrier();
}

void Qwen4Gpu::encode_layer(Layer &L, uint32_t slot) {
    const Qwen4Config &c = cfg;
    if (L.ple >= 0) encode_ple(L, slot);
    encode_hyper(L.attn_hc);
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
        gemv_inject(L.proj_out, lin_y.addr);
    } else {
        AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, pos, max_ctx, max_ctx / kChunk, c.eps, c.rope_theta,
                      1.0f / std::sqrt((float)c.head_dim), L.proj_in.rows, 1, 0};
        gpu.dispatch("attn_prep", c.heads + c.kv_heads, 1, c.head_dim, {proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), q.addr, L.kcache.addr, L.vcache.addr},
                     &ap, sizeof(ap));
        gpu.barrier();
        const bool sel = encode_indexer(L, proj.addr, pos, 1);
        gpu.dispatch(sel ? "attn_partial_g4_c64_sel" : "attn_partial_g4_c64", c.heads / 4, (pos + kChunk) / kChunk, 128, {q.addr, L.kcache.addr, L.vcache.addr, part.addr, idx_sel.addr},
                     &ap, sizeof(ap));
        gpu.barrier();
        gpu.dispatch("attn_combine_c64", c.heads, 1, c.head_dim, {part.addr, proj.addr, att.addr}, &ap, sizeof(ap));
        gpu.barrier();
        gemv_inject(L.proj_out, att.addr);
    }
    encode_hyper(L.mlp_hc);
    encode_moe(L);
}

bool Qwen4Gpu::encode_indexer(Layer &L, uint64_t in, uint32_t p0, uint32_t rows) {
    const Qwen4Config &c = cfg;
    const uint32_t top = (uint32_t)(c.idx_budget / c.idx_ratio), blocks = (p0 + rows) / 4;
    IdxParams ip{rows, p0, L.proj_in.rows, (uint32_t)((2 * c.heads + 2 * c.kv_heads) * c.head_dim), (uint32_t)c.idx_heads, (uint32_t)c.idx_dim,
                 (uint32_t)c.rope_dims, max_ctx, 4, top, c.eps, c.rope_theta};
    gpu.dispatch("qidx_prep", c.idx_heads + 1, rows, c.idx_dim, {in, gpu.addr(*L.idx_q_norm), idx_q.addr, L.idx_raw.addr}, &ip, sizeof(ip));
    gpu.barrier();
    if (blocks > p0 / 4) {
        gpu.dispatch("qidx_blocks", blocks - p0 / 4, 1, c.idx_dim, {L.idx_raw.addr, gpu.addr(*L.idx_k_norm), L.idx_blk.addr}, &ip, sizeof(ip));
        gpu.barrier();
    }
    if (blocks <= top) return false;
    gpu.dispatch("qidx_score", (blocks + 127) / 128, rows, 128, {idx_q.addr, L.idx_blk.addr, idx_score.addr}, &ip, sizeof(ip));
    gpu.barrier();
    gpu.dispatch("qidx_select", rows, 1, 1024, {idx_score.addr, idx_sel.addr}, &ip, sizeof(ip));
    gpu.barrier();
    return true;
}

void Qwen4Gpu::encode_step(uint32_t slot, std::vector<float> *layer_out) {
    if (pos >= max_ctx) MINF_FAIL("qwen4 gpu: context full (%u tokens)", max_ctx);
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden;
    EmbedParams ep{H, slot};
    gpu.dispatch("embed_q4", (H / 8 + 255) / 256, 1, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), streams.addr, tokens.addr}, &ep, sizeof(ep));
    gpu.barrier();
    HcParams hp{H, (uint32_t)c.hc};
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
    encode_hyper(mix);
    gemv("gemv_q4", lm_head, mixed.addr, logits.addr);
    gpu.barrier();
    pos++;
}

void Qwen4Gpu::encode_top(uint32_t k, float presence, float repetition) {
    SampleParams sp{(uint32_t)cfg.vocab, k, kTopGroups, 0, presence, repetition};
    gpu.dispatch("topk_partial", kTopGroups, 1, 128, {logits.addr, seen.addr, top.addr}, &sp, sizeof(sp));
    gpu.barrier();
}

void Qwen4Gpu::encode_argmax(uint32_t slot, float presence, float repetition) {
    encode_top(1, presence, repetition);
    SampleParams sp{(uint32_t)cfg.vocab, 1, kTopGroups, slot, presence, repetition};
    gpu.dispatch("argmax_final", 1, 1, 32, {top.addr, tokens.addr, seen.addr}, &sp, sizeof(sp));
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

void Qwen4Gpu::prefill_steps(const int32_t *toks, uint32_t n) {
    for (uint32_t done = 0; done < n;) {
        const uint32_t m = std::min(n - done, kMaxSteps);
        for (uint32_t i = 0; i < m; i++) ((uint32_t *)tokens.cpu)[i] = (uint32_t)toks[done + i];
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
        encode_argmax(s + 1, presence, repetition);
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
