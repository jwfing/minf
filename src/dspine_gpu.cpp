#include "dspine_gpu.h"

#include "convert.h"
#include "dequant.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace {

struct SpnPrep {
    uint32_t hq, hkv, pos0, max_ctx, stride, koff, voff;
    float eps, theta;
};

struct SpnAttn {
    uint32_t hq, hkv, pos0, rows, max_ctx, window;
    float scale;
};

struct SpnMm {
    uint32_t rows, n, k, lda, ldc;
};

struct SpnCode {
    uint32_t c, anchor;
    float eps;
};

struct TopParams {
    uint32_t vocab, k, groups, slot;
    float presence, repetition;
};

const uint32_t kHeads = 32, kKvHeads = 8, kHead = 128, kCode = 1024, kRank = 512, kTopK = 16, kGroups = 128, kLayers = 5;
// Measured on M5 Pro at position 64 (ms): batched verify of nb tokens (matmul2d path, and the GEMV fallback up to 8), and the draft forward of a block.
const float kVerifyMs[17] = {0, 56, 59, 59, 62, 68, 88, 89, 90, 91, 92, 93, 94, 95, 97, 98, 100};
const float kVerifyGemvMs[9] = {0, 56, 60, 59, 61, 68, 148, 197, 235};
const float kDraftMs[17] = {0, 0, 7.8f, 9.0f, 9.2f, 9.9f, 11.7f, 12.2f, 12.7f, 12.9f, 13.2f, 13.5f, 13.7f, 14.0f, 14.3f, 14.6f, 14.9f};
// Block size while recent acceptance is below kSmallBelow drafts per round.
const uint32_t kSmallBlock = 5;
const float kSmallBelow = 2.0f;
// Greedy acceptance of a draft whose earlier drafts were accepted, by draft confidence (851 rounds over 10 prompts, block 16).
const float kConfEdge[8] = {0.99f, 0.95f, 0.9f, 0.8f, 0.7f, 0.5f, 0.3f, 0.0f};
const float kConfAccept[8] = {0.985f, 0.935f, 0.856f, 0.779f, 0.684f, 0.572f, 0.43f, 0.43f};

float bf16f(const uint8_t *p) {
    uint32_t u = (uint32_t)(p[0] | (p[1] << 8)) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

}

bool DspineGpu::fits(const QwenGpu &target, const std::string &dir) {
    const WeightFile w = load_weights(dir);
    for (const auto &kv : w.st_meta)
        if (kv.first == "target_lm_head") return target.lm_head.sb && std::stoull(kv.second) == dspine_lm_head_id(*target.lm_head.sb);
    return false;
}

DspineGpu::DspineGpu(QwenGpu &target, const std::string &dir) : t(target), wf(load_weights(dir)) {
    if (wf.format != "mtw") MINF_FAIL("dspine: %s is not an mtw directory (minf convert <dspine_dir> <out> <qwen_mtw_dir>)", dir.c_str());
    std::unordered_map<std::string, std::string> meta(wf.st_meta.begin(), wf.st_meta.end());
    auto m = [&](const char *k) {
        auto it = meta.find(k);
        if (it == meta.end()) MINF_FAIL("dspine: %s has no %s metadata", dir.c_str(), k);
        return it->second;
    };
    if (m("model") != "dspine" || m("q4") != "xor8") MINF_FAIL("dspine: %s is not a converted DSpine draft", dir.c_str());
    if (!t.lm_head.sb || std::stoull(m("target_lm_head")) != dspine_lm_head_id(*t.lm_head.sb))
        MINF_FAIL("dspine: %s was converted against a different Qwen lm_head (reconvert with this target)", dir.c_str());
    max_block = (uint32_t)std::stoul(m("block"));
    window = (uint32_t)std::stoul(m("window"));
    mask_token = (uint32_t)std::stoul(m("mask_token"));
    theta = std::stof(m("theta"));
    eps = std::stof(m("eps"));
    bridge_eps = std::stof(m("bridge_eps"));
    if (std::fabs(eps - t.cfg.eps) > 1e-9f) MINF_FAIL("dspine: draft rms eps %g differs from the target's %g", eps, t.cfg.eps);
    std::vector<int32_t> cap;
    for (size_t s = 0, e; s < m("target_layers").size(); s = e + 1) {
        e = m("target_layers").find(',', s);
        if (e == std::string::npos) e = m("target_layers").size();
        cap.push_back(std::stoi(m("target_layers").substr(s, e - s)));
    }
    if (cap.size() != kLayers) MINF_FAIL("dspine: expected %u target layers, got %zu", kLayers, cap.size());
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &x : wf.tensors) by[x.name] = &x;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("dspine: missing tensor %s", n.c_str());
        return it->second;
    };
    auto mat = [&](const std::string &n, uint32_t rows, uint32_t k) {
        QwenGpu::QMat q;
        q.w = get(n + ".weight");
        q.sb = get(n + ".sb");
        q.rows = (uint32_t)q.w->shape[0];
        q.k = (uint32_t)q.w->shape[1] * 8;
        q.type = "q4";
        if (q.rows != rows || q.k != k) MINF_FAIL("dspine: %s is %ux%u, expected %ux%u", n.c_str(), q.rows, q.k, rows, k);
        return q;
    };
    const uint32_t H = (uint32_t)t.cfg.hidden, F = (uint32_t)t.cfg.ffn, V = (uint32_t)t.cfg.vocab;
    fc = mat("fc", H, kLayers * H);
    ctx_kv = mat("ctx_kv", kLayers * 2 * kKvHeads * kHead, H);
    hidden_norm = get("hidden_norm");
    norm = get("norm");
    read = get("read");
    packed = get("packed");
    gate_bias = get("gate_bias");
    write_w = get("write_w");
    codebook = get("codebook");
    tg = get("tg");
    tsv = get("tsv");
    if (tg->shape != std::vector<int64_t>{V, kRank} || tsv->shape != std::vector<int64_t>{V, 2 * kRank} || codebook->shape != std::vector<int64_t>{V, kCode})
        MINF_FAIL("dspine: bridge tables do not match the target vocabulary");
    norm_w.resize(H);
    dequant_row(*norm, 0, norm_w.data());
    gate_b.resize(kRank);
    dequant_row(*gate_bias, 0, gate_b.data());
    cache_ctx = (t.max_ctx + max_block + 127) / 128 * 128;
    t.gpu.map_weights(wf, UINT64_MAX);
    for (uint32_t l = 0; l < kLayers; l++) {
        const std::string q = "l" + std::to_string(l) + ".";
        Layer L;
        L.attn_in = mat(q + "attn_in", (kHeads + 2 * kKvHeads) * kHead, H);
        L.attn_out = mat(q + "attn_out", H, kHeads * kHead);
        L.gate_up = mat(q + "gate_up", 2 * F, H);
        L.down = mat(q + "down", H, F);
        L.in_norm = get(q + "in_norm");
        L.post_norm = get(q + "post_norm");
        L.q_norm = get(q + "q_norm");
        L.k_norm = get(q + "k_norm");
        L.kc = t.gpu.alloc_buffer((uint64_t)kKvHeads * cache_ctx * kHead * 2);
        L.vc = t.gpu.alloc_buffer((uint64_t)kKvHeads * cache_ctx * kHead * 2);
        layers.push_back(L);
    }
    const uint64_t B = max_block, S = 1024;
    tok = t.gpu.alloc_buffer(B * 4);
    xr = t.gpu.alloc_buffer(B * H * 4);
    qkv = t.gpu.alloc_buffer(B * (kHeads + 2 * kKvHeads) * kHead * 4);
    qb = t.gpu.alloc_buffer(B * kHeads * kHead * 4);
    att = t.gpu.alloc_buffer(B * kHeads * kHead * 4);
    ffn = t.gpu.alloc_buffer(B * F * 4);
    rms = t.gpu.alloc_buffer(B * 4);
    raw = t.gpu.alloc_buffer(B * H * 4);
    proj = t.gpu.alloc_buffer(B * kCode * 4);
    codes = t.gpu.alloc_buffer(B * kCode * 4);
    pk = t.gpu.alloc_buffer(B * 3 * kRank * 4);
    msg = t.gpu.alloc_buffer(B * kRank * 4);
    delta = t.gpu.alloc_buffer(B * H * 4);
    ctxh = t.gpu.alloc_buffer(S * H * 4);
    kvo = t.gpu.alloc_buffer(S * ctx_kv.rows * 4);
    logits = t.gpu.alloc_buffer(B * V * 4);
    top = t.gpu.alloc_buffer(B * kGroups * kTopK * 8);
    lse = t.gpu.alloc_buffer(B * kGroups * 8);
    no_seen = t.gpu.alloc_buffer(V);
    memset(no_seen.cpu, 0, no_seen.bytes);
    t.set_capture(cap);
    t.gpu.check_budget("dspine");
    MINF_LOG("dspine: block up to %u, window %u, draft context capacity %u", max_block, window, cache_ctx);
}

void DspineGpu::mm(uint64_t a, uint32_t lda, uint64_t b, uint64_t c, uint32_t ldc, uint32_t rows, uint32_t n, uint32_t k) {
    if (k % 256 || rows > 16) MINF_FAIL("dspine: bf16 matmul of %u rows with k=%u", rows, k);
    const SpnMm p{rows, n, k, lda, ldc};
    t.gpu.dispatch("spn_mm", (n + 31) / 32, 1, 256, {a, b, c}, &p, sizeof(p));
    t.gpu.barrier();
}

// Appends draft context K/V for the target hidden rows now in t.cap (positions ctx_len ..).
void DspineGpu::encode_append(uint32_t rows) {
    const uint32_t H = (uint32_t)t.cfg.hidden, K = fc.k;
    if (ctx_len + rows > t.max_ctx) MINF_FAIL("dspine: draft context full (%u tokens)", t.max_ctx);
    if (rows <= t.max_batch()) {
        t.gemv_batch("", fc, t.cap.addr, ctxh.addr, nullptr, rows);
        t.gpu.barrier();
        t.gemv_batch("norm", ctx_kv, ctxh.addr, kvo.addr, hidden_norm, rows);
        t.gpu.barrier();
    } else {
        const uint32_t sub = (uint32_t)std::min<uint64_t>(t.pf_a.bytes / K, t.pf_as.bytes / (K / 64 * 8));
        for (uint32_t r0 = 0; r0 < rows; r0 += sub)
            t.gemm(fc, t.cap.addr + (uint64_t)r0 * K * 4, K, nullptr, false, ctxh.addr + (uint64_t)r0 * H * 4, false, std::min(sub, rows - r0));
        t.gemm(ctx_kv, ctxh.addr, H, hidden_norm, false, kvo.addr, false, rows);
    }
    for (uint32_t l = 0; l < kLayers; l++) {
        const SpnPrep p{0, kKvHeads, ctx_len, cache_ctx, ctx_kv.rows, l * 2 * kKvHeads * kHead, (l * 2 + 1) * kKvHeads * kHead, eps, theta};
        const Layer &L = layers[l];
        t.gpu.dispatch("spn_prep", kKvHeads, rows, kHead,
                       {kvo.addr, t.gpu.addr(*L.k_norm), t.gpu.addr(*L.k_norm), qb.addr, L.kc.addr, L.vc.addr}, &p, sizeof(p));
    }
    t.gpu.barrier();
    ctx_len += rows;
}

void DspineGpu::encode_bridge(uint32_t l, uint32_t T) {
    const uint32_t H = (uint32_t)t.cfg.hidden;
    const uint32_t rp[2] = {H, l == kLayers - 1};
    t.gpu.dispatch("spn_rms", T, 1, 256, {xr.addr, rms.addr, raw.addr}, rp, sizeof(rp));
    t.gpu.barrier();
    mm(xr.addr, H, t.gpu.addr(*read) + (uint64_t)l * kCode * H * 2, proj.addr, kCode, T, kCode, H);
    const SpnCode cp{kCode, (uint32_t)anchor, bridge_eps};
    t.gpu.dispatch("spn_code", T, 1, 256, {proj.addr, rms.addr, t.gpu.addr(*codebook), codes.addr}, &cp, sizeof(cp));
    t.gpu.barrier();
    mm(codes.addr, kCode, t.gpu.addr(*packed), pk.addr, 3 * kRank, T, 3 * kRank, kCode);
    const uint32_t rank = kRank;
    t.gpu.dispatch("spn_msg", kRank / 256, T, 256, {pk.addr, t.gpu.addr(*gate_bias), msg.addr}, &rank, sizeof(rank));
    t.gpu.barrier();
    mm(msg.addr, kRank, t.gpu.addr(*write_w) + (uint64_t)l * H * kRank * 2, delta.addr, H, T, H, kRank);
    t.gpu.dispatch("spn_write", H / 256, T, 256, {xr.addr, rms.addr, delta.addr}, &H, sizeof(H));
    t.gpu.barrier();
}

void DspineGpu::encode_draft(uint32_t T) {
    const uint32_t H = (uint32_t)t.cfg.hidden, V = (uint32_t)t.cfg.vocab;
    uint32_t *tk = (uint32_t *)tok.cpu;
    tk[0] = (uint32_t)anchor;
    for (uint32_t i = 1; i < T; i++) tk[i] = mask_token;
    const uint32_t ep[2] = {H, 0};
    t.gpu.dispatch("embed_q4", (H / 8 + 255) / 256, T, 256, {t.gpu.addr(*t.embed.w), t.gpu.addr(*t.embed.sb), xr.addr, tok.addr}, ep, sizeof(ep));
    t.gpu.barrier();
    for (uint32_t l = 0; l < kLayers; l++) {
        const Layer &L = layers[l];
        t.gemv_batch("norm", L.attn_in, xr.addr, qkv.addr, L.in_norm, T);
        t.gpu.barrier();
        const SpnPrep pp{kHeads, kKvHeads, ctx_len, cache_ctx, L.attn_in.rows, kHeads * kHead, (kHeads + kKvHeads) * kHead, eps, theta};
        t.gpu.dispatch("spn_prep", kHeads + kKvHeads, T, kHead,
                       {qkv.addr, t.gpu.addr(*L.q_norm), t.gpu.addr(*L.k_norm), qb.addr, L.kc.addr, L.vc.addr}, &pp, sizeof(pp));
        t.gpu.barrier();
        const SpnAttn ap{kHeads, kKvHeads, ctx_len, T, cache_ctx, window, 1.0f / std::sqrt((float)kHead)};
        t.gpu.dispatch("spn_attn", kHeads, 1, 128, {qb.addr, L.kc.addr, L.vc.addr, att.addr}, &ap, sizeof(ap));
        t.gpu.barrier();
        t.gemv_batch("add", L.attn_out, att.addr, xr.addr, nullptr, T);
        t.gpu.barrier();
        t.gemv_batch("swiglu_norm", L.gate_up, xr.addr, ffn.addr, L.post_norm, T);
        t.gpu.barrier();
        t.gemv_batch("add", L.down, ffn.addr, xr.addr, nullptr, T);
        t.gpu.barrier();
        encode_bridge(l, T);
    }
    t.gemv_batch("norm", t.lm_head, xr.addr + (uint64_t)H * 4, logits.addr, norm, T - 1);
    t.gpu.barrier();
    for (uint32_t b = 0; b + 1 < T; b++) {
        const TopParams sp{V, kTopK, kGroups, 0, 0.0f, 1.0f};
        t.gpu.dispatch("topk_partial", kGroups, 1, 128, {logits.addr + (uint64_t)b * V * 4, no_seen.addr, top.addr + (uint64_t)b * kGroups * kTopK * 8},
                       &sp, sizeof(sp));
        t.gpu.dispatch("lse_partial", kGroups, 1, 128, {logits.addr + (uint64_t)b * V * 4, lse.addr + (uint64_t)b * kGroups * 8}, &sp, sizeof(sp));
    }
}

// Serial last-write refinement: walk the rows, scoring each row's top-16 candidates given the previous draft token, then pick or sample one.
std::vector<int32_t> DspineGpu::tail(uint32_t T, const Sampler *s) {
    const uint32_t H = (uint32_t)t.cfg.hidden, words = H / 8, groups = H / 64;
    const uint8_t *hw = t.lm_head.w->data, *hs = t.lm_head.sb->data;
    std::vector<int32_t> out;
    std::vector<std::pair<float, uint32_t>> c;
    std::vector<float> rn(H), m(kRank);
    int32_t prev = anchor;
    conf.clear();
    q.clear();
    const bool sample = s && s->params.temperature > 0;
    const bool pen = s && (s->params.presence_penalty != 0 || s->params.repetition_penalty != 1);
    std::unordered_set<int32_t> seen;
    if (pen) seen.insert(s->seen.begin(), s->seen.end());
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (uint32_t i = 0; i + 1 < T; i++) {
        const float *tp = (const float *)top.cpu + (uint64_t)i * kGroups * kTopK * 2;
        c.clear();
        for (uint32_t j = 0; j < kGroups * kTopK; j++) {
            uint32_t id;
            memcpy(&id, &tp[2 * j + 1], 4);
            if (id != 0xFFFFFFFFu) c.push_back({tp[2 * j], id});
        }
        if (c.size() < kTopK) MINF_FAIL("dspine: only %zu draft candidates", c.size());
        std::partial_sort(c.begin(), c.begin() + kTopK, c.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::sort(c.begin(), c.begin() + kTopK, [](const auto &a, const auto &b) { return a.second < b.second; });
        const uint32_t row = i + 1;
        const float *rr = (const float *)raw.cpu + (uint64_t)row * H, r_rms = ((const float *)rms.cpu)[row];
        const float *gq = (const float *)pk.cpu + (uint64_t)row * 3 * kRank;
        for (uint32_t h = 0; h < H; h++) rn[h] = rr[h] * norm_w[h];
        const uint8_t *sv = tsv->data + (uint64_t)prev * 2 * kRank * 2;
        for (uint32_t r = 0; r < kRank; r++) m[r] = bf16f(sv + (kRank + r) * 2) / (1.0f + std::exp(-(gq[r] + bf16f(sv + r * 2) + gate_b[r])));
        std::vector<Candidate> d(kTopK);
        for (uint32_t k = 0; k < kTopK; k++) {
            const uint32_t id = c[k].second;
            const uint32_t *wr = (const uint32_t *)hw + (uint64_t)id * words;
            const uint8_t *sr = hs + (uint64_t)id * groups * 4;
            float base = 0;
            for (uint32_t g = 0; g < groups; g++) {
                const float sc = bf16f(sr + 4 * g), bi = bf16f(sr + 4 * g + 2);
                float acc = 0, sum = 0;
                for (uint32_t w = 0; w < 8; w++) {
                    const uint32_t v = wr[g * 8 + w] ^ 0x88888888u;
                    for (uint32_t e = 0; e < 8; e++) {
                        const float x = rn[g * 64 + w * 8 + e];
                        acc += x * (float)((v >> (4 * e)) & 15);
                        sum += x;
                    }
                }
                base += sc * acc + bi * sum;
            }
            const uint8_t *tr = tg->data + (uint64_t)id * kRank * 2;
            float w = 0;
            for (uint32_t r = 0; r < kRank; r++) w += m[r] * bf16f(tr + r * 2);
            float score = base + r_rms * w;
            if (pen && seen.count((int32_t)id)) {
                if (s->params.repetition_penalty != 1) score = score > 0 ? score / s->params.repetition_penalty : score * s->params.repetition_penalty;
                score -= s->params.presence_penalty;
            }
            d[k] = {(int32_t)id, score};
        }
        std::sort(d.begin(), d.end(), [](const Candidate &a, const Candidate &b) { return a.p > b.p || (a.p == b.p && a.id < b.id); });
        if (sample && s->params.top_k > 0 && s->params.top_k < (int)kTopK) d.resize((size_t)s->params.top_k);
        d = sample ? s->finish(d) : std::vector<Candidate>{{d[0].id, 1.0f}};
        const int32_t pick = sample ? s->pick(d, uni(rng)) : d[0].id;
        q.push_back(std::move(d));
        float pick_logit = 0;
        for (uint32_t k = 0; k < kTopK; k++)
            if ((int32_t)c[k].second == pick) pick_logit = c[k].first;
        const float *lp = (const float *)lse.cpu + (uint64_t)i * kGroups * 2;
        float M = -INFINITY, S = 0;
        for (uint32_t g = 0; g < kGroups; g++) {
            if (lp[2 * g] == -INFINITY) continue;
            const float mn = std::max(M, lp[2 * g]);
            S = (M == -INFINITY ? 0.0f : S * std::exp(M - mn)) + lp[2 * g + 1] * std::exp(lp[2 * g] - mn), M = mn;
        }
        conf.push_back(std::exp(pick_logit - M) / S);
        out.push_back(pick);
        if (pen) seen.insert(pick);
        prev = pick;
    }
    return out;
}

// Verifies the prefix of [anchor, drafts] that maximizes expected tokens per ms, from calibrated draft confidences and the cost tables.
uint32_t DspineGpu::verify_len(uint32_t T) const {
    const float kctx = (float)ctx_len / 1024.0f, draft = kDraftMs[T];
    float e = 1.0f, p = 1.0f, best = 0.0f;
    uint32_t nb = 2;
    for (uint32_t i = 0; i + 1 < T; i++) {
        const float c = conf[i];
        uint32_t k = 0;
        while (c < kConfEdge[k]) k++;
        p *= kConfAccept[k];
        e += p;
        const uint32_t n = i + 2;
        const float v = e / (draft + (t.tensor ? kVerifyMs[n] : kVerifyGemvMs[n]) + kctx * (0.3f + 0.04f * (float)n));
        if (v > best) best = v, nb = n;
    }
    return nb;
}

void DspineGpu::sync() {
    if (t.pos == 0) ctx_len = 0;
    if (ctx_len != t.pos) MINF_FAIL("dspine: draft context has %u rows but the target %u", ctx_len, t.pos);
}

void DspineGpu::prefill(const int32_t *toks, uint32_t n) {
    sync();
    if (n == 0) return;
    t.on_prefill_chunk = [this](uint32_t P, uint32_t rows) {
        if (P != ctx_len) MINF_FAIL("dspine: prefill chunk at %u but the draft context has %u rows", P, ctx_len);
        encode_append(rows);
    };
    t.prefill(toks, n, nullptr);
    t.on_prefill_chunk = nullptr;
}

int32_t DspineGpu::first(int32_t last, Sampler *s) {
    sync();
    if (s) rng.seed(s->params.seed ^ 0x9e3779b97f4a7c15ull);
    anchor = s ? s->speculate(t.forward_batch(&last, 1), (size_t)t.cfg.vocab, {last}).back() : t.verify(&last, 1)[0];
    pending = 1;
    recent = 16.0f;
    return anchor;
}

void DspineGpu::snapshot(uint32_t n, std::vector<uint8_t> &out) const {
    if (n != ctx_len) MINF_FAIL("dspine: snapshot of %u tokens but the draft context has %u", n, ctx_len);
    const uint64_t row = (uint64_t)n * kHead * 2, stride = (uint64_t)cache_ctx * kHead * 2;
    out.resize(kLayers * 2 * kKvHeads * row);
    uint8_t *o = out.data();
    for (const Layer &L : layers)
        for (const GpuBuf *b : {&L.kc, &L.vc})
            for (uint32_t h = 0; h < kKvHeads; h++) memcpy(o, (const uint8_t *)b->cpu + h * stride, row), o += row;
}

void DspineGpu::restore(const std::vector<uint8_t> &s, uint32_t n) {
    const uint64_t row = (uint64_t)n * kHead * 2, stride = (uint64_t)cache_ctx * kHead * 2;
    if (n > t.max_ctx || s.size() != kLayers * 2 * kKvHeads * row) MINF_FAIL("dspine: saved draft state does not hold %u tokens", n);
    const uint8_t *o = s.data();
    for (Layer &L : layers)
        for (GpuBuf *b : {&L.kc, &L.vc})
            for (uint32_t h = 0; h < kKvHeads; h++) memcpy((uint8_t *)b->cpu + h * stride, o, row), o += row;
    ctx_len = n;
}

const std::vector<int32_t> &DspineGpu::step(uint32_t max_T, Sampler *s) {
    if (max_T < 2 || max_T > max_block || max_T > t.max_batch()) MINF_FAIL("dspine: block %u outside 2..%u", max_T, std::min(max_block, t.max_batch()));
    const uint32_t T = recent < kSmallBelow ? std::min(max_T, kSmallBlock) : max_T;
    t.gpu.begin();
    t.encode_rollback(pending - 1);
    encode_append(pending);
    encode_draft(T);
    t.gpu.end_and_wait();
    std::vector<int32_t> in{anchor};
    for (int32_t d : tail(T, s)) in.push_back(d);
    const uint32_t nb = verify_len(T);
    in.resize(nb);
    if (s) {
        const std::vector<std::vector<Candidate>> qn(q.begin(), q.begin() + nb - 1);
        emitted = s->speculate(t.forward_batch(in.data(), nb), (size_t)t.cfg.vocab, in, &qn);
    } else {
        const std::vector<int32_t> &out = t.verify(in.data(), nb);
        uint32_t a = 0;
        while (a + 1 < nb && in[a + 1] == out[a]) a++;
        emitted.assign(in.begin() + 1, in.begin() + 1 + a);
        emitted.push_back(out[a]);
    }
    const uint32_t a = (uint32_t)emitted.size() - 1;
    pending = a + 1;
    anchor = emitted.back();
    // A small block accepted in full counts as a long run, so the next round drafts the full block.
    recent = 0.7f * recent + 0.3f * (a + 1 == T && T < max_T ? 16.0f : (float)a);
    rounds++;
    accepted += a;
    verified += nb - 1;
    return emitted;
}
