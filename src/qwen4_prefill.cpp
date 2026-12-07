#include "qwen4_gpu.h"
#include "qwen4_params.h"

#include "log.h"

#include <algorithm>
#include <cmath>

using namespace qwen4_params;

namespace {

// From kDequantRows prompt rows, a dense GEMM first dequantizes its weights to half: the device-memory matmul2d then outruns the staged tiles.
const uint32_t kGroupThreads = 1024, kMoeChunk = 64, kDequantRows = 512;

uint32_t max_chunks(const Qwen4Config &c, uint32_t rows) { return (rows * (uint32_t)c.top_k + kMoeChunk - 1) / kMoeChunk + (uint32_t)c.experts; }

template <typename L> std::vector<const Qwen4Gpu::QMat *> dense_mats(const L &l) {
    return {&l.proj_in, &l.proj_out, &l.shared_gate_up, &l.shared_gate, &l.shared_down, &l.attn_hc.down, &l.mlp_hc.down, &l.attn_hc.up, &l.mlp_hc.up, &l.ple_kv};
}

}

void Qwen4Gpu::alloc_prefill(uint32_t max_proj) {
    const Qwen4Config &c = cfg;
    const uint64_t P = kPrefillRows, H = c.hidden, N = H * c.hc, A = P * c.top_k;
    const uint64_t y_cols = std::max<uint64_t>({(uint64_t)c.lin_v_heads * c.lin_v_dim, (uint64_t)c.heads * c.head_dim, (uint64_t)c.ple_dim});
    const uint64_t max_k = std::max<uint64_t>({N, y_cols, (uint64_t)c.shared_ffn});
    pf_tok = gpu.alloc_buffer(P * 4);
    pf_st = gpu.alloc_buffer(P * N * 4);
    pf_n = gpu.alloc_buffer(P * N * 4);
    pf_up = gpu.alloc_buffer(P * N * 4);
    pf_dn = gpu.alloc_buffer(P * (c.hc_lowrank + c.hc) * 4);
    pf_act = gpu.alloc_buffer(P * c.hc_lowrank * 4);
    pf_inj = gpu.alloc_buffer(P * 16);
    pf_proj = gpu.alloc_buffer(P * std::max<uint64_t>(max_proj, N + H) * 4);
    pf_y = gpu.alloc_buffer(P * y_cols * 4);
    pf_q = gpu.alloc_buffer(P * c.heads * c.head_dim * 4);
    pf_o = gpu.alloc_buffer(P * H * 4);
    pf_a = gpu.alloc_buffer(P * max_k * 2);
    pf_ffn = gpu.alloc_buffer(P * 2 * c.shared_ffn * 4);
    pf_sg = gpu.alloc_buffer(P * 4);
    pf_sd = gpu.alloc_buffer(P * H * 4);
    pf_logits = gpu.alloc_buffer(P * c.experts * 4);
    pf_ids = gpu.alloc_buffer(A * 4);
    pf_wts = gpu.alloc_buffer(A * 4);
    pf_offs = gpu.alloc_buffer((c.experts + 1) * 4);
    pf_list = gpu.alloc_buffer(A * 4);
    uint64_t wh = 0;
    for (const Layer &L : layers) {
        uint64_t sum = 0;
        for (const QMat *m : dense_mats(L)) sum += (uint64_t)m->rows * m->k * 2;
        wh = std::max(wh, sum);
    }
    pf_wh[0] = gpu.alloc_buffer(wh);
    pf_wh[1] = gpu.alloc_buffer(wh);
    for (size_t i = 0; i < layers.size(); i++) {
        uint64_t at = pf_wh[i % 2].addr;
        for (const QMat *m : dense_mats(layers[i])) {
            pf_wh_at[m] = at;
            at += (uint64_t)m->rows * m->k * 2;
        }
    }
    pf_chunks = gpu.alloc_buffer((1 + 2 * (uint64_t)max_chunks(c, kPrefillRows)) * 4);
    pf_xg = gpu.alloc_buffer(A * H * 2);
    pf_ag = gpu.alloc_buffer(A * c.moe_ffn * 2);
    pf_part = gpu.alloc_buffer(A * H * 2);
    pf_rows = gpu.alloc_buffer(P * 32 * 8);
}

void Qwen4Gpu::pf_gemm(const QMat &m, uint64_t in, uint32_t in_stride, bool swiglu, uint64_t out, uint32_t rows) {
    Q4MmParams p{rows, m.rows, m.k, in_stride, swiglu};
    gpu.dispatch("q4pf_half", (m.k + 255) / 256, rows, 256, {in, pf_a.addr}, &p, sizeof(p));
    gpu.barrier();
    pf_mm(m, pf_a.addr, out, rows);
}

void Qwen4Gpu::pf_mm(const QMat &m, uint64_t in, uint64_t out, uint32_t rows) {
    Q4MmParams p{rows, m.rows, m.k, m.k, 0};
    if (rows < kDequantRows) {
        gpu.dispatch("q4pf_mm", (m.rows + 63) / 64, (rows + 63) / 64, 128, {gpu.addr(*m.w), gpu.addr(*m.sb), in, out}, &p, sizeof(p));
    } else {
        // Narrow matrices (the hyper-connection down projection) fill 32-row tiles better than 128-row ones.
        if (m.rows < 512)
            gpu.dispatch("q4pf_hmm_narrow", (m.rows + 31) / 32, (rows + 127) / 128, 128, {pf_wh_at.at(&m), in, out}, &p, sizeof(p));
        else
            gpu.dispatch("q4pf_hmm", (m.rows + 127) / 128, (rows + 31) / 32, 128, {pf_wh_at.at(&m), in, out}, &p, sizeof(p));
    }
    gpu.barrier();
}

void Qwen4Gpu::pf_hyper(const HyperConn &hc, uint32_t rows, bool normed) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden;
    PfParams pp{rows, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, hc.down.rows, (uint32_t)c.top_k, (uint32_t)c.experts, c.eps};
    if (!normed) {
        gpu.dispatch("q4pf_hc_norm", c.hc, rows, 256, {pf_st.addr, gpu.addr(*hc.norm), pf_n.addr}, &pp, sizeof(pp));
        gpu.barrier();
    }
    pf_mm(hc.down, pf_n.addr, pf_dn.addr, rows);
    gpu.dispatch("q4pf_hc_act", rows, 1, 256, {pf_dn.addr, pf_act.addr, pf_inj.addr}, &pp, sizeof(pp));
    gpu.barrier();
    Q4MmParams up{rows, hc.up.rows, hc.up.k, H, 0};
    const bool dev = rows >= kDequantRows;
    gpu.dispatch(dev ? "q4pf_hc_up_mix_dev" : "q4pf_hc_up_mix", H / 16, (rows + 63) / 64, 128,
                 {gpu.addr(*hc.up.w), gpu.addr(*hc.up.sb), dev ? pf_wh_at.at(&hc.up) : 0, pf_act.addr, pf_n.addr, pf_a.addr}, &up, sizeof(up));
    gpu.barrier();
}

void Qwen4Gpu::pf_ple(Layer &L, uint32_t p0, uint32_t rows) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden, N = H * (uint32_t)c.hc, R = (uint32_t)((c.ple_kernel - 1) * c.ngram);
    PlePfParams pp{};
    for (int i = 0; i < c.ngram; i++) pp.mults[i] = c.ple_mults[L.ple][i];
    for (int h = 0; h < c.ngram_heads(); h++) pp.sizes[h] = c.ple_sizes[L.ple][h];
    pp.ngram = (uint32_t)c.ngram;
    pp.heads_per_ngram = (uint32_t)c.heads_per_ngram;
    pp.eos = (uint32_t)c.eos;
    pp.rows = rows;
    pp.h = H;
    pp.hc = (uint32_t)c.hc;
    pp.pos = p0;
    pp.taps = (uint32_t)c.ple_kernel;
    pp.dilation = (uint32_t)c.ngram;
    pp.dim = (uint32_t)(c.ple_dim / c.ngram_heads());
    pp.ple_dim = (uint32_t)c.ple_dim;
    pp.eps = c.eps;
    gpu.dispatch("q4pf_ple_rows", 1, 1, kGroupThreads, {pf_tok.addr, L.ple_hist.addr, pf_rows.addr}, &pp, sizeof(pp));
    gpu.barrier();
    for (int h = 0; h < c.ngram_heads(); h++) {
        pp.head = (uint32_t)h;
        gpu.dispatch("q4pf_ple_embed", 1, rows, pp.dim / 8, {gpu.addr(*L.ple_tables[h].w), gpu.addr(*L.ple_tables[h].sb), pf_rows.addr, pf_y.addr}, &pp,
                     sizeof(pp));
    }
    gpu.barrier();
    pf_gemm(L.ple_kv, pf_y.addr, pp.ple_dim, false, pf_proj.addr, rows);
    gpu.dispatch("q4pf_ple_gate", c.hc, rows, 1024,
                 {pf_st.addr, pf_proj.addr, gpu.addr(*L.ple_norm_key), gpu.addr(*L.ple_norm_query), gpu.addr(*L.ple_norm_conv), pf_up.addr, pf_n.addr}, &pp,
                 sizeof(pp));
    gpu.barrier();
    gpu.dispatch("q4pf_ple_conv", (N + 255) / 256, rows, 256, {pf_st.addr, pf_up.addr, pf_n.addr, gpu.addr(*L.ple_conv), L.ple_ring.addr}, &pp, sizeof(pp));
    gpu.barrier();
    gpu.dispatch("q4pf_ple_ring", (N + 255) / 256, std::min(rows, R), 256, {pf_n.addr, L.ple_ring.addr}, &pp, sizeof(pp));
    gpu.barrier();
}

void Qwen4Gpu::pf_moe(Layer &L, uint32_t rows, const HyperConn *next) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden, F = (uint32_t)c.moe_ffn, A = rows * (uint32_t)c.top_k, chunks = max_chunks(c, rows);
    PfParams pp{rows, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, 0, (uint32_t)c.top_k, (uint32_t)c.experts, c.eps};
    gpu.dispatch("q4pf_router", ((uint32_t)c.experts + 63) / 64, (rows + 63) / 64, 128, {gpu.addr(*L.router), pf_a.addr, pf_logits.addr}, &pp, sizeof(pp));
    pf_mm(L.shared_gate_up, pf_a.addr, pf_ffn.addr, rows);
    pf_mm(L.shared_gate, pf_a.addr, pf_sg.addr, rows);
    gpu.dispatch("q4pf_route", (rows + 1) / 2, 1, 64, {pf_logits.addr, pf_ids.addr, pf_wts.addr}, &pp, sizeof(pp));
    gpu.barrier();
    const uint32_t gp[2] = {A, (uint32_t)c.experts};
    gpu.dispatch("moe_group", 1, 1, kGroupThreads, {pf_ids.addr, pf_offs.addr, pf_list.addr, pf_chunks.addr}, gp, sizeof(gp));
    gpu.barrier();
    const uint32_t xp[3] = {A, H, (uint32_t)c.top_k};
    gpu.dispatch("q4pf_gather", (H / 4 + 255) / 256, A, 256, {pf_a.addr, pf_list.addr, pf_xg.addr}, xp, sizeof(xp));
    gpu.barrier();
    pf_gemm(L.shared_down, pf_ffn.addr, 2 * F, true, pf_sd.addr, rows);
    Q4MoeMmParams gu{F, H, 2 * F};
    gpu.dispatch("q4pf_moe_gate_up", F / 32, chunks, 128,
                 {gpu.addr(*L.experts_gate_up.w), gpu.addr(*L.experts_gate_up.sb), pf_offs.addr, pf_list.addr, pf_xg.addr, pf_ag.addr, pf_chunks.addr}, &gu,
                 sizeof(gu));
    gpu.barrier();
    Q4MoeMmParams dn{H, F, H};
    gpu.dispatch("q4pf_moe_down", H / 64, chunks, 128,
                 {gpu.addr(*L.experts_down.w), gpu.addr(*L.experts_down.sb), pf_offs.addr, pf_list.addr, pf_ag.addr, pf_part.addr, pf_chunks.addr}, &dn,
                 sizeof(dn));
    gpu.barrier();
    if (next)
        gpu.dispatch("q4pf_combine_norm", rows, 1, 256,
                     {pf_part.addr, pf_wts.addr, pf_sd.addr, pf_sg.addr, pf_inj.addr, pf_st.addr, gpu.addr(*next->norm), pf_n.addr}, &pp, sizeof(pp));
    else
        gpu.dispatch("q4pf_moe_combine", (H + 255) / 256, rows, 256, {pf_part.addr, pf_wts.addr, pf_sd.addr, pf_sg.addr, pf_inj.addr, pf_st.addr}, &pp,
                     sizeof(pp));
    gpu.barrier();
}

void Qwen4Gpu::pf_dequant(const Layer &L) {
    for (const QMat *m : dense_mats(L)) {
        if (!m->rows) continue;
        const bool hc_up = m == &L.attn_hc.up || m == &L.mlp_hc.up;
        Q4MmParams p{0, m->rows, m->k, hc_up ? (uint32_t)cfg.hidden : 0, 0};
        gpu.dispatch(hc_up ? "q4pf_dq_hc" : "q4pf_dq", (m->rows * m->k / 32 + 255) / 256, 1, 256, {gpu.addr(*m->w), gpu.addr(*m->sb), pf_wh_at.at(m)}, &p,
                     sizeof(p));
    }
}

void Qwen4Gpu::pf_layer(Layer &L, uint32_t p0, uint32_t rows, bool normed, const Layer *next) {
    const Qwen4Config &c = cfg;
    const uint32_t H = (uint32_t)c.hidden, stride = L.proj_in.rows;
    if (L.ple >= 0) pf_ple(L, p0, rows);
    pf_hyper(L.attn_hc, rows, normed && L.ple < 0);
    pf_mm(L.proj_in, pf_a.addr, pf_proj.addr, rows);
    if (L.linear) {
        const uint32_t lin_c = (uint32_t)(2 * c.lin_k_heads * c.lin_k_dim + c.lin_v_heads * c.lin_v_dim), vd = (uint32_t)(c.lin_v_heads * c.lin_v_dim);
        DnPfParams dp{rows, stride, lin_c, (uint32_t)c.lin_k_heads, (uint32_t)c.lin_v_heads, lin_c, lin_c + vd, lin_c + vd + (uint32_t)c.lin_v_heads, c.eps};
        const uint32_t in = L.cur, out = L.cur ^ 1;
        L.cur ^= 1;
        gpu.dispatch("q4pf_dn_conv", lin_c / 128, rows, 128, {pf_proj.addr, gpu.addr(*L.conv), L.conv_state[in].addr, pf_n.addr}, &dp, sizeof(dp));
        gpu.dispatch("q4pf_dn_conv_state", (lin_c + 255) / 256, 3, 256, {pf_proj.addr, L.conv_state[in].addr, L.conv_state[out].addr}, &dp, sizeof(dp));
        gpu.barrier();
        gpu.dispatch("q4pf_dn_scan", c.lin_v_heads, 2, 256,
                     {pf_proj.addr, pf_n.addr, gpu.addr(*L.ssm_a), gpu.addr(*L.dt_bias), L.ssm[in].addr, L.ssm[out].addr, pf_up.addr}, &dp, sizeof(dp));
        // The next layer's weights dequantize beside the sequential scan, which leaves the GPU underused.
        if (next && rows >= kDequantRows) pf_dequant(*next);
        gpu.barrier();
        gpu.dispatch("q4pf_dn_out", c.lin_v_heads, rows, 128, {pf_up.addr, pf_proj.addr, gpu.addr(*L.gnorm), pf_a.addr}, &dp, sizeof(dp));
        gpu.barrier();
        pf_mm(L.proj_out, pf_a.addr, pf_o.addr, rows);
    } else {
        AttnParams ap{(uint32_t)c.heads, (uint32_t)c.kv_heads, (uint32_t)c.rope_dims, p0, max_ctx, 1, c.eps, c.rope_theta, 1.0f / std::sqrt((float)c.head_dim),
                      stride, rows, 0};
        gpu.dispatch("attn_prep", c.heads + c.kv_heads, rows, c.head_dim, {pf_proj.addr, gpu.addr(*L.q_norm), gpu.addr(*L.k_norm), pf_q.addr, L.kcache.addr,
                                                                          L.vcache.addr},
                     &ap, sizeof(ap));
        const bool sel = encode_indexer(L, pf_proj.addr, p0, rows);
        if (next && rows >= kDequantRows) pf_dequant(*next);
        gpu.dispatch(sel ? "attn_prefill_sel" : "attn_prefill", c.heads, (rows + 15) / 16, 128, {pf_q.addr, L.kcache.addr, L.vcache.addr, pf_proj.addr, pf_y.addr, idx_sel.addr},
                     &ap, sizeof(ap));
        gpu.barrier();
        pf_gemm(L.proj_out, pf_y.addr, (uint32_t)(c.heads * c.head_dim), false, pf_o.addr, rows);
    }
    PfParams pp{rows, H, (uint32_t)c.hc, (uint32_t)c.hc_lowrank, 0, (uint32_t)c.top_k, (uint32_t)c.experts, c.eps};
    gpu.dispatch("q4pf_inject_norm", rows, 1, 256, {pf_o.addr, 0, 0, 0, pf_inj.addr, pf_st.addr, gpu.addr(*L.mlp_hc.norm), pf_n.addr}, &pp, sizeof(pp));
    gpu.barrier();
    pf_hyper(L.mlp_hc, rows, true);
    pf_moe(L, rows, next && next->ple < 0 ? &next->attn_hc : nullptr);
}

int32_t Qwen4Gpu::prefill_next(const int32_t *toks, uint32_t n, float presence, float repetition) {
    if (n == 0) MINF_FAIL("qwen4 gpu: empty prompt");
    if (!pf_st.cpu) {
        prefill(toks, n - 1);
        return greedy(toks[n - 1], 1, presence, repetition)[0];
    }
    prefill(toks, n, true, presence, repetition);
    return (int32_t)((const uint32_t *)tokens.cpu)[1];
}

void Qwen4Gpu::prefill(const int32_t *toks, uint32_t n, bool next_token, float presence, float repetition) {
    for (uint32_t i = 0; i < n; i++)
        if (toks[i] < 0 || toks[i] >= cfg.vocab) MINF_FAIL("qwen4 gpu: token %d out of range", toks[i]);
    if (pos + n > max_ctx) MINF_FAIL("qwen4 gpu: context full (%u tokens)", max_ctx);
    if (!pf_st.cpu) return prefill_steps(toks, n);
    const uint32_t H = (uint32_t)cfg.hidden;
    for (uint32_t done = 0; done < n;) {
        const uint32_t rows = std::min(n - done, kPrefillRows);
        for (uint32_t i = 0; i < rows; i++) ((uint32_t *)pf_tok.cpu)[i] = (uint32_t)toks[done + i];
        gpu.begin();
        if (rows >= kDequantRows) pf_dequant(layers[0]);
        EmbedParams ep{H, 0};
        gpu.dispatch("embed_q4", (H / 8 + 255) / 256, rows, 256, {gpu.addr(*embed.w), gpu.addr(*embed.sb), pf_o.addr, pf_tok.addr}, &ep, sizeof(ep));
        gpu.barrier();
        PfParams pp{rows, H, (uint32_t)cfg.hc, 0, 0, 0, 0, cfg.eps};
        gpu.dispatch("q4pf_tile", (H + 255) / 256, rows, 256, {pf_o.addr, pf_st.addr}, &pp, sizeof(pp));
        gpu.barrier();
        for (size_t i = 0; i < layers.size(); i++)
            pf_layer(layers[i], pos, rows, i > 0, i + 1 < layers.size() ? &layers[i + 1] : nullptr);
        if (next_token && done + rows == n) {
            // The last row's streams go through the decode path's output head, so the first generated token needs no decode step.
            const uint32_t n4 = H * (uint32_t)cfg.hc / 4;
            gpu.dispatch("ink_copy", (n4 + 255) / 256, 1, 256, {pf_st.addr + (uint64_t)(rows - 1) * n4 * 16, streams.addr}, &n4, sizeof(n4));
            gpu.barrier();
            encode_hyper(mix);
            gemv("gemv_q4", lm_head, mixed.addr, logits.addr);
            gpu.barrier();
            encode_argmax(1, presence, repetition);
        }
        gpu.end_and_wait();
        pos += rows;
        done += rows;
    }
}
