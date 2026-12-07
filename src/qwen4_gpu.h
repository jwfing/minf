#pragma once
#include "gpu.h"
#include "qwen4_ref.h"
#include "sampler.h"

#include <string>
#include <unordered_map>
#include <vector>

struct Qwen4Gpu {
    Qwen4Config cfg;
    WeightFile wf;
    Gpu gpu;
    uint32_t max_ctx;
    struct QMat {
        const Tensor *w = nullptr, *sb = nullptr;
        uint32_t rows = 0, k = 0;
    };
    struct HyperConn {
        const Tensor *norm = nullptr;
        QMat down, up;
    };
    struct Layer {
        bool linear = false;
        int ple = -1;
        HyperConn attn_hc, mlp_hc;
        QMat proj_in, proj_out;
        const Tensor *conv = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *gnorm = nullptr;
        const Tensor *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr, *router = nullptr;
        QMat experts_gate_up, experts_down, shared_gate_up, shared_down, shared_gate;
        std::vector<QMat> ple_tables;
        QMat ple_kv;
        const Tensor *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr;
        // idx_raw: each position's raw indexer key; idx_blk: pooled, normed and roped key of each complete 4-token block.
        GpuBuf conv_state[2], ssm[2], kcache, vcache, idx_raw, idx_blk, ple_ring, ple_hist;
        uint32_t cur = 0;
    };
    std::vector<Layer> layers;
    HyperConn mix;
    QMat embed, lm_head;
    GpuBuf streams, down, inv, mixed, proj, lin_y, q, part, att, gate, router, sel, sel_w, moe_h, ffn;
    GpuBuf ple_rows, emb, ple_kv, logits, tokens, seen, top;
    // QSA indexer queries, block scores and selection rows, for up to kPrefillRows query rows.
    GpuBuf idx_q, idx_score, idx_sel;
    static constexpr uint32_t kPrefillRows = 2048;
    // Batched prefill buffers, one row per prompt token of a chunk.
    GpuBuf pf_tok, pf_st, pf_n, pf_up, pf_dn, pf_act, pf_inj, pf_proj, pf_y, pf_q, pf_o, pf_a, pf_ffn, pf_sg, pf_sd;
    GpuBuf pf_logits, pf_ids, pf_wts, pf_offs, pf_list, pf_chunks, pf_xg, pf_ag, pf_part, pf_rows;
    // Half copies of the dense weights of even and odd layers for long prefill chunks, and where each matrix's copy lives.
    GpuBuf pf_wh[2];
    std::unordered_map<const QMat *, uint64_t> pf_wh_at;
    uint32_t pos = 0;

    Qwen4Gpu(const std::string &mtw_dir, uint32_t max_ctx);
    // Logits for the next token; layer_out gets the streams after the embedding and after each layer.
    const float *forward(int32_t token, std::vector<float> *layer_out = nullptr);
    // Batched in chunks when the GPU has tensor units, else token by token; next_token leaves the greedy next token in tokens[1].
    void prefill(const int32_t *toks, uint32_t n, bool next_token = false, float presence = 0.0f, float repetition = 1.0f);
    // Prefills all n tokens and returns the greedy next token.
    int32_t prefill_next(const int32_t *toks, uint32_t n, float presence, float repetition);
    const std::vector<int32_t> &greedy(int32_t token, uint32_t n, float presence, float repetition);
    const std::vector<Candidate> &forward_top(int32_t token, uint32_t k, float presence, float repetition);
    void mark_seen(int32_t token);
    void reset();
    // Runs one prefill and one decode step so that the first request does not pay for pipeline compilation.
    void warmup();

private:
    std::vector<int32_t> greedy_out;
    std::vector<Candidate> top_out;
    void gemv(const char *kernel, const QMat &m, uint64_t in, uint64_t out, uint32_t rows = 0);
    void encode_hyper(const HyperConn &hc);
    void gemv_inject(const QMat &m, uint64_t in);
    void encode_ple(Layer &L, uint32_t slot);
    void encode_moe(Layer &L);
    void encode_layer(Layer &L, uint32_t slot);
    // Indexer keys of rows queries from p0 (attention projections at proj), and their QSA selection rows when some query selects (returns true).
    bool encode_indexer(Layer &L, uint64_t proj, uint32_t p0, uint32_t rows);
    void encode_step(uint32_t slot, std::vector<float> *layer_out);
    void encode_top(uint32_t k, float presence, float repetition);
    // Greedy token from the logits into tokens[slot], marked as seen.
    void encode_argmax(uint32_t slot, float presence, float repetition);
    void prefill_steps(const int32_t *toks, uint32_t n);
    void alloc_prefill(uint32_t max_proj);
    void pf_gemm(const QMat &m, uint64_t in, uint32_t in_stride, bool swiglu, uint64_t out, uint32_t rows);
    // out = in (half, [rows, m.k]) times m.
    void pf_mm(const QMat &m, uint64_t in, uint64_t out, uint32_t rows);
    // normed: the streams' norm for hc is already in pf_n.
    void pf_hyper(const HyperConn &hc, uint32_t rows, bool normed);
    void pf_ple(Layer &L, uint32_t p0, uint32_t rows);
    // next: the hyper-connection that reads the streams after this layer without a PLE in between, whose norm is then fused into the last update.
    void pf_moe(Layer &L, uint32_t rows, const HyperConn *next);
    void pf_layer(Layer &L, uint32_t p0, uint32_t rows, bool normed, const Layer *next);
    // Fills L's half weight copies; no barrier, so it can run beside other work.
    void pf_dequant(const Layer &L);
};
