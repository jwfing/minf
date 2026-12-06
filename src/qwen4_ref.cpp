#include "qwen4_ref.h"

#include "cpu_ops.h"
#include "dequant.h"
#include "json.h"
#include "log.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <dispatch/dispatch.h>
#include <numeric>
#include <unordered_map>

namespace {

const uint64_t kGamma = 0x9E3779B97F4A7C15ull, kSeedPrime = 10007;

uint64_t splitmix64(uint64_t v) {
    v += kGamma;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

bool is_prime(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

int get_int(const Json &t, const char *key) { return (int)t.at(key).as_int(); }

std::vector<float> to_f32(const Tensor *t) {
    std::vector<float> v((size_t)(tensor_rows(*t) * tensor_cols(*t)));
    for (int64_t r = 0; r < tensor_rows(*t); r++) dequant_row(*t, r, v.data() + r * tensor_cols(*t));
    return v;
}

// y = rows [row0, row0 + l.out) of l times x; row0 selects one expert of a stacked weight.
void matvec(const QLinear &l, const float *x, float *y, int64_t row0 = 0) {
    const int64_t chunk = 64, n_chunks = (l.out + chunk - 1) / chunk;
    dispatch_apply((size_t)n_chunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
      std::vector<float> row((size_t)l.in);
      const int64_t r1 = std::min(l.out, (int64_t)(c + 1) * chunk);
      for (int64_t r = (int64_t)c * chunk; r < r1; r++) {
          dequant_mlx_row(*l.w, *l.s, *l.b, row0 + r, row.data());
          vDSP_dotpr(row.data(), 1, x, 1, &y[r], (vDSP_Length)l.in);
      }
    });
}

void group_norm(const float *x, const float *w, int groups, int n, float eps, float *y) {
    for (int g = 0; g < groups; g++) rms_norm(x + (size_t)g * n, w + (size_t)g * n, n, eps, y + (size_t)g * n);
}

}

int Qwen4Config::ple_index(int layer) const {
    for (size_t i = 0; i < ple_layers.size(); i++)
        if (ple_layers[i] == layer) return (int)i;
    return -1;
}

Qwen4Config load_qwen4_config(const std::string &dir) {
    const Json j = json_parse_file(dir + "/config.json");
    if (j.at("model_type").as_string() != "qwen4_moe") MINF_FAIL("qwen4: %s is not a qwen4_moe model", dir.c_str());
    const Json &t = j.at("text_config");
    Qwen4Config c;
    c.hidden = get_int(t, "hidden_size");
    c.layers = get_int(t, "num_hidden_layers");
    c.vocab = get_int(t, "vocab_size");
    c.heads = get_int(t, "num_attention_heads");
    c.kv_heads = get_int(t, "num_key_value_heads");
    c.head_dim = get_int(t, "head_dim");
    c.lin_k_heads = get_int(t, "linear_num_key_heads");
    c.lin_v_heads = get_int(t, "linear_num_value_heads");
    c.lin_k_dim = get_int(t, "linear_key_head_dim");
    c.lin_v_dim = get_int(t, "linear_value_head_dim");
    c.conv_kernel = get_int(t, "linear_conv_kernel_dim");
    c.experts = get_int(t, "num_experts");
    c.top_k = get_int(t, "num_experts_per_tok");
    c.moe_ffn = get_int(t, "moe_intermediate_size");
    c.shared_ffn = get_int(t, "shared_expert_intermediate_size");
    c.hc = get_int(t, "hc_count");
    c.hc_lowrank = get_int(t, "hc_lowrank");
    c.idx_heads = get_int(t, "indexer_n_heads");
    c.idx_dim = get_int(t, "indexer_head_dim");
    c.idx_budget = get_int(t, "indexer_budget");
    c.idx_ratio = get_int(t, "indexer_compress_ratio");
    c.ngram = get_int(t, "ngram_size");
    c.heads_per_ngram = get_int(t, "heads_per_ngram");
    c.ple_dim = get_int(t, "ple_embed_dim");
    const Json *pk = t.find("ple_conv_kernel_size");
    c.ple_kernel = pk ? (int)pk->as_int() : 4;
    const Json &eos = t.at("eos_token_id");
    c.eos = (int32_t)(eos.kind == Json::Array ? eos.arr.at(0).as_int() : eos.as_int());
    c.eps = (float)t.at("rms_norm_eps").as_double();
    const Json &rp = t.at("rope_parameters");
    c.rope_theta = (float)rp.at("rope_theta").as_double();
    c.rope_dims = (int)std::lround(c.head_dim * rp.at("partial_rotary_factor").as_double());
    for (const Json &lt : t.at("layer_types").arr) {
        const std::string &s = lt.as_string();
        if (s != "linear_attention" && s != "full_attention" && s != "indexed_attention") MINF_FAIL("qwen4: layer type %s not supported", s.c_str());
        c.linear.push_back(s == "linear_attention");
    }
    if ((int)c.linear.size() != c.layers) MINF_FAIL("qwen4: %zu layer types for %d layers", c.linear.size(), c.layers);
    const Json *gate = t.find("output_gate_type");
    if (!gate || gate->as_string() != "sigmoid") MINF_FAIL("qwen4: expected a sigmoid DeltaNet output gate");
    if (get_int(t, "indexer_kv_heads") != 1) MINF_FAIL("qwen4: expected one indexer key head");
    if (t.at("tie_word_embeddings").b) MINF_FAIL("qwen4: tied embeddings not supported");
    if (c.ple_dim % c.ngram_heads()) MINF_FAIL("qwen4: ple_embed_dim %d not divisible by %d n-gram heads", c.ple_dim, c.ngram_heads());

    const Json *seed_j = t.find("seed");
    const uint64_t seed = seed_j ? (uint64_t)seed_j->as_int() : 1234, base = (uint64_t)t.at("ngram_vocab_size_base").as_int();
    const uint64_t half = std::max<uint64_t>(1, (uint64_t)INT64_MAX / (uint64_t)c.vocab / 2);
    uint64_t prime = base - 1;
    for (const Json &id : t.at("ple_layer_ids").arr) {
        const int pi = (int)c.ple_layers.size();
        c.ple_layers.push_back((int)id.as_int() - 1);
        std::vector<uint64_t> mults, sizes;
        for (int i = 0; i < c.ngram; i++) mults.push_back(2 * (splitmix64(seed + kSeedPrime * pi + kGamma * (i + 1)) % half) + 1);
        for (int h = 0; h < c.ngram_heads(); h++) {
            do prime++;
            while (!is_prime(prime));
            sizes.push_back(prime);
        }
        c.ple_mults.push_back(mults);
        c.ple_sizes.push_back(sizes);
    }
    return c;
}

void qwen4_ngram_rows(const Qwen4Config &c, int pi, const int32_t *hist, uint64_t *rows) {
    const std::vector<uint64_t> &m = c.ple_mults[pi], &sizes = c.ple_sizes[pi];
    // Tokens before an EOS read as EOS: step s >= 2 is EOS when step s - 1 is.
    int32_t prev = hist[c.ngram - 1];
    uint64_t mixed = (uint64_t)prev * m[0];
    for (int s = 1; s < c.ngram; s++) {
        const int32_t tok = s >= 2 && prev == c.eos ? c.eos : hist[c.ngram - 1 - s];
        mixed ^= (uint64_t)tok * m[s];
        prev = tok;
        for (int h = 0; h < c.heads_per_ngram; h++) {
            const int head = (s - 1) * c.heads_per_ngram + h;
            rows[head] = mixed % sizes[head];
        }
    }
}

Qwen4Ref::Qwen4Ref(const std::string &dir) : cfg(load_qwen4_config(dir)), wf(load_weights(dir)) {
    std::unordered_map<std::string, const Tensor *> by;
    for (const Tensor &t : wf.tensors) by[t.name] = &t;
    auto get = [&](const std::string &n) {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("qwen4: missing tensor %s", n.c_str());
        return it->second;
    };
    auto ql = [&](const std::string &p) {
        QLinear l{get(p + ".weight"), get(p + ".scales"), get(p + ".biases"), 0, 0};
        l.out = l.w->shape[l.w->shape.size() - 2];
        l.in = l.s->shape.back() * 64;
        return l;
    };
    auto hyper = [&](const std::string &p) { return HyperConn{get(p + "hc_norm.weight"), ql(p + "input_mix_weight_down"), ql(p + "input_mix_weight_up")}; };
    const Qwen4Config &c = cfg;
    const std::string m = "model.";
    embed = ql(m + "embed_tokens");
    lm_head = ql("lm_head");
    mix = hyper(m + "hyper_connection_mixer.");
    layers.resize(c.layers);
    for (int i = 0; i < c.layers; i++) {
        Layer &L = layers[i];
        const std::string p = m + "layers." + std::to_string(i) + ".";
        L.linear = c.linear[i];
        L.attn_hc = hyper(p + "attn_hyper_connection.");
        L.mlp_hc = hyper(p + "mlp_hyper_connection.");
        if (L.linear) {
            const std::string a = p + "linear_attn.";
            L.qkv = ql(a + "in_proj_qkv");
            L.z = ql(a + "in_proj_z");
            L.a = ql(a + "in_proj_a");
            L.b = ql(a + "in_proj_b");
            L.out = ql(a + "out_proj");
            L.conv = get(a + "conv1d.weight");
            L.a_log = get(a + "A_log");
            L.dt_bias = get(a + "dt_bias");
            L.gnorm = get(a + "norm.weight");
            L.conv_state.assign((size_t)(c.conv_kernel - 1) * L.qkv.out, 0.0f);
            L.ssm_state.assign((size_t)c.lin_v_heads * c.lin_v_dim * c.lin_k_dim, 0.0f);
        } else {
            const std::string a = p + "self_attn.";
            L.q = ql(a + "q_proj");
            L.k = ql(a + "k_proj");
            L.v = ql(a + "v_proj");
            L.o = ql(a + "o_proj");
            L.q_norm = get(a + "q_norm.weight");
            L.k_norm = get(a + "k_norm.weight");
        }
        const std::string f = p + "mlp.";
        L.router = get(f + "gate.weight");
        L.expert_gate = ql(f + "switch_mlp.gate_proj");
        L.expert_up = ql(f + "switch_mlp.up_proj");
        L.expert_down = ql(f + "switch_mlp.down_proj");
        L.shared_gate = ql(f + "shared_expert.gate_proj");
        L.shared_up = ql(f + "shared_expert.up_proj");
        L.shared_down = ql(f + "shared_expert.down_proj");
        L.shared_scale = ql(f + "shared_expert_gate");
        L.ple = c.ple_index(i);
        if (L.ple < 0) continue;
        const std::string e = p + "ple.";
        for (int h = 0; h < c.ngram_heads(); h++) L.ple_tables.push_back(ql(e + "ple_embedding.ngram_embedding." + std::to_string(h)));
        L.ple_key = ql(e + "key_proj");
        L.ple_value = ql(e + "value_proj");
        L.ple_norm_key = get(e + "norm_key.weight");
        L.ple_norm_query = get(e + "norm_query.weight");
        L.ple_norm_conv = get(e + "norm_conv.weight");
        L.ple_conv = get(e + "conv1d.weight");
        L.ple_state.assign((size_t)(c.ple_kernel - 1) * c.ngram * c.hc * c.hidden, 0.0f);
    }
    hist.assign((size_t)c.ngram - 1, c.eos);
    MINF_LOG("qwen4 ref: %d layers, hidden %d x %d streams, %d experts", c.layers, c.hidden, c.hc, c.experts);
}

void Qwen4Ref::hyper_conn(const HyperConn &hc, const std::vector<float> &streams, std::vector<float> &mixed, std::vector<float> *inject) {
    const Qwen4Config &c = cfg;
    const int H = c.hidden, R = c.hc_lowrank;
    const std::vector<float> nw = to_f32(hc.norm);
    std::vector<float> normed(streams.size()), down((size_t)hc.down.out), up((size_t)c.hc * H);
    group_norm(streams.data(), nw.data(), c.hc, H, c.eps, normed.data());
    matvec(hc.down, normed.data(), down.data());
    for (int r = 0; r < R; r++) down[r] = silu(down[r] / (float)c.hc);
    matvec(hc.up, down.data(), up.data());
    mixed.assign(H, 0.0f);
    for (int s = 0; s < c.hc; s++)
        for (int i = 0; i < H; i++) mixed[i] += sigmoid(up[(size_t)s * H + i]) * normed[(size_t)s * H + i] / (float)c.hc;
    if (!inject) return;
    inject->resize(c.hc);
    for (int s = 0; s < c.hc; s++) (*inject)[s] = 2.0f * sigmoid(down[R + s] / (float)c.hc);
}

void Qwen4Ref::ple_step(Layer &L, std::vector<float> &streams) {
    const Qwen4Config &c = cfg;
    const int H = c.hidden, S = c.hc, N = S * H, Dh = c.ple_dim / c.ngram_heads();
    std::vector<int32_t> h = hist;
    std::vector<uint64_t> rows((size_t)c.ngram_heads());
    qwen4_ngram_rows(c, L.ple, h.data(), rows.data());
    std::vector<float> emb((size_t)c.ple_dim), key(N), value(H), query(N), gated(N), gn(N);
    for (int t = 0; t < c.ngram_heads(); t++) dequant_mlx_row(*L.ple_tables[t].w, *L.ple_tables[t].s, *L.ple_tables[t].b, (int64_t)rows[t], emb.data() + t * Dh);
    matvec(L.ple_key, emb.data(), key.data());
    matvec(L.ple_value, emb.data(), value.data());
    const std::vector<float> nk = to_f32(L.ple_norm_key), nq = to_f32(L.ple_norm_query), nc = to_f32(L.ple_norm_conv), cw = to_f32(L.ple_conv);
    group_norm(key.data(), nk.data(), S, H, c.eps, key.data());
    group_norm(streams.data(), nq.data(), S, H, c.eps, query.data());
    for (int s = 0; s < S; s++) {
        float g = 0;
        vDSP_dotpr(key.data() + (size_t)s * H, 1, query.data() + (size_t)s * H, 1, &g, (vDSP_Length)H);
        g /= std::sqrt((float)H);
        g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
        for (int i = 0; i < H; i++) gated[(size_t)s * H + i] = sigmoid(g) * value[i];
    }
    group_norm(gated.data(), nc.data(), S, H, c.eps, gn.data());
    // Dilated causal conv: taps at t - (K - 1 - k) * ngram over the state rows (oldest first) and the current row.
    const int K = c.ple_kernel, D = c.ngram, rows_kept = (K - 1) * D;
    for (int ch = 0; ch < N; ch++) {
        float acc = cw[(size_t)ch * K + K - 1] * gn[ch];
        for (int k = 0; k < K - 1; k++) acc += cw[(size_t)ch * K + k] * L.ple_state[(size_t)(k * D) * N + ch];
        streams[ch] += gated[ch] + silu(acc);
    }
    std::copy(L.ple_state.begin() + N, L.ple_state.end(), L.ple_state.begin());
    std::copy(gn.begin(), gn.end(), L.ple_state.begin() + (size_t)(rows_kept - 1) * N);
}

void Qwen4Ref::moe_step(Layer &L, const std::vector<float> &x, std::vector<float> &y) {
    const Qwen4Config &c = cfg;
    const int H = c.hidden, F = c.moe_ffn, E = c.experts;
    const std::vector<float> rw = to_f32(L.router);
    std::vector<float> logit(E);
    for (int e = 0; e < E; e++) vDSP_dotpr(rw.data() + (size_t)e * H, 1, x.data(), 1, &logit[e], (vDSP_Length)H);
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + c.top_k, idx.end(), [&](int a, int b) { return logit[a] > logit[b]; });
    float mx = logit[idx[0]], sum = 0;
    std::vector<float> w(c.top_k);
    for (int k = 0; k < c.top_k; k++) sum += w[k] = std::exp(logit[idx[k]] - mx);
    y.assign(H, 0.0f);
    std::vector<float> g(F), u(F), out(H);
    for (int k = 0; k < c.top_k; k++) {
        const int e = idx[k];
        matvec(L.expert_gate, x.data(), g.data(), (int64_t)e * F);
        matvec(L.expert_up, x.data(), u.data(), (int64_t)e * F);
        for (int i = 0; i < F; i++) g[i] = silu(g[i]) * u[i];
        matvec(L.expert_down, g.data(), out.data(), (int64_t)e * H);
        for (int i = 0; i < H; i++) y[i] += w[k] / sum * out[i];
    }
    const int SF = (int)L.shared_gate.out;
    std::vector<float> sg(SF), su(SF);
    float scale = 0;
    matvec(L.shared_gate, x.data(), sg.data());
    matvec(L.shared_up, x.data(), su.data());
    matvec(L.shared_scale, x.data(), &scale);
    for (int i = 0; i < SF; i++) sg[i] = silu(sg[i]) * su[i];
    matvec(L.shared_down, sg.data(), out.data());
    for (int i = 0; i < H; i++) y[i] += sigmoid(scale) * out[i];
}

std::vector<float> Qwen4Ref::forward(int32_t token, std::vector<float> *layer_out) {
    const Qwen4Config &c = cfg;
    const int H = c.hidden;
    if (pos + 1 > c.idx_budget) MINF_FAIL("qwen4 ref: contexts past %d tokens need the QSA indexer", c.idx_budget);
    hist.push_back(token);
    std::vector<float> x(H), streams((size_t)c.hc * H), mixed, inject, y(H);
    dequant_mlx_row(*embed.w, *embed.s, *embed.b, token, x.data());
    for (int s = 0; s < c.hc; s++) std::copy(x.begin(), x.end(), streams.begin() + (size_t)s * H);
    if (layer_out) layer_out->insert(layer_out->end(), streams.begin(), streams.end());
    for (Layer &L : layers) {
        if (L.ple >= 0) ple_step(L, streams);
        hyper_conn(L.attn_hc, streams, mixed, &inject);
        if (L.linear) {
            const int C = (int)L.qkv.out, Hv = c.lin_v_heads;
            std::vector<float> qkv(C), z(L.z.out), a(Hv), b(Hv), att((size_t)Hv * c.lin_v_dim);
            matvec(L.qkv, mixed.data(), qkv.data());
            matvec(L.z, mixed.data(), z.data());
            matvec(L.a, mixed.data(), a.data());
            matvec(L.b, mixed.data(), b.data());
            std::vector<float> cw = to_f32(L.conv), ssm_a = to_f32(L.a_log), dtb = to_f32(L.dt_bias), gw = to_f32(L.gnorm);
            for (float &v : ssm_a) v = -std::exp(v);
            DeltaNetDims dims{C, c.conv_kernel, c.lin_k_heads, Hv, c.lin_k_dim, c.lin_v_dim, c.eps, false, true};
            deltanet_step(dims, qkv.data(), z.data(), a.data(), b.data(), cw.data(), ssm_a.data(), dtb.data(), gw.data(),
                          L.conv_state.data(), L.ssm_state.data(), att.data());
            matvec(L.out, att.data(), y.data());
        } else {
            std::vector<float> in(L.q.out + L.k.out + L.v.out), att((size_t)c.heads * c.head_dim);
            matvec(L.q, mixed.data(), in.data());
            matvec(L.k, mixed.data(), in.data() + L.q.out);
            matvec(L.v, mixed.data(), in.data() + L.q.out + L.k.out);
            const std::vector<float> qn = to_f32(L.q_norm), kn = to_f32(L.k_norm);
            AttnDims dims{c.heads, c.kv_heads, c.head_dim, c.rope_dims, c.eps, c.rope_theta};
            attention_step(dims, in.data(), qn.data(), kn.data(), L.kcache, L.vcache, pos, att.data());
            matvec(L.o, att.data(), y.data());
        }
        for (int s = 0; s < c.hc; s++)
            for (int i = 0; i < H; i++) streams[(size_t)s * H + i] += inject[s] * y[i];
        hyper_conn(L.mlp_hc, streams, mixed, &inject);
        moe_step(L, mixed, y);
        for (int s = 0; s < c.hc; s++)
            for (int i = 0; i < H; i++) streams[(size_t)s * H + i] += inject[s] * y[i];
        if (layer_out) layer_out->insert(layer_out->end(), streams.begin(), streams.end());
    }
    hyper_conn(mix, streams, mixed, nullptr);
    std::vector<float> logits(c.vocab);
    matvec(lm_head, mixed.data(), logits.data());
    hist.erase(hist.begin());
    pos++;
    return logits;
}
