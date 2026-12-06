#include "qwen4_ref.h"

#include "json.h"
#include "log.h"

#include <cmath>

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
