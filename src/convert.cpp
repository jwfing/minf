#include "convert.h"

#include "dequant.h"
#include "inkling_ref.h"
#include "json.h"
#include "log.h"
#include "qwen4_ref.h"
#include "qwen_ref.h"
#include "tokenizer.h"
#include "weights.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <memory>
#include <unordered_map>

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct OutTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<std::pair<const uint8_t *, uint64_t>> pieces;
    uint64_t bytes = 0;
    std::shared_ptr<std::vector<uint8_t>> owned;
    bool xor8 = false;
};

struct Writer {
    std::unordered_map<std::string, const Tensor *> by;
    std::vector<OutTensor> out;

    explicit Writer(const WeightFile &wf) {
        for (const Tensor &x : wf.tensors) by[x.name] = &x;
    }

    const Tensor &get(const std::string &n) const {
        auto it = by.find(n);
        if (it == by.end()) MINF_FAIL("convert: missing tensor %s", n.c_str());
        return *it->second;
    }

    void raw(const std::string &dst, const std::string &src) {
        const Tensor &t = get(src);
        out.push_back(OutTensor{dst, dtype_name(t.dtype), t.shape, {{t.data, t.bytes}}, t.bytes, nullptr});
    }

    void f32(const std::string &dst, const std::string &src, bool neg_exp = false) {
        const Tensor &t = get(src);
        int64_t rows = tensor_rows(t), cols = tensor_cols(t);
        auto buf = std::make_shared<std::vector<uint8_t>>((size_t)(rows * cols * 4));
        float *p = (float *)buf->data();
        for (int64_t r = 0; r < rows; r++) dequant_row(t, r, p + r * cols);
        if (neg_exp)
            for (int64_t i = 0; i < rows * cols; i++) p[i] = -std::exp(p[i]);
        out.push_back(OutTensor{dst, "F32", t.shape, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void vec(const std::string &dst, const std::vector<float> &v) {
        auto buf = std::make_shared<std::vector<uint8_t>>(v.size() * 4);
        memcpy(buf->data(), v.data(), buf->size());
        out.push_back(OutTensor{dst, "F32", {(int64_t)v.size()}, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void q8(const std::string &dst, const std::vector<const InklingRef::Mat *> &parts) {
        const int64_t cols = parts[0]->cols, row_bytes = cols / 32 * 34;
        if (cols % 32) MINF_FAIL("convert: %s has %lld columns, not a multiple of 32", dst.c_str(), (long long)cols);
        std::vector<std::pair<const InklingRef::Mat *, int64_t>> rows;
        for (const InklingRef::Mat *m : parts) {
            if (m->cols != cols) MINF_FAIL("convert: %s parts differ in columns", dst.c_str());
            for (int64_t r = 0; r < m->rows; r++) rows.push_back({m, r});
        }
        auto buf = std::make_shared<std::vector<uint8_t>>(rows.size() * row_bytes);
        uint8_t *base = buf->data();
        dispatch_apply(rows.size(), DISPATCH_APPLY_AUTO, ^(size_t i) {
          std::vector<float> x((size_t)cols);
          rows[i].first->row(rows[i].second, x.data());
          for (int64_t b = 0; b < cols / 32; b++) {
              const float *v = x.data() + b * 32;
              float amax = 0;
              for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(v[j]));
              const __fp16 d = (__fp16)(amax / 127.0f);
              const float id = amax ? 127.0f / amax : 0.0f;
              uint8_t *o = base + i * row_bytes + b * 34;
              memcpy(o, &d, 2);
              for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)(int8_t)std::lround(v[j] * id);
          }
        });
        out.push_back(OutTensor{dst, "Q8_0", {(int64_t)rows.size(), cols}, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    // Copies MLX 4-bit group-64 weights; with experts > 0 the sources are stacked [experts, rows, cols] and each expert's parts are kept together.
    void quant(const std::string &dst, const std::vector<std::string> &srcs, int64_t experts = 0) {
        OutTensor w{dst + ".weight", "U32", {0, 0}, {}, 0, nullptr, true}, sb{dst + ".sb", "BF16", {0, 0}, {}, 0, nullptr};
        sb.owned = std::make_shared<std::vector<uint8_t>>();
        const size_t dims = experts ? 3 : 2;
        for (const std::string &s : srcs) {
            const Tensor &tw = get(s + ".weight"), &ts = get(s + ".scales"), &tb = get(s + ".biases");
            if (tw.shape.size() != dims || ts.shape.size() != dims || tw.dtype != DType::U32 || ts.dtype != DType::BF16 ||
                tb.dtype != DType::BF16 || ts.shape != tb.shape || ts.shape[dims - 2] != tw.shape[dims - 2] ||
                ts.shape[dims - 1] * 64 != tw.shape[dims - 1] * 8 || (experts && (tw.shape[0] != experts || ts.shape[0] != experts)))
                MINF_FAIL("convert: %s is not a 4-bit group-64 MLX weight", s.c_str());
            if (w.shape[1] && w.shape[1] != tw.shape[dims - 1]) MINF_FAIL("convert: %s has a different input size", s.c_str());
            w.shape[1] = tw.shape[dims - 1];
            sb.shape[1] = ts.shape[dims - 1] * 2;
        }
        std::vector<uint8_t> &buf = *sb.owned;
        for (int64_t e = 0; e < std::max<int64_t>(experts, 1); e++)
            for (const std::string &s : srcs) {
                const Tensor &tw = get(s + ".weight"), &ts = get(s + ".scales"), &tb = get(s + ".biases");
                const uint64_t wb = tw.bytes / std::max<int64_t>(experts, 1), sbytes = ts.bytes / std::max<int64_t>(experts, 1);
                w.shape[0] += tw.shape[dims - 2];
                sb.shape[0] += ts.shape[dims - 2];
                w.pieces.push_back({tw.data + e * wb, wb});
                w.bytes += wb;
                const size_t base = buf.size();
                buf.resize(base + 2 * sbytes);
                const uint8_t *sp = ts.data + e * sbytes, *bp = tb.data + e * sbytes;
                for (uint64_t i = 0; i < sbytes / 2; i++) {
                    memcpy(&buf[base + 4 * i], sp + 2 * i, 2);
                    memcpy(&buf[base + 4 * i + 2], bp + 2 * i, 2);
                }
                sb.bytes += 2 * sbytes;
            }
        sb.pieces.push_back({sb.owned->data(), sb.bytes});
        out.push_back(w);
        out.push_back(sb);
    }

    // MLX affine 4-bit, group 64: one bf16 scale and bias per group, rows of all parts concatenated.
    void q4(const std::string &dst, const std::vector<const Tensor *> &parts) {
        const int64_t cols = tensor_cols(*parts[0]);
        if (cols % 64) MINF_FAIL("convert: %s has %lld columns, not a multiple of 64", dst.c_str(), (long long)cols);
        std::vector<std::pair<const Tensor *, int64_t>> rows;
        for (const Tensor *t : parts) {
            if (tensor_cols(*t) != cols) MINF_FAIL("convert: %s parts differ in columns", dst.c_str());
            for (int64_t r = 0; r < tensor_rows(*t); r++) rows.push_back({t, r});
        }
        const size_t n = rows.size(), wrow = (size_t)cols / 2, srow = (size_t)cols / 64 * 4;
        auto wb = std::make_shared<std::vector<uint8_t>>(n * wrow), sb = std::make_shared<std::vector<uint8_t>>(n * srow);
        uint8_t *wbase = wb->data(), *sbase = sb->data();
        const auto *rp = rows.data();
        dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) {
          std::vector<float> x((size_t)cols);
          dequant_row(*rp[i].first, rp[i].second, x.data());
          uint8_t *w = wbase + i * wrow;
          uint16_t *so = (uint16_t *)(sbase + i * srow);
          for (int64_t g = 0; g < cols / 64; g++) {
              const float *v = x.data() + g * 64;
              float mx = v[0], mn = v[0];
              for (int j = 1; j < 64; j++) mx = std::max(mx, v[j]), mn = std::min(mn, v[j]);
              float scale = std::max((mx - mn) / 15.0f, 1e-7f);
              const bool side = std::fabs(mn) > std::fabs(mx);
              scale = side ? scale : -scale;
              const float edge = side ? mn : mx, q0 = std::round(edge / scale);
              if (q0 != 0) scale = edge / q0;
              const uint16_t s16 = to_bf16(scale), b16 = to_bf16(q0 == 0 ? 0.0f : edge);
              const float sf = from_bf16(s16), bf = from_bf16(b16);
              so[2 * g] = s16, so[2 * g + 1] = b16;
              for (int j = 0; j < 64; j += 2) {
                  const auto q = [&](float y) { return (uint8_t)std::clamp(std::lround((y - bf) / sf), 0L, 15L); };
                  w[g * 32 + j / 2] = (uint8_t)(q(v[j]) | (q(v[j + 1]) << 4));
              }
          }
        });
        out.push_back(OutTensor{dst + ".weight", "U32", {(int64_t)n, cols / 8}, {{wbase, wb->size()}}, wb->size(), wb, true});
        out.push_back(OutTensor{dst + ".sb", "BF16", {(int64_t)n, cols / 32}, {{sbase, sb->size()}}, sb->size(), sb});
    }

    void cat(const std::string &dst, const std::vector<const Tensor *> &parts, const std::vector<int64_t> &shape) {
        OutTensor o{dst, dtype_name(parts[0]->dtype), shape, {}, 0, nullptr};
        for (const Tensor *t : parts) {
            if (t->dtype != parts[0]->dtype) MINF_FAIL("convert: %s parts differ in type", dst.c_str());
            o.pieces.push_back({t->data, t->bytes});
            o.bytes += t->bytes;
        }
        int64_t n = 2;
        for (int64_t d : shape) n *= d;
        if ((uint64_t)n != o.bytes) MINF_FAIL("convert: %s has %llu bytes, shape needs %lld", dst.c_str(), (unsigned long long)o.bytes, (long long)n);
        out.push_back(o);
    }

    void owned_bf16(const std::string &dst, std::shared_ptr<std::vector<uint8_t>> buf, const std::vector<int64_t> &shape) {
        out.push_back(OutTensor{dst, "BF16", shape, {{buf->data(), buf->size()}}, buf->size(), buf});
    }

    void write(const std::string &dst, const std::string &meta) const {
        std::string header = "{\"__metadata__\":{\"format\":\"mtw\"," + meta + "}";
        uint64_t off = 0;
        for (const OutTensor &o : out) {
            header += ",\"" + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[";
            for (size_t k = 0; k < o.shape.size(); k++) header += (k ? "," : "") + std::to_string(o.shape[k]);
            header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + o.bytes) + "]}";
            off = (off + o.bytes + 255) / 256 * 256;
        }
        header += "}";
        while ((8 + header.size()) % 256) header += ' ';
        std::filesystem::create_directories(dst);
        std::string path = dst + "/model.mtw";
        FILE *f = fopen(path.c_str(), "wb");
        if (!f) MINF_FAIL("convert: cannot create %s", path.c_str());
        uint64_t n = header.size();
        bool ok = fwrite(&n, 8, 1, f) == 1 && fwrite(header.data(), 1, n, f) == n;
        static const uint8_t zeros[256] = {};
        std::vector<uint8_t> chunk(1 << 20);
        for (const OutTensor &o : out) {
            for (const auto &pc : o.pieces) {
                if (!o.xor8) {
                    ok = ok && fwrite(pc.first, 1, pc.second, f) == pc.second;
                    continue;
                }
                for (uint64_t off = 0; off < pc.second; off += chunk.size()) {
                    uint64_t n = std::min<uint64_t>(chunk.size(), pc.second - off);
                    for (uint64_t i = 0; i < n; i++) chunk[i] = pc.first[off + i] ^ 0x88;
                    ok = ok && fwrite(chunk.data(), 1, n, f) == n;
                }
            }
            uint64_t pad = (256 - o.bytes % 256) % 256;
            ok = ok && fwrite(zeros, 1, pad, f) == pad;
        }
        if (!ok || fclose(f) != 0) MINF_FAIL("convert: write %s failed", path.c_str());
        MINF_LOG("convert: wrote %s, %zu tensors, %.3f GB", path.c_str(), out.size(), (8 + n + off) / 1e9);
    }
};

void copy_files(const std::string &src, const std::string &dst) {
    for (const char *name : {"config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"}) {
        std::error_code ec;
        std::filesystem::copy_file(src + "/" + name, dst + "/" + name, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) MINF_FAIL("convert: copy %s/%s: %s", src.c_str(), name, ec.message().c_str());
    }
}

void convert_mlx(const std::string &src, const std::string &dst, const std::string &mtp_dir) {
    QwenConfig c = load_qwen_config(src);
    WeightFile wf = load_weights(src);
    Writer w(wf);
    std::unique_ptr<WeightFile> mtp;
    if (!mtp_dir.empty()) {
        if (json_parse_file(mtp_dir + "/config.json").at("model_type").as_string() != "qwen3_5_mtp")
            MINF_FAIL("convert: %s is not a qwen3_5_mtp model", mtp_dir.c_str());
        mtp = std::make_unique<WeightFile>(load_weights(mtp_dir));
        for (const Tensor &x : mtp->tensors) w.by["mtp." + x.name] = &x;
        w.quant("mtp.fc", {"mtp.fc"});
        w.f32("mtp.enorm", "mtp.pre_fc_norm_embedding.weight");
        w.f32("mtp.hnorm", "mtp.pre_fc_norm_hidden.weight");
        w.f32("mtp.norm", "mtp.norm.weight");
        const std::string p = "mtp.layers.0.", a = p + "self_attn.";
        w.f32("mtp.in_norm", p + "input_layernorm.weight");
        w.f32("mtp.post_norm", p + "post_attention_layernorm.weight");
        w.quant("mtp.gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
        w.quant("mtp.down", {p + "mlp.down_proj"});
        w.quant("mtp.attn_in", {a + "q_proj", a + "k_proj", a + "v_proj"});
        w.quant("mtp.attn_out", {a + "o_proj"});
        w.f32("mtp.q_norm", a + "q_norm.weight");
        w.f32("mtp.k_norm", a + "k_norm.weight");
    }
    const std::string m = "language_model.model.";
    w.quant("embed", {m + "embed_tokens"});
    w.quant("lm_head", {"language_model.lm_head"});
    w.f32("final_norm", m + "norm.weight");
    for (int i = 0; i < c.layers; i++) {
        std::string p = m + "layers." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        w.f32(q + "in_norm", p + "input_layernorm.weight");
        w.f32(q + "post_norm", p + "post_attention_layernorm.weight");
        w.quant(q + "gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
        w.quant(q + "down", {p + "mlp.down_proj"});
        if ((i + 1) % c.full_interval != 0) {
            std::string a = p + "linear_attn.";
            w.quant(q + "lin_in", {a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"});
            w.quant(q + "lin_out", {a + "out_proj"});
            w.f32(q + "conv", a + "conv1d.weight");
            w.f32(q + "ssm_a", a + "A_log", true);
            w.f32(q + "dt_bias", a + "dt_bias");
            w.f32(q + "gnorm", a + "norm.weight");
        } else {
            std::string a = p + "self_attn.";
            w.quant(q + "attn_in", {a + "q_proj", a + "k_proj", a + "v_proj"});
            w.quant(q + "attn_out", {a + "o_proj"});
            w.f32(q + "q_norm", a + "q_norm.weight");
            w.f32(q + "k_norm", a + "k_norm.weight");
        }
    }
    w.write(dst, "\"model\":\"qwen3_5\",\"q4\":\"xor8\",\"v_heads\":\"grouped\"");
    copy_files(src, dst);
}

void hyper_connection(Writer &w, const std::string &dst, const std::string &src) {
    w.f32(dst + "_norm", src + "hc_norm.weight");
    w.quant(dst + "_down", {src + "input_mix_weight_down"});
    w.quant(dst + "_up", {src + "input_mix_weight_up"});
}

void convert_qwen4(const std::string &src, const std::string &dst) {
    const Qwen4Config c = load_qwen4_config(src);
    WeightFile wf = load_weights(src);
    Writer w(wf);
    const std::string m = "model.";
    w.quant("embed", {m + "embed_tokens"});
    w.quant("lm_head", {"lm_head"});
    hyper_connection(w, "mix", m + "hyper_connection_mixer.");
    for (int i = 0; i < c.layers; i++) {
        const std::string p = m + "layers." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        hyper_connection(w, q + "attn_hc", p + "attn_hyper_connection.");
        hyper_connection(w, q + "mlp_hc", p + "mlp_hyper_connection.");
        if (c.linear[i]) {
            const std::string a = p + "linear_attn.";
            w.quant(q + "lin_in", {a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"});
            w.quant(q + "lin_out", {a + "out_proj"});
            w.f32(q + "conv", a + "conv1d.weight");
            w.f32(q + "ssm_a", a + "A_log", true);
            w.f32(q + "dt_bias", a + "dt_bias");
            w.f32(q + "gnorm", a + "norm.weight");
        } else {
            const std::string a = p + "self_attn.";
            w.quant(q + "attn_in", {a + "q_proj", a + "k_proj", a + "v_proj", a + "indexer.index_qk_proj"});
            w.quant(q + "attn_out", {a + "o_proj"});
            w.f32(q + "q_norm", a + "q_norm.weight");
            w.f32(q + "k_norm", a + "k_norm.weight");
            w.f32(q + "idx_q_norm", a + "indexer.q_layernorm.weight");
            w.f32(q + "idx_k_norm", a + "indexer.k_layernorm.weight");
        }
        const std::string f = p + "mlp.";
        w.raw(q + "router", f + "gate.weight");
        w.quant(q + "experts_gate_up", {f + "switch_mlp.gate_proj", f + "switch_mlp.up_proj"}, c.experts);
        w.quant(q + "experts_down", {f + "switch_mlp.down_proj"}, c.experts);
        w.quant(q + "shared_gate_up", {f + "shared_expert.gate_proj", f + "shared_expert.up_proj"});
        w.quant(q + "shared_down", {f + "shared_expert.down_proj"});
        w.quant(q + "shared_gate", {f + "shared_expert_gate"});
        if (c.ple_index(i) < 0) continue;
        const std::string e = p + "ple.";
        for (int h = 0; h < c.ngram_heads(); h++) w.quant(q + "ple_table" + std::to_string(h), {e + "ple_embedding.ngram_embedding." + std::to_string(h)});
        w.quant(q + "ple_kv", {e + "key_proj", e + "value_proj"});
        w.f32(q + "ple_norm_key", e + "norm_key.weight");
        w.f32(q + "ple_norm_query", e + "norm_query.weight");
        w.f32(q + "ple_norm_conv", e + "norm_conv.weight");
        w.f32(q + "ple_conv", e + "conv1d.weight");
    }
    w.write(dst, "\"model\":\"qwen4_moe\",\"q4\":\"xor8\",\"v_heads\":\"grouped\"");
    copy_files(src, dst);
}

double meta_num(const WeightFile &wf, const std::string &key) {
    for (const auto &kv : wf.gguf_meta)
        if (kv.first == key) {
            const GgufValue &v = kv.second;
            return v.type == 6 || v.type == 12 ? v.f : v.type == 0 || v.type == 2 || v.type == 4 || v.type == 10 ? (double)v.u : (double)v.i;
        }
    MINF_FAIL("convert: gguf has no %s", key.c_str());
}

void check_gguf_config(const WeightFile &wf, const QwenConfig &c, const Tokenizer &tok) {
    struct Item {
        const char *key;
        double want;
    } items[] = {
        {"qwen35.block_count", (double)c.layers},
        {"qwen35.embedding_length", (double)c.hidden},
        {"qwen35.feed_forward_length", (double)c.ffn},
        {"qwen35.attention.head_count", (double)c.heads},
        {"qwen35.attention.head_count_kv", (double)c.kv_heads},
        {"qwen35.attention.key_length", (double)c.head_dim},
        {"qwen35.attention.value_length", (double)c.head_dim},
        {"qwen35.rope.dimension_count", (double)c.rope_dims},
        {"qwen35.ssm.conv_kernel", (double)c.conv_kernel},
        {"qwen35.ssm.state_size", (double)c.lin_k_dim},
        {"qwen35.ssm.group_count", (double)c.lin_k_heads},
        {"qwen35.ssm.time_step_rank", (double)c.lin_v_heads},
        {"qwen35.ssm.inner_size", (double)c.lin_v_heads * c.lin_v_dim},
        {"qwen35.full_attention_interval", (double)c.full_interval},
    };
    for (const Item &it : items)
        if (meta_num(wf, it.key) != it.want) MINF_FAIL("convert: gguf %s = %g, config says %g", it.key, meta_num(wf, it.key), it.want);
    if (std::fabs(meta_num(wf, "qwen35.rope.freq_base") - c.rope_theta) > 1e-3 * c.rope_theta ||
        std::fabs(meta_num(wf, "qwen35.attention.layer_norm_rms_epsilon") - c.eps) > 1e-3 * c.eps)
        MINF_FAIL("convert: gguf rope base or rms eps differs from config");
    for (const auto &kv : wf.gguf_meta) {
        if (kv.first != "tokenizer.ggml.tokens") continue;
        const auto &toks = kv.second.arr;
        if ((int)toks.size() != c.vocab || toks.size() < tok.id_to_token.size())
            MINF_FAIL("convert: gguf has %zu tokens, config vocab %d, tokenizer %zu", toks.size(), c.vocab, tok.id_to_token.size());
        for (size_t i = 0; i < tok.id_to_token.size(); i++)
            if (toks[i].s != tok.id_to_token[i]) MINF_FAIL("convert: token %zu differs between gguf and tokenizer.json", i);
        return;
    }
    MINF_FAIL("convert: gguf has no tokenizer.ggml.tokens");
}

void convert_gguf(const std::string &src, const std::string &hf, const std::string &dst) {
    QwenConfig c = load_qwen_config(hf);
    WeightFile wf = load_weights(src);
    if (wf.format != "gguf") MINF_FAIL("convert: %s is not a gguf file", src.c_str());
    Tokenizer tok(hf + "/tokenizer.json");
    check_gguf_config(wf, c, tok);
    Writer w(wf);
    w.raw("embed.weight", "token_embd.weight");
    w.raw("lm_head.weight", "output.weight");
    w.f32("final_norm", "output_norm.weight");
    for (int i = 0; i < c.layers; i++) {
        std::string p = "blk." + std::to_string(i) + ".", q = "l" + std::to_string(i) + ".";
        w.f32(q + "in_norm", p + "attn_norm.weight");
        w.f32(q + "post_norm", p + "post_attention_norm.weight");
        w.raw(q + "gate.weight", p + "ffn_gate.weight");
        w.raw(q + "up.weight", p + "ffn_up.weight");
        w.raw(q + "down.weight", p + "ffn_down.weight");
        if ((i + 1) % c.full_interval != 0) {
            w.raw(q + "qkv.weight", p + "attn_qkv.weight");
            w.raw(q + "z.weight", p + "attn_gate.weight");
            w.raw(q + "beta.weight", p + "ssm_beta.weight");
            w.raw(q + "alpha.weight", p + "ssm_alpha.weight");
            w.raw(q + "lin_out.weight", p + "ssm_out.weight");
            w.f32(q + "conv", p + "ssm_conv1d.weight");
            w.f32(q + "ssm_a", p + "ssm_a");
            w.f32(q + "dt_bias", p + "ssm_dt.bias");
            w.f32(q + "gnorm", p + "ssm_norm.weight");
        } else {
            w.raw(q + "q.weight", p + "attn_q.weight");
            w.raw(q + "k.weight", p + "attn_k.weight");
            w.raw(q + "v.weight", p + "attn_v.weight");
            w.raw(q + "attn_out.weight", p + "attn_output.weight");
            w.f32(q + "q_norm", p + "attn_q_norm.weight");
            w.f32(q + "k_norm", p + "attn_k_norm.weight");
        }
    }
    w.write(dst, "\"model\":\"qwen3_5\",\"q4\":\"xor8\",\"v_heads\":\"tiled\"");
    copy_files(hf, dst);
}

void convert_inkling(const std::string &src, const std::string &dst) {
    InklingRef m(src);
    if (m.wf.format != "safetensors") MINF_FAIL("convert: inkling source must be the native safetensors directory");
    const InklingConfig &c = m.cfg;
    Writer w(m.wf);
    w.q8("embed", {&m.embed});
    w.q8("unembed", {&m.unembed});
    w.vec("embed_norm", m.embed_norm);
    w.vec("final_norm", m.final_norm);
    w.vec("out_query", m.out_query);
    for (int li = 0; li < c.layers; li++) {
        const InklingRef::Layer &L = m.layers[li];
        const std::string q = "l" + std::to_string(li) + ".";
        if (L.full) {
            w.q8(q + "attn_in", {&L.wq, &L.gate, &L.wr, &L.sink});
            w.q8(q + "k_in", {&L.wk, &L.k_dyn});
            w.q8(q + "v_in", {&L.wv, &L.v_dyn});
            w.vec(q + "norm1", L.norm[1]);
            w.vec(q + "norm2", L.norm[2]);
        } else {
            w.q8(q + "attn_in", {&L.wq, &L.wk, &L.wv, &L.gate, &L.wr, &L.sink});
        }
        w.q8(q + "attn_out", {&L.wo});
        w.vec(q + "norm0", L.norm[0]);
        w.vec(q + "ffn_norm", L.ffn_norm);
        w.vec(q + "q_scale", L.q_scale);
        w.vec(q + "rel_scale", L.rel_scale);
        w.vec(q + "rel_proj", L.rel_proj);
        w.vec(q + "k_conv", L.k_conv);
        w.vec(q + "v_conv", L.v_conv);
        w.vec(q + "attn_conv", L.attn_conv);
        w.vec(q + "ffn_conv", L.ffn_conv);
        if (li > 0) w.vec(q + "attn_query", L.attn_query);
        w.vec(q + "ffn_query", L.ffn_query);
        w.vec(q + "router", L.router);
        w.vec(q + "router_bias", L.router_bias);
        for (const auto &e : {std::make_pair("w13", &L.w13), std::make_pair("w2", &L.w2)}) {
            w.raw(q + e.first + ".weight", e.second->w->name);
            w.raw(q + e.first + ".scale", e.second->scale->name);
            if (!e.second->factor.empty()) w.vec(q + e.first + ".factor", e.second->factor);
        }
        if (li >= c.loop_start && li < c.loop_end) {
            w.vec(q + "msg_query", L.msg_query);
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 3; j++) w.vec(q + "ctrl" + std::to_string(k) + std::to_string(j), L.ctrl[k][j]);
        }
    }
    w.write(dst, "\"model\":\"inkling2_loop\"");
    copy_files(src, dst);
}

void serial_tables(Writer &w, const Tensor &head_w, const Tensor &head_sb, int64_t V, int64_t H) {
    const Tensor &cb = w.get("selected_prefix_bridge.codebook"), &fw = w.get("selected_prefix_bridge.feature_write_weights");
    const int64_t C = cb.shape[1], R = fw.shape[2], L = fw.shape[0];
    std::vector<float> norm(H), wl((size_t)(H * R)), pv((size_t)(2 * R * C));
    dequant_row(w.get("norm.weight"), 0, norm.data());
    for (int64_t i = 0; i < H * R; i++) wl[i] = from_bf16(((const uint16_t *)fw.data)[(L - 1) * H * R + i]);
    for (int64_t r = 0; r < R; r++) {
        dequant_row(w.get("selected_prefix_bridge.predecessor_gate.weight"), r, pv.data() + r * C);
        dequant_row(w.get("selected_prefix_bridge.prev.weight"), r, pv.data() + (R + r) * C);
    }
    auto tg = std::make_shared<std::vector<uint8_t>>((size_t)(V * R * 2)), tsv = std::make_shared<std::vector<uint8_t>>((size_t)(V * 2 * R * 2));
    const int64_t chunk = 4096, words = H / 8, groups = H / 64;
    const float sqrt_c = std::sqrt((float)C);
    std::vector<float> a((size_t)(chunk * std::max(H, C))), o((size_t)(chunk * 2 * R));
    float *ap = a.data(), *op = o.data();
    const float *np = norm.data();
    for (int64_t c0 = 0; c0 < V; c0 += chunk) {
        const int64_t n = std::min(chunk, V - c0);
        dispatch_apply((size_t)n, DISPATCH_APPLY_AUTO, ^(size_t i) {
          const uint32_t *wr = (const uint32_t *)head_w.data + (c0 + (int64_t)i) * words;
          const uint16_t *sr = (const uint16_t *)head_sb.data + (c0 + (int64_t)i) * groups * 2;
          for (int64_t k = 0; k < H; k++) {
              const uint32_t v = wr[k / 8] ^ 0x88888888u;
              const float x = from_bf16(sr[k / 64 * 2]) * (float)((v >> (4 * (k % 8))) & 15) + from_bf16(sr[k / 64 * 2 + 1]);
              ap[i * H + k] = from_bf16(to_bf16(x * np[k]));
          }
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)R, (int)H, 1.0f, ap, (int)H, wl.data(), (int)R, 0.0f, op, (int)R);
        uint16_t *t = (uint16_t *)tg->data() + c0 * R;
        for (int64_t i = 0; i < n * R; i++) t[i] = to_bf16(op[i]);
        const uint16_t *cr = (const uint16_t *)cb.data + c0 * C;
        for (int64_t i = 0; i < n * C; i++) ap[i] = from_bf16(to_bf16(sqrt_c * from_bf16(cr[i])));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)(2 * R), (int)C, 1.0f, ap, (int)C, pv.data(), (int)C, 0.0f, op, (int)(2 * R));
        t = (uint16_t *)tsv->data() + c0 * 2 * R;
        for (int64_t i = 0; i < n * 2 * R; i++) t[i] = to_bf16(op[i]);
    }
    w.owned_bf16("tg", tg, {V, R});
    w.owned_bf16("tsv", tsv, {V, 2 * R});
}

void convert_dspine(const std::string &src, const std::string &dst, const std::string &target) {
    const Json cfg = json_parse_file(src + "/config.json");
    const Json &d = cfg.at("dflash_config"), &br = d.at("selected_prefix_code_bridge");
    auto num = [&](const Json &j, const char *k) { return j.at(k).as_int(); };
    const int64_t H = num(cfg, "hidden_size"), L = num(cfg, "num_hidden_layers"), V = num(cfg, "vocab_size");
    if (H != 5120 || L != 5 || num(cfg, "num_attention_heads") != 32 || num(cfg, "num_key_value_heads") != 8 || num(cfg, "head_dim") != 128 ||
        num(cfg, "intermediate_size") != 17408 || num(br, "code_size") != 1024 || num(br, "rank") != 512 ||
        num(cfg.at("code_bridge_second_pass"), "head_topk") != 16 || d.at("selected_prefix_feature_layers").arr.size() != (size_t)L ||
        d.at("selected_prefix_feature_write_mode").as_string() != "independent" || d.at("selected_prefix_terminal").b)
        MINF_FAIL("convert: %s is not a DSpine draft with the Qwen3.8-27B-DSpine-b16 layout", src.c_str());
    std::string layers;
    for (const Json &x : d.at("target_layer_ids").arr) layers += (layers.empty() ? "" : ",") + std::to_string(x.as_int());
    const QwenConfig tc = load_qwen_config(target);
    if (tc.hidden != H || tc.vocab != V || num(cfg, "num_target_layers") != tc.layers)
        MINF_FAIL("convert: draft %s does not match target %s", src.c_str(), target.c_str());
    WeightFile tw = load_weights(target), wf = load_weights(src);
    if (tw.format != "mtw") MINF_FAIL("convert: dspine target %s must be a converted mtw directory", target.c_str());
    Writer tgt(tw), w(wf);
    const Tensor &head_w = tgt.get("lm_head.weight"), &head_sb = tgt.get("lm_head.sb");
    if (head_w.dtype != DType::U32 || head_w.shape != std::vector<int64_t>{V, H / 8}) MINF_FAIL("convert: target lm_head must be MLX 4-bit");
    for (const char *v : {"draft_block_causal_version", "last_write_refine_version", "selected_prefix_bridge.independent_write_version",
                          "selected_prefix_bridge.terminal_disabled_version"}) {
        const Tensor &t = w.get(v);
        int64_t x = 0;
        memcpy(&x, t.data, 8);
        if (x != 1) MINF_FAIL("convert: unsupported %s %lld", v, (long long)x);
    }
    const Tensor &out_w = w.get("selected_prefix_bridge.out.weight");
    for (uint64_t i = 0; i < out_w.bytes / 2; i++)
        if (((const uint16_t *)out_w.data)[i] & 0x7fff) MINF_FAIL("convert: dspine terminal projection is not zero");
    w.q4("fc", {&w.get("fc.weight")});
    w.f32("hidden_norm", "hidden_norm.weight");
    w.f32("norm", "norm.weight");
    std::vector<const Tensor *> ctx;
    for (int64_t l = 0; l < L; l++) {
        const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.", q = "l" + std::to_string(l) + ".";
        w.f32(q + "in_norm", p + "input_layernorm.weight");
        w.f32(q + "post_norm", p + "post_attention_layernorm.weight");
        w.f32(q + "q_norm", a + "q_norm.weight");
        w.f32(q + "k_norm", a + "k_norm.weight");
        w.q4(q + "attn_in", {&w.get(a + "q_proj.weight"), &w.get(a + "k_proj.weight"), &w.get(a + "v_proj.weight")});
        w.q4(q + "attn_out", {&w.get(a + "o_proj.weight")});
        w.q4(q + "gate_up", {&w.get(p + "mlp.gate_proj.weight"), &w.get(p + "mlp.up_proj.weight")});
        w.q4(q + "down", {&w.get(p + "mlp.down_proj.weight")});
        ctx.push_back(&w.get(a + "k_proj.weight"));
        ctx.push_back(&w.get(a + "v_proj.weight"));
    }
    w.q4("ctx_kv", ctx);
    const std::string b = "selected_prefix_bridge.";
    w.cat("read", {&w.get(b + "early_read_weights"), &w.get(b + "read_weight")}, {L, 1024, H});
    w.cat("packed", {&w.get(b + "gate.weight"), &w.get(b + "predecessor_gate.weight"), &w.get(b + "prev.weight")}, {1536, 1024});
    w.f32("gate_bias", b + "gate.bias");
    w.cat("write_w", {&w.get(b + "feature_write_weights")}, {L, H, 512});
    w.cat("codebook", {&w.get(b + "codebook")}, {V, 1024});
    serial_tables(w, head_w, head_sb, V, H);
    char meta[512];
    snprintf(meta, sizeof meta,
             "\"model\":\"dspine\",\"q4\":\"xor8\",\"target_layers\":\"%s\",\"block\":\"%lld\",\"window\":\"%lld\",\"mask_token\":\"%lld\","
             "\"theta\":\"%.9g\",\"eps\":\"%.9g\",\"bridge_eps\":\"%.9g\",\"target_lm_head\":\"%llu\"",
             layers.c_str(), (long long)num(cfg, "block_size"), (long long)num(cfg, "sliding_window"), (long long)num(d, "mask_token_id"),
             cfg.at("rope_theta").as_double(), cfg.at("rms_norm_eps").as_double(), br.at("eps").as_double(), (unsigned long long)dspine_lm_head_id(head_sb));
    w.write(dst, meta);
    std::error_code ec;
    std::filesystem::copy_file(src + "/config.json", dst + "/config.json", std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) MINF_FAIL("convert: copy %s/config.json: %s", src.c_str(), ec.message().c_str());
}

}

void convert_model(const std::string &src, const std::string &dst, const std::string &extra) {
    bool gguf = src.size() > 5 && src.compare(src.size() - 5, 5, ".gguf") == 0;
    if (gguf && extra.empty()) MINF_FAIL("convert: a gguf source needs the HF config directory as third argument");
    std::string cfg_dir = gguf ? extra : src;
    if (!gguf) {
        const Json c = json_parse_file(src + "/config.json");
        const Json *arch = c.find("architectures");
        if (arch && !arch->arr.empty() && arch->arr[0].as_string() == "DSpineDraftModel") {
            if (extra.empty()) MINF_FAIL("convert: a DSpine draft needs the converted Qwen mtw directory as third argument");
            return convert_dspine(src, dst, extra);
        }
    }
    if (!gguf && json_parse_file(src + "/config.json").at("model_type").as_string() == "inkling2_loop") {
        if (!extra.empty()) MINF_FAIL("convert: an inkling source takes no third argument");
        return convert_inkling(src, dst);
    }
    if (!gguf && json_parse_file(src + "/config.json").at("model_type").as_string() == "qwen4_moe") {
        if (!extra.empty()) MINF_FAIL("convert: a qwen4_moe source takes no third argument");
        return convert_qwen4(src, dst);
    }
    if (json_parse_file(cfg_dir + "/config.json").at("model_type").as_string() != "qwen3_5")
        MINF_FAIL("convert: %s is not a qwen3_5 model", cfg_dir.c_str());
    if (gguf) convert_gguf(src, extra, dst);
    else convert_mlx(src, dst, extra);
}
