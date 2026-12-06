#include "chat.h"
#include "convert.h"
#include "dspark_gpu.h"
#include "dspine_gpu.h"
#include "inkling_gpu.h"
#include "json.h"
#include "log.h"
#include "qwen4_gpu.h"
#include "qwen_gpu.h"
#include "sampler.h"
#include "server.h"
#include "tokenizer.h"
#include "tune.h"
#include "weights.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>

namespace {

const double kPeakGBs = 303.3;

const char *kGgufTypeNames[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "str", "arr", "u64", "i64", "f64"};

std::string escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else o += c;
    }
    return o;
}

std::string scalar(const GgufValue &v) {
    char buf[64];
    switch (v.type) {
    case 0: case 2: case 4: case 7: case 10: snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v.u); return buf;
    case 1: case 3: case 5: case 11: snprintf(buf, sizeof(buf), "%lld", (long long)v.i); return buf;
    case 6: snprintf(buf, sizeof(buf), "%.9g", v.f); return buf;
    case 12: snprintf(buf, sizeof(buf), "%.17g", v.f); return buf;
    case 8: return escape(v.s);
    default: MINF_FAIL("gguf value type %u is not a scalar", v.type);
    }
}

std::string shape_str(const std::vector<int64_t> &shape) {
    std::string s;
    for (size_t k = 0; k < shape.size(); k++) s += (k ? "," : "") + std::to_string(shape[k]);
    return s;
}

int cmd_device() {
    Gpu gpu(minf_metallib());
    const Device &d = gpu.device;
    bool tensor = d.tensor;
    for (const char *k : {"ink_q8_m2d", "ink_attn_b", "moe_gate_up_mm", "moe_down_mm", "gemm_q4"}) tensor = tensor && gpu.has_pipeline(k);
    printf("name\t%s\nfamily\tApple%u\ngpu_cores\t%u\nneural_accelerators\t%d\ntensor_kernels\t%d\nmemory_gb\t%.2f\nworking_set_gb\t%.2f\noverrides\t%s\n",
           d.name.c_str(), d.family, d.cores, d.neural, tensor, d.memory / 1e9, d.working_set / 1e9, d.overrides.empty() ? "-" : d.overrides.c_str() + 1);
    return 0;
}

int cmd_info(const std::string &path) {
    WeightFile w = load_weights(path);
    printf("format\t%s\n", w.format.c_str());
    if (w.format == "gguf") printf("gguf_version\t%u\n", w.gguf_version);
    for (const auto &kv : w.gguf_meta) {
        const GgufValue &v = kv.second;
        if (v.type == 9) {
            std::string head;
            for (size_t k = 0; k < v.arr.size() && k < 4; k++) head += (k ? " | " : "") + scalar(v.arr[k]);
            printf("meta\t%s\tarr[%s]\tlen=%zu\t%s\n", kv.first.c_str(), kGgufTypeNames[v.arr_type], v.arr.size(),
                   head.c_str());
        } else {
            printf("meta\t%s\t%s\t%s\n", kv.first.c_str(), kGgufTypeNames[v.type], scalar(v).c_str());
        }
    }
    for (const auto &kv : w.st_meta) printf("meta\t%s\tstr\t%s\n", kv.first.c_str(), escape(kv.second).c_str());
    std::map<std::string, std::pair<size_t, uint64_t>> by_type;
    uint64_t total = 0;
    for (const Tensor &t : w.tensors) {
        char head[17] = {0};
        for (int k = 0; k < 8 && (uint64_t)k < t.bytes; k++) snprintf(head + 2 * k, 3, "%02x", t.data[k]);
        printf("tensor\t%s\t%s\t%s\t%llu\t%s\n", t.name.c_str(), dtype_name(t.dtype), shape_str(t.shape).c_str(),
               (unsigned long long)t.bytes, head);
        auto &e = by_type[dtype_name(t.dtype)];
        e.first++;
        e.second += t.bytes;
        total += t.bytes;
    }
    for (const auto &kv : by_type)
        printf("dtype\t%s\t%zu\t%llu\n", kv.first.c_str(), kv.second.first, (unsigned long long)kv.second.second);
    printf("total\t%zu\t%llu\n", w.tensors.size(), (unsigned long long)total);
    return 0;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Args {
    std::map<std::string, std::string> kv;
    std::set<std::string> flags;
    std::string get(const std::string &k, const std::string &def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
};

double num(const Args &a, const std::string &k, const std::string &def, double lo, double hi) {
    std::string s = a.get(k, def);
    char *end = nullptr;
    double v = strtod(s.c_str(), &end);
    if (s.empty() || *end != '\0' || !(v >= lo && v <= hi)) MINF_FAIL("bad value for %s: '%s'", k.c_str(), s.c_str());
    return v;
}

int64_t integer(const Args &a, const std::string &k, const std::string &def, int64_t lo, int64_t hi) {
    double v = num(a, k, def, (double)lo, (double)hi);
    if (v != (double)(int64_t)v) MINF_FAIL("bad value for %s: not an integer", k.c_str());
    return (int64_t)v;
}

Args parse(int argc, char **argv, const std::set<std::string> &flag_names, const std::set<std::string> &value_names) {
    Args a;
    for (int i = 2; i < argc; i++) {
        std::string k = argv[i];
        if (flag_names.count(k)) a.flags.insert(k);
        else if (value_names.count(k) && i + 1 < argc) a.kv[k] = argv[++i];
        else MINF_FAIL("unknown or incomplete argument %s", k.c_str());
    }
    return a;
}

void check_qwen(const std::string &dir) {
    Json c = json_parse_file(dir + "/config.json");
    if (c.at("model_type").as_string() != "qwen3_5")
        MINF_FAIL("%s: model_type %s not supported", dir.c_str(), c.at("model_type").as_string().c_str());
}

std::set<int32_t> eos_ids(const std::string &dir) {
    Json g = json_parse_file(dir + "/generation_config.json");
    std::set<int32_t> ids;
    const Json &e = g.at("eos_token_id");
    if (e.kind == Json::Array)
        for (const Json &x : e.arr) ids.insert((int32_t)x.as_int());
    else
        ids.insert((int32_t)e.as_int());
    return ids;
}

int run_inkling(const Args &a, const std::string &dir) {
    if (a.kv.count("--prefill-chunk")) MINF_FAIL("--prefill-chunk applies to qwen models only");
    const std::string dspark = a.get("--dspark", "");
    if (a.kv.count("--spec") && dspark.empty()) MINF_FAIL("--spec for inkling needs --dspark <draft gguf>");
    SamplerParams sp;
    sp.temperature = (float)num(a, "--temp", "1.0", 0, 100);
    if (sp.temperature > 0 && sp.temperature < 1e-3f) MINF_FAIL("--temp must be 0 (greedy) or >= 0.001");
    sp.top_k = (int)integer(a, "--top-k", "0", 0, 1 << 30);
    sp.top_p = (float)num(a, "--top-p", "1", 0, 1);
    sp.min_p = (float)num(a, "--min-p", "0", 0, 1);
    sp.presence_penalty = (float)num(a, "--presence", "0", -100, 100);
    sp.repetition_penalty = (float)num(a, "--repeat", "1", 0, 100);
    sp.seed = (uint64_t)integer(a, "--seed", "0", 0, (int64_t)1 << 53);
    const int n_max = (int)integer(a, "-n", "512", 1, 1 << 30);
    Tokenizer tok(dir + "/tokenizer.json");
    std::string text = a.get("-p", "");
    if (!a.flags.count("--raw")) text = render_inkling_chat({{"user", text, "", "", "", Json()}}, a.flags.count("--no-think") ? "none" : a.get("--effort", ""), Json());
    const std::vector<int32_t> prompt = tok.encode(text);
    if (prompt.empty()) MINF_FAIL("empty prompt");
    const std::set<int32_t> eos = eos_ids(dir);
    InklingGpu model(dir, (uint32_t)integer(a, "--ctx", "32768", 256, 1 << 20));
    model.warmup();
    if (prompt.size() + (size_t)n_max > model.max_ctx) MINF_FAIL("prompt plus -n exceeds --ctx %u", model.max_ctx);
    Sampler sampler(sp);
    const bool greedy = sp.temperature == 0;
    if (greedy) model.presence = sp.presence_penalty, model.repetition = sp.repetition_penalty;
    const int spec_k = dspark.empty() ? 0 : (int)integer(a, "--spec", "2", 1, (int64_t)kSpecMax - 1);
    if (spec_k && (!greedy || sp.presence_penalty != 0 || sp.repetition_penalty != 1 || a.kv.count("--prompt-cache")))
        MINF_FAIL("--dspark needs --temp 0, no penalties and no --prompt-cache");
    std::unique_ptr<DsparkGpu> draft;
    if (spec_k) draft = std::make_unique<DsparkGpu>(model, dspark);
    if (prompt.size() + (size_t)n_max + (size_t)spec_k + 1 > model.max_ctx) MINF_FAIL("prompt plus -n plus --spec exceeds --ctx %u", model.max_ctx);
    MINF_LOG("sampling path: %s", spec_k ? "gpu greedy, dspark speculative" : greedy ? "gpu greedy (penalties on the gpu)" : "cpu full logits");
    const double t0 = now();
    const std::string cache = a.get("--prompt-cache", "");
    const std::vector<int32_t> head(prompt.begin(), prompt.end() - 1);
    const uint32_t cached = cache.empty() || head.empty() ? 0 : model.load_state(cache, head);
    if (!draft && cached < head.size()) model.prefill(head.data() + cached, (uint32_t)(head.size() - cached));
    const bool save = !cache.empty() && cached < head.size();
    if (save) model.snapshot(head);
    std::vector<int32_t> out;
    std::string shown;
    size_t printed = 0;
    auto emit = [&](int32_t id) {
        if (eos.count(id) || (int)out.size() >= n_max) return false;
        if (out.empty()) MINF_LOG("first token %.0f ms after start of prompt processing", (now() - t0) * 1e3);
        out.push_back(id);
        tok.decode_append(id, shown);
        const size_t done = complete_utf8(shown);
        fwrite(shown.data() + printed, 1, done - printed, stdout);
        fflush(stdout);
        printed = done;
        return (int)out.size() < n_max;
    };
    int32_t next = draft ? draft->prefill(prompt.data(), (uint32_t)prompt.size()) : model.step(prompt.back());
    const double t1 = now();
    if (draft) {
        std::vector<int32_t> pend{next};
        bool go = true;
        while (go) {
            for (int32_t id : pend)
                if (!(go = emit(id))) break;
            if (go) pend = draft->step(out.back(), (uint32_t)spec_k);
        }
        MINF_LOG("dspark: %llu verify rounds, k=%d, mean accepted %.2f drafts per round (%.2f tokens per round)", (unsigned long long)draft->rounds, spec_k,
                draft->rounds ? (double)draft->accepted / draft->rounds : 0.0, draft->rounds ? 1.0 + (double)draft->accepted / draft->rounds : 0.0);
    }
    while (!draft) {
        const int32_t id = greedy ? next : sampler.sample(model.read_logits());
        if (!emit(id)) break;
        next = model.step(id);
    }
    const double t2 = now();
    if (save) model.write_snapshot(cache);
    fwrite(shown.data() + printed, 1, shown.size() - printed, stdout);
    printf("\n");
    MINF_LOG("prompt %zu tokens (%u from cache) processed in %.0f ms", prompt.size(), cached, (t1 - t0) * 1e3);
    MINF_LOG("generated %zu tokens", out.size());
    if (out.size() > 1) MINF_LOG("decode %zu tokens %.2f tok/s", out.size() - 1, (out.size() - 1) / (t2 - t1));
    return 0;
}

int run_qwen_dspine(const Args &a, QwenGpu &model, Tokenizer &tok, const std::vector<int32_t> &prompt, const std::set<int32_t> &eos, int n_max,
                    const SamplerParams &sp) {
    if (a.kv.count("--prompt-cache")) MINF_FAIL("--dspine does not support --prompt-cache");
    model.prefill_chunk = (uint32_t)integer(a, "--prefill-chunk", "512", 1, 1024);
    DspineGpu draft(model, a.get("--dspine", ""));
    const uint32_t max_block = std::min(draft.max_block, model.max_batch());
    const uint32_t block = (uint32_t)integer(a, "--spec", std::to_string(max_block), 2, max_block);
    if (prompt.size() + (size_t)n_max + block > model.max_ctx) MINF_FAIL("prompt plus -n plus --spec exceeds --ctx %u", model.max_ctx);
    const bool gpu_greedy = sp.temperature == 0 && sp.presence_penalty == 0 && sp.repetition_penalty == 1;
    Sampler sampler(sp);
    Sampler *smp = gpu_greedy ? nullptr : &sampler;
    MINF_LOG("sampling path: %s, dspine speculative, block %u", gpu_greedy ? "gpu greedy" : "cpu acceptance", block);
    const double t0 = now();
    std::vector<int32_t> out;
    std::string shown;
    size_t printed = 0;
    auto emit = [&](int32_t id) {
        if (eos.count(id) || (int)out.size() >= n_max) return false;
        if (out.empty()) MINF_LOG("first token %.0f ms after start of prompt processing", (now() - t0) * 1e3);
        out.push_back(id);
        tok.decode_append(id, shown);
        const size_t done = complete_utf8(shown);
        fwrite(shown.data() + printed, 1, done - printed, stdout);
        fflush(stdout);
        printed = done;
        return (int)out.size() < n_max;
    };
    draft.prefill(prompt.data(), (uint32_t)prompt.size() - 1);
    std::vector<int32_t> pend{draft.first(prompt.back(), smp)};
    const double t1 = now();
    for (bool go = true; go;) {
        for (int32_t id : pend)
            if (!(go = emit(id))) break;
        if (go) pend = draft.step(std::min(block, (uint32_t)(n_max - (int)out.size()) + 1), smp);
    }
    const double t2 = now();
    fwrite(shown.data() + printed, 1, shown.size() - printed, stdout);
    printf("\n");
    MINF_LOG("prompt %zu tokens processed in %.0f ms", prompt.size(), (t1 - t0) * 1e3);
    MINF_LOG("generated %zu tokens", out.size());
    if (out.size() > 1) MINF_LOG("decode %zu tokens %.2f tok/s", out.size() - 1, (out.size() - 1) / (t2 - t1));
    if (draft.rounds)
        MINF_LOG("dspine: %llu verify rounds, block %u, %.2f drafts verified and %.2f tokens emitted per round", (unsigned long long)draft.rounds,
                 block, (double)draft.verified / draft.rounds, 1.0 + (double)draft.accepted / draft.rounds);
    return 0;
}

int run_qwen4(const Args &a, const std::string &dir) {
    for (const char *k : {"--spec", "--prefill-chunk", "--prompt-cache", "--dspine", "--dspark"})
        if (a.kv.count(k)) MINF_FAIL("%s is not supported for qwen4 models", k);
    const bool think = !a.flags.count("--no-think");
    SamplerParams sp;
    sp.temperature = (float)num(a, "--temp", "1.0", 0, 100);
    if (sp.temperature > 0 && sp.temperature < 1e-3f) MINF_FAIL("--temp must be 0 (greedy) or >= 0.001");
    sp.top_k = (int)integer(a, "--top-k", "20", 0, 1 << 30);
    sp.top_p = (float)num(a, "--top-p", "0.95", 0, 1);
    sp.min_p = (float)num(a, "--min-p", "0", 0, 1);
    sp.presence_penalty = (float)num(a, "--presence", "0", -100, 100);
    sp.repetition_penalty = (float)num(a, "--repeat", "1", 0, 100);
    sp.seed = (uint64_t)integer(a, "--seed", "0", 0, (int64_t)1 << 53);
    const int n_max = (int)integer(a, "-n", "512", 1, 1 << 30);
    Tokenizer tok(dir + "/tokenizer.json");
    std::string text = a.get("-p", "");
    if (!a.flags.count("--raw")) text = render_qwen4_chat({{"user", text, "", "", "", Json()}}, think ? a.get("--effort", "high") : "off", Json());
    const std::vector<int32_t> prompt = tok.encode(text);
    if (prompt.empty()) MINF_FAIL("empty prompt");
    const std::set<int32_t> eos = eos_ids(dir);
    Qwen4Gpu model(dir, (uint32_t)integer(a, "--ctx", "2048", 256, 1 << 20));
    if (prompt.size() + (size_t)n_max > model.max_ctx) MINF_FAIL("prompt plus -n exceeds --ctx %u", model.max_ctx);
    Sampler sampler(sp);
    const bool greedy = sp.temperature == 0, gpu_top = !greedy && sp.top_k >= 1 && sp.top_k <= 32;
    MINF_LOG("sampling path: %s", greedy ? "gpu greedy" : gpu_top ? "gpu top-k" : "cpu full logits");
    const double t0 = now();
    model.prefill(prompt.data(), (uint32_t)prompt.size() - 1);
    const double t1 = now();
    std::vector<int32_t> out, pending;
    std::vector<Candidate> top;
    std::vector<float> logits;
    std::string shown;
    size_t printed = 0;
    int32_t last = prompt.back();
    while ((int)out.size() < n_max) {
        int32_t id;
        if (greedy) {
            if (pending.empty()) {
                pending = model.greedy(last, (uint32_t)std::min(16, n_max - (int)out.size()), sp.presence_penalty, sp.repetition_penalty);
                std::reverse(pending.begin(), pending.end());
            }
            id = pending.back();
            pending.pop_back();
        } else if (gpu_top) {
            id = sampler.sample_top(model.forward_top(last, (uint32_t)sp.top_k, sp.presence_penalty, sp.repetition_penalty));
            model.mark_seen(id);
        } else {
            const float *l = model.forward(last);
            logits.assign(l, l + model.cfg.vocab);
            id = sampler.sample(logits);
        }
        if (eos.count(id)) break;
        if (out.empty()) MINF_LOG("first token %.0f ms after start of prompt processing", (now() - t0) * 1e3);
        out.push_back(id);
        last = id;
        tok.decode_append(id, shown);
        const size_t done = complete_utf8(shown);
        fwrite(shown.data() + printed, 1, done - printed, stdout);
        fflush(stdout);
        printed = done;
    }
    const double t2 = now();
    fwrite(shown.data() + printed, 1, shown.size() - printed, stdout);
    printf("\n");
    if (prompt.size() > 1) MINF_LOG("prompt %zu tokens prefilled %.2f tok/s", prompt.size() - 1, (prompt.size() - 1) / (t1 - t0));
    MINF_LOG("generated %zu tokens", out.size());
    if (!out.empty()) MINF_LOG("decode %zu tokens %.2f tok/s", out.size(), out.size() / (t2 - t1));
    return 0;
}

int bench_qwen4(const std::string &dir, int np, int ng) {
    Qwen4Gpu model(dir, (uint32_t)((np + ng + 255) / 256 * 256));
    const Qwen4Config &c = model.cfg;
    double bytes = 0;
    for (const Tensor &t : model.wf.tensors) {
        if (t.name.rfind("embed.", 0) == 0 || t.name.find("ple_table") != std::string::npos) continue;
        bytes += t.name.find(".experts_") != std::string::npos ? (double)t.bytes * c.top_k / c.experts : (double)t.bytes;
    }
    std::vector<int32_t> ptoks;
    for (int i = 0; i + 1 < np; i++) ptoks.push_back(1000 + i % 1000);
    model.greedy(1000, 4, 0.0f, 1.0f);
    model.reset();
    const double t0 = now();
    model.prefill(ptoks.data(), (uint32_t)ptoks.size());
    const double t1 = now(), g1 = model.gpu.gpu_seconds;
    int32_t last = 1000 + (np - 1) % 1000;
    for (int done = 0; done < ng;) {
        const uint32_t n = (uint32_t)std::min(ng - done, 256);
        last = model.greedy(last, n, 0.0f, 1.0f).back();
        done += (int)n;
    }
    const double t2 = now(), gpu_busy = model.gpu.gpu_seconds - g1, tg = ng / (t2 - t1), gbs = bytes * tg / 1e9;
    printf("pp%d\t%.2f tok/s\n", np - 1, (np - 1) / (t1 - t0));
    printf("tg%d\t%.2f tok/s\n", ng, tg);
    printf("bytes_per_token\t%.3f GB\t(%d of %d experts, n-gram table rows and embedding rows not counted)\n", bytes / 1e9, c.top_k, c.experts);
    printf("bandwidth\t%.1f GB/s\t%.1f%% of %.1f GB/s\n", gbs, 100.0 * gbs / kPeakGBs, kPeakGBs);
    printf("submit_sync_overhead\t%.2f%%\t(gpu busy %.1f ms of %.1f ms decode wall)\n", 100.0 * (1.0 - gpu_busy / (t2 - t1)), gpu_busy * 1e3, (t2 - t1) * 1e3);
    return 0;
}

int cmd_run(int argc, char **argv) {
    Args a = parse(argc, argv, {"--raw", "--no-think"},
                   {"-m", "-p", "-n", "--effort", "--temp", "--top-k", "--top-p", "--min-p", "--presence", "--repeat",
                    "--seed", "--ctx", "--spec", "--prefill-chunk", "--prompt-cache", "--dspark", "--dspine"});
    std::string dir = a.get("-m", "");
    if (dir.empty() || !a.kv.count("-p")) MINF_FAIL("run needs -m <model_dir> and -p <prompt>");
    if (json_parse_file(dir + "/config.json").at("model_type").as_string() == "inkling2_loop") {
        if (a.kv.count("--dspine")) MINF_FAIL("--dspine applies to qwen models only");
        return run_inkling(a, dir);
    }
    if (json_parse_file(dir + "/config.json").at("model_type").as_string() == "qwen4_moe") return run_qwen4(a, dir);
    if (a.kv.count("--dspark")) MINF_FAIL("--dspark applies to inkling models only");
    check_qwen(dir);
    bool think = !a.flags.count("--no-think");
    SamplerParams sp;
    sp.temperature = (float)num(a, "--temp", think ? "1.0" : "0.7", 0, 100);
    if (sp.temperature > 0 && sp.temperature < 1e-3f) MINF_FAIL("--temp must be 0 (greedy) or >= 0.001");
    sp.top_k = (int)integer(a, "--top-k", "20", 0, 1 << 30);
    sp.top_p = (float)num(a, "--top-p", think ? "0.95" : "0.8", 0, 1);
    sp.min_p = (float)num(a, "--min-p", "0", 0, 1);
    sp.presence_penalty = (float)num(a, "--presence", think ? "0" : "1.5", -100, 100);
    sp.repetition_penalty = (float)num(a, "--repeat", "1", 0, 100);
    sp.seed = (uint64_t)integer(a, "--seed", "0", 0, (int64_t)1 << 53);
    int n_max = (int)integer(a, "-n", "512", 1, 1 << 30);
    Tokenizer tok(dir + "/tokenizer.json");
    std::string text = a.get("-p", "");
    if (!a.flags.count("--raw")) {
        ChatOptions opt;
        opt.enable_thinking = think;
        opt.reasoning_effort = a.get("--effort", "xhigh");
        text = render_qwen_chat({{"user", text, "", "", "", Json()}}, opt);
    }
    std::vector<int32_t> prompt = tok.encode(text);
    if (prompt.empty()) MINF_FAIL("empty prompt");
    std::set<int32_t> eos = eos_ids(dir);
    QwenGpu model(dir, (uint32_t)integer(a, "--ctx", "32768", 256, 262144));
    model.warmup();
    if (a.kv.count("--dspine")) return run_qwen_dspine(a, model, tok, prompt, eos, n_max, sp);
    Sampler sampler(sp);
    const bool greedy = sp.temperature == 0, gpu_top = !greedy && sp.top_k >= 1 && sp.top_k <= 32;
    const int spec_k = (int)integer(a, "--spec", model.has_mtp ? std::to_string(kMtpDraft) : "0", 0, 7);
    if (spec_k && !model.has_mtp) MINF_FAIL("--spec needs a model with mtp weights (minf convert with the MTP directory)");
    const bool spec_fast = spec_k && greedy && sp.presence_penalty == 0 && sp.repetition_penalty == 1;
    if (prompt.size() + (size_t)n_max + 2 * (size_t)spec_k > model.max_ctx)
        MINF_FAIL("prompt plus -n plus 2 x --spec exceeds --ctx %u", model.max_ctx);
    MINF_LOG("sampling path: %s", spec_fast ? "gpu greedy, mtp speculative" : spec_k ? "cpu acceptance, mtp speculative"
                                 : greedy ? "gpu greedy" : gpu_top ? "gpu top-k" : "cpu full logits");
    double t0 = now();
    std::vector<float> logits(model.cfg.vocab);
    std::vector<Candidate> top;
    model.prefill_chunk = (uint32_t)integer(a, "--prefill-chunk", "512", 0, 1024);
    const std::string cache = a.get("--prompt-cache", "");
    const std::vector<int32_t> head(prompt.begin(), prompt.end() - 1);
    const uint32_t cached = cache.empty() ? 0 : model.load_state(cache, head, spec_k != 0);
    const bool save = !cache.empty() && cached < head.size();
    std::thread prep;
    if (save) prep = std::thread([&] { model.prepare_snapshot((uint32_t)head.size(), spec_k != 0); });
    if (model.prefill_chunk)
        model.prefill(head.data() + cached, (uint32_t)head.size() - cached, spec_k ? prompt.data() + 1 + cached : nullptr);
    else
        for (size_t i = cached; i < head.size(); i++) model.forward(prompt[i], nullptr, spec_k ? prompt[i + 1] : -1);
    if (save) {
        prep.join();
        model.snapshot(head, spec_k != 0);
    }
    auto step = [&](int32_t t) {
        if (gpu_top) {
            top = model.forward_top(t, (uint32_t)sp.top_k, sp.presence_penalty, sp.repetition_penalty);
        } else {
            const float *l = model.forward(t);
            std::copy(l, l + model.cfg.vocab, logits.begin());
        }
    };
    std::vector<int32_t> out, pending, spec_in;
    std::vector<std::vector<Candidate>> spec_q;
    if (spec_k && !spec_fast) model.set_draft_sampling(&sp);
    size_t spec_steps = 0;
    std::string shown;
    out.reserve(n_max);
    pending.reserve(16);
    shown.reserve((size_t)n_max * 16);
    size_t printed = 0;
    int32_t last = prompt.back();
    if (!greedy && !spec_k) step(last);
    const size_t V = (size_t)model.cfg.vocab;
    double t1 = now();
    while ((int)out.size() < n_max) {
        int32_t id;
        if (spec_k) {
            if (pending.empty() && spec_fast && spec_in.empty()) {
                spec_in = model.greedy_draft(last, std::min((uint32_t)spec_k, kDraftStage));
                pending.assign(1, spec_in[0]);
            } else if (pending.empty()) {
                const QwenGpu::SpecResult *r;
                if (spec_in.empty())
                    r = &model.spec_commit(sampler.speculate(model.forward(last), V, {last}), (uint32_t)spec_k);
                else if (spec_fast)
                    r = &model.spec_step(spec_in, (uint32_t)spec_k);
                else {
                    const std::vector<int32_t> emitted = sampler.speculate(model.forward_batch(spec_in.data(), (uint32_t)spec_in.size()), V, spec_in,
                                                                           spec_q.empty() ? nullptr : &spec_q);
                    model.note_acceptance((uint32_t)emitted.size() - 1, (uint32_t)spec_in.size() - 1);
                    r = &model.spec_commit(emitted, (uint32_t)spec_k);
                }
                spec_steps += !spec_in.empty();
                pending = r->emitted;
                spec_in.assign(1, r->emitted.back());
                spec_in.insert(spec_in.end(), r->drafts.begin(), r->drafts.end());
                spec_q = r->q;
                std::reverse(pending.begin(), pending.end());
            }
            id = pending.back();
            pending.pop_back();
        } else if (greedy) {
            if (pending.empty()) {
                uint32_t n = (uint32_t)std::min(16, n_max - (int)out.size());
                pending = model.greedy(last, n, sp.presence_penalty, sp.repetition_penalty);
                std::reverse(pending.begin(), pending.end());
            }
            id = pending.back();
            pending.pop_back();
        } else {
            id = gpu_top ? sampler.sample_top(top) : sampler.sample(logits);
            if (gpu_top) model.mark_seen(id);
        }
        if (eos.count(id)) break;
        if (out.empty()) MINF_LOG("first token %.0f ms after start of prompt processing", (now() - t0) * 1e3);
        out.push_back(id);
        last = id;
        tok.decode_append(id, shown);
        size_t done = complete_utf8(shown);
        fwrite(shown.data() + printed, 1, done - printed, stdout);
        fflush(stdout);
        printed = done;
        if (!greedy && !spec_k && (int)out.size() < n_max) step(id);
    }
    double t2 = now();
    if (save) model.write_snapshot(cache);
    fwrite(shown.data() + printed, 1, shown.size() - printed, stdout);
    printf("\n");
    size_t prefilled = greedy || spec_k ? prompt.size() - 1 : prompt.size();
    if (prefilled) MINF_LOG("prompt %zu tokens prefilled %.2f tok/s", prefilled, prefilled / (t1 - t0));
    MINF_LOG("generated %zu tokens", out.size());
    if (!out.empty()) MINF_LOG("decode %zu tokens %.2f tok/s", out.size(), out.size() / (t2 - t1));
    if (spec_steps) MINF_LOG("speculative: %zu verify steps, k=%d", spec_steps, spec_k);
    return 0;
}

int bench_inkling(const std::string &dir, int np, int ng) {
    InklingGpu model(dir, (uint32_t)(np + ng));
    const InklingConfig &c = model.cfg;
    double bytes = (double)model.unembed->bytes * c.vocab_unpadded / c.vocab;
    for (int vi = 0; vi < c.visits(); vi++) {
        const InklingGpu::LayerW &L = model.layers[vi < c.layers ? vi : c.loop_start + (vi - c.layers) % (c.loop_end - c.loop_start)];
        for (const Tensor *t : {L.attn_in, L.k_in, L.v_in, L.attn_out, L.router})
            if (t) bytes += (double)t->bytes;
        bytes += (double)(L.w13->bytes + L.s13->bytes + L.w2->bytes + L.s2->bytes) * c.top_k / c.experts;
    }
    std::vector<int32_t> ptoks;
    for (int i = 0; i < np; i++) ptoks.push_back(1000 + i % 1000);
    model.warmup();
    double t0 = now();
    int32_t last = model.prefill(ptoks.data(), (uint32_t)np);
    double t1 = now(), g1 = model.gpu.gpu_seconds;
    for (int i = 0; i < ng; i++) last = model.step(last);
    double t2 = now(), gpu_busy = model.gpu.gpu_seconds - g1, tg = ng / (t2 - t1), gbs = bytes * tg / 1e9;
    printf("pp%d\t%.2f tok/s\n", np, np / (t1 - t0));
    printf("tg%d\t%.2f tok/s\n", ng, tg);
    printf("bytes_per_token\t%.3f GB\t(dense Q8_0, 8 of %d experts, router, unembed rows used)\n", bytes / 1e9, c.experts);
    printf("bandwidth\t%.1f GB/s\t%.1f%% of %.1f GB/s\n", gbs, 100.0 * gbs / kPeakGBs, kPeakGBs);
    printf("submit_sync_overhead\t%.2f%%\t(gpu busy %.1f ms of %.1f ms decode wall)\n", 100.0 * (1.0 - gpu_busy / (t2 - t1)), gpu_busy * 1e3,
           (t2 - t1) * 1e3);
    return 0;
}

int cmd_bench(int argc, char **argv) {
    Args a = parse(argc, argv, {}, {"-m", "-p", "-n", "--prefill-chunk"});
    std::string dir = a.get("-m", "");
    if (dir.empty()) MINF_FAIL("bench needs -m <model_dir>");
    int np = (int)integer(a, "-p", "512", 2, 1 << 20), ng = (int)integer(a, "-n", "128", 1, 1 << 20);
    if (json_parse_file(dir + "/config.json").at("model_type").as_string() == "inkling2_loop") {
        if (a.kv.count("--prefill-chunk")) MINF_FAIL("--prefill-chunk applies to qwen models only");
        return bench_inkling(dir, np, ng);
    }
    if (json_parse_file(dir + "/config.json").at("model_type").as_string() == "qwen4_moe") {
        if (a.kv.count("--prefill-chunk")) MINF_FAIL("--prefill-chunk applies to qwen3_5 models only");
        return bench_qwen4(dir, np, ng);
    }
    check_qwen(dir);
    QwenGpu model(dir, (uint32_t)((np + ng + 255) / 256 * 256));
    model.warmup();
    uint64_t bytes = 0;
    for (const Tensor &t : model.wf.tensors)
        if (t.name.rfind("embed.", 0) != 0) bytes += t.bytes;
    double t0 = now();
    model.prefill_chunk = (uint32_t)integer(a, "--prefill-chunk", "512", 0, 1024);
    std::vector<int32_t> ptoks;
    for (int i = 0; i + 1 < np; i++) ptoks.push_back(1000 + i % 1000);
    if (model.prefill_chunk) model.prefill(ptoks.data(), (uint32_t)ptoks.size(), nullptr);
    else
        for (int32_t t : ptoks) model.forward(t);
    double t1 = now(), g1 = model.gpu.gpu_seconds;
    int32_t last = 1000 + (np - 1) % 1000;
    for (int done = 0; done < ng;) {
        uint32_t n = (uint32_t)std::min(ng - done, 256);
        last = model.greedy(last, n, 0.0f, 1.0f).back();
        done += (int)n;
    }
    double t2 = now(), gpu_busy = model.gpu.gpu_seconds - g1;
    double tg = ng / (t2 - t1), gbs = (double)bytes * tg / 1e9;
    printf("pp%d\t%.2f tok/s\n", np - 1, (np - 1) / (t1 - t0));
    printf("tg%d\t%.2f tok/s\n", ng, tg);
    printf("weights_per_token\t%.3f GB\n", bytes / 1e9);
    printf("bandwidth\t%.1f GB/s\t%.1f%% of %.1f GB/s\n", gbs, 100.0 * gbs / kPeakGBs, kPeakGBs);
    printf("submit_sync_overhead\t%.2f%%\t(gpu busy %.1f ms of %.1f ms decode wall)\n", 100.0 * (1.0 - gpu_busy / (t2 - t1)),
           gpu_busy * 1e3, (t2 - t1) * 1e3);
    return 0;
}

int cmd_serve(int argc, char **argv) {
    Args a = parse(argc, argv, {}, {"--models", "--port", "--ctx", "--cache-gb", "--dspark", "--dspine"});
    const std::string spec = a.get("--models", "");
    if (spec.empty()) MINF_FAIL("serve needs --models name=dir[,name=dir...]");
    std::map<std::string, std::string> models;
    std::string first;
    for (size_t b = 0; b <= spec.size();) {
        size_t e = spec.find(',', b);
        if (e == std::string::npos) e = spec.size();
        const std::string item = spec.substr(b, e - b);
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == item.size()) MINF_FAIL("serve: bad --models entry '%s' (want name=dir)", item.c_str());
        if (!models.emplace(item.substr(0, eq), item.substr(eq + 1)).second) MINF_FAIL("serve: model name %s given twice", item.substr(0, eq).c_str());
        if (first.empty()) first = item.substr(0, eq);
        b = e + 1;
    }
    return serve(models, first, (uint32_t)integer(a, "--ctx", "32768", 256, 1 << 20), (int)integer(a, "--port", "8080", 1, 65535),
                 num(a, "--cache-gb", "8", 0, 1024), a.get("--dspark", ""), a.get("--dspine", ""));
}

void usage() {
    fprintf(stderr, "usage:\n"
                    "  minf info <model.gguf | model.safetensors | model_dir>\n"
                    "  minf device\n"
                    "  minf tune -m <inkling_mtw_dir>\n"
                    "  minf run -m <mtw_dir> -p <prompt> [--raw] [--no-think] [--effort none|minimal|low|medium|high|xhigh|max] [-n N] [--ctx N]\n"
                    "          [--temp T] [--top-k K] [--top-p P] [--min-p P] [--presence X] [--repeat X] [--seed S] [--spec K] [--prefill-chunk N]\n"
                    "          [--prompt-cache FILE] [--dspine <dspine_mtw_dir>]\n"
                    "  minf bench -m <mtw_dir> [-p N] [-n N] [--prefill-chunk N]\n"
                    "  minf convert <mlx_model_dir> <out_dir> [mlx_mtp_dir]\n"
                    "  minf convert <model.gguf> <out_dir> <hf_config_dir>\n"
                    "  minf convert <inkling_dir> <out_dir>\n"
                    "  minf convert <dspine_draft_dir> <out_dir> <qwen_mtw_dir>\n"
                    "  minf serve --models name=mtw_dir[,name=mtw_dir...] [--port 8080] [--ctx N] [--cache-gb 8]\n"
                    "          [--dspark <inkling draft gguf>] [--dspine <dspine_mtw_dir>]\n");
    exit(1);
}

}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    std::string cmd = argv[1];
    if (cmd == "info" && argc == 3) return cmd_info(argv[2]);
    if (cmd == "device" && argc == 2) return cmd_device();
    if (cmd == "tune" && argc == 4 && std::string(argv[2]) == "-m") return tune_inkling(argv[3]);
    if (cmd == "run") return cmd_run(argc, argv);
    if (cmd == "convert" && (argc == 4 || argc == 5)) {
        convert_model(argv[2], argv[3], argc == 5 ? argv[4] : "");
        return 0;
    }
    if (cmd == "bench") return cmd_bench(argc, argv);
    if (cmd == "serve") return cmd_serve(argc, argv);
    usage();
}
