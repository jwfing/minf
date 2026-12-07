#include "server.h"

#include "chat.h"
#include "dspark_gpu.h"
#include "dspine_gpu.h"
#include "inkling_gpu.h"
#include "qwen4_gpu.h"
#include "json.h"
#include "log.h"
#include "qwen_gpu.h"
#include "sampler.h"
#include "tokenizer.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <list>
#include <memory>
#include <netinet/in.h>
#include <set>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string jstr(const std::string &s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c < 0x20) {
            char b[8];
            snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else o += (char)c;
    }
    return o + "\"";
}

const uint32_t kInkDraft = 2;

struct Engine {
    std::string name, dir;
    bool inkling = false, qwen4 = false;
    uint32_t ctx = 0;
    std::unique_ptr<QwenGpu> qwen;
    std::unique_ptr<Qwen4Gpu> q4;
    std::unique_ptr<InklingGpu> ink;
    std::string dspark, dspine;
    std::unique_ptr<DsparkGpu> draft;
    std::unique_ptr<DspineGpu> spine;
    std::unique_ptr<Tokenizer> tok;
    std::set<int32_t> eos;
    std::unordered_map<int32_t, std::string> markers;
    struct Cached {
        std::vector<int32_t> toks;
        std::vector<uint8_t> state, draft;
    };
    std::list<Cached> cache;
    uint64_t cache_budget = 0, cache_bytes = 0;
};

std::set<int32_t> read_eos(const std::string &dir) {
    const Json g = json_parse_file(dir + "/generation_config.json");
    const Json &e = g.at("eos_token_id");
    std::set<int32_t> ids;
    if (e.kind == Json::Array)
        for (const Json &x : e.arr) ids.insert((int32_t)x.as_int());
    else
        ids.insert((int32_t)e.as_int());
    return ids;
}

void load(Engine &e, const std::string &name, const std::string &dir, uint32_t ctx) {
    const double t0 = now();
    e.draft.reset();
    e.spine.reset();
    e.qwen.reset();
    e.q4.reset();
    e.ink.reset();
    e.name = name, e.dir = dir, e.ctx = ctx;
    const std::string type = json_parse_file(dir + "/config.json").at("model_type").as_string();
    e.inkling = type == "inkling2_loop";
    e.qwen4 = type == "qwen4_moe";
    if (!e.inkling && !e.qwen4 && type != "qwen3_5") MINF_FAIL("serve: %s: model_type %s not supported", dir.c_str(), type.c_str());
    e.tok = std::make_unique<Tokenizer>(dir + "/tokenizer.json");
    e.eos = read_eos(dir);
    e.markers.clear();
    e.cache.clear();
    e.cache_bytes = 0;
    for (const auto &a : e.tok->added) e.markers[a.second] = a.first;
    if (e.inkling) {
        e.ink = std::make_unique<InklingGpu>(dir, ctx);
        e.ink->warmup();
        if (!e.dspark.empty()) e.draft = std::make_unique<DsparkGpu>(*e.ink, e.dspark);
    } else if (e.qwen4) {
        e.q4 = std::make_unique<Qwen4Gpu>(dir, ctx);
        e.q4->warmup();
    } else {
        e.qwen = std::make_unique<QwenGpu>(dir, ctx);
        e.qwen->warmup();
        if (!e.dspine.empty() && DspineGpu::fits(*e.qwen, e.dspine)) e.spine = std::make_unique<DspineGpu>(*e.qwen, e.dspine);
        else if (!e.dspine.empty()) MINF_LOG("serve: dspine draft %s was converted for another Qwen model, %s uses mtp", e.dspine.c_str(), name.c_str());
    }
    MINF_LOG("serve: model %s (%s) ready in %.2f s, GPU memory %.2f GB", name.c_str(), dir.c_str(), now() - t0,
            (e.inkling ? e.ink->gpu.allocated() : e.qwen4 ? e.q4->gpu.allocated() : e.qwen->gpu.allocated()) / 1e9);
}

bool use_mtp(const Engine &e) { return e.qwen && e.qwen->has_mtp && !e.spine; }

uint32_t cache_restore(Engine &e, const std::vector<int32_t> &head) {
    if (e.qwen4) return 0;
    auto best = e.cache.end();
    for (auto it = e.cache.begin(); it != e.cache.end(); ++it)
        if (it->toks.size() <= head.size() && (best == e.cache.end() || it->toks.size() > best->toks.size()) &&
            std::equal(it->toks.begin(), it->toks.end(), head.begin()))
            best = it;
    if (best == e.cache.end()) return 0;
    e.cache.splice(e.cache.begin(), e.cache, best);
    const Engine::Cached &c = e.cache.front();
    const uint32_t n = e.inkling ? e.ink->restore(c.state, head, "memory") : e.qwen->restore(c.state, head, use_mtp(e), "memory");
    if (n && e.draft) e.draft->restore(c.draft, n);
    if (n && e.spine) e.spine->restore(c.draft, n);
    return n;
}

void cache_save(Engine &e, const std::vector<int32_t> &head) {
    if (head.empty() || !e.cache_budget || e.qwen4) return;
    for (auto it = e.cache.begin(); it != e.cache.end();)
        if (it->toks.size() <= head.size() && std::equal(it->toks.begin(), it->toks.end(), head.begin()))
            e.cache_bytes -= it->state.size() + it->draft.size(), it = e.cache.erase(it);
        else
            ++it;
    std::vector<uint8_t> st, dr;
    if (e.inkling) e.ink->snapshot(head), st.swap(e.ink->snap);
    else e.qwen->snapshot(head, use_mtp(e)), st.swap(e.qwen->snap);
    if (e.draft) e.draft->snapshot((uint32_t)head.size(), dr);
    if (e.spine) e.spine->snapshot((uint32_t)head.size(), dr);
    const uint64_t bytes = st.size() + dr.size();
    if (bytes > e.cache_budget) {
        MINF_LOG("prompt cache: state of %zu tokens (%.2f GB) exceeds the cache budget, not kept", head.size(), bytes / 1e9);
        return;
    }
    while (e.cache_bytes + bytes > e.cache_budget) e.cache_bytes -= e.cache.back().state.size() + e.cache.back().draft.size(), e.cache.pop_back();
    e.cache_bytes += bytes;
    e.cache.push_front({head, std::move(st), std::move(dr)});
}

bool try_json(const std::string &t, Json &out) {
    minf_throw = true;
    try {
        out = json_parse(t);
    } catch (const MinfError &) {
        minf_throw = false;
        return false;
    }
    minf_throw = false;
    return true;
}

std::string esc(const std::string &s) {
    const std::string q = jstr(s);
    return q.substr(1, q.size() - 2);
}

std::string param_type(const Json &tools, const std::string &fn, const std::string &param) {
    for (const Json &t : tools.arr) {
        const Json *f = t.find("function");
        const Json &d = f ? *f : t;
        const Json *n = d.find("name"), *pp = d.find("parameters");
        if (!n || n->kind != Json::String || n->s != fn || !pp) continue;
        const Json *props = pp->find("properties"), *pr = props ? props->find(param) : nullptr, *ty = pr ? pr->find("type") : nullptr;
        return ty && ty->kind == Json::String ? ty->s : "";
    }
    return "";
}

// 1 = text matches, 0 = could still match, -1 = cannot match
int prefix_state(const std::string &buf, size_t at, const std::string &lit) {
    const size_t n = std::min(buf.size() - at, lit.size());
    if (buf.compare(at, n, lit, 0, n) != 0) return -1;
    return n == lit.size() ? 1 : 0;
}

size_t held_suffix(const std::string &buf, size_t from, const std::string &tag) {
    for (size_t k = std::min(tag.size(), buf.size() - from); k > 0; k--)
        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) return k;
    return 0;
}

struct ToolParse {
    bool inkling = false;
    const Json *tools = nullptr;
    std::string buf, name, args, pname;
    bool open = false, bad = false, in_value = false, value_str = false, first = true, done = false;
    size_t cur = 0, vstart = 0;

    std::string feed(bool final) {
        if (!open && !bad) header();
        if (!open) return "";
        const std::string out = inkling ? feed_json(final) : feed_xml(final);
        args += out;
        return out;
    }

    void header() {
        const size_t b = buf.find_first_not_of(" \n\t\r");
        if (b == std::string::npos) return;
        const std::string lead = inkling ? "{\"name\":\"" : "<function=";
        const int st = prefix_state(buf, b, lead);
        if (st <= 0) {
            bad = st < 0;
            return;
        }
        const size_t s0 = b + lead.size(), e0 = buf.find(inkling ? '"' : '>', s0);
        if (e0 == std::string::npos) return;
        name = buf.substr(s0, e0 - s0);
        if (name.empty() || name.find('\\') != std::string::npos) {
            bad = true;
            return;
        }
        if (!inkling) {
            open = true, cur = e0 + 1;
            return;
        }
        const int st2 = prefix_state(buf, e0 + 1, ",\"args\":");
        if (st2 < 0) bad = true;
        if (st2 > 0) open = true, cur = e0 + 1 + 8;
    }

    std::string feed_json(bool final) {
        const size_t e = buf.find_last_not_of(" \n\t\r");
        size_t end = e == std::string::npos || e < cur ? cur : buf[e] == '}' ? e : e + 1;
        if (final && (end == cur || buf[end] != '}')) bad = true, end = e == std::string::npos || e < cur ? cur : e + 1;
        const size_t sent = cur + args.size();
        std::string out = end > sent ? buf.substr(sent, end - sent) : "";
        Json j;
        if (final && !bad && (!try_json(args + out, j) || j.kind != Json::Object)) bad = true;
        return out;
    }

    std::string feed_xml(bool final) {
        std::string out;
        while (!done) {
            if (!in_value) {
                const size_t b = buf.find_first_not_of(" \n\t\r", cur);
                if (b == std::string::npos) break;
                if (prefix_state(buf, b, "</function>") > 0) {
                    done = true;
                    break;
                }
                const int st = prefix_state(buf, b, "<parameter=");
                if (st < 0 && prefix_state(buf, b, "</function>") < 0) bad = true, done = true;
                const size_t gt = st > 0 ? buf.find('>', b + 11) : std::string::npos;
                if (gt == std::string::npos || (gt + 1 == buf.size() && !final)) break;
                pname = buf.substr(b + 11, gt - b - 11);
                vstart = gt + 1 + (buf[gt + 1] == '\n' ? 1 : 0);
                value_str = param_type(*tools, name, pname) == "string";
                out += std::string(first ? "{" : ",") + jstr(pname) + ":" + (value_str ? "\"" : "");
                first = false, in_value = true, cur = vstart;
            }
            const size_t tag = buf.find("</parameter>", vstart);
            if (tag == std::string::npos) {
                if (value_str) {
                    const size_t safe = buf.size() - std::max(held_suffix(buf, cur, "\n</parameter>"), held_suffix(buf, cur, "</parameter>"));
                    if (safe > cur) out += esc(buf.substr(cur, safe - cur)), cur = safe;
                }
                break;
            }
            const size_t vend = tag > vstart && buf[tag - 1] == '\n' ? tag - 1 : tag;
            Json val;
            if (value_str) out += esc(buf.substr(cur, vend - cur)) + "\"";
            else out += try_json(buf.substr(vstart, vend - vstart), val) ? json_dump(val, false, false) : jstr(buf.substr(vstart, vend - vstart));
            in_value = false, cur = tag + 12;
        }
        if (final) {
            if (in_value) bad = true, out += value_str ? esc(buf.substr(cur)) + "\"" : jstr(buf.substr(vstart));
            if (!done) bad = true;
            out += first ? "{}" : "}";
        }
        return out;
    }
};

struct Request {
    std::string method, path, body;
};

bool read_request(int fd, Request &r) {
    std::string buf;
    char tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    r.method = head.substr(0, sp1);
    r.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t len = 0;
    for (size_t p = head.find("\r\n"); p != std::string::npos; p = head.find("\r\n", p + 2)) {
        const size_t e = head.find("\r\n", p + 2);
        std::string line = head.substr(p + 2, e == std::string::npos ? std::string::npos : e - p - 2);
        for (size_t i = 0; i < line.size() && line[i] != ':'; i++) line[i] = (char)tolower(line[i]);
        if (line.rfind("content-length:", 0) == 0) len = (size_t)strtoull(line.c_str() + 15, nullptr, 10);
    }
    r.body = buf.substr(hdr_end + 4);
    while (r.body.size() < len) {
        const ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        r.body.append(tmp, (size_t)n);
    }
    return true;
}

bool send_all(int fd, const std::string &s) {
    for (size_t off = 0; off < s.size();) {
        const ssize_t n = send(fd, s.data() + off, s.size() - off, 0);
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

void reply(int fd, int code, const std::string &body) {
    const char *status = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Internal Server Error";
    send_all(fd, "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                     "\r\nConnection: close\r\n\r\n" + body);
}

std::string error_body(const std::string &msg) { return "{\"error\":{\"message\":" + jstr(msg) + ",\"type\":\"invalid_request_error\"}}"; }

std::string text_of(const Json &c) {
    if (c.kind == Json::String) return c.s;
    if (c.kind == Json::Null) return "";
    if (c.kind != Json::Array) throw std::runtime_error("message content must be a string or an array of text parts");
    std::string out;
    for (const Json &p : c.arr) {
        if (p.at("type").as_string() != "text") throw std::runtime_error("only text content parts are supported");
        out += p.at("text").as_string();
    }
    return out;
}

double opt_num(const Json &j, const char *k, double def) {
    const Json *v = j.find(k);
    return v && v->kind != Json::Null ? v->as_double() : def;
}

struct Split {
    bool reasoning = false, content_started = false;
    std::string reasoning_text, content_text;
};

void chat(int fd, Engine &e, const Json &req, const std::map<std::string, std::string> &models) {
    const Json *mj = req.find("model");
    const std::string want = mj && mj->kind == Json::String ? mj->s : e.name;
    if (want != e.name) {
        auto it = models.find(want);
        if (it == models.end()) throw std::runtime_error("unknown model " + want);
        minf_throw = false;
        load(e, it->first, it->second, e.ctx);
        minf_throw = true;
    }
    std::vector<ChatMessage> msgs;
    for (const Json &m : req.at("messages").arr) {
        const Json *rc = m.find("reasoning_content"), *nm = m.find("name"), *tid = m.find("tool_call_id"), *tcs = m.find("tool_calls");
        Json calls;
        if (tcs && tcs->kind == Json::Array) {
            calls = *tcs;
            for (Json &tc : calls.arr)
                for (auto &kv : tc.obj)
                    if (kv.first == "function")
                        for (auto &f : kv.second.obj)
                            if (f.first == "arguments" && f.second.kind == Json::String) f.second = json_parse(f.second.s);
        }
        const Json *ct = m.find("content");
        msgs.push_back({m.at("role").as_string(), ct ? text_of(*ct) : "", rc && rc->kind == Json::String ? rc->s : "", nm && nm->kind == Json::String ? nm->s : "",
                        tid && tid->kind == Json::String ? tid->s : "", calls});
    }
    const Json *tj = req.find("tools");
    const Json tools = tj && tj->kind == Json::Array ? *tj : Json();
    const Json *ej = req.find("reasoning_effort");
    const std::string effort = ej && ej->kind == Json::String ? ej->s : "";
    std::string text;
    bool thinking = true;
    if (e.inkling) {
        text = render_inkling_chat(msgs, effort, tools);
    } else if (e.qwen4) {
        // Qwen4 efforts are xhigh, high, low and off; other OpenAI values map to the nearest one.
        const std::string eff = effort.empty() || effort == "medium" ? "high" : effort == "none" ? "off" : effort == "minimal" ? "low" : effort;
        if (eff != "xhigh" && eff != "high" && eff != "low" && eff != "off") throw std::runtime_error("reasoning_effort " + effort + " is not supported");
        thinking = eff != "off";
        text = render_qwen4_chat(msgs, eff, tools);
    } else {
        ChatOptions opt;
        thinking = effort != "none";
        opt.enable_thinking = thinking;
        opt.reasoning_effort = effort.empty() || effort == "none" || effort == "high" ? "xhigh" : effort;
        opt.tools = tools;
        text = render_qwen_chat(msgs, opt);
    }
    const std::vector<int32_t> prompt = e.tok->encode(text);
    const Json *mt = req.find("max_tokens");
    if (!mt || mt->kind == Json::Null) mt = req.find("max_completion_tokens");
    const int64_t mt_v = mt && mt->kind != Json::Null ? mt->as_int() : 2048;
    if (mt_v < 1 || mt_v > (int64_t)e.ctx) throw std::runtime_error("max_tokens must be between 1 and the context " + std::to_string(e.ctx));
    const int max_tokens = (int)mt_v;
    if (prompt.size() + (size_t)max_tokens + 2 * kMtpDraft + 1 > e.ctx)
        throw std::runtime_error("prompt (" + std::to_string(prompt.size()) + " tokens) plus max_tokens exceeds the context " + std::to_string(e.ctx));
    SamplerParams sp;
    sp.temperature = (float)opt_num(req, "temperature", e.inkling || e.qwen4 || thinking ? 1.0 : 0.7);
    sp.top_p = (float)opt_num(req, "top_p", e.inkling ? 1.0 : e.qwen4 || thinking ? 0.95 : 0.8);
    sp.top_k = (int)opt_num(req, "top_k", e.inkling ? 0 : 20);
    sp.min_p = (float)opt_num(req, "min_p", 0);
    sp.presence_penalty = (float)opt_num(req, "presence_penalty", e.inkling || e.qwen4 || thinking ? 0 : 1.5);
    sp.repetition_penalty = (float)opt_num(req, "repetition_penalty", 1);
    const double seed = opt_num(req, "seed", 0);
    if (seed < 0 || seed > 9007199254740992.0 || seed != (double)(uint64_t)seed) throw std::runtime_error("seed must be a non-negative integer");
    sp.seed = (uint64_t)seed;
    if (sp.temperature < 0 || (sp.temperature > 0 && sp.temperature < 1e-3f)) throw std::runtime_error("temperature must be 0 or >= 0.001");
    const Json *sj = req.find("stream");
    const bool stream = sj && sj->kind == Json::Bool && sj->b;
    const Json *ie = req.find("ignore_eos");
    const bool ignore_eos = ie && ie->kind == Json::Bool && ie->b;
    const Json *so = req.find("stream_options"), *iu = so && so->kind == Json::Object ? so->find("include_usage") : nullptr;
    const bool stream_usage = stream && iu && iu->kind == Json::Bool && iu->b;
    Sampler sampler(sp);
    minf_throw = false;
    const bool greedy = sp.temperature == 0;
    const bool spec = use_mtp(e) && greedy && sp.presence_penalty == 0 && sp.repetition_penalty == 1;
    const bool spec_sample = use_mtp(e) && !greedy;
    const bool ink_greedy = greedy && sp.presence_penalty == 0 && sp.repetition_penalty == 1;
    std::vector<int32_t> spec_in;
    std::vector<std::vector<Candidate>> spec_q;
    if (e.qwen) e.qwen->set_draft_sampling(spec_sample ? &sp : nullptr);
    uint64_t mtp_rounds = 0, mtp_drafts = 0, mtp_tokens = 0;
    const double t0 = now();
    const std::vector<int32_t> head(prompt.begin(), prompt.end() - 1);
    const uint64_t rounds0 = e.draft ? e.draft->rounds : 0, accepted0 = e.draft ? e.draft->accepted : 0;
    const uint64_t spn_r0 = e.spine ? e.spine->rounds : 0, spn_a0 = e.spine ? e.spine->accepted : 0, spn_v0 = e.spine ? e.spine->verified : 0;
    Sampler *spn_s = greedy && sp.presence_penalty == 0 && sp.repetition_penalty == 1 ? nullptr : &sampler;
    int32_t next;
    std::vector<int32_t> pending;
    const uint32_t cached = cache_restore(e, head);
    if (e.inkling) {
        if (!cached) e.ink->reset();
        e.ink->presence = greedy ? sp.presence_penalty : 0.0f;
        e.ink->repetition = greedy ? sp.repetition_penalty : 1.0f;
        if (cached < head.size() && e.draft) e.draft->prefill(head.data() + cached, (uint32_t)(head.size() - cached));
        else if (cached < head.size()) e.ink->prefill(head.data() + cached, (uint32_t)(head.size() - cached));
    } else if (e.qwen4 && greedy) {
        e.q4->reset();
        pending.assign(1, e.q4->prefill_next(prompt.data(), (uint32_t)prompt.size(), sp.presence_penalty, sp.repetition_penalty));
    } else if (e.qwen4) {
        e.q4->reset();
        e.q4->prefill(head.data(), (uint32_t)head.size());
    } else {
        if (!cached) e.qwen->reset();
        if (e.spine) e.spine->prefill(head.data() + cached, (uint32_t)(head.size() - cached));
        else if (cached < head.size())
            e.qwen->prefill(head.data() + cached, (uint32_t)(head.size() - cached), e.qwen->has_mtp ? prompt.data() + 1 + cached : nullptr);
    }
    if (cached < head.size()) cache_save(e, head);
    const double t_cache = now();
    if (e.inkling) next = e.draft ? e.draft->prefill(&prompt.back(), 1) : e.ink->step(prompt.back());
    else next = 0;
    const std::string id = "chatcmpl-" + std::to_string((long long)(t0 * 1e6));
    const std::string created = std::to_string((long long)time(nullptr));
    bool alive = true;
    if (stream)
        alive = send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    auto chunk = [&](const std::string &delta, const std::string &finish) {
        return "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + jstr(e.name) +
               ",\"choices\":[{\"index\":0,\"delta\":{" + delta + "},\"finish_reason\":" + (finish.empty() ? "null" : jstr(finish)) + "}]}\n\n";
    };
    if (stream) alive = alive && send_all(fd, chunk("\"role\":\"assistant\"", ""));
    Split sp_out;
    sp_out.reasoning = !e.inkling && thinking;
    bool tool_mode = false, header = false;
    ToolParse tp;
    std::vector<std::pair<std::string, std::string>> calls;
    auto call_id = [&](size_t k) { return "call_" + id.substr(9) + "_" + std::to_string(k); };
    auto tool_feed = [&](bool final) {
        const bool was_open = tp.open;
        const std::string frag = tp.feed(final);
        if (!tp.open) return;
        const std::string idx = "\"tool_calls\":[{\"index\":" + std::to_string(was_open ? calls.size() - 1 : calls.size());
        if (!was_open) {
            calls.emplace_back(tp.name, "");
            if (stream)
                alive = alive && send_all(fd, chunk(idx + ",\"id\":\"" + call_id(calls.size() - 1) + "\",\"type\":\"function\",\"function\":{\"name\":" +
                                                        jstr(tp.name) + ",\"arguments\":\"\"}}]",
                                                    ""));
        }
        if (frag.empty()) return;
        calls.back().second += frag;
        if (stream) alive = alive && send_all(fd, chunk(idx + ",\"function\":{\"arguments\":" + jstr(frag) + "}}]", ""));
    };
    auto end_tool = [&]() {
        tool_feed(true);
        Json j;
        const Json *n = nullptr, *a = nullptr;
        if (!tp.open && e.inkling && try_json(tp.buf, j) && j.kind == Json::Object && (n = j.find("name")) && n->kind == Json::String && (a = j.find("args")) &&
            a->kind == Json::Object) {
            tp.open = true, tp.bad = false, tp.name = n->s;
            calls.emplace_back(n->s, "");
            const std::string args = json_dump(*a, false, false), idx = "\"tool_calls\":[{\"index\":" + std::to_string(calls.size() - 1);
            calls.back().second = args;
            if (stream)
                alive = alive && send_all(fd, chunk(idx + ",\"id\":\"" + call_id(calls.size() - 1) + "\",\"type\":\"function\",\"function\":{\"name\":" +
                                                        jstr(n->s) + ",\"arguments\":" + jstr(args) + "}}]",
                                                    ""));
        }
        if (!tp.open) {
            MINF_LOG("serve: unparsable tool call kept as content: %s", tp.buf.c_str());
            sp_out.content_text += tp.buf;
            if (stream) alive = alive && send_all(fd, chunk("\"content\":" + jstr(tp.buf), ""));
        } else if (tp.bad) {
            MINF_LOG("serve: tool call %s has malformed arguments, sent as generated: %s", tp.name.c_str(), tp.buf.c_str());
        }
        tool_mode = false;
    };
    std::string bytes;
    size_t sent = 0;
    int n_out = 0;
    std::string finish = "length";
    int32_t last = prompt.back();
    auto flush_text = [&](bool last_piece) {
        const size_t done = complete_utf8(bytes);
        if (last_piece && done < bytes.size()) {
            MINF_LOG("serve: dropped %zu bytes of an incomplete UTF-8 sequence", bytes.size() - done);
            bytes.resize(done);
        }
        if (done <= sent) return;
        std::string piece = bytes.substr(sent, done - sent);
        sent = done;
        if (tool_mode) {
            tp.buf += piece;
            tool_feed(false);
            return;
        }
        if (header) return;
        std::string &dst = sp_out.reasoning ? sp_out.reasoning_text : sp_out.content_text;
        if (!sp_out.reasoning && !sp_out.content_started) {
            const size_t b = piece.find_first_not_of("\n");
            if (b == std::string::npos) return;
            piece = piece.substr(b);
            sp_out.content_started = true;
        }
        dst += piece;
        if (stream) alive = alive && send_all(fd, chunk(std::string(sp_out.reasoning ? "\"reasoning_content\":" : "\"content\":") + jstr(piece), ""));
    };
    while (n_out < max_tokens && alive) {
        int32_t tokid;
        if (e.draft) {
            if (pending.empty() && n_out == 0) {
                pending.assign(1, ink_greedy ? next : sampler.speculate(e.ink->plog_rows(), (size_t)e.ink->cfg.vocab_unpadded, {last}).back());
            } else if (pending.empty() && ink_greedy) {
                pending = e.draft->step(last, kInkDraft);
                std::reverse(pending.begin(), pending.end());
            } else if (pending.empty()) {
                const float *l = e.draft->draft_verify(last, kInkDraft);
                std::vector<int32_t> in(1, last);
                in.insert(in.end(), e.draft->drafts(), e.draft->drafts() + kInkDraft);
                pending = sampler.speculate(l, (size_t)e.ink->cfg.vocab_unpadded, in);
                e.draft->commit((uint32_t)pending.size() - 1);
                std::reverse(pending.begin(), pending.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (e.inkling) {
            tokid = greedy ? next : sampler.sample(e.ink->read_logits());
        } else if (e.spine) {
            if (pending.empty() && n_out == 0) {
                pending.assign(1, e.spine->first(last, spn_s));
            } else if (pending.empty()) {
                const uint32_t block = std::min(std::min(e.spine->max_block, e.qwen->max_batch()), (uint32_t)(max_tokens - n_out) + 1);
                const std::vector<int32_t> &em = e.spine->step(block, spn_s);
                pending.assign(em.rbegin(), em.rend());
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (spec) {
            if (pending.empty() && spec_in.empty()) {
                spec_in = e.qwen->greedy_draft(last, kDraftStage);
                pending.assign(1, spec_in[0]);
            } else if (pending.empty()) {
                const QwenGpu::SpecResult &r = e.qwen->spec_step(spec_in, kMtpDraft);
                pending.assign(r.emitted.rbegin(), r.emitted.rend());
                spec_in.assign(1, r.emitted.back());
                spec_in.insert(spec_in.end(), r.drafts.begin(), r.drafts.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (spec_sample) {
            if (pending.empty()) {
                const size_t V = (size_t)e.qwen->cfg.vocab;
                const std::vector<int32_t> emitted =
                    spec_in.empty() ? sampler.speculate(e.qwen->forward(last), V, {last})
                                    : sampler.speculate(e.qwen->forward_batch(spec_in.data(), (uint32_t)spec_in.size()), V, spec_in,
                                                        spec_q.empty() ? nullptr : &spec_q);
                if (spec_in.size() > 1) e.qwen->note_acceptance((uint32_t)emitted.size() - 1, (uint32_t)spec_in.size() - 1);
                const QwenGpu::SpecResult &r = e.qwen->spec_commit(emitted, kMtpDraft);
                mtp_rounds += spec_in.size() > 1, mtp_drafts += spec_in.empty() ? 0 : spec_in.size() - 1;
                mtp_tokens += spec_in.size() > 1 ? r.emitted.size() : 0;
                pending.assign(r.emitted.rbegin(), r.emitted.rend());
                spec_in.assign(1, r.emitted.back());
                spec_in.insert(spec_in.end(), r.drafts.begin(), r.drafts.end());
                spec_q = r.q;
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (e.qwen4 && greedy) {
            if (pending.empty()) {
                pending = e.q4->greedy(last, (uint32_t)std::min(n_out ? 16 : 1, max_tokens - n_out), sp.presence_penalty, sp.repetition_penalty);
                std::reverse(pending.begin(), pending.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else if (e.qwen4) {
            if (sp.top_k >= 1 && sp.top_k <= 32) {
                tokid = sampler.sample_top(e.q4->forward_top(last, (uint32_t)sp.top_k, sp.presence_penalty, sp.repetition_penalty));
            } else {
                const float *l = e.q4->forward(last);
                tokid = sampler.sample(std::vector<float>(l, l + e.q4->cfg.vocab));
            }
            e.q4->mark_seen(tokid);
        } else if (greedy) {
            if (pending.empty()) {
                pending = e.qwen->greedy(last, (uint32_t)std::min(16, max_tokens - n_out), sp.presence_penalty, sp.repetition_penalty);
                std::reverse(pending.begin(), pending.end());
            }
            tokid = pending.back();
            pending.pop_back();
        } else {
            const float *l = e.qwen->forward(last);
            tokid = sampler.sample(std::vector<float>(l, l + e.qwen->cfg.vocab));
        }
        if (e.eos.count(tokid) && !ignore_eos) {
            finish = "stop";
            break;
        }
        n_out++;
        last = tokid;
        auto mk = e.markers.find(tokid);
        if (mk != e.markers.end()) {
            flush_text(true);
            const std::string &m = mk->second;
            if (m == "<think>" || m == "<|content_thinking|>") sp_out.reasoning = true, header = false;
            else if (m == "</think>" || m == "<|content_text|>") sp_out.reasoning = false, header = false;
            else if (m == "<|message_model|>") header = true;
            else if (m == "<tool_call>" || m == "<|content_invoke_tool_json|>") tool_mode = true, header = false, tp = ToolParse{}, tp.inkling = e.inkling, tp.tools = &tools;
            else if (tool_mode && (m == "</tool_call>" || m == "<|end_message|>")) end_tool();
            else if (m == "<|end_message|>") header = false;
        } else {
            e.tok->decode_append(tokid, bytes);
            flush_text(false);
        }
        if (e.inkling && !e.draft && n_out < max_tokens) next = e.ink->step(tokid);
    }
    flush_text(true);
    if (tool_mode) end_tool();
    if (!calls.empty() && finish == "stop") finish = "tool_calls";
    const double t1 = now();
    if (!alive) finish = "client disconnected";
    MINF_LOG("serve: %s prompt %zu tokens (%u cached), prefill %.2f s, %d generated in %.2f s, finish %s, cache %zu entries %.2f GB", e.name.c_str(),
             prompt.size(), cached, t_cache - t0, n_out, t1 - t0, finish.c_str(), e.cache.size(), e.cache_bytes / 1e9);
    if (mtp_rounds)
        MINF_LOG("serve: mtp %llu verify rounds, %.2f drafts and %.2f tokens per round", (unsigned long long)mtp_rounds, (double)mtp_drafts / mtp_rounds,
                 (double)mtp_tokens / mtp_rounds);
    if (e.spine && e.spine->rounds > spn_r0) {
        const double r = (double)(e.spine->rounds - spn_r0);
        MINF_LOG("serve: dspine %.0f verify rounds, %.2f drafts verified and %.2f tokens emitted per round", r, (double)(e.spine->verified - spn_v0) / r,
                 1.0 + (double)(e.spine->accepted - spn_a0) / r);
    }
    if (e.draft && e.draft->rounds > rounds0)
        MINF_LOG("serve: dspark %llu rounds, %.2f tokens per round", (unsigned long long)(e.draft->rounds - rounds0),
                 1.0 + (double)(e.draft->accepted - accepted0) / (double)(e.draft->rounds - rounds0));
    if (!alive) return;
    const std::string usage = "{\"prompt_tokens\":" + std::to_string(prompt.size()) + ",\"completion_tokens\":" + std::to_string(n_out) +
                              ",\"total_tokens\":" + std::to_string(prompt.size() + n_out) + "}";
    std::string calls_json = "[";
    for (size_t k = 0; k < calls.size(); k++)
        calls_json += std::string(k ? "," : "") + "{\"id\":\"" + call_id(k) + "\",\"type\":\"function\",\"function\":{\"name\":" + jstr(calls[k].first) +
                      ",\"arguments\":" + jstr(calls[k].second) + "}}";
    calls_json += "]";
    if (stream) {
        send_all(fd, chunk("", finish));
        if (stream_usage)
            send_all(fd, "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":" + jstr(e.name) +
                             ",\"choices\":[],\"usage\":" + usage + "}\n\n");
        send_all(fd, "data: [DONE]\n\n");
        return;
    }
    std::string msg = "{\"role\":\"assistant\",\"content\":" + (calls.empty() || !sp_out.content_text.empty() ? jstr(sp_out.content_text) : "null");
    if (!sp_out.reasoning_text.empty()) msg += ",\"reasoning_content\":" + jstr(sp_out.reasoning_text);
    if (!calls.empty()) msg += ",\"tool_calls\":" + calls_json;
    msg += "}";
    reply(fd, 200,
          "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + created + ",\"model\":" + jstr(e.name) + ",\"choices\":[{\"index\":0,\"message\":" +
              msg + ",\"finish_reason\":" + jstr(finish) + "}],\"usage\":" + usage + "}");
}

}

int serve(const std::map<std::string, std::string> &models, const std::string &first, uint32_t ctx, int port, double cache_gb, const std::string &dspark,
          const std::string &dspine) {
    Engine e;
    e.cache_budget = (uint64_t)(cache_gb * 1e9);
    e.dspark = dspark;
    e.dspine = dspine;
    signal(SIGPIPE, SIG_IGN);
    load(e, first, models.at(first), ctx);
    const int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) MINF_FAIL("serve: socket: %s", strerror(errno));
    const int on = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(srv, (sockaddr *)&addr, sizeof(addr)) != 0) MINF_FAIL("serve: bind 127.0.0.1:%d: %s", port, strerror(errno));
    if (listen(srv, 16) != 0) MINF_FAIL("serve: listen: %s", strerror(errno));
    MINF_LOG("serve: listening on http://127.0.0.1:%d", port);
    for (;;) {
        const int fd = accept(srv, nullptr, nullptr);
        if (fd < 0 && (errno == ECONNABORTED || errno == EINTR)) {
            MINF_LOG("serve: accept: %s, retrying", strerror(errno));
            continue;
        }
        if (fd < 0) MINF_FAIL("serve: accept: %s", strerror(errno));
        const int nosig = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
        Request r;
        if (!read_request(fd, r)) {
            MINF_LOG("serve: dropped a malformed or closed request");
            close(fd);
            continue;
        }
        MINF_LOG("serve: %s %s", r.method.c_str(), r.path.c_str());
        if (r.method == "GET" && r.path == "/health") {
            reply(fd, 200, "{\"status\":\"ok\",\"model\":" + jstr(e.name) + "}");
        } else if (r.method == "GET" && r.path == "/v1/models") {
            std::string body = "{\"object\":\"list\",\"data\":[";
            bool comma = false;
            for (const auto &m : models) body += std::string(comma ? "," : "") + "{\"id\":" + jstr(m.first) + ",\"object\":\"model\",\"owned_by\":\"minf\"}", comma = true;
            reply(fd, 200, body + "]}");
        } else if (r.method == "POST" && r.path == "/v1/chat/completions") {
            try {
                minf_throw = true;
                chat(fd, e, json_parse(r.body), models);
            } catch (const std::exception &ex) {
                minf_throw = false;
                MINF_LOG("serve: request rejected: %s", ex.what());
                reply(fd, 400, error_body(ex.what()));
            }
        } else {
            reply(fd, 404, error_body("no route for " + r.method + " " + r.path));
        }
        close(fd);
    }
}
