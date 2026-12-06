#include "chat.h"

#include "log.h"

#include <algorithm>

namespace {

bool py_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

size_t cp_len(unsigned char c) { return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4; }

uint32_t cp_at(const std::string &s, size_t i, size_t n) {
    uint32_t c = (unsigned char)s[i] & (n == 1 ? 0x7F : n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
    for (size_t k = 1; k < n && i + k < s.size(); k++) c = c << 6 | ((unsigned char)s[i + k] & 0x3F);
    return c;
}

std::string trim(const std::string &s) {
    std::vector<std::pair<size_t, size_t>> cps;
    for (size_t i = 0; i < s.size();) {
        size_t n = cp_len((unsigned char)s[i]);
        cps.emplace_back(i, n);
        i += n;
    }
    size_t b = 0, e = cps.size();
    while (b < e && py_space(cp_at(s, cps[b].first, cps[b].second))) b++;
    while (e > b && py_space(cp_at(s, cps[e - 1].first, cps[e - 1].second))) e--;
    if (b == e) return "";
    return s.substr(cps[b].first, cps[e - 1].first + cps[e - 1].second - cps[b].first);
}

std::string reasoning_instructions(const ChatOptions &opt) {
    if (!opt.enable_thinking) return "";
    const std::string &e = opt.reasoning_effort;
    if (e == "xhigh")
        return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
               "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final "
               "answer.";
    if (e == "low")
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
               "conclusion without unnecessary elaboration.";
    if (e == "medium") return "";
    MINF_FAIL("chat: unsupported reasoning effort %s (xhigh, medium, low)", e.c_str());
}

const Json &tool_fn(const Json &tc) {
    const Json *f = tc.find("function");
    return f ? *f : tc;
}

}

std::string render_qwen_chat(const std::vector<ChatMessage> &messages, const ChatOptions &opt) {
    if (messages.empty()) MINF_FAIL("chat: no messages");
    std::string ri = reasoning_instructions(opt), out;
    if (opt.tools.kind == Json::Array && !opt.tools.arr.empty()) {
        out += "<|im_start|>system\n" + (ri.empty() ? "" : ri + "\n\n") + "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const Json &t : opt.tools.arr) out += "\n" + json_dump(t, false, false);
        out += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
               "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
               "multiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
               "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide "
               "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
               "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
        if (messages[0].role == "system") {
            std::string c = trim(messages[0].content);
            if (!c.empty()) out += "\n\n" + c;
        }
        out += "<|im_end|>\n";
    } else if (messages[0].role == "system") {
        std::string c = trim(messages[0].content);
        if (!c.empty()) out += "<|im_start|>system\n" + (ri.empty() ? "" : ri + "\n\n") + c + "<|im_end|>\n";
        else if (!ri.empty()) out += "<|im_start|>system\n" + ri + "<|im_end|>\n";
    } else if (!ri.empty()) {
        out += "<|im_start|>system\n" + ri + "<|im_end|>\n";
    }
    bool has_user = false;
    for (const auto &m : messages) {
        std::string c = trim(m.content);
        bool tool_response = c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 &&
                             c.compare(c.size() - 16, 16, "</tool_response>") == 0;
        has_user |= m.role == "user" && !tool_response;
    }
    if (!has_user) MINF_FAIL("chat: no user query found in messages");
    for (size_t i = 0; i < messages.size(); i++) {
        const ChatMessage &m = messages[i];
        std::string c = trim(m.content);
        if (m.role == "system") {
            if (i != 0) MINF_FAIL("chat: system message must be at the beginning");
        } else if (m.role == "user") {
            out += "<|im_start|>user\n" + c + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            out += "<|im_start|>assistant\n<think>\n" + trim(m.reasoning) + "\n</think>\n\n" + c;
            for (size_t k = 0; k < m.tool_calls.arr.size(); k++) {
                const Json &fn = tool_fn(m.tool_calls.arr[k]);
                out += std::string(k ? "\n" : !trim(c).empty() ? "\n\n" : "") + "<tool_call>\n<function=" + fn.at("name").as_string() + ">\n";
                const Json *args = fn.find("arguments");
                if (args && args->kind == Json::Object)
                    for (const auto &kv : args->obj)
                        out += "<parameter=" + kv.first + ">\n" + (kv.second.kind == Json::String ? kv.second.s : json_dump(kv.second, false, false)) + "\n</parameter>\n";
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i > 0 && messages[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + c + "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            MINF_FAIL("chat: unsupported message role %s", m.role.c_str());
        }
    }
    if (opt.add_generation_prompt)
        out += opt.enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    return out;
}

std::string render_inkling_chat(const std::vector<ChatMessage> &messages, const std::string &effort, const Json &tools) {
    static const std::pair<const char *, const char *> kEffort[] = {{"none", "0"},     {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"},
                                                                   {"high", "0.9"},    {"xhigh", "0.99"},  {"max", "0.99"}};
    std::string level = effort.empty() ? "0.9" : "";
    for (const auto &e : kEffort)
        if (effort == e.first) level = e.second;
    if (level.empty()) MINF_FAIL("chat: unknown reasoning effort %s (none, minimal, low, medium, high, xhigh, max)", effort.c_str());
    const std::string effort_msg = "<|message_system|><|content_text|>Thinking effort level: " + level + "<|end_message|>";
    std::string out;
    if (tools.kind == Json::Array && !tools.arr.empty()) {
        Json specs;
        specs.kind = Json::Array;
        for (const Json &t : tools.arr) {
            const Json &fn = tool_fn(t);
            const Json *d = fn.find("description"), *p = fn.find("parameters"), *ty = t.find("type");
            Json spec, empty_obj, str;
            spec.kind = Json::Object, empty_obj.kind = Json::Object, str.kind = Json::String;
            str.s = d && d->kind == Json::String ? d->s : "";
            spec.obj.emplace_back("description", str);
            spec.obj.emplace_back("name", fn.at("name"));
            spec.obj.emplace_back("parameters", p && p->kind == Json::Object && !p->obj.empty() ? *p : empty_obj);
            str.s = ty && ty->kind == Json::String && !ty->s.empty() ? ty->s : "function";
            spec.obj.emplace_back("type", str);
            specs.arr.push_back(spec);
        }
        out += "<|message_system|>tool_declare<|content_xml|>" + json_dump(specs, true, true) + "<|end_message|>";
    }
    bool emitted = false;
    for (size_t mi = 0; mi < messages.size(); mi++) {
        const ChatMessage &m = messages[mi];
        std::string head;
        if (m.role == "user") head = "<|message_user|>";
        else if (m.role == "assistant") head = "<|message_model|>";
        else if (m.role == "system") head = "<|message_system|>";
        else if (m.role == "tool") head = "<|message_tool|>";
        else MINF_FAIL("chat: unknown message role %s", m.role.c_str());
        if (!emitted && m.role != "system") {
            out += effort_msg;
            emitted = true;
        }
        if (m.role == "tool" && !m.name.empty()) head += m.name;
        else if (m.role == "tool" && !m.tool_call_id.empty())
            for (size_t pi = 0; pi < messages.size(); pi++)
                if (messages[pi].role == "assistant")
                    for (const Json &tc : messages[pi].tool_calls.arr) {
                        const Json *tid = tc.find("id");
                        if (tid && tid->kind == Json::String && tid->s == m.tool_call_id) head += tool_fn(tc).at("name").as_string();
                    }
        if (m.role == "assistant" && !m.name.empty()) head += m.name;
        const bool assistant = m.role == "assistant", calls = assistant && !m.tool_calls.arr.empty();
        if (assistant && !m.reasoning.empty()) out += head + "<|content_thinking|>" + m.reasoning + "<|end_message|>";
        if (!m.content.empty() || !(assistant && (calls || !m.reasoning.empty()))) out += head + "<|content_text|>" + m.content + "<|end_message|>";
        for (const Json &tc : m.tool_calls.arr) {
            const Json &fn = tool_fn(tc);
            const std::string &name = fn.at("name").as_string();
            if (!m.name.empty() && m.name != name) MINF_FAIL("chat: assistant name %s does not match its tool call %s", m.name.c_str(), name.c_str());
            const Json *args = fn.find("arguments");
            if (args && args->kind != Json::Object && args->kind != Json::Null) MINF_FAIL("chat: tool call arguments must be an object");
            Json nm;
            nm.kind = Json::String, nm.s = name;
            out += "<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":" + json_dump(nm, true, true) + ",\"args\":{";
            std::vector<const std::pair<std::string, Json> *> kv;
            if (args && args->kind == Json::Object)
                for (const auto &e : args->obj) kv.push_back(&e);
            std::stable_sort(kv.begin(), kv.end(), [](auto a, auto b) { return a->first < b->first; });
            for (size_t k = 0; k < kv.size(); k++) {
                Json key;
                key.kind = Json::String, key.s = kv[k]->first;
                out += (k ? "," : "") + json_dump(key, false, false) + ":" + json_dump(kv[k]->second, true, false);
            }
            out += "}}<|end_message|>";
        }
        if (assistant) out += "<|content_model_end_sampling|>";
    }
    if (!emitted) out += effort_msg;
    return out;
}

std::string render_qwen4_chat(const std::vector<ChatMessage> &messages, const std::string &effort, const Json &tools, bool add_generation_prompt) {
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off")
        MINF_FAIL("chat: unsupported reasoning effort %s (xhigh, high, low, off)", effort.c_str());
    std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (tools.kind == Json::Array && !tools.arr.empty()) {
        out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
               "<tools></tools> XML tags:\n<tools>\n";
        for (const Json &t : tools.arr) {
            if (t.kind != Json::Object) MINF_FAIL("chat: a tool spec must be an object");
            const Json *type = t.find("type"), *fn = t.find("function");
            if (type && type->kind == Json::String && type->s == "function" && fn) {
                out += json_dump(t, false, false);
            } else {
                Json w;
                w.kind = Json::Object;
                Json ty;
                ty.kind = Json::String;
                ty.s = "function";
                w.obj = {{"type", ty}, {"function", fn ? *fn : t}};
                out += json_dump(w, false, false);
            }
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
               "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    out += "<|im_end|>\n";
    std::vector<const ChatMessage *> order, pending;
    std::vector<int> pending_pos;
    std::vector<std::string> call_ids;
    bool unresolved = false;
    auto flush = [&]() {
        std::vector<size_t> idx(pending.size());
        for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
        if (!unresolved) std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return pending_pos[a] < pending_pos[b]; });
        for (size_t i : idx) order.push_back(pending[i]);
        pending.clear();
        pending_pos.clear();
        unresolved = false;
    };
    for (const ChatMessage &m : messages) {
        if (m.role != "tool") {
            flush();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const Json &tc : m.tool_calls.arr) {
                    const Json *id = tc.kind == Json::Object ? tc.find("id") : nullptr;
                    if (id && id->kind != Json::Null) call_ids.push_back(id->kind == Json::String ? id->s : json_dump(*id, true, false));
                }
            }
            order.push_back(&m);
            continue;
        }
        int pos = -1;
        for (size_t i = 0; i < call_ids.size() && pos < 0 && !m.tool_call_id.empty(); i++)
            if (call_ids[i] == m.tool_call_id) pos = (int)i;
        unresolved |= pos < 0;
        pending.push_back(&m);
        pending_pos.push_back(pos);
    }
    flush();
    for (const ChatMessage *mp : order) {
        const ChatMessage &m = *mp;
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        } else if (role == "assistant") {
            const std::string reasoning = trim(m.reasoning), content = trim(m.content);
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content;
            for (const Json &tc : m.tool_calls.arr) {
                const Json &fn = tool_fn(tc);
                const Json *name = fn.find("name"), *args = fn.find("arguments");
                out += "<tool_call>\n<function=" + (name && name->kind == Json::String ? name->s : std::string()) + ">\n";
                if (args && args->kind == Json::Object) {
                    for (const auto &kv : args->obj)
                        out += "<parameter=" + kv.first + ">\n" + (kv.second.kind == Json::String ? kv.second.s : json_dump(kv.second, false, false)) + "\n</parameter>\n";
                } else if (args && args->kind != Json::Null && !(args->kind == Json::String && trim(args->s).empty())) {
                    MINF_FAIL("chat: tool call arguments must be an object");
                }
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            MINF_FAIL("chat: unsupported message role %s", m.role.c_str());
        }
    }
    if (add_generation_prompt) out += effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
    return out;
}
