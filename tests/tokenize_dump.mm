#include "../src/chat.h"
#include "../src/json.h"
#include "../src/log.h"
#include "../src/tokenizer.h"

#include <iostream>
#include <iterator>
#include <string>

static std::string jstr(const std::string &s) {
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

int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    Json req = json_parse(in);
    Tokenizer tok(req.at("tokenizer").as_string());
    for (const Json &c : req.at("cases").arr) {
        std::string text;
        if (const Json *t = c.find("text")) {
            text = t->as_string();
        } else {
            std::vector<ChatMessage> msgs;
            for (const Json &m : c.at("messages").arr) {
                const Json *r = m.find("reasoning_content"), *n = m.find("name"), *id = m.find("tool_call_id"), *tc = m.find("tool_calls");
                const Json &ct = m.at("content");
                msgs.push_back({m.at("role").as_string(), ct.kind == Json::Null ? "" : ct.as_string(), r ? r->as_string() : "", n ? n->as_string() : "",
                                id ? id->as_string() : "", tc ? *tc : Json()});
            }
            const Json *tpl = req.find("template");
            if (tpl && tpl->as_string() == "inkling") {
                const Json *e = c.find("reasoning_effort");
                const Json *tools = c.find("tools");
                text = render_inkling_chat(msgs, e && e->kind == Json::String ? e->as_string() : "", tools ? *tools : Json());
            } else if (tpl && tpl->as_string() == "qwen4") {
                const Json *tools = c.find("tools");
                text = render_qwen4_chat(msgs, c.at("reasoning_effort").as_string(), tools ? *tools : Json(), c.at("add_generation_prompt").b);
            } else {
                ChatOptions opt;
                opt.enable_thinking = c.at("enable_thinking").b;
                opt.reasoning_effort = c.at("reasoning_effort").as_string();
                opt.add_generation_prompt = c.at("add_generation_prompt").b;
                if (const Json *tools = c.find("tools")) opt.tools = *tools;
                text = render_qwen_chat(msgs, opt);
            }
        }
        std::vector<int32_t> ids = tok.encode(text);
        std::string o = "{\"rendered\":" + jstr(text) + ",\"ids\":[";
        for (size_t k = 0; k < ids.size(); k++) o += (k ? "," : "") + std::to_string(ids[k]);
        o += "],\"decoded\":" + jstr(tok.decode(ids)) + "}";
        printf("%s\n", o.c_str());
    }
    return 0;
}
