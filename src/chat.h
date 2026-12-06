#pragma once
#include "json.h"

#include <string>
#include <vector>

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string name, tool_call_id;
    Json tool_calls;
};

struct ChatOptions {
    bool enable_thinking = true;
    std::string reasoning_effort = "xhigh";
    bool add_generation_prompt = true;
    Json tools;
};

std::string render_qwen_chat(const std::vector<ChatMessage> &messages, const ChatOptions &opt);
// Qwen4 template: effort is xhigh, high, low or off; tool results that name their calls are put in call order.
std::string render_qwen4_chat(const std::vector<ChatMessage> &messages, const std::string &effort, const Json &tools, bool add_generation_prompt = true);
std::string render_inkling_chat(const std::vector<ChatMessage> &messages, const std::string &effort, const Json &tools);
