import json
import random
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "build/tokenize_dump"
WHICH = sys.argv[1] if len(sys.argv) > 1 else "qwen"
MODEL = ROOT / {"inkling": "models/thinkingmachines__Inkling-2-Mini", "qwen4": "models/qwen4-35b-a3b"}.get(WHICH, "models/mlx-community__Qwen3.8-27B-4bit")


def fuzz(rng, n):
    ranges = [(0x20, 0x7E), (0x4E00, 0x9FFF), (0x3040, 0x30FF), (0x0400, 0x04FF), (0x0600, 0x06FF),
              (0x1F300, 0x1F6FF), (0x0300, 0x036F), (0x2000, 0x206F), (0x30, 0x39), (0xAC00, 0xD7A3)]
    out = []
    for _ in range(n):
        if rng.random() < 0.15:
            out.append(rng.choice([" ", "  ", "\n", "\n\n", "\t", "\r\n", "'s", "'LL", "<think>", "<|im_end|>",
                                   "\x00", "\ufeff", "\x0b", "\x1c", "\x85", "\u3000", "\u2028", "\xa0"]))
        else:
            a, b = rng.choice(ranges)
            out.append(chr(rng.randint(a, b)))
    return "".join(out)


texts = [
    "Hello, world!",
    "I'm here. DON'T stop. We'll see; they'd've gone.",
    "  leading spaces and trailing   ",
    "line1\nline2\r\n\n\n  indented\tTab",
    "数字 12345 和 3.14159，中文标点。",
    "日本語のテキスト、カタカナ、ひらがな。",
    "emoji 😀👍🏽 family 👨‍👩‍👧",
    "é café Å",
    "def f(x):\n    return x ** 2  # comment\n",
    "<|im_start|>user\nhi<|im_end|>\n<think>\nok\n</think>",
    "<tool_call>\n<function=a>\n</function>\n</tool_call>",
    "",
    " ",
    "\n",
    "a\x00b\x00",
    "\ufeffx",
    "\ufeff",
    "x<|im_end|>\ufeffy",
    "\x01\x02\x1f\x7f control",
    "\u3000全角空格\u3000 \xa0nbsp\u2028sep\x85nel",
]
texts.append((ROOT / "docs/PRD.md").read_text())
texts.append((MODEL / "chat_template.jinja").read_text())
texts += ["<|message_user|><|content_text|>hi<|end_message|><|content_model_end_sampling|>", "x<|end_message|>y<|begin_of_text|>",
          "tool_declare<|content_xml|>{\"a\":1}", "It's  DONE'S done's ABC'LL"]
WHOLE_WORDS = ["def f(**kwargs): plt.yticks()", "kwargs Klebsiella について yticks keineswegs Gebäude szükség"]
texts += WHOLE_WORDS
rng = random.Random(0)
texts += [fuzz(rng, rng.randint(1, 400)) for _ in range(200)]

chats = [
    {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": True, "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False, "reasoning_effort": "xhigh"},
    {"messages": [{"role": "system", "content": "  Be brief.  "}, {"role": "user", "content": "2+2?"}],
     "enable_thinking": True, "reasoning_effort": "low"},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
     "enable_thinking": True, "reasoning_effort": "medium"},
    {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "x"}],
     "enable_thinking": True, "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "写一首诗"},
                  {"role": "assistant", "content": "床前明月光", "reasoning_content": " think \n"},
                  {"role": "user", "content": "再来一首"}], "enable_thinking": True, "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                  {"role": "user", "content": "c"}], "enable_thinking": False, "reasoning_effort": "low"},
    {"messages": [{"role": "system", "content": "\u3000Be \u2028"}, {"role": "user", "content": "\xa0hi\u3000"},
                  {"role": "assistant", "content": "ok\u2029", "reasoning_content": "\x85 r\x1c"},
                  {"role": "user", "content": "\x1f again \u205f"}], "enable_thinking": True, "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
     "enable_thinking": True, "reasoning_effort": "xhigh", "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "q"}], "enable_thinking": False, "reasoning_effort": "medium",
     "add_generation_prompt": False},
]
for c in chats:
    c.setdefault("add_generation_prompt", True)
if WHICH == "inkling":
    efforts = [None, "none", "minimal", "low", "medium", "high", "xhigh", "max"]
    chats = [{"messages": c["messages"], "reasoning_effort": efforts[i % len(efforts)]} for i, c in enumerate(chats)]
    chats += [{"messages": [{"role": "system", "content": "only system"}], "reasoning_effort": None},
              {"messages": [{"role": "system", "content": "s1"}, {"role": "system", "content": "s2"}, {"role": "user", "content": ""}],
               "reasoning_effort": "high"},
              {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "only thinking"},
                            {"role": "user", "content": "next"}], "reasoning_effort": "none"},
              {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}], "reasoning_effort": "max"}]

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                                                                         "days": {"type": "integer"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "add", "description": "Add two numbers — ü", "parameters": {"type": "object", "properties": {
             "b": {"type": "number"}, "a": {"type": "number"}}}}}]
call1 = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}
call2 = {"id": "c2", "type": "function", "function": {"name": "add", "arguments": {"b": 2.5, "a": 1}}}
FLOATS = [100000.0, 0.0001, 1e16, 1.5e-7, -0.0, 123456789012345.6, 0.1, 2e-5, 1e15, 3.0]
TOOLS[1]["function"]["parameters"]["properties"]["a"].update({"minimum": 0.0001, "maximum": 100000.0, "examples": FLOATS})
tool_chats = [
    [{"role": "user", "content": "Weather in Paris?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}],
    [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "", "tool_calls": [call1]},
     {"role": "tool", "tool_call_id": "c1", "content": "sunny, 21 C"}],
    [{"role": "user", "content": "Weather and a sum"}, {"role": "assistant", "content": "Let me check.", "reasoning_content": "two tools", "tool_calls": [call1, call2]},
     {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "rain"}, {"role": "tool", "tool_call_id": "c2", "content": "3.5"},
     {"role": "user", "content": "thanks"}],
    [{"role": "user", "content": "floats"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c3", "type": "function", "function": {"name": "add", "arguments": {"a": FLOATS, "b": 100000.0}}}]},
     {"role": "tool", "tool_call_id": "c3", "content": "ok"}],
]
if WHICH == "qwen4":
    tool_chats.append([{"role": "user", "content": "both"}, {"role": "assistant", "content": "", "tool_calls": [call1, call2]},
                       {"role": "tool", "tool_call_id": "c2", "content": "3.5"}, {"role": "tool", "tool_call_id": "c1", "content": "rain"},
                       {"role": "developer", "content": "dev"}, {"role": "user", "content": "more"}])
for m in tool_chats:
    if WHICH == "inkling":
        chats.append({"messages": m, "reasoning_effort": "low", "tools": TOOLS})
    else:
        chats.append({"messages": m, "enable_thinking": True, "reasoning_effort": "xhigh", "add_generation_prompt": True, "tools": TOOLS})

if WHICH == "qwen4":
    # Qwen4 has one effort setting: thinking off is effort "off", and its levels are xhigh, high and low.
    for c in chats:
        e = {"medium": "high"}.get(c.get("reasoning_effort"), c.get("reasoning_effort"))
        c["reasoning_effort"] = e if c.get("enable_thinking", True) else "off"
        c["enable_thinking"] = None
req = {"tokenizer": str(MODEL / "tokenizer.json"), "template": WHICH, "cases": [{"text": t} for t in texts] + chats}
out = subprocess.run([str(DUMP)], input=json.dumps(req).encode(), capture_output=True, check=True).stdout.decode()
results = [json.loads(line) for line in out.split("\n") if line]
assert len(results) == len(req["cases"])

tok = AutoTokenizer.from_pretrained(str(MODEL))
if WHICH == "inkling":
    from tokenizers import Tokenizer as HfTokenizer
    spec = json.loads((MODEL / "tokenizer.json").read_text())
    spec["model"]["ignore_merges"] = False
    plain = HfTokenizer.from_str(json.dumps(spec))
    if all(plain.encode(t, add_special_tokens=False).ids == tok.encode(t, add_special_tokens=False) for t in WHOLE_WORDS):
        raise SystemExit("FAIL: the ignore_merges texts encode the same without ignore_merges, the test cannot see that option")
bad = 0
for case, res in zip(req["cases"], results):
    if "text" in case:
        text = case["text"]
    else:
        if WHICH == "inkling":
            text = tok.apply_chat_template(case["messages"], tokenize=False, reasoning_effort=case["reasoning_effort"], tools=case.get("tools"))
        elif WHICH == "qwen4":
            text = tok.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=case["add_generation_prompt"],
                                           reasoning_effort=case["reasoning_effort"], tools=case.get("tools"))
        else:
            text = tok.apply_chat_template(case["messages"], tokenize=False,
                                           add_generation_prompt=case["add_generation_prompt"],
                                           enable_thinking=case["enable_thinking"],
                                           reasoning_effort=case["reasoning_effort"], tools=case.get("tools"))
        if res["rendered"] != text:
            print("FAIL chat render:", json.dumps(case)[:120], "\n  got", repr(res["rendered"][:200]),
                  "\n  ref", repr(text[:200]))
            bad += 1
            continue
    ref = tok.encode(text, add_special_tokens=False)
    if res["ids"] != ref:
        print("FAIL encode:", repr(text[:80]), "got", res["ids"][:20], "ref", ref[:20])
        bad += 1
    if res["decoded"] != tok.decode(ref, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        print("FAIL decode round trip:", repr(text[:80]))
        bad += 1
print(f"{'OK  ' if bad == 0 else 'FAIL'} {WHICH}: {len(texts)} texts, {len(chats)} chats, {bad} failures")
sys.exit(0 if bad == 0 else 1)
