import argparse
import json
import time
import urllib.request

# Single-client streaming benchmark for OpenAI-compatible servers: decode rate and time to first token, timed on the client.
SHORT = "Why does ice float?"
PARAGRAPH = ("The history of metallurgy spans thousands of years, from the first cold-hammered copper ornaments to modern superalloys. "
             "Early smiths learned that heating ore with charcoal released metal, and that mixing tin with copper gave bronze, harder "
             "than either part. Iron smelting spread slowly because it needed higher temperatures and careful control of carbon. ")


def long_prompt(words):
    text, i = [], 0
    while sum(len(t.split()) for t in text) < words:
        text.append(f"Section {i + 1}. " + PARAGRAPH)
        i += 1
    return "\n\n".join(text) + "\n\nSummarize the document above in detail."


def run(url, model, prompt, max_tokens, effort, key=""):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 42, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if effort:
        body["reasoning_effort"] = effort
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})})
    t0 = time.perf_counter()
    first = last = None
    usage, events = None, 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    events += 1
    gen = usage["completion_tokens"] if usage else None
    rate = (gen - 1) / (last - first) if gen and last and last > first else float("nan")
    return {"prompt_tokens": usage and usage["prompt_tokens"], "completion_tokens": gen, "ttft_s": first - t0, "decode_tok_s": rate,
            "events": events}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--long-words", type=int, default=2600)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--effort", default="off")
    ap.add_argument("--api-key", default="")
    a = ap.parse_args()
    run(a.url, a.model, "Hi", 16, a.effort, a.api_key)
    for name, prompt in [("short", SHORT), ("long", long_prompt(a.long_words))]:
        for i in range(a.runs):
            # A distinct first line per request keeps a server's prefix cache from serving the prompt.
            r = run(a.url, a.model, f"Request {time.time_ns()}.\n{prompt}", a.max_tokens, a.effort, a.api_key)
            print(json.dumps({"prompt": name, "run": i + 1, **r}), flush=True)


if __name__ == "__main__":
    main()
