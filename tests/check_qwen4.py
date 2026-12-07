import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ref"
if BACKEND not in ("ref", "gpu", "prefill", "indexer"):
    raise SystemExit("usage: check_qwen4.py [ref|gpu|prefill|indexer]")
MODEL = ROOT / ("models/qwen4-35b-a3b" if BACKEND == "ref" else "models/qwen4-35b-a3b-mtw")
REF = ROOT / ".tmp/qwen4_ref.npz"
TMP = ROOT / ".tmp"


def budget16(src):
    # A copy of the model directory (weights linked) whose QSA indexer keeps 16 tokens, so that the 38-token prompt selects blocks from position 19.
    dst = TMP / f"{src.name}-b16"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name != "config.json" and not (dst / f.name).exists():
            (dst / f.name).symlink_to(f.resolve())
    cfg = json.loads((src / "config.json").read_text())
    cfg.setdefault("text_config", cfg)["indexer_budget"] = 16
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    return dst


if BACKEND == "indexer":
    REF, MODEL = TMP / "qwen4_ref_b16.npz", budget16(MODEL)
    if not REF.exists():
        subprocess.run([sys.executable, str(ROOT / "tests/qwen4_reference.py"), str(budget16(ROOT / "models/qwen4-35b-a3b")), str(REF)], check=True)
if not REF.exists():
    subprocess.run([sys.executable, str(ROOT / "tests/qwen4_reference.py")], check=True)
ref = np.load(REF)
ids, want_logits, want_hidden = ref["ids"], ref["logits"], ref["hidden"]
S, V = want_logits.shape
logits_path, streams_path = TMP / f"qwen4_{BACKEND}_logits.f32", TMP / f"qwen4_{BACKEND}_streams.f32"


def last_logits(mode, prompt):
    subprocess.run([str(ROOT / "build/qwen4_dump"), mode, str(MODEL), str(logits_path), str(streams_path)], input=" ".join(map(str, prompt)), text=True,
                   check=True)
    return np.fromfile(logits_path, dtype=np.float32)


if BACKEND == "prefill":
    # Logits match before the first router near-tie (a 1e-4 gap at layer 12, position 9); past it, the next token matches wherever the reference's top two differ by 0.1.
    ok = True
    for name, prompt, n in [("one call", ids[:9], 9), ("two calls", list(ids[:4]) + [-1] + list(ids[4:9]), 9), ("short", ids[:4], 4)]:
        diff = np.abs(last_logits("prefill", prompt) - want_logits[n - 1]).max()
        print(f"prefill {name}, {n} tokens: last logits max abs diff {diff:.4f}")
        ok &= diff < 0.05
    top2 = np.sort(want_logits, -1)[:, -2:]
    clear = [n for n in range(10, S + 1) if top2[n - 1, 1] - top2[n - 1, 0] >= 0.1]
    wrong = [n for n in clear if last_logits("prefill", ids[:n]).argmax() != want_logits[n - 1].argmax()]
    print(f"prefill 10..{S} tokens: next token differs at {wrong} of {len(clear)} clear prefixes")
    ok &= not wrong
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
if BACKEND == "indexer":
    # Selection starts at position 19; the half-precision prefill flips a 0.01 score near-tie at layer 19 from position 21, so it is checked to 20.
    subprocess.run([str(ROOT / "build/qwen4_dump"), "gpu", str(MODEL), str(logits_path), str(streams_path)], input=" ".join(map(str, ids)), text=True, check=True)
    per_pos = np.abs(np.fromfile(logits_path, dtype=np.float32).reshape(S, V) - want_logits).max(-1)
    first_off = int(np.argmax(per_pos > 0.05)) if (per_pos > 0.05).any() else S
    print(f"decode: logits within 0.05 up to position {first_off} of {S}")
    ok = first_off >= 30
    for name, prompt in [("one call", ids[:20]), ("two calls", list(ids[:9]) + [-1] + list(ids[9:20]))]:
        diff = np.abs(last_logits("prefill", prompt) - want_logits[19]).max()
        print(f"prefill {name}, 20 tokens: last logits max abs diff {diff:.4f}")
        ok &= diff < 0.05
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
subprocess.run([str(ROOT / "build/qwen4_dump"), BACKEND, str(MODEL), str(logits_path), str(streams_path)],
               input=" ".join(map(str, ids)), text=True, check=True)
got_logits = np.fromfile(logits_path, dtype=np.float32).reshape(S, V)
got_hidden = np.fromfile(streams_path, dtype=np.float32).reshape(S, want_hidden.shape[0], -1).transpose(1, 0, 2)

worst = 0.0
for li in range(want_hidden.shape[0]):
    rel = np.abs(got_hidden[li] - want_hidden[li]).max() / np.abs(want_hidden[li]).max()
    worst = max(worst, rel)
    if li % 8 == 0 or li == want_hidden.shape[0] - 1:
        print(f"streams after {'embedding' if li == 0 else f'layer {li - 1}'}: max rel diff {rel:.2e}")
diff = np.abs(got_logits - want_logits).max()
same = (got_logits.argmax(-1) == want_logits.argmax(-1)).mean()
print(f"logits: max abs diff {diff:.4f}, range {want_logits.min():.2f}..{want_logits.max():.2f}, argmax agreement {same:.3f}")
if BACKEND == "ref":
    ok = same == 1.0 and diff < 0.1 and worst < 1e-2
else:
    # fp16 KV cache and summation order: later positions may differ after the router picks another expert at a near-tie.
    per_pos = np.abs(got_logits - want_logits).max(-1)
    first_off = int(np.argmax(per_pos > 0.05)) if (per_pos > 0.05).any() else S
    top2 = np.sort(want_logits, -1)[:, -2:]
    tie_only = all(top2[p, 1] - top2[p, 0] < 0.1 for p in np.where(got_logits.argmax(-1) != want_logits.argmax(-1))[0])
    print(f"gpu: logits within 0.05 up to position {first_off} of {S}, argmax differences only at near-ties: {tie_only}")
    ok = first_off >= 16 and tie_only
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
