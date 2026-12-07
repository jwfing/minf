import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ref"
if BACKEND not in ("ref", "gpu", "prefill"):
    raise SystemExit("usage: check_qwen4.py [ref|gpu|prefill]")
MODEL = ROOT / ("models/qwen4-35b-a3b" if BACKEND == "ref" else "models/qwen4-35b-a3b-mtw")
REF = ROOT / ".tmp/qwen4_ref.npz"
TMP = ROOT / ".tmp"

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
    # Batched prefill (one call, and split into two calls) before the first router near-tie at position 17, then the whole prompt's next token.
    ok = True
    for name, prompt, n in [("one call", ids[:16], 16), ("two calls", list(ids[:7]) + [-1] + list(ids[7:16]), 16), ("short", ids[:4], 4)]:
        diff = np.abs(last_logits("prefill", prompt) - want_logits[n - 1]).max()
        print(f"prefill {name}, {n} tokens: last logits max abs diff {diff:.4f}")
        ok &= diff < 0.05
    got = last_logits("prefill", ids)
    print(f"prefill {S} tokens: argmax {got.argmax()} (reference {want_logits[-1].argmax()})")
    ok &= got.argmax() == want_logits[-1].argmax()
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
