import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen4_exp import modeling_qwen4_exp as mod
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models/qwen4-35b-a3b"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / ".tmp/qwen4_ref.npz"
PROMPT = ("<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of France is Paris, which is also its largest city.")
# MLX stores these norms as 1 + w; the transformers modules add the 1 themselves.
FOLDED = ("q_norm.weight", "k_norm.weight", "q_layernorm.weight", "k_layernorm.weight", "hc_norm.weight",
          "norm_key.weight", "norm_query.weight", "norm_conv.weight")

torch.set_grad_enabled(False)
text = json.loads((MODEL / "config.json").read_text())["text_config"]
cfg = Qwen4ExpTextConfig(**{k: v for k, v in text.items() if k != "model_type"})
cfg._attn_implementation = "eager"
index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
files = {}


def raw(name):
    shard = index[name]
    if shard not in files:
        files[shard] = safe_open(str(MODEL / shard), framework="pt")
    return files[shard].get_tensor(name)


def dequant(w, scales, biases):
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    q = ((w.to(torch.int64).unsqueeze(-1) >> shifts) & 15).flatten(-2).float()
    q = q.unflatten(-1, (scales.shape[-1], -1))
    return (q * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).flatten(-2)


def tensor(name):
    if name + ".weight" in index and name + ".scales" in index:
        return dequant(raw(name + ".weight"), raw(name + ".scales"), raw(name + ".biases"))
    t = raw(name).float()
    return t - 1 if name.endswith(FOLDED) else t


def quantized_rows(name, rows):
    return dequant(raw(name + ".weight")[rows], raw(name + ".scales")[rows], raw(name + ".biases")[rows])


class NGramTables(torch.nn.Module):
    """The per-head n-gram tables as one embedding over global ids; reads only the rows it needs."""

    def __init__(self, prefix, offsets):
        super().__init__()
        self.prefix, self.offsets = prefix, offsets
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, ids):
        heads = [quantized_rows(f"{self.prefix}.{h}", ids[..., h] - off) for h, off in enumerate(self.offsets)]
        return torch.stack(heads, dim=-2)


def gated_residual(module, p):
    down = tensor(p + "input_mix_weight_down")
    module.hc_norm.weight.copy_(tensor(p + "hc_norm.weight"))
    module.input_mix_weight_down.weight.copy_(down[:cfg.hc_lowrank])
    module.input_mix_weight_up.weight.copy_(tensor(p + "input_mix_weight_up"))
    if module.block_inject_weight is not None:
        module.block_inject_weight.weight.copy_(down[cfg.hc_lowrank:])


def load_layer(li):
    with torch.device("meta"):
        layer = mod.Qwen4ExpTextDecoderLayer(cfg, li)
    p = f"model.layers.{li}."
    if layer.ple is not None:
        emb = layer.ple.ple_embedding
        emb.ngram_embedding = NGramTables(p + "ple.ple_embedding.ngram_embedding", emb.head_offsets)
    layer = layer.to_empty(device="cpu").float().eval()
    if layer.ple is not None:
        emb = layer.ple.ple_embedding
        emb.layer_multipliers = mod._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index,
                                                             emb.seed)
        emb.ngram_heads_vocab_sizes = torch.tensor(emb.head_vocab_sizes)
        emb.ngram_heads_offsets = torch.tensor(emb.head_offsets)
    sd = {}
    for name, _ in layer.named_parameters():
        if name.startswith(("attn_hyper_connection.", "mlp_hyper_connection.", "mlp.experts.", "ple.ple_embedding.")):
            continue
        src = p + name
        if name.endswith(".weight") and src[:-len(".weight")] + ".scales" in index:
            src = src[:-len(".weight")]
        t = tensor(src)
        if name.endswith("conv1d.weight"):
            t = t.transpose(1, 2)
        sd[name] = t
    sw = p + "mlp.switch_mlp."
    sd["mlp.experts.gate_up_proj"] = torch.cat([tensor(sw + "gate_proj"), tensor(sw + "up_proj")], dim=1)
    sd["mlp.experts.down_proj"] = tensor(sw + "down_proj")
    missing, _ = layer.load_state_dict(sd, strict=False)
    gated_residual(layer.attn_hyper_connection, p + "attn_hyper_connection.")
    gated_residual(layer.mlp_hyper_connection, p + "mlp_hyper_connection.")
    left = [m for m in missing if not m.startswith(("attn_hyper_connection.", "mlp_hyper_connection.", "ple.ple_embedding."))]
    if left:
        raise SystemExit(f"layer {li}: weights not loaded: {left}")
    return layer


tok = AutoTokenizer.from_pretrained(str(MODEL))
ids = torch.tensor([tok.encode(PROMPT, add_special_tokens=False)])
S = ids.shape[1]
h = quantized_rows("model.embed_tokens", ids[0]).unsqueeze(0)
rotary = mod.Qwen4ExpTextRotaryEmbedding(cfg)
pos = torch.arange(S).view(1, 1, -1).expand(3, 1, -1)
cos_sin = rotary(h, pos)
mask = torch.full((S, S), torch.finfo(torch.float32).min).triu(1).view(1, 1, S, S)
h = h.repeat(1, 1, cfg.hc_count)
hidden = [h[0].numpy().copy()]
for li in range(cfg.num_hidden_layers):
    layer = load_layer(li)
    h = layer(h, position_embeddings=cos_sin, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=ids)
    hidden.append(h[0].numpy().copy())
    print(f"layer {li} rms {h.pow(2).mean().sqrt().item():.4f}", flush=True)
    del layer
mixer = mod.Qwen4ExpTextGatedResidual(cfg, use_combine=False).float().eval()
gated_residual(mixer, "model.hyper_connection_mixer.")
out = mixer(h)[0]
logits = out @ tensor("lm_head").T
pred = logits.argmax(-1)
print("next tokens:", repr(tok.decode(pred[-8:])))
print("teacher-forced match:", (pred[:-1] == ids[0, 1:]).float().mean().item())
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, ids=ids[0].numpy(), hidden=np.stack(hidden), logits=logits.numpy())
print("wrote", OUT)
