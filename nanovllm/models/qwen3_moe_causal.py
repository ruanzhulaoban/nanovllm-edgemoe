"""Self-contained Qwen3-MoE (softmax attention) for nano-vllm.

Target: standard `Qwen3MoeForCausalLM` checkpoints (e.g. Qwen3-30B-A3B: hidden 2048, 48 layers,
32 q-heads / 4 kv-heads, head_dim 128, 128 experts top-8, moe_inter 768, per-head q/k RMSNorm,
RoPE theta 1e6, no qkv bias, untied lm_head).  NOT the Qwen3.5 hybrid/linear-attn/FP8/VL model.

Assembles: embed -> [RMSNorm -> Qwen3MoeAttention -> RMSNorm -> MoE] x L -> norm -> lm_head.
Attention is nano-vllm's own paged flash `Attention` (identical path to the dense Qwen3 model);
experts are pluggable: `OffloadedExperts` (param-less, streamed from ExpertStore) for the real 30B
on a 24GB GPU, or `DenseExperts` for small tests.  Base (non-expert) weights load as normal params;
expert weights stream from the ExpertStore.
"""
import torch
from torch import nn

from nanovllm.layers.attention import Attention
from nanovllm.models.qwen3_moe import Qwen3MoeSparseMoeBlock


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        d = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(d)


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Rotary(nn.Module):
    def __init__(self, head_dim, theta=1e6, max_pos=40960):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, positions, q, k):
        # positions: [T]; q: [T, Hq, hd]; k: [T, Hk, hd]
        freqs = torch.outer(positions.float(), self.inv_freq.to(positions.device))   # [T, hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)                                       # [T, hd]
        cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
        q = (q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype)
        k = (k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype)
        return q, k


class Qwen3MoeAttention(nn.Module):
    def __init__(self, hidden, n_heads, n_kv, head_dim, rope_theta, rms_eps):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim, rms_eps)
        self.k_norm = RMSNorm(head_dim, rms_eps)
        self.rotary = Rotary(head_dim, rope_theta)
        self.attn = Attention(n_heads, head_dim, head_dim ** -0.5, n_kv)

    def forward(self, positions, x):
        q = self.q_norm(self.q_proj(x).view(-1, self.n_heads, self.hd))
        k = self.k_norm(self.k_proj(x).view(-1, self.n_kv, self.hd))
        v = self.v_proj(x).view(-1, self.n_kv, self.hd)
        q, k = self.rotary(positions, q, k)
        o = self.attn(q, k, v)                              # [T, n_heads, hd]
        return self.o_proj(o.flatten(1))


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, cfg, experts_factory):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.self_attn = Qwen3MoeAttention(
            cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["head_dim"], cfg["rope_theta"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.mlp = Qwen3MoeSparseMoeBlock(
            cfg["hidden_size"], cfg["num_experts"], cfg["num_experts_per_tok"],
            cfg["moe_intermediate_size"], cfg["norm_topk_prob"], experts=experts_factory())

    def forward(self, positions, x):
        x = x + self.self_attn(positions, self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3MoeModel(nn.Module):
    def __init__(self, cfg, experts_factory):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [Qwen3MoeDecoderLayer(cfg, experts_factory) for _ in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x)


class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, cfg, experts_factory=None):
        super().__init__()
        # default experts backend: DenseExperts (small tests).  For the real 30B pass a factory
        # returning OffloadedExperts(runtime, layer_id, ...) -- param-less, streamed from disk.
        if experts_factory is None:
            from nanovllm.models.qwen3_moe import DenseExperts
            experts_factory = lambda: DenseExperts(
                cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"])
        self.cfg = cfg
        self.model = Qwen3MoeModel(cfg, experts_factory)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)


def config_from_hf(path):
    import json, os
    c = json.load(open(os.path.join(path, "config.json")))
    return {k: c[k] for k in (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
        "norm_topk_prob", "rms_norm_eps", "rope_theta", "vocab_size")}


# ------------------------------------------------------------------ loader name map
def expected_base_params(cfg):
    """State-dict keys this model OWNS as params (everything EXCEPT the routed experts, which are
    fused-on-load into DenseExperts or streamed into the ExpertStore for OffloadedExperts)."""
    L = cfg["num_hidden_layers"]
    names = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(L):
        p = f"model.layers.{i}."
        names |= {p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
                  p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                  p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                  p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight",
                  p + "mlp.gate.weight"}
    return names


def expert_param_names(cfg):
    """HF expert tensor names (loaded into DenseExperts via fusion, or into the ExpertStore)."""
    names = set()
    for i in range(cfg["num_hidden_layers"]):
        for e in range(cfg["num_experts"]):
            p = f"model.layers.{i}.mlp.experts.{e}."
            names |= {p + "gate_proj.weight", p + "up_proj.weight", p + "down_proj.weight"}
    return names
