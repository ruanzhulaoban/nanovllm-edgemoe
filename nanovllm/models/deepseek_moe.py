"""DeepSeek-MoE-16B (model_type="deepseek") for nano-vllm with expert offload.

Differences from Qwen3-MoE (nanovllm/models/qwen3_moe_causal.py):
  * MHA with NO q/k RMSNorm (16 heads, 16 kv heads, head_dim 128), rope theta 1e4;
  * router: gate -> softmax -> top-6, NO renormalization (norm_topk_prob=False);
  * 2 SHARED experts per MoE layer (a dense MLP of inter = 2*moe_inter added to the routed output);
  * layer 0 is a dense MLP (first_k_dense_replace=1); MoE layers are 1..27;
  * 28 layers total, hidden 2048, moe_inter 1408, vocab 102400.

Only the ROUTED experts are offloaded (ExpertStore / OffloadedExperts); shared experts, the dense
layer 0, attention and embeddings are normal GPU-resident params.  Checkpoint expert keys match the
Qwen3 pattern: model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight.
"""
import torch
from torch import nn

from nanovllm.layers.attention import Attention
from nanovllm.models.qwen3_moe_causal import RMSNorm, Rotary


class DeepseekAttention(nn.Module):
    """Plain MHA (no qk-norm), Qwen3-style otherwise."""

    def __init__(self, hidden, n_heads, n_kv, head_dim, rope_theta, rms_eps):
        super().__init__()
        self.n_heads, self.n_kv, self.hd = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)
        self.rotary = Rotary(head_dim, rope_theta)
        self.attn = Attention(n_heads, head_dim, head_dim ** -0.5, n_kv)

    def forward(self, positions, x):
        q = self.q_proj(x).view(-1, self.n_heads, self.hd)
        k = self.k_proj(x).view(-1, self.n_kv, self.hd)
        v = self.v_proj(x).view(-1, self.n_kv, self.hd)
        q, k = self.rotary(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o.flatten(1))


class DenseMLP(nn.Module):
    """Standard SiLU MLP (dense layer 0; also the shared-experts block with inter=2*moe_inter)."""

    def __init__(self, hidden, inter):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class MoEWithShared(nn.Module):
    """DeepSeek MoE block: gate(softmax, top-6, NO renorm) + routed experts + 2 shared experts.
    Attribute names match the HF checkpoint directly (mlp.gate / mlp.shared_experts)."""

    def __init__(self, hidden, num_experts, top_k, moe_inter, n_shared, experts=None):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        if experts is None:
            from nanovllm.models.qwen3_moe import DenseExperts
            experts = DenseExperts(num_experts, hidden, moe_inter)
        self.experts = experts
        self.shared_experts = DenseMLP(hidden, moe_inter * n_shared)

    def forward(self, x):
        # hidden: [T, H].  DeepSeek-MoE routing: softmax -> top-k, weights NOT renormalized.
        routing = torch.softmax(self.gate(x), dim=-1, dtype=torch.float32)
        top_w, top_i = torch.topk(routing, self.top_k, dim=-1)
        top_w = top_w.to(x.dtype)
        return self.experts(x, top_i, top_w) + self.shared_experts(x)


class DeepseekDecoderLayer(nn.Module):
    def __init__(self, cfg, layer_id, experts_factory):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.self_attn = DeepseekAttention(
            cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["head_dim"], cfg["rope_theta"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        if layer_id < cfg["first_k_dense_replace"]:
            self.mlp = DenseMLP(cfg["hidden_size"], cfg["intermediate_size"])     # dense layer 0
        else:
            self.mlp = MoEWithShared(cfg["hidden_size"], cfg["n_routed_experts"],
                                     cfg["num_experts_per_tok"], cfg["moe_intermediate_size"],
                                     cfg["n_shared_experts"], experts=experts_factory())

    def forward(self, positions, x):
        x = x + self.self_attn(positions, self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class DeepseekMoEModel(nn.Module):
    def __init__(self, cfg, experts_factory):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [DeepseekDecoderLayer(cfg, i, experts_factory) for i in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x)


class DeepseekMoeForCausalLM(nn.Module):
    def __init__(self, cfg, experts_factory=None):
        super().__init__()
        if experts_factory is None:
            from nanovllm.models.qwen3_moe import DenseExperts
            experts_factory = lambda: DenseExperts(cfg["n_routed_experts"], cfg["hidden_size"],
                                                   cfg["moe_intermediate_size"])
        self.cfg = cfg
        self.model = DeepseekMoEModel(cfg, experts_factory)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)


def config_from_hf(path):
    """HF deepseek config -> our flat cfg dict (adds head_dim + the offload geometry keys)."""
    import json, os
    c = json.load(open(os.path.join(path, "config.json")))
    head_dim = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
    return {
        "hidden_size": c["hidden_size"],
        "num_hidden_layers": c["num_hidden_layers"],
        "num_attention_heads": c["num_attention_heads"],
        "num_key_value_heads": c["num_key_value_heads"],
        "head_dim": head_dim,
        # offload geometry (ExpertStore expects these names)
        "num_experts": c["n_routed_experts"],
        "num_experts_per_tok": c["num_experts_per_tok"],
        "moe_intermediate_size": c["moe_intermediate_size"],
        # deepseek extras
        "n_routed_experts": c["n_routed_experts"],
        "n_shared_experts": c["n_shared_experts"],
        "first_k_dense_replace": c.get("first_k_dense_replace", 0),
        "intermediate_size": c["intermediate_size"],
        "norm_topk_prob": c.get("norm_topk_prob", False),
        "rms_norm_eps": c["rms_norm_eps"],
        "rope_theta": c.get("rope_theta", 10000.0),
        "vocab_size": c["vocab_size"],
    }
