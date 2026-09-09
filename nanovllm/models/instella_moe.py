"""Instella-MoE-16B-A3B (model_type="deepseek_v3") for nano-vllm with expert offload.

Faithful re-implementation of AMD's modeling_instella_moe.py (which wraps transformers'
deepseek_v3 blocks) in nano-vllm's flat-token paged style.  Key pieces:

  * **MLA attention, materialized**: q_proj (no q-lora) -> split nope(96)|rope(32);
    kv_a_proj_with_mqa -> latent(512)+k_rot(32); kv_a_layernorm; kv_b_proj -> per-head
    nope(96)|v(128); k = cat(k_nope, k_rot) = 128 dims; v = 128 dims.  We MATERIALIZE per-head
    K/V into the standard paged flash-attention cache (16 q heads / 16 kv heads, head_dim 128) --
    the correctness-first choice: same memory layout as an MHA model (8x the latent size; the
    absorbed/latent path is a future optimization).  transformers' own <=5.14 path does exactly
    this ("_kv_and_cache_materialized").
  * **yarn rope, interleaved** on ONLY the 32 rope dims, theta=8e6, factor=40, beta 32/1,
    mscale=1.0 -> attention_factor(cos/sin)=1.0, and DeepseekV3Attention.scaling =
    qk_head_dim^-0.5 * yarn_mscale^2 (computed in code, ~0.1655).  rope_interleave=True: output is
    cat(rot_evens, rot_odds) (de-interleaved, matching apply_rotary_pos_emb_interleave).
  * **gated_attention**: attn_out *= sigmoid(gate_proj(x)) before o_proj.
  * **router**: sigmoid scores + e_score_correction_bias for SELECTION (noaux_tc), weights =
    raw sigmoid scores, renorm (norm_topk_prob=True), x routed_scaling_factor=2.5.
    n_group=1/topk_group=1 makes the group mask a no-op.
  * **FarSkip residual** (farskip=true covers all MoE layers 1..26): layer 1 (first MoE layer,
    non-tuple input) returns (full_residual, no_routed_residual); layers 2..26 consume the tuple:
    attention reads the no_routed stream, MLP reads the full stream (WITHOUT the just-computed
    attention output -- see FarSkipDecoderLayer.forward), both streams updated and passed on.
    Layer 0 is dense and returns a plain tensor.  Final norm reads stream[0].
  * layer 0 dense MLP (first_k_dense_replace=1); 27 layers total; 64 experts top-6 + 2 shared;
    vocab 128896.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from nanovllm.layers.attention import Attention
from nanovllm.models.qwen3_moe_causal import RMSNorm
from nanovllm.models.deepseek_moe import DenseMLP


# ------------------------------------------------------------------ yarn rope (transcribed from
# transformers.modeling_rope_utils._compute_yarn_parameters + yarn_get_mscale)
def yarn_inv_freq(dim: int, base: float, factor: float, beta_fast: float, beta_slow: float,
                  original_max_pos: int) -> torch.Tensor:
    def find_correction_dim(num_rotations):
        return dim * math.log(original_max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(find_correction_dim(beta_fast)), 0)
    high = min(math.ceil(find_correction_dim(beta_slow)), dim - 1)
    pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
    inv_extra = 1.0 / pos_freqs
    inv_inter = 1.0 / (factor * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2).float() - low) / max(high - low, 1e-3), 0, 1)
    fac = 1 - ramp                                        # inv_freq_extrapolation_factor
    return inv_inter * (1 - fac) + inv_extra * fac


def yarn_mscale(factor: float, mscale_all_dim: float) -> float:
    if factor <= 1 or not mscale_all_dim:
        return 1.0
    return 0.1 * mscale_all_dim * math.log(factor) + 1.0


class YarnInterleavedRotary(nn.Module):
    """cos/sin for positions; applies interleaved rotation to the rope dims.  cos/sin here are
    [T, dim/2] (per-pair angles); the apply step de-interleaves to cat(rot_evens, rot_odds)."""

    def __init__(self, rope_dim: int, cfg):
        super().__init__()
        self._rope_dim = rope_dim
        self._cfg_snapshot = {**cfg["rope_scaling"], "rope_theta": cfg["rope_theta"]}
        self.register_buffer("inv_freq", self._build_inv_freq(), persistent=False)

    def _build_inv_freq(self) -> torch.Tensor:
        rs = self._cfg_snapshot
        return yarn_inv_freq(self._rope_dim, rs["rope_theta"], rs["factor"], rs["beta_fast"],
                             rs["beta_slow"], rs["original_max_position_embeddings"])

    def materialize(self, device) -> None:
        """Recompute + move inv_freq after meta-device construction (loader step)."""
        self.inv_freq = self._build_inv_freq().to(device)

    def forward(self, positions, q_rot, k_rot):
        # positions [T]; q_rot [T, Hq, rope_dim]; k_rot [T, Hkv, rope_dim]
        ang = torch.outer(positions.float(), self.inv_freq.to(positions.device))   # [T, rope/2]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]

        def rot(x):
            x1, x2 = x[..., 0::2], x[..., 1::2]
            e = x1 * cos - x2 * sin
            o = x2 * cos + x1 * sin
            return torch.cat([e, o], dim=-1).to(x.dtype)     # cat(rot_evens, rot_odds), HF 一致

        return rot(q_rot), rot(k_rot)


class InstellaMLAAttention(nn.Module):
    """MLA with materialized per-head K/V + gated attention output."""

    def __init__(self, cfg):
        super().__init__()
        H = cfg["hidden_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.qk_nope, self.qk_rope = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"]
        self.qk_head_dim = self.qk_nope + self.qk_rope            # 128
        self.v_head_dim = cfg["v_head_dim"]                       # 128
        self.kv_lora_rank = cfg["kv_lora_rank"]                   # 512
        self.q_proj = nn.Linear(H, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(H, self.kv_lora_rank + self.qk_rope, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, cfg["rms_norm_eps"])
        self.kv_b_proj = nn.Linear(self.kv_lora_rank,
                                   self.num_heads * (self.qk_nope + self.v_head_dim), bias=False)
        self.gate_proj = nn.Linear(H, self.num_heads * self.v_head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, H, bias=False)
        self.rotary = YarnInterleavedRotary(self.qk_rope, cfg)
        mscale = yarn_mscale(cfg["rope_scaling"]["factor"], cfg["rope_scaling"]["mscale_all_dim"])
        self.scaling = (self.qk_head_dim ** -0.5) * mscale * mscale
        # materialized MHA: 16 kv heads, head_dim 128 for both K and V
        self.attn = Attention(self.num_heads, self.qk_head_dim, self.scaling, self.num_heads)

    def forward(self, positions, x):
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.num_heads, self.qk_head_dim)
        q_pass, q_rot = q.split([self.qk_nope, self.qk_rope], dim=-1)
        compressed = self.kv_a_proj_with_mqa(x)                              # [T, 544]
        kv_latent, k_rot = compressed.split([self.kv_lora_rank, self.qk_rope], dim=-1)
        kv_latent = self.kv_a_layernorm(kv_latent)
        q_rot, k_rot = self.rotary(positions, q_rot, k_rot[:, None, :])      # rope dims only
        kvb = self.kv_b_proj(kv_latent).view(T, self.num_heads, self.qk_nope + self.v_head_dim)
        k_nope, v = kvb.split([self.qk_nope, self.v_head_dim], dim=-1)
        k = torch.cat([k_nope, k_rot.expand(-1, self.num_heads, -1)], dim=-1)  # [T,16,128]
        v = v.contiguous()                                   # split 视图的 stride(1)=224,落连续
        q = torch.cat([q_pass, q_rot], dim=-1)                               # [T,16,128]
        o = self.attn(q, k, v).flatten(1)                        # [T, Hq*hd](prefill 3D/decode 4D 统一)
        o = o * torch.sigmoid(self.gate_proj(x))                 # gated attention(广播安全)
        return self.o_proj(o)


class SigmoidRouter(nn.Module):
    """Deepseek-V3-style noaux_tc router: sigmoid + bias for SELECTION, raw sigmoid for weights,
    renorm, x routed_scaling_factor.  n_group=1 makes the group mask a no-op (not implemented)."""

    def __init__(self, hidden, num_experts, top_k, scaling):
        super().__init__()
        self.top_k = top_k
        self.scaling = scaling
        self.weight = nn.Parameter(torch.empty(num_experts, hidden))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts))

    def forward(self, x):
        logits = torch.nn.functional.linear(x.float(), self.weight.float())      # [T, E]
        scores = logits.sigmoid()
        choice = scores + self.e_score_correction_bias
        top_i = torch.topk(choice, self.top_k, dim=-1, sorted=False).indices
        top_w = scores.gather(1, top_i)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
        return top_i, (top_w * self.scaling).to(x.dtype)


class InstellaMoEBlock(nn.Module):
    """gate + routed experts (pluggable) + 2 shared experts; returns (routed+shared, shared) for
    the FarSkip dataflow.  Attribute names match the HF checkpoint."""

    def __init__(self, cfg, experts=None):
        super().__init__()
        self.gate = SigmoidRouter(cfg["hidden_size"], cfg["num_experts"],
                                  cfg["num_experts_per_tok"], cfg["routed_scaling_factor"])
        if experts is None:
            from nanovllm.models.qwen3_moe import DenseExperts
            experts = DenseExperts(cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"])
        self.experts = experts
        self.shared_experts = DenseMLP(cfg["hidden_size"],
                                       cfg["moe_intermediate_size"] * cfg["n_shared_experts"])

    def forward(self, x):
        routed, shared = self.forward_split(x)
        return routed + shared

    def forward_split(self, x):
        top_i, top_w = self.gate(x)
        routed = self.experts(x, top_i, top_w)
        return routed, self.shared_experts(x)


class InstellaDecoderLayer(nn.Module):
    def __init__(self, cfg, layer_id, experts_factory):
        super().__init__()
        self.farskip = layer_id >= cfg["first_k_dense_replace"]   # layers 1..26 (all MoE layers)
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.self_attn = InstellaMLAAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        if layer_id < cfg["first_k_dense_replace"]:
            self.mlp = DenseMLP(cfg["hidden_size"], cfg["intermediate_size"])
        else:
            self.mlp = InstellaMoEBlock(cfg, experts=experts_factory())

    def forward(self, positions, hidden):
        """FarSkip residual dataflow (see FarSkipDecoderLayer.forward in modeling_instella_moe)."""
        if self.farskip:
            if isinstance(hidden, tuple):
                residual, input_to_attn = hidden[0], hidden[1]
                input_to_mlp = residual                    # MLP reads the FULL stream (pre-attn)
            else:
                residual = input_to_attn = hidden          # first farskip layer (from dense layer 0)
                input_to_mlp = None                        # -> set to post-attn residual below
        else:
            residual = input_to_attn = hidden
            input_to_mlp = None
        attn_out = self.self_attn(positions, self.input_layernorm(input_to_attn))
        residual = residual + attn_out
        if input_to_mlp is None:
            input_to_mlp = residual
        input_to_mlp = self.post_attention_layernorm(input_to_mlp)
        if self.farskip:
            routed, shared = self.mlp.forward_split(input_to_mlp)
            residual_no_routed = residual + shared
            residual = residual + routed + shared
            return residual, residual_no_routed
        return residual + self.mlp(input_to_mlp)


class InstellaMoEModel(nn.Module):
    def __init__(self, cfg, experts_factory):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [InstellaDecoderLayer(cfg, i, experts_factory) for i in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        if isinstance(x, tuple):
            x = x[0]                                       # routed-inclusive stream
        return self.norm(x)


class InstellaMoEForCausalLM(nn.Module):
    def __init__(self, cfg, experts_factory=None):
        super().__init__()
        self.cfg = cfg
        self.model = InstellaMoEModel(cfg, experts_factory)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)


def config_from_hf(path):
    import json, os
    c = json.load(open(os.path.join(path, "config.json")))
    return {
        "hidden_size": c["hidden_size"],
        "num_hidden_layers": c["num_hidden_layers"],
        "num_attention_heads": c["num_attention_heads"],
        "num_key_value_heads": c["num_attention_heads"],       # materialized MHA: kv == q heads
        "head_dim": c["qk_nope_head_dim"] + c["qk_rope_head_dim"],
        "num_experts": c["n_routed_experts"],
        "num_experts_per_tok": c["num_experts_per_tok"],
        "moe_intermediate_size": c["moe_intermediate_size"],
        "n_shared_experts": c["n_shared_experts"],
        "first_k_dense_replace": c.get("first_k_dense_replace", 0),
        "intermediate_size": c["intermediate_size"],
        "rms_norm_eps": c["rms_norm_eps"],
        "rope_theta": c.get("rope_theta", 8000000.0),
        "rope_scaling": c["rope_scaling"],
        "qk_nope_head_dim": c["qk_nope_head_dim"],
        "qk_rope_head_dim": c["qk_rope_head_dim"],
        "v_head_dim": c["v_head_dim"],
        "kv_lora_rank": c["kv_lora_rank"],
        "routed_scaling_factor": c.get("routed_scaling_factor", 1.0),
        "vocab_size": c["vocab_size"],
    }
