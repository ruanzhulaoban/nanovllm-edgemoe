"""Qwen3-MoE sparse block for nano-vllm: router gate + pluggable experts backend.

`Qwen3MoeSparseMoeBlock` does the routing (gate -> softmax -> top-k -> optional renorm) and
delegates the expert GEMMs to a backend with the interface

    backend.forward(hidden_states, top_k_index, top_k_weights) -> hidden_states

`DenseExperts` (all experts resident on GPU) is the reference/testable backend.  The offload
backend `nanovllm.engine.expert_offload.OffloadedExperts` has the SAME signature and drops in
unchanged -- that is where expert streaming (ExpertStore / ExpertCacheManager) lives.
"""
import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.activation import SiluAndMul


def cache_aware_topk(probabilities, resident, top_k, strength):
    """Trade retained router probability mass for resident experts outside top-1."""
    confidence, anchor = probabilities.max(dim=-1, keepdim=True)
    bonus = strength * (1 - confidence) / top_k
    scores = probabilities + bonus * resident
    scores.scatter_(-1, anchor, float("inf"))
    indices = scores.topk(top_k, dim=-1).indices
    return probabilities.gather(-1, indices), indices


class DenseExperts(nn.Module):
    """Reference backend: all experts resident.  Fused weights, loop over the experts actually
    hit this step (same control flow as OffloadedExperts, minus the streaming)."""

    def __init__(self, num_experts, hidden, moe_inter):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up = nn.Parameter(torch.empty(num_experts, 2 * moe_inter, hidden))
        self.down = nn.Parameter(torch.empty(num_experts, hidden, moe_inter))
        self.act = SiluAndMul()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        T, H = hidden_states.shape
        out = torch.zeros_like(hidden_states)
        flat = top_k_index.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        for e, c in enumerate(counts):
            if not c:
                continue
            mask = (top_k_index == e)                      # [T, k] which slots pick expert e
            tok, slot = mask.nonzero(as_tuple=True)         # tokens routed to e
            x = hidden_states[tok]                          # [c, H]
            gu = x @ self.gate_up[e].t()                    # [c, 2*inter]
            y = self.act(gu) @ self.down[e].t()             # [c, H]
            out.index_add_(0, tok, y * top_k_weights[tok, slot].unsqueeze(-1))
        return out


class Qwen3MoeSparseMoeBlock(nn.Module):

    def __init__(self, hidden, num_experts, top_k, moe_inter, norm_topk_prob=True, experts=None):
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.experts = experts or DenseExperts(num_experts, hidden, moe_inter)

    def forward(self, hidden_states):
        # hidden_states: [T, H] (flat, no batch dim -- nano-vllm's flat token layout)
        logits = self.gate(hidden_states)                  # [T, num_experts]
        routing = F.softmax(logits, dim=-1, dtype=torch.float32)
        resident = None
        strength = getattr(self.experts, "cache_routing_strength", 0.0)
        if strength:
            resident = self.experts.routing_residency()
        if resident is None or self.top_k == 1:
            top_w, top_i = torch.topk(routing, self.top_k, dim=-1)
        else:
            top_w, top_i = cache_aware_topk(routing, resident, self.top_k, strength)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        top_w = top_w.to(hidden_states.dtype)
        return self.experts(hidden_states, top_i, top_w)
