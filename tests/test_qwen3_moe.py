"""Unit test: Qwen3MoeSparseMoeBlock (gate routing + DenseExperts) vs a naive reference."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault("flash_attn", types.SimpleNamespace(
    flash_attn_varlen_func=None, flash_attn_with_kvcache=None))

import torch
import torch.nn.functional as F
from nanovllm.models.qwen3_moe import Qwen3MoeSparseMoeBlock, cache_aware_topk

torch.manual_seed(0)


def test_cache_aware_routing_preserves_anchor_and_unbiased_weights():
    probabilities = torch.tensor([[0.40, 0.30, 0.29, 0.01], [0.95, 0.03, 0.02, 0.00]])
    resident = torch.tensor([False, False, True, True])
    weights, indices = cache_aware_topk(probabilities, resident, top_k=2, strength=0.2)
    assert indices.tolist() == [[0, 2], [0, 1]]
    torch.testing.assert_close(weights, probabilities.gather(-1, indices))


def naive_moe(x, gate_w, gu, dn, top_k, norm):
    logits = x @ gate_w.t()
    routing = F.softmax(logits, dim=-1, dtype=torch.float32)
    top_w, top_i = torch.topk(routing, top_k, dim=-1)
    if norm:
        top_w = top_w / top_w.sum(-1, keepdim=True)
    top_w = top_w.to(x.dtype)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for k in range(top_k):
            e = int(top_i[t, k])
            h = x[t] @ gu[e].t()
            inter = h.shape[0] // 2
            act = F.silu(h[:inter]) * h[inter:]
            out[t] += top_w[t, k] * (act @ dn[e].t())
    return out


def test_moe():
    H, E, K, I, T = 16, 8, 2, 32, 5
    blk = Qwen3MoeSparseMoeBlock(H, E, K, I, norm_topk_prob=True)
    nn_init = lambda p: torch.nn.init.normal_(p, std=0.02)
    nn_init(blk.gate.weight)
    nn_init(blk.experts.gate_up)
    nn_init(blk.experts.down)
    x = torch.randn(T, H)

    got = blk(x)
    ref = naive_moe(x, blk.gate.weight, blk.experts.gate_up, blk.experts.down, K, True)
    err = (got - ref).abs().max().item()
    assert got.shape == (T, H)
    assert err < 1e-5, f"MoE block mismatch vs naive reference, max|err|={err}"
    print(f"[moe] block matches naive reference, max|err|={err:.2e}, shape={tuple(got.shape)}")
    print("PASS: Qwen3MoeSparseMoeBlock (gate + DenseExperts) correct; "
          "OffloadedExperts drops in via same forward(hidden, top_i, top_w) signature")


if __name__ == "__main__":
    test_moe()
