"""Coverage test: Qwen3MoeForCausalLM assembly matches a real Qwen3-30B-A3B checkpoint
(names + shapes), on META device (no GPU/memory).  Proves "it would load".

Checkpoint: /cephfs/wanghanshuo/models/qwen3-30b (standard softmax Qwen3-MoE)."""
import sys, os, types, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault("flash_attn", types.SimpleNamespace(
    flash_attn_varlen_func=None, flash_attn_with_kvcache=None))

import torch
from torch import nn
from nanovllm.models.qwen3_moe_causal import (
    Qwen3MoeForCausalLM, config_from_hf, expected_base_params, expert_param_names)

CKPT = os.environ.get("QWEN3_CKPT", "/root/models/qwen3-30b")


class _NoParamExperts(nn.Module):                      # param-less: model owns only BASE weights
    def forward(self, h, i, w): return h


def _ckpt_shapes(names):
    """Read shapes for `names` from the safetensors shards (headers only, no data load)."""
    from safetensors import safe_open
    idx = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    by_shard = {}
    for n in names:
        by_shard.setdefault(idx[n], []).append(n)
    shapes = {}
    for shard, ns in by_shard.items():
        with safe_open(os.path.join(CKPT, shard), framework="pt") as f:
            for n in ns:
                shapes[n] = tuple(f.get_slice(n).get_shape())
    return shapes


def test_matches_checkpoint():
    assert os.path.exists(CKPT), f"checkpoint missing: {CKPT}"
    cfg = config_from_hf(CKPT)
    print(f"cfg: hidden={cfg['hidden_size']} L={cfg['num_hidden_layers']} "
          f"heads={cfg['num_attention_heads']}/{cfg['num_key_value_heads']} hd={cfg['head_dim']} "
          f"E={cfg['num_experts']} topk={cfg['num_experts_per_tok']} inter={cfg['moe_intermediate_size']}")

    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, experts_factory=lambda: _NoParamExperts())
    model_params = {n: tuple(p.shape) for n, p in model.named_parameters()}

    ckpt = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    ckpt_keys = set(ckpt)
    ckpt_expert = {k for k in ckpt_keys if ".mlp.experts." in k}
    ckpt_base = ckpt_keys - ckpt_expert

    # 1) names: model's base params == checkpoint's non-expert tensors == our expected set
    assert set(model_params) == expected_base_params(cfg), \
        f"model params != expected: +{set(model_params)-expected_base_params(cfg)} " \
        f"-{expected_base_params(cfg)-set(model_params)}"
    assert set(model_params) == ckpt_base, \
        f"base name mismatch vs ckpt: +{set(model_params)-ckpt_base} -{ckpt_base-set(model_params)}"
    print(f"[names] base params match: {len(ckpt_base)} tensors")

    # 2) shapes: every base param matches the checkpoint shape
    ck_shapes = _ckpt_shapes(ckpt_base)
    bad = [(n, model_params[n], ck_shapes[n]) for n in ckpt_base if model_params[n] != ck_shapes[n]]
    assert not bad, f"shape mismatches: {bad[:5]}"
    print(f"[shapes] all {len(ckpt_base)} base tensors match checkpoint shapes")

    # 3) expert tensors: our expected expert-name set == checkpoint's, and nothing is unmapped
    assert expert_param_names(cfg) == ckpt_expert, "expert name/count mismatch"
    assert set(model_params) | ckpt_expert == ckpt_keys, "some checkpoint tensor is unmapped!"
    print(f"[experts] {len(ckpt_expert)} expert tensors accounted for "
          f"({cfg['num_experts']}E x 3 x {cfg['num_hidden_layers']}L)")
    print(f"[total] {len(ckpt_keys)} checkpoint tensors fully covered "
          f"(base {len(ckpt_base)} as params + experts {len(ckpt_expert)} to store)")
    print("PASS: Qwen3MoeForCausalLM assembly matches qwen3-30b checkpoint (names+shapes) -- would load")


if __name__ == "__main__":
    test_matches_checkpoint()
