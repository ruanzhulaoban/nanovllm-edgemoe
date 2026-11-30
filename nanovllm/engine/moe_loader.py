"""Architecture-dispatching MoE loader: one entry for every supported MoE checkpoint.

Dispatches on config.json's `architectures` and delegates to the per-architecture loader.
Currently: Qwen3-MoE (Qwen3MoeForCausalLM) and DeepSeek-MoE-16B (DeepseekForCausalLM).
"""
from __future__ import annotations

import glob
import json
import os

import torch
from safetensors import safe_open

from nanovllm.engine.qwen3_moe_loader import build_offload_runtime, load_qwen3_moe


def _load_deepseek(model_path: str, device, dtype, gpu_cache_experts, num_slots, topk_per_layer,
                   cpu_mem_limit_gib, disk_latency_ms, quant):
    """DeepSeek-MoE-16B: layer 0 dense, MoE layers 1..27 -> expert-store layer_offset=1."""
    from nanovllm.models.deepseek_moe import DeepseekMoeForCausalLM, config_from_hf
    from nanovllm.engine.expert_offload import OffloadedExperts

    cfg = config_from_hf(model_path)
    first_dense = cfg["first_k_dense_replace"]                 # 1
    num_moe_layers = cfg["num_hidden_layers"] - first_dense    # 27 store-side layers
    store_cfg = {**cfg, "num_hidden_layers": num_moe_layers}
    runtime, store, cache = build_offload_runtime(
        model_path, store_cfg, dtype, device,
        gpu_cache_experts=(None if num_slots is not None else gpu_cache_experts),
        num_slots=num_slots, topk_per_layer=topk_per_layer,
        cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms, quant=quant,
        layer_offset=first_dense)

    class _Stub(torch.nn.Module):
        def forward(self, hidden, top_k_index, top_k_weights):
            return hidden

    with torch.device("meta"):
        model = DeepseekMoeForCausalLM(cfg, experts_factory=lambda: _Stub())
    for layer in range(first_dense, cfg["num_hidden_layers"]):
        model.model.layers[layer].mlp.experts = OffloadedExperts(
            runtime, layer - first_dense, cfg["num_experts"], cfg["hidden_size"],
            cfg["moe_intermediate_size"])

    non_expert = {}
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as shard_handle:
            for tensor_name in shard_handle.keys():
                if ".mlp.experts." in tensor_name:
                    continue
                non_expert[tensor_name] = shard_handle.get_tensor(tensor_name).to(device=device,
                                                                                  dtype=dtype)
    missing, unexpected = model.load_state_dict(non_expert, strict=False, assign=True)
    real_missing = [n for n in missing if ".mlp.experts." not in n and "inv_freq" not in n]
    assert not real_missing, f"missing base weights: {real_missing[:8]}"
    assert not unexpected, f"unexpected weights: {unexpected[:8]}"
    for module in model.modules():
        if hasattr(module, "inv_freq") and module.inv_freq.is_meta:
            head_dim = cfg["head_dim"]
            inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))
            module.inv_freq = inv_freq.to(device)
    stray = [n for n, p in model.named_parameters() if p.is_meta]
    assert not stray, f"{len(stray)} params still meta: {stray[:5]}"

    # the engine's KV sizing needs the FULL layer count; the store/cache use MoE-layer count
    model.cfg["num_moe_layers"] = num_moe_layers
    print(f"[deepseek-loader] loaded base ({len(non_expert)} tensors) + {num_moe_layers} offloaded "
          f"MoE layers (pool {cache.num_slots} slots, decode top-{cache.topk_per_layer}/layer "
          f"of {cfg['num_experts']})", flush=True)
    return model, runtime, store, cache


def load_moe_model(model_path: str, device="cuda", dtype=torch.bfloat16, *,
                   cache_routing_strength: float = 0.0, **kw):
    """Dispatch on the checkpoint's architecture.  Returns (model, runtime, store, cache)."""
    archs = json.load(open(os.path.join(model_path, "config.json")))["architectures"]
    if "Qwen3MoeForCausalLM" in archs:
        return load_qwen3_moe(model_path, device=device, dtype=dtype,
                              cache_routing_strength=cache_routing_strength, **kw)
    if cache_routing_strength != 0.0:
        raise ValueError("cache-aware routing currently supports Qwen3-MoE only")
    if "DeepseekForCausalLM" in archs:
        return _load_deepseek(model_path, device=device, dtype=dtype, **kw)
    if "InstellaMoEForCausalLM" in archs:
        return _load_instella(model_path, device=device, dtype=dtype, **kw)
    raise ValueError(f"unsupported architectures: {archs} (supported: Qwen3MoeForCausalLM, "
                     f"DeepseekForCausalLM, InstellaMoEForCausalLM)")


def _load_instella(model_path: str, device, dtype, gpu_cache_experts, num_slots, topk_per_layer,
                   cpu_mem_limit_gib, disk_latency_ms, quant):
    """Instella-MoE (deepseek_v3/MLA): layer 0 dense, MoE layers 1..26 -> layer_offset=1."""
    from nanovllm.models.instella_moe import (InstellaMoEForCausalLM, YarnInterleavedRotary,
                                              config_from_hf)
    from nanovllm.engine.expert_offload import OffloadedExperts

    cfg = config_from_hf(model_path)
    first_dense = cfg["first_k_dense_replace"]
    num_moe_layers = cfg["num_hidden_layers"] - first_dense
    store_cfg = {**cfg, "num_hidden_layers": num_moe_layers}
    runtime, store, cache = build_offload_runtime(
        model_path, store_cfg, dtype, device,
        gpu_cache_experts=(None if num_slots is not None else gpu_cache_experts),
        num_slots=num_slots, topk_per_layer=topk_per_layer,
        cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms, quant=quant,
        layer_offset=first_dense)

    class _Stub(torch.nn.Module):
        def forward(self, hidden, top_k_index, top_k_weights):
            return hidden

    with torch.device("meta"):
        model = InstellaMoEForCausalLM(cfg, experts_factory=lambda: _Stub())
    for layer in range(first_dense, cfg["num_hidden_layers"]):
        model.model.layers[layer].mlp.experts = OffloadedExperts(
            runtime, layer - first_dense, cfg["num_experts"], cfg["hidden_size"],
            cfg["moe_intermediate_size"])

    non_expert = {}
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as shard_handle:
            for tensor_name in shard_handle.keys():
                if ".mlp.experts." in tensor_name:
                    continue
                non_expert[tensor_name] = shard_handle.get_tensor(tensor_name).to(device=device,
                                                                                  dtype=dtype)
    missing, unexpected = model.load_state_dict(non_expert, strict=False, assign=True)
    real_missing = [n for n in missing if ".mlp.experts." not in n and "inv_freq" not in n]
    assert not real_missing, f"missing base weights: {real_missing[:8]}"
    assert not unexpected, f"unexpected weights: {unexpected[:8]}"
    for module in model.modules():
        if isinstance(module, YarnInterleavedRotary):
            module.materialize(device)
        elif hasattr(module, "inv_freq") and module.inv_freq.is_meta:
            head_dim = cfg["head_dim"]
            inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))
            module.inv_freq = inv_freq.to(device)
    stray = [n for n, p in model.named_parameters() if p.is_meta]
    assert not stray, f"{len(stray)} params still meta: {stray[:5]}"
    model.cfg["num_moe_layers"] = num_moe_layers
    print(f"[instella-loader] loaded base ({len(non_expert)} tensors) + {num_moe_layers} offloaded "
          f"MoE layers (pool {cache.num_slots} slots, decode top-{cache.topk_per_layer}/layer "
          f"of {cfg['num_experts']})", flush=True)
    return model, runtime, store, cache
