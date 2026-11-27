"""Load a standard Qwen3-MoE checkpoint into Qwen3MoeForCausalLM with pure-GPU expert offload.

Base (non-expert) weights load as GPU params; routed experts stream on demand from an ExpertStore
(disk -> host-RAM -> GPU) via a unified ExpertCacheManager, wired as param-less OffloadedExperts
per layer.  Self-contained: uses nanovllm.engine.expert_offload, no external offload runtime.
"""
import glob
import os

import torch
from torch import nn
from safetensors import safe_open

from nanovllm.engine.expert_offload import (
    ExpertStore, Prefetcher, MoERuntime, OffloadedExperts,
)
from nanovllm.engine.expert_cache import EvictionPolicy, ExpertCacheManager
from nanovllm.models.qwen3_moe_causal import Qwen3MoeForCausalLM, config_from_hf


def build_offload_runtime(model_path: str, cfg: dict, dtype: torch.dtype, device: "torch.device | str",
                          gpu_cache_experts: int | None = None, num_slots: int | None = None,
                          topk_per_layer: int | None = None, cpu_mem_limit_gib: float | None = None,
                          disk_latency_ms: float = 0.0, quant: str | None = None,
                          layer_offset: int = 0):
    """Build (runtime, store, cache) for a pure-GPU expert-offload run.

    Pool sizing: give EITHER `num_slots` (the flat pool size, the native knob) OR `gpu_cache_experts`
    (per-layer cap; then num_slots = cap * L reproduces the old per-layer cache exactly).
    `topk_per_layer` (decode per-layer budget) defaults to num_slots // L (uniform)."""
    num_layers = cfg["num_hidden_layers"]
    num_experts = cfg["num_experts"]
    hidden = cfg["hidden_size"]
    moe_inter = cfg["moe_intermediate_size"]
    if num_slots is None:
        assert gpu_cache_experts is not None, "give num_slots or gpu_cache_experts"
        num_slots = gpu_cache_experts * num_layers
    if topk_per_layer is None:
        topk_per_layer = max(1, num_slots // num_layers)   # = cap when num_slots == cap * L
    store = ExpertStore(model_path, num_experts, num_layers, hidden, moe_inter, dtype,
                        pin_memory=(cpu_mem_limit_gib is None),
                        cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms,
                        quant=quant, layer_offset=layer_offset)
    # Unified flat expert pool of `num_slots` slots, each mapping to any (layer, expert); the same
    # slots are repurposed by eviction policy at run time (decode top-k / prefill streaming).
    cache = ExpertCacheManager(
        num_slots=num_slots, num_layers=num_layers, num_experts=num_experts,
        policy=EvictionPolicy.ALL_LAYER_TOPK, topk_per_layer=topk_per_layer,
        hidden=hidden, moe_inter=moe_inter, dtype=dtype, device=torch.device(device), store=store)
    store.init_ram_tier()                        # build + warm the host-RAM tier after pools exist
    # prefetcher is off by default; enable with runtime.prefetcher.enabled = True (needs phase-aware
    # LAYER_STREAMING so a whole layer's prefetched working set stays resident).
    runtime = MoERuntime(cache, act_fn=nn.SiLU(), prefetcher=Prefetcher(cache, num_layers=num_layers))
    return runtime, store, cache


def load_qwen3_moe(model_path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                   gpu_cache_experts: int = 32, num_slots: int | None = None,
                   topk_per_layer: int | None = None, cpu_mem_limit_gib: float | None = None,
                   disk_latency_ms: float = 0.0, quant: str | None = None,
                   static_placement=None, max_tokens=32768, cpu_group_tokens=128, online_config=None):
    """Return (model, runtime, store, cache).  `model` is on `device` with base weights loaded and
    every layer's mlp.experts = OffloadedExperts (param-less, streamed from the store).  Pool size:
    give `num_slots` (flat pool) or `gpu_cache_experts` (per-layer cap → num_slots = cap * L)."""
    cfg = config_from_hf(model_path)
    num_layers = cfg["num_hidden_layers"]
    if static_placement is None:
        runtime, store, cache = build_offload_runtime(
            model_path, cfg, dtype, device, gpu_cache_experts=(None if num_slots is not None else gpu_cache_experts),
            num_slots=num_slots, topk_per_layer=topk_per_layer,
            cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms, quant=quant)
    else:
        from nanovllm.engine.static_experts import StaticExperts, build_static_runtime
        runtime, store, cache, transfer = build_static_runtime(
            model_path, cfg, dtype, device, static_placement, max_tokens, cpu_group_tokens, online_config)

    # 1) build the model skeleton on META (no memory); experts are a param-less placeholder.
    class _Stub(nn.Module):
        def forward(self, hidden: "torch.Tensor", top_k_index: "torch.Tensor",
                    top_k_weights: "torch.Tensor") -> "torch.Tensor":
            return hidden
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, experts_factory=lambda: _Stub())

    # 2) wire the real offloaded experts per layer.
    for layer_id in range(num_layers):
        if static_placement is None:
            experts = OffloadedExperts(
                runtime, layer_id, cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"])
        else:
            experts = StaticExperts(runtime, store, layer_id, static_placement[layer_id], device,
                                    transfer, getattr(runtime, "online_experts", None))
        model.model.layers[layer_id].mlp.experts = experts

    # 3) stream base (non-expert) weights -> GPU, assign into the meta model.
    non_expert = {}
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as shard_handle:
            for tensor_name in shard_handle.keys():
                if ".mlp.experts." in tensor_name:
                    continue
                non_expert[tensor_name] = shard_handle.get_tensor(tensor_name).to(device=device, dtype=dtype)
    missing, unexpected = model.load_state_dict(non_expert, strict=False, assign=True)
    real_missing = [name for name in missing if ".mlp.experts." not in name and "inv_freq" not in name]
    assert not real_missing, f"missing base weights: {real_missing[:8]}"
    assert not unexpected, f"unexpected weights: {unexpected[:8]}"

    # 4) materialise the non-persistent rotary buffers (were on meta) on the device.
    for module in model.modules():
        if hasattr(module, "inv_freq") and module.inv_freq.is_meta:
            head_dim = cfg["head_dim"]
            inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))
            module.inv_freq = inv_freq.to(device)
    stray = [name for name, param in model.named_parameters() if param.is_meta]
    assert not stray, f"{len(stray)} params still meta: {stray[:5]}"

    if static_placement is None:
        print(f"[qwen3-loader] loaded base ({len(non_expert)} tensors) + {num_layers} offloaded MoE layers "
              f"(pool {cache.num_slots} slots, decode top-{cache.topk_per_layer}/layer "
              f"of {cfg['num_experts']})", flush=True)
    else:
        store._handles.clear()
        print(f"[qwen3-loader] loaded {num_layers} static MoE layers, {cache.num_slots} GPU experts",
              flush=True)
    return model, runtime, store, cache
