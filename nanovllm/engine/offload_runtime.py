"""Model-independent expert store, cache and runtime construction."""
import torch
from torch import nn

from nanovllm.engine.expert_cache import EvictionPolicy, ExpertCacheManager
from nanovllm.engine.expert_offload import ExpertStore, Prefetcher, MoERuntime


class ExpertPlaceholder(nn.Module):
    """Replaced by OffloadedExperts before running the model."""

    def forward(self, hidden, top_k_index, top_k_weights):
        raise RuntimeError("Expert module was not bound during model loading")


def build_offload_runtime(model_path: str, cfg: dict, dtype: torch.dtype, device: "torch.device | str",
                          gpu_cache_experts: int | None = None, num_slots: int | None = None,
                          topk_per_layer: int | None = None, cpu_mem_limit_gib: float | None = None,
                          disk_latency_ms: float = 0.0, quant: str | None = None,
                          layer_offset: int = 0, expert_payload_dir=None, defer_pool=False):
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
        hidden=hidden, moe_inter=moe_inter, dtype=dtype, device=torch.device(device), store=store, defer_pool=defer_pool)
    if expert_payload_dir is None:
        store.init_ram_tier()
    else:
        from nanovllm.engine.expert_payload import ExpertPayloads
        cache.expert_payloads = ExpertPayloads(expert_payload_dir, num_layers, num_experts,
                                               hidden, moe_inter)
    # prefetcher is off by default; enable with runtime.prefetcher.enabled = True (needs phase-aware
    # LAYER_STREAMING so a whole layer's prefetched working set stays resident).
    prefetcher = Prefetcher(cache, num_layers=num_layers) if expert_payload_dir is None else None
    runtime = MoERuntime(cache, act_fn=nn.SiLU(), prefetcher=prefetcher)
    return runtime, store, cache
