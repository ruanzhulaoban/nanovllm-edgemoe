"""Load a standard Qwen3-MoE checkpoint into Qwen3MoeForCausalLM with pure-GPU expert offload.

Base (non-expert) weights load as GPU params; routed experts stream on demand from an ExpertStore
(disk -> host-RAM -> GPU) via a unified ExpertCacheManager, wired as param-less OffloadedExperts
per layer.  Self-contained: uses nanovllm.engine.expert_offload, no external offload runtime.
"""
import glob
import os

import torch
from safetensors import safe_open

from nanovllm.engine.expert_offload import OffloadedExperts
from nanovllm.engine.offload_runtime import ExpertPlaceholder, build_offload_runtime
from nanovllm.models.qwen3_moe_causal import Qwen3MoeForCausalLM, config_from_hf


def load_qwen3_moe(model_path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                   gpu_cache_experts: int = 32, num_slots: int | None = None,
                   topk_per_layer: int | None = None, cpu_mem_limit_gib: float | None = None,
                   disk_latency_ms: float = 0.0, quant: str | None = None, expert_payload_dir=None, defer_pool=False):
    """Return (model, runtime, store, cache).  `model` is on `device` with base weights loaded and
    every layer's mlp.experts = OffloadedExperts (param-less, streamed from the store).  Pool size:
    give `num_slots` (flat pool) or `gpu_cache_experts` (per-layer cap → num_slots = cap * L)."""
    if expert_payload_dir is not None and (
        dtype != torch.bfloat16 or torch.device(device).type != "cuda" or quant is not None
        or cpu_mem_limit_gib is not None or disk_latency_ms
    ):
        raise ValueError("expert payloads require CUDA BF16 with the complete payload in host RAM")
    cfg = config_from_hf(model_path)
    num_layers = cfg["num_hidden_layers"]
    runtime, store, cache = build_offload_runtime(
        model_path, cfg, dtype, device, gpu_cache_experts=(None if num_slots is not None else gpu_cache_experts),
        num_slots=num_slots, topk_per_layer=topk_per_layer,
        cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms, quant=quant,
        expert_payload_dir=expert_payload_dir, defer_pool=defer_pool)

    # 1) build the model skeleton on META (no memory); experts are a param-less placeholder.
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, experts_factory=ExpertPlaceholder)

    # 2) wire the real offloaded experts per layer.
    for layer_id in range(num_layers):
        model.model.layers[layer_id].mlp.experts = OffloadedExperts(
            runtime, layer_id, cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"])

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

    print(f"[qwen3-loader] loaded base ({len(non_expert)} tensors) + {num_layers} offloaded MoE layers "
          f"(pool {cache.num_slots} slots, decode top-{cache.topk_per_layer}/layer "
          f"of {cfg['num_experts']})", flush=True)
    return model, runtime, store, cache
