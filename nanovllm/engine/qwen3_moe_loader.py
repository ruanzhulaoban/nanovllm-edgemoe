"""Load a standard Qwen3-MoE checkpoint into Qwen3MoeForCausalLM with pure-GPU expert offload.

Base (non-expert) weights load as GPU params; routed experts stream on demand from an ExpertStore
(disk -> host-RAM -> GPU) via a fixed-capacity GpuExpertCache, wired as param-less OffloadedExperts
per layer.  Self-contained: uses nanovllm.engine.expert_offload, no external offload runtime.
"""
import glob
import os

import torch
from torch import nn
from safetensors import safe_open

from nanovllm.engine.expert_offload import (
    ExpertStore, GpuExpertCache, Prefetcher, MoERuntime, OffloadedExperts,
)
from nanovllm.models.qwen3_moe_causal import Qwen3MoeForCausalLM, config_from_hf


def build_offload_runtime(model_path, cfg, dtype, device, gpu_cache_experts,
                          cpu_mem_limit_gib=None, disk_latency_ms=0.0):
    """Build (runtime, store, cache) for a pure-GPU expert-offload run."""
    L, E, H, I = (cfg["num_hidden_layers"], cfg["num_experts"],
                  cfg["hidden_size"], cfg["moe_intermediate_size"])
    store = ExpertStore(model_path, E, L, H, I, dtype,
                        pin_memory=(cpu_mem_limit_gib is None),
                        cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms)
    cache = GpuExpertCache(list(range(L)), gpu_cache_experts, E, H, I, dtype,
                           torch.device(device), store)
    store.init_ram_tier()                        # build + warm the host-RAM tier after pools exist
    runtime = MoERuntime(cache, act_fn=nn.SiLU(), prefetcher=Prefetcher(cache))
    return runtime, store, cache


def load_qwen3_moe(model_path, device="cuda", dtype=torch.bfloat16,
                   gpu_cache_experts=32, cpu_mem_limit_gib=None, disk_latency_ms=0.0):
    """Return (model, runtime, store, cache).  `model` is on `device` with base weights loaded and
    every layer's mlp.experts = OffloadedExperts (param-less, streamed from the store)."""
    cfg = config_from_hf(model_path)
    L = cfg["num_hidden_layers"]
    runtime, store, cache = build_offload_runtime(
        model_path, cfg, dtype, device, gpu_cache_experts, cpu_mem_limit_gib, disk_latency_ms)

    # 1) build the model skeleton on META (no memory); experts are a param-less placeholder.
    class _Stub(nn.Module):
        def forward(self, h, i, w):
            return h
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(cfg, experts_factory=lambda: _Stub())

    # 2) wire the real offloaded experts per layer.
    for l in range(L):
        model.model.layers[l].mlp.experts = OffloadedExperts(
            runtime, l, cfg["num_experts"], cfg["hidden_size"], cfg["moe_intermediate_size"])

    # 3) stream base (non-expert) weights -> GPU, assign into the meta model.
    non_expert = {}
    for shard in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".mlp.experts." in k:
                    continue
                non_expert[k] = f.get_tensor(k).to(device=device, dtype=dtype)
    missing, unexpected = model.load_state_dict(non_expert, strict=False, assign=True)
    real_missing = [k for k in missing if ".mlp.experts." not in k and "inv_freq" not in k]
    assert not real_missing, f"missing base weights: {real_missing[:8]}"
    assert not unexpected, f"unexpected weights: {unexpected[:8]}"

    # 4) materialise the non-persistent rotary buffers (were on meta) on the device.
    for m in model.modules():
        if hasattr(m, "inv_freq") and m.inv_freq.is_meta:
            hd = cfg["head_dim"]
            inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hd, 2).float() / hd))
            m.inv_freq = inv.to(device)
    stray = [n for n, p in model.named_parameters() if p.is_meta]
    assert not stray, f"{len(stray)} params still meta: {stray[:5]}"

    print(f"[qwen3-loader] loaded base ({len(non_expert)} tensors) + {L} offloaded MoE layers "
          f"(cache {gpu_cache_experts}/{cfg['num_experts']} experts/layer)", flush=True)
    return model, runtime, store, cache
