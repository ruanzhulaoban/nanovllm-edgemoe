"""Pure-GPU MoE expert offloading for nano-vllm.

Expert weights live off-GPU in a disk -> host-RAM -> GPU hierarchy and are streamed to the GPU
just in time.  Three pieces:

  * ExpertStore     -- reads per-expert weights from the checkpoint's safetensors, with a bounded
                       host-RAM tier (LRU) in front of disk.  Research knobs: cpu_mem_limit_gib
                       (RAM tier size) and disk_latency_ms (injected per-miss disk penalty).
  * GpuExpertCache  -- a fixed pool of `capacity` GPU expert slots per offloaded layer, filled on
                       demand from the store over a dedicated copy stream, evicted LRU.
  * OffloadedExperts-- a param-less nn.Module whose forward(hidden, top_i, top_w) computes the MoE
                       output, computing GPU-resident experts first then streaming in the misses.

Everything is plain torch (F.linear / SiLU / index_add_) -- no custom kernels.  This is a clean,
pure-GPU rewrite of the mllm_moe offload runtime with the CPU-compute / int8 / substitution /
prefetch-policy / tracing machinery dropped; a minimal prefetch hook is left for future work.
"""
from __future__ import annotations

import glob
import json
import os
import time
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open


# ----------------------------------------------------------------------------- disk -> RAM store


class ExpertStore:
    """Tiered expert-weight store: reads (gate, up, down) for one expert from the checkpoint, with
    a bounded host-RAM LRU tier in front of the disk-mmap'd safetensors shards.

    A read hits the RAM tier (cheap) or faults to disk (expensive); when cpu_mem_limit_gib bounds
    the tier below the full expert footprint, the excess stays on disk and faults in on demand.
    disk_latency_ms injects a per-miss sleep so a fast page cache doesn't mask real disk latency.
    """

    def __init__(self, model_path, num_experts, num_layers, hidden, moe_inter, dtype,
                 pin_memory=True, cpu_mem_limit_gib=None, disk_latency_ms=0.0):
        self.model_path = model_path
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.hidden = hidden
        self.moe_inter = moe_inter
        self.dtype = dtype
        self.pin_memory = pin_memory
        self.cpu_mem_limit_gib = cpu_mem_limit_gib
        self.disk_latency_s = disk_latency_ms / 1000.0

        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            self._key2shard = json.load(open(index_path))["weight_map"]
        else:                                  # single-shard checkpoint: map every key to it
            shard = os.path.basename(glob.glob(os.path.join(model_path, "*.safetensors"))[0])
            self._key2shard = {}               # filled lazily in _get
            self._single_shard = shard
        self._handles: dict[str, safe_open] = {}

        # host-RAM tier: LRU of (layer, expert) -> (gate, up, down); None => every read hits disk
        self._ram: "OrderedDict[tuple[int, int], tuple] | None" = None
        self.ram_hits = 0
        self.disk_misses = 0

    # -- low-level safetensors access --------------------------------------
    def _handle(self, shard):
        h = self._handles.get(shard)
        if h is None:
            h = safe_open(os.path.join(self.model_path, shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h

    def _get(self, key):
        shard = self._key2shard.get(key) or getattr(self, "_single_shard")
        return self._handle(shard).get_tensor(key)

    def _read_disk(self, layer_id, expert_id):
        """Read one expert's three projections from the checkpoint (the disk path)."""
        base = f"model.layers.{layer_id}.mlp.experts.{expert_id}."
        gate = self._get(base + "gate_proj.weight").to(self.dtype)   # [moe_inter, hidden]
        up = self._get(base + "up_proj.weight").to(self.dtype)       # [moe_inter, hidden]
        down = self._get(base + "down_proj.weight").to(self.dtype)   # [hidden, moe_inter]
        if self.pin_memory:
            gate, up, down = gate.pin_memory(), up.pin_memory(), down.pin_memory()
        return gate, up, down

    # -- RAM tier ----------------------------------------------------------
    def bytes_per_expert(self):
        el = torch.tensor([], dtype=self.dtype).element_size()
        return (2 * self.moe_inter * self.hidden + self.hidden * self.moe_inter) * el

    def init_ram_tier(self):
        """Build + warm the bounded host-RAM tier.  Sized by cpu_mem_limit_gib (else holds every
        expert).  Warms expert-major so each layer starts with an even resident share."""
        total = self.num_layers * self.num_experts
        if self.cpu_mem_limit_gib is None:
            self._ram_cap = total
        else:
            self._ram_cap = max(1, min(total, int(self.cpu_mem_limit_gib * (1 << 30)
                                                  // self.bytes_per_expert())))
        self._ram = OrderedDict()
        n = 0
        for e in range(self.num_experts):
            for l in range(self.num_layers):
                if n >= self._ram_cap:
                    break
                self.read_expert(l, e)
                n += 1
            if n >= self._ram_cap:
                break
        self.ram_hits = self.disk_misses = 0     # warmup reads don't count
        gib = self._ram_cap * self.bytes_per_expert() / (1 << 30)
        tail = "FULL (all experts fit)" if self._ram_cap >= total else f"{total - self._ram_cap} on disk"
        print(f"[expert-store] RAM tier: {self._ram_cap}/{total} experts ({gib:.1f} GiB), {tail} "
              f"(pin={self.pin_memory})", flush=True)

    def read_expert(self, layer_id, expert_id):
        """Return (gate, up, down) for one expert, from the RAM tier (hit) or disk (miss)."""
        if self._ram is None:                    # no RAM tier: always disk
            return self._read_disk(layer_id, expert_id)
        key = (layer_id, expert_id)
        val = self._ram.get(key)
        if val is not None:
            self._ram.move_to_end(key)
            self.ram_hits += 1
            return val
        val = self._read_disk(layer_id, expert_id)
        if self.disk_latency_s:                  # model a slow disk the page cache would hide
            time.sleep(self.disk_latency_s)
        self.disk_misses += 1
        self._ram[key] = val
        if len(self._ram) > self._ram_cap:
            self._ram.popitem(last=False)        # evict LRU
        return val

    def reset_stats(self):
        self.ram_hits = self.disk_misses = 0


# ----------------------------------------------------------------------------- GPU expert cache


class _LayerCache:
    """Per-layer GPU slot allocator with LRU eviction (never evicts a `protected` expert)."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.slot_of: dict[int, int] = {}        # expert_id -> slot
        self.free = list(range(capacity))
        self._lru: "OrderedDict[int, None]" = OrderedDict()

    def resident(self):
        return set(self.slot_of)

    def touch(self, expert_id):
        self._lru.move_to_end(expert_id)

    def acquire(self, expert_id, protected):
        """Return (slot, evicted_expert|-1) for a missing expert, evicting LRU if the pool is full."""
        if self.free:
            slot = self.free.pop()
        else:
            victim = next((e for e in self._lru if e not in protected), None)
            if victim is None:
                raise RuntimeError("expert cache full of protected experts (capacity too small)")
            slot = self.slot_of.pop(victim)
            self._lru.pop(victim, None)
            evicted = victim
            self.slot_of[expert_id] = slot
            self._lru[expert_id] = None
            return slot, evicted
        self.slot_of[expert_id] = slot
        self._lru[expert_id] = None
        return slot, -1


class GpuExpertCache:
    """Fixed pool of `capacity` GPU expert slots per offloaded layer, streamed from the store."""

    def __init__(self, offload_layers, capacity, num_experts, hidden, moe_inter, dtype, device,
                 store: ExpertStore, use_stream=True):
        self.layers = list(offload_layers)
        self.capacity = capacity
        self.dtype = dtype
        self.device = device
        self.store = store
        self.swap_ins = 0                        # PCIe expert loads (research metric)
        self._caches = {l: _LayerCache(capacity) for l in self.layers}
        # fused gate+up pool [cap, 2*moe_inter, hidden]; down pool [cap, hidden, moe_inter]
        self._gate_up = {l: torch.empty(capacity, 2 * moe_inter, hidden, dtype=dtype, device=device)
                         for l in self.layers}
        self._down = {l: torch.empty(capacity, hidden, moe_inter, dtype=dtype, device=device)
                      for l in self.layers}
        self.stream = torch.cuda.Stream(device=device) if use_stream else None

    def resident(self, layer):
        return self._caches[layer].resident()

    def contains(self, layer, expert_id):
        return expert_id in self._caches[layer].slot_of

    def slot(self, layer, expert_id):
        return self._caches[layer].slot_of[expert_id]

    def touch(self, layer, expert_id):
        self._caches[layer].touch(expert_id)

    def weights(self, layer, slot):
        """Return the fused (gate_up[2*moe_inter, hidden], down[hidden, moe_inter]) for a slot."""
        return self._gate_up[layer][slot], self._down[layer][slot]

    def swap_in(self, layer, expert_id, protected):
        """Copy one expert CPU->GPU (on the swap stream), returning (slot, evicted|-1)."""
        slot, evicted = self._caches[layer].acquire(expert_id, protected)
        self.swap_ins += 1
        gate, up, down = self.store.read_expert(layer, expert_id)
        gu, dn = self._gate_up[layer][slot], self._down[layer][slot]
        I = gate.shape[0]
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                gu[:I].copy_(gate, non_blocking=True)
                gu[I:].copy_(up, non_blocking=True)
                dn.copy_(down, non_blocking=True)
        else:
            gu[:I].copy_(gate)
            gu[I:].copy_(up)
            dn.copy_(down)
        return slot, evicted

    def sync(self):
        """Make the compute stream wait for outstanding swap copies (device-side ordering)."""
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)


# ----------------------------------------------------------------------------- prefetch hook (stub)


class Prefetcher:
    """Placeholder for speculative expert prefetching (e.g. use layer L's routing to warm layer
    L+1's experts).  Left unwired so the pure-GPU path is on-demand; fill in `prefetch` to enable.

    A real implementation would, given the experts a layer needs, issue GpuExpertCache.swap_in for
    the predicted next-layer experts on the swap stream so the copy overlaps this layer's compute.
    """

    def __init__(self, cache: GpuExpertCache):
        self.cache = cache
        self.enabled = False

    def prefetch(self, layer_id, expert_ids):    # no-op until implemented
        pass


# ----------------------------------------------------------------------------- runtime + experts


class MoERuntime:
    """Shared handle the offloaded layers use: the GPU cache, activation fn, and prefetch hook.

    `coverage` is an optional list; when set, each layer appends the number of unique experts it
    routed to this step (the expert working set) -- the signal for coverage-vs-cap experiments.
    """

    def __init__(self, cache: GpuExpertCache, act_fn, prefetcher: Prefetcher | None = None):
        self.cache = cache
        self.act_fn = act_fn
        self.prefetcher = prefetcher
        self.coverage: list[int] | None = None


class OffloadedExperts(nn.Module):
    """Param-less MoE expert backend: streams experts from the store/cache on demand.

    forward(hidden_states, top_k_index, top_k_weights) matches DenseExperts' interface.  GPU-
    resident experts compute first; misses are swapped in one at a time (computed before the next
    swap can evict its slot).  Compute is plain torch: fused gate+up matmul -> SiLU*up -> down.
    """

    def __init__(self, runtime: MoERuntime, layer_id, num_experts, hidden, moe_inter):
        super().__init__()
        self.runtime = runtime
        self.layer_id = layer_id
        self.num_experts = num_experts

    def _expert_mlp(self, cur, gate_up, down):
        gate, up = F.linear(cur, gate_up).chunk(2, dim=-1)   # [T, 2*inter] -> gate, up
        h = self.runtime.act_fn(gate) * up                    # SiLU(gate) * up
        return F.linear(h, down)                              # down projection

    def forward(self, hidden_states, top_k_index, top_k_weights):
        cache = self.runtime.cache
        layer = self.layer_id
        final = torch.zeros_like(hidden_states)

        # routing histogram (one GPU->CPU sync) -> the experts this step needs
        K = top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        needed = [e for e, c in enumerate(counts) if c]
        if self.runtime.coverage is not None:
            self.runtime.coverage.append(len(needed))     # unique experts this layer routed to
        if not needed:
            return final

        # group each expert's tokens into a contiguous slice via one argsort (no per-expert sync)
        order = torch.argsort(flat)
        sorted_tok = torch.div(order, K, rounding_mode="floor")   # flat pos -> token row
        sorted_kpos = order - sorted_tok * K                      # flat pos -> k column
        tok_slice, off = {}, 0
        for e in needed:
            tok_slice[e] = (off, off + counts[e])
            off += counts[e]

        def emit(e, gate_up, down):
            st, en = tok_slice[e]
            tok, kpos = sorted_tok[st:en], sorted_kpos[st:en]
            out = self._expert_mlp(hidden_states[tok], gate_up, down)
            w = top_k_weights[tok, kpos].unsqueeze(-1)
            final.index_add_(0, tok, (out * w).to(final.dtype))

        hits = [e for e in needed if cache.contains(layer, e)]
        misses = [e for e in needed if not cache.contains(layer, e)]

        # GPU-resident experts first (computed while still resident; their slots may be reused after)
        for e in hits:
            cache.touch(layer, e)
            emit(e, *cache.weights(layer, cache.slot(layer, e)))

        # stream in the misses one at a time; each is computed before the next swap can evict it, so
        # only the expert being swapped in needs protecting (works even at cap=1).
        for e in misses:
            slot, _ = cache.swap_in(layer, e, protected={e})
            cache.sync()
            emit(e, *cache.weights(layer, slot))

        return final
