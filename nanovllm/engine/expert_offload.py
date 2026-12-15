"""Pure-GPU MoE expert offloading for nano-vllm.

Expert weights live off-GPU in a disk -> host-RAM -> GPU hierarchy and are streamed to the GPU
just in time.  Pieces (the GPU slot pool + eviction policies live in expert_cache.ExpertCacheManager):

  * ExpertStore     -- reads expert weights from the checkpoint's safetensors, quantized for transfer
                       (fp8 / int4), stored as per-LAYER contiguous blocks (read_layer) so a whole
                       layer streams in ONE DMA.  Knobs: cpu_mem_limit_gib, disk_latency_ms.
  * Prefetcher      -- next-layer prefetch: full_layer=True streams the WHOLE next layer (no
                       prediction, zero miss); else predictive top-k.  See docs/prefill_streaming.md.
  * MoERuntime      -- shared handle (cache, act_fn, prefetcher) + per-segment timing probes.
  * OffloadedExperts-- a param-less nn.Module whose forward(hidden, top_i, top_w) computes the MoE
                       output, computing GPU-resident experts (grouped or per-expert) then any misses.

Expert compute is plain torch (F.linear / SiLU); fetch dequant uses fused Triton kernels
(nanovllm.kernel.dequant).  Clean pure-GPU rewrite of the mllm_moe offload runtime.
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

from typing import TYPE_CHECKING

from nanovllm.utils.context import get_context

try:                                              # keep the group size in lockstep with the dequant kernel
    from nanovllm.kernel.dequant import INT4_GROUP_SIZE
except Exception:                                 # importable without triton; must match the kernel default
    INT4_GROUP_SIZE = 128

if TYPE_CHECKING:                                 # for the duck-typed `cache` union annotation below;
    # ExpertCacheManager lives in a module this one does not import at runtime (kept dependency-free),
    # so the reference is TYPE_CHECKING-only -- free thanks to `from __future__ import annotations`
    # (every annotation is a lazy string, never evaluated at import time).
    from nanovllm.engine.expert_cache import ExpertCacheManager


# ----------------------------------------------------------------------------- disk -> RAM store


class ExpertStore:
    """Tiered expert-weight store: reads (gate, up, down) for one expert from the checkpoint, with
    a bounded host-RAM LRU tier in front of the disk-mmap'd safetensors shards.

    A read hits the RAM tier (cheap) or faults to disk (expensive); when cpu_mem_limit_gib bounds
    the tier below the full expert footprint, the excess stays on disk and faults in on demand.
    disk_latency_ms injects a per-miss sleep so a fast page cache doesn't mask real disk latency.
    """

    def __init__(self, model_path: str, num_experts: int, num_layers: int, hidden: int,
                 moe_inter: int, dtype: torch.dtype, pin_memory: bool = True,
                 cpu_mem_limit_gib: float | None = None, disk_latency_ms: float = 0.0,
                 quant: str | None = None, layer_offset: int = 0) -> None:
        self.model_path = model_path
        self.num_experts = num_experts
        self.num_layers = num_layers
        # store layer i reads checkpoint layer (i + layer_offset): deepseek's layer 0 is dense,
        # so its 27 MoE layers live at checkpoint ids 1..27.
        self.layer_offset = layer_offset
        self.hidden = hidden
        self.moe_inter = moe_inter
        self.dtype = dtype
        self.pin_memory = pin_memory
        self.cpu_mem_limit_gib = cpu_mem_limit_gib
        self.disk_latency_s = disk_latency_ms / 1000.0
        # quant=None keeps weights in `dtype` (bf16); quant="fp8" stores/transfers experts as fp8
        # (e4m3, per-tensor scale) to HALVE the PCIe fetch, then dequant to bf16 on the GPU at load.
        self.quant = quant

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
        # when the whole model fits in RAM: per-layer CONTIGUOUS blocks {layer: {gate_up[E,2I,H],
        # down[E,H,I], scale}} so read_layer() can feed ONE batched CPU->GPU DMA (kills the per-expert
        # memcpy launch storm).  read_expert() then slices a view from the block.  None => use _ram.
        self._layer_blocks: "dict[int, dict] | None" = None
        self.ram_hits = 0
        self.disk_misses = 0

    # -- low-level safetensors access --------------------------------------
    def _handle(self, shard: str) -> safe_open:
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(os.path.join(self.model_path, shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle

    def _get(self, key: str) -> torch.Tensor:
        shard = self._key2shard.get(key) or getattr(self, "_single_shard")
        return self._handle(shard).get_tensor(key)

    @staticmethod
    def _to_fp8(weight: torch.Tensor) -> "tuple[torch.Tensor, float]":
        """Quantize a bf16 weight to fp8 e4m3 with one per-tensor scale.  Returns (fp8_tensor, scale)."""
        fp8_max = 448.0                                  # e4m3 max magnitude
        scale = (weight.abs().amax().float() / fp8_max).clamp(min=1e-12).item()
        quantized = (weight.float() / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return quantized, scale

    @staticmethod
    def _to_int4(weight: torch.Tensor,
                 group_size: int = INT4_GROUP_SIZE) -> "tuple[torch.Tensor, torch.Tensor]":
        """Quantize a weight [R, C] to group-wise signed int4 (halves the fetch again vs fp8).  Two
        4-bit values pack per uint8 byte (elem 2j -> low nibble, 2j+1 -> high); each contiguous run of
        `group_size` columns shares one absmax/7 scale.  Returns (packed_uint8 [R, C//2],
        scale_float32 [R, C//group_size]).  Must match dequant_int4_to_bf16's layout + group size."""
        num_rows, num_cols = weight.shape
        grouped = weight.float().reshape(num_rows, num_cols // group_size, group_size)
        scale = (grouped.abs().amax(dim=2) / 7.0).clamp(min=1e-12)          # [R, C//group_size]
        q = (grouped / scale[:, :, None]).round().clamp(-8, 7).reshape(num_rows, num_cols).to(torch.int8)
        packed = ((q[:, 0::2] & 0xF) | ((q[:, 1::2] & 0xF) << 4)).to(torch.uint8).contiguous()
        return packed, scale.contiguous()

    def _read_disk(self, layer_id: int, expert_id: int) -> \
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]":
        """Read one expert's three projections from the checkpoint.  Returns (gate, up, down, scale):
        scale is None for bf16, (gate/up/down_scale) per-tensor floats for fp8, or a triple of
        group-wise scale TENSORS for int4 (gate/up/down each packed uint8 with its own scale grid)."""
        base = f"model.layers.{layer_id + self.layer_offset}.mlp.experts.{expert_id}."
        gate = self._get(base + "gate_proj.weight").to(self.dtype)   # [moe_inter, hidden]
        up = self._get(base + "up_proj.weight").to(self.dtype)       # [moe_inter, hidden]
        down = self._get(base + "down_proj.weight").to(self.dtype)   # [hidden, moe_inter]
        scale = None
        if self.quant == "fp8":
            gate, gate_scale = self._to_fp8(gate)
            up, up_scale = self._to_fp8(up)
            down, down_scale = self._to_fp8(down)
            scale = (gate_scale, up_scale, down_scale)
        elif self.quant == "int4":
            gate, gate_scale = self._to_int4(gate)
            up, up_scale = self._to_int4(up)
            down, down_scale = self._to_int4(down)
            scale = (gate_scale, up_scale, down_scale)
        if self.pin_memory:
            gate, up, down = gate.pin_memory(), up.pin_memory(), down.pin_memory()
            if self.quant == "int4":                     # int4 scales are tensors DMA'd async -> pin too
                scale = tuple(s.pin_memory() for s in scale)
        return gate, up, down, scale

    # -- RAM tier ----------------------------------------------------------
    def bytes_per_expert(self) -> int:
        num_elems = 2 * self.moe_inter * self.hidden + self.hidden * self.moe_inter
        if self.quant == "int4":                         # 0.5 byte/elem packed + tiny group-scale grid
            group_size = INT4_GROUP_SIZE
            scale_bytes = (2 * self.moe_inter * (self.hidden // group_size)
                           + self.hidden * (self.moe_inter // group_size)) * 4
            return num_elems // 2 + scale_bytes
        elem_size = 1 if self.quant == "fp8" else torch.tensor([], dtype=self.dtype).element_size()
        return num_elems * elem_size

    def _build_layer_block(self, layer_id: int) -> dict:
        """Read a whole layer's E experts into ONE contiguous (pinned) block for batched DMA:
        {gate_up[E, 2*inter, hidden], down[E, hidden, inter], scale}.  gate_up[e, :inter]=gate,
        [e, inter:]=up.  scale: None (bf16); (gate/up/down float32 [E]) (fp8); (gate/up/down group-scale
        [E, ...]) (int4).  Same quantization as _read_disk, just laid out layer-contiguously."""
        E, I, H = self.num_experts, self.moe_inter, self.hidden
        quant_dtype = (torch.float8_e4m3fn if self.quant == "fp8"
                       else torch.uint8 if self.quant == "int4" else self.dtype)
        packed_cols = (H // 2) if self.quant == "int4" else H
        down_cols = (I // 2) if self.quant == "int4" else I
        gate_up = torch.empty(E, 2 * I, packed_cols, dtype=quant_dtype)
        down = torch.empty(E, H, down_cols, dtype=quant_dtype)
        if self.quant == "int4":
            group_size = INT4_GROUP_SIZE
            gate_scale = torch.empty(E, I, H // group_size, dtype=torch.float32)
            up_scale = torch.empty(E, I, H // group_size, dtype=torch.float32)
            down_scale = torch.empty(E, H, I // group_size, dtype=torch.float32)
        elif self.quant == "fp8":
            gate_scale = torch.empty(E, dtype=torch.float32)
            up_scale = torch.empty(E, dtype=torch.float32)
            down_scale = torch.empty(E, dtype=torch.float32)
        for expert_id in range(E):
            base = f"model.layers.{layer_id + self.layer_offset}.mlp.experts.{expert_id}."
            gate = self._get(base + "gate_proj.weight").to(self.dtype)
            up = self._get(base + "up_proj.weight").to(self.dtype)
            down_w = self._get(base + "down_proj.weight").to(self.dtype)
            if self.quant == "fp8":
                q, gate_scale[expert_id] = self._to_fp8(gate); gate_up[expert_id, :I] = q
                q, up_scale[expert_id] = self._to_fp8(up); gate_up[expert_id, I:] = q
                q, down_scale[expert_id] = self._to_fp8(down_w); down[expert_id] = q
            elif self.quant == "int4":
                q, gate_scale[expert_id] = self._to_int4(gate); gate_up[expert_id, :I] = q
                q, up_scale[expert_id] = self._to_int4(up); gate_up[expert_id, I:] = q
                q, down_scale[expert_id] = self._to_int4(down_w); down[expert_id] = q
            else:                                            # bf16
                gate_up[expert_id, :I] = gate; gate_up[expert_id, I:] = up; down[expert_id] = down_w
        scale = None if self.quant not in ("fp8", "int4") else (gate_scale, up_scale, down_scale)
        if self.pin_memory:
            gate_up, down = gate_up.pin_memory(), down.pin_memory()
            if scale is not None:
                scale = tuple(s.pin_memory() for s in scale)
        return {"gate_up": gate_up, "down": down, "scale": scale}

    # -- disk cache for the fp8/int4 layer blocks (re-quantizing 60GB of bf16 on every engine load
    # costs ~5-8 min; the quantized per-layer blocks are a pure function of (model_path, quant),
    # so persist them once and reload (fast read + re-pin) on later runs.  Cache file lives next to
    # the model; any shape/dtype mismatch or IO error falls back to a full rebuild.
    def _layer_block_cache_path(self) -> str:
        tag = self.quant if self.quant in ("fp8", "int4") else "bf16"
        return os.path.join(self.model_path, f".expert_layer_blocks_{tag}.pt")

    def _save_layer_blocks(self) -> None:
        try:
            payload = {}
            for layer_id, block in self._layer_blocks.items():
                entry = {"gate_up": block["gate_up"], "down": block["down"]}
                if block["scale"] is not None:
                    entry["scale"] = tuple(block["scale"])
                payload[layer_id] = entry
            torch.save(payload, self._layer_block_cache_path())
            print(f"[expert-store] saved layer-block cache -> {self._layer_block_cache_path()}",
                  flush=True)
        except Exception as exc:                             # cache write is best-effort
            print(f"[expert-store] layer-block cache save failed ({exc}); continuing", flush=True)

    def _load_layer_blocks(self) -> bool:
        path = self._layer_block_cache_path()
        if not os.path.exists(path):
            return False
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if len(payload) != self.num_layers:
                raise ValueError(f"cached {len(payload)} layers, expected {self.num_layers}")
            blocks = {}
            for layer_id, entry in payload.items():
                gate_up, down = entry["gate_up"], entry["down"]
                if gate_up.shape[0] != self.num_experts:
                    raise ValueError(f"layer {layer_id}: cached {gate_up.shape[0]} experts")
                scale = tuple(entry["scale"]) if entry.get("scale") is not None else None
                if self.pin_memory:
                    gate_up, down = gate_up.pin_memory(), down.pin_memory()
                    if scale is not None:
                        scale = tuple(s.pin_memory() for s in scale)
                blocks[layer_id] = {"gate_up": gate_up, "down": down, "scale": scale}
            self._layer_blocks = blocks
            print(f"[expert-store] loaded layer-block cache <- {path}", flush=True)
            return True
        except Exception as exc:
            print(f"[expert-store] layer-block cache unusable ({exc}); rebuilding", flush=True)
            self._layer_blocks = None
            return False

    def init_ram_tier(self) -> None:
        """Build + warm the host-RAM tier.  When the whole model fits (no cpu_mem_limit_gib) this builds
        per-layer CONTIGUOUS blocks (for batched DMA); otherwise a bounded per-expert LRU tier sized by
        cpu_mem_limit_gib, warmed expert-major so each layer starts with an even resident share."""
        total_experts = self.num_layers * self.num_experts
        if self.cpu_mem_limit_gib is None:                   # full fit -> per-layer contiguous blocks
            if self._load_layer_blocks():
                self.ram_hits = self.disk_misses = 0
                return
            self._layer_blocks = {layer_id: self._build_layer_block(layer_id)
                                  for layer_id in range(self.num_layers)}
            self._save_layer_blocks()
            self.ram_hits = self.disk_misses = 0
            gib = total_experts * self.bytes_per_expert() / (1 << 30)
            print(f"[expert-store] RAM tier: {total_experts} experts ({gib:.1f} GiB) as "
                  f"{self.num_layers} contiguous per-layer blocks (pin={self.pin_memory})", flush=True)
            return
        # bounded tier: cap the per-expert LRU by cpu_mem_limit_gib; the excess faults from disk.
        self._ram_cap = max(1, min(total_experts, int(self.cpu_mem_limit_gib * (1 << 30)
                                                      // self.bytes_per_expert())))
        self._ram = OrderedDict()
        warmed = 0
        for expert_id in range(self.num_experts):
            for layer_id in range(self.num_layers):
                if warmed >= self._ram_cap:
                    break
                self.read_expert(layer_id, expert_id)
                warmed += 1
            if warmed >= self._ram_cap:
                break
        self.ram_hits = self.disk_misses = 0     # warmup reads don't count
        gib = self._ram_cap * self.bytes_per_expert() / (1 << 30)
        tail = ("FULL (all experts fit)" if self._ram_cap >= total_experts
                else f"{total_experts - self._ram_cap} on disk")
        print(f"[expert-store] RAM tier: {self._ram_cap}/{total_experts} experts ({gib:.1f} GiB), {tail} "
              f"(pin={self.pin_memory})", flush=True)

    def read_layer(self, layer_id: int) -> "tuple[torch.Tensor, torch.Tensor, tuple | None]":
        """Whole layer as ONE contiguous block for a batched DMA: (gate_up[E,2I,H], down[E,H,I], scale).
        Only available when the model fits in RAM as per-layer blocks (init_ram_tier, no cpu_mem_limit)."""
        if self._layer_blocks is None:
            raise RuntimeError("read_layer needs per-layer blocks (full-fit RAM tier; no cpu_mem_limit_gib)")
        block = self._layer_blocks[layer_id]
        self.ram_hits += self.num_experts
        return block["gate_up"], block["down"], block["scale"]

    def read_expert(self, layer_id: int, expert_id: int) -> \
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple | None]":
        """Return (gate, up, down, scale) for one expert, from a per-layer block (slice), the RAM tier
        (hit), or disk (miss)."""
        if self._layer_blocks is not None:       # slice a view from the layer's contiguous block
            block = self._layer_blocks[layer_id]
            inter = self.moe_inter
            gate = block["gate_up"][expert_id, :inter]
            up = block["gate_up"][expert_id, inter:]
            down = block["down"][expert_id]
            block_scale = block["scale"]
            if block_scale is None:
                scale = None
            elif self.quant == "fp8":            # per-tensor floats
                scale = (block_scale[0][expert_id].item(), block_scale[1][expert_id].item(),
                         block_scale[2][expert_id].item())
            else:                                # int4 group-scale tensors (views)
                scale = (block_scale[0][expert_id], block_scale[1][expert_id], block_scale[2][expert_id])
            self.ram_hits += 1
            return gate, up, down, scale
        if self._ram is None:                    # no RAM tier: always disk
            return self._read_disk(layer_id, expert_id)
        key = (layer_id, expert_id)
        cached = self._ram.get(key)
        if cached is not None:
            self._ram.move_to_end(key)
            self.ram_hits += 1
            return cached
        weights = self._read_disk(layer_id, expert_id)
        if self.disk_latency_s:                  # model a slow disk the page cache would hide
            time.sleep(self.disk_latency_s)
        self.disk_misses += 1
        self._ram[key] = weights
        if len(self._ram) > self._ram_cap:
            self._ram.popitem(last=False)        # evict LRU
        return weights

    def reset_stats(self) -> None:
        self.ram_hits = self.disk_misses = 0


# ----------------------------------------------------------------------------- prefetch hook (stub)


class Prefetcher:
    """Next-layer expert prefetch for the prefill LAYER_STREAMING pipeline.  TWO modes:

    * ``full_layer=True`` -- TRUE layer-wise streaming (prefill).  Each layer prefetches ALL of the
      next layer's experts, NO prediction.  The whole-layer set is a superset of any routing, so the
      next layer's forward sees ZERO misses by construction; the only fetch wait is the one ``sync``
      at the layer start, which the previous layer's compute hides.  Cheap only under a layer-major
      schedule (each expert fetched once) -- under batch-major it re-fetches the whole layer per step.

    * ``full_layer=False`` -- predictive top-k prefetch (the decode / per-layer-top-k world).  A
      layer's routing isn't known until it executes, so PREDICT the next layer's hot experts from
      accumulated per-layer routing popularity and prefetch only the top ``prefetch_k``.  Mispredicts
      leave misses that load on demand.  This is NOT layer-wise streaming -- it is the small-budget
      approximation used when fetching the whole layer every step is too expensive.

    Either way the DMAs go on the cache's swap stream WITHOUT syncing, so they overlap the intervening
    layers' compute; ``sync`` before the hits just realizes the overlap instead of stalling on PCIe.
    Requires LAYER_STREAMING to be the active policy (phase-aware) so a whole layer's experts can stay
    resident; under ALL_LAYER_TOPK the per-layer budget would evict most of them.
    """

    def __init__(self, cache: "ExpertCacheManager", enabled: bool = False, prefetch_k: int = 96,
                 depth: int = 2, num_layers: int | None = None, full_layer: bool = False,
                 decode_prefetch_n: int = 0) -> None:
        self.cache = cache                        # ExpertCacheManager (needs admit(); not the legacy cache)
        self.enabled = enabled
        # True: prefetch the WHOLE next layer (all experts, no prediction, zero miss = layer-wise
        # streaming).  False: predictive top-k prefetch of `prefetch_k` experts (decode-style).
        self.full_layer = full_layer
        self.prefetch_k = prefetch_k              # experts to prefetch per layer (predictive mode only)
        # decode 阶段预取: 预取下一层最热 N 个 expert(0=关,不改变旧行为)。实取 min(N, 每层驻留预算
        # topk_per_layer)——预取超过驻留预算的会被立即驱逐,是浪费。按 layer_popularity 热度选,靠相邻
        # token 路由相似(上一 token 的热度预测本 token)-> 降同步 miss 量,不追求零 miss。
        self.decode_prefetch_n = decode_prefetch_n
        # how many layers AHEAD to prefetch (= window_layers).  Prefetching layer L+depth while at
        # layer L gives its DMA `depth` layers of compute+attention to overlap -- depth=1 only overlaps
        # one layer's (short) attention, too little to hide a layer's ~86-expert fetch.
        self.depth = depth
        self.num_layers = num_layers
        self.layer_popularity: dict[int, dict[int, int]] = {}   # layer -> {expert: cumulative tokens}
        self._prefetched_for: dict[int, set[int]] = {}          # layer -> experts we prefetched for it
        # metrics
        self.prefetched = 0                       # experts prefetched (speculative DMAs issued)
        self.prefetch_useful = 0                  # of those, how many the layer then actually needed
        self.prefetch_demand = 0                  # experts the layers actually needed (hit-rate denominator)

    def record(self, layer_id: int, counts: dict[int, int]) -> None:
        """Accumulate this layer's routing (expert -> token count) into its popularity histogram."""
        popularity = self.layer_popularity.setdefault(layer_id, {})
        for expert_id, count in counts.items():
            if count:
                popularity[expert_id] = popularity.get(expert_id, 0) + count

    def predict(self, layer_id: int, k: int) -> list[int]:
        """Top-k most historically-popular experts for `layer_id` (empty if no history yet)."""
        popularity = self.layer_popularity.get(layer_id)
        if not popularity:
            return []
        return [e for e, _ in sorted(popularity.items(), key=lambda kv: -kv[1])[:k]]

    def account(self, layer_id: int, needed: list[int]) -> None:
        """Score last round's prefetch for `layer_id`: how many prefetched experts it actually needed."""
        prefetched = self._prefetched_for.get(layer_id)
        if prefetched is None:
            return
        self.prefetch_demand += len(needed)
        self.prefetch_useful += len(prefetched & set(needed))

    def prefetch(self, next_layer_id: int) -> None:
        """Admit `next_layer_id`'s experts (DMA on the swap stream, no sync), installing their mappings
        so the next layer's forward sees them as resident.  In ``full_layer`` mode this is the WHOLE
        layer (all experts, no prediction -> a superset of any routing -> zero misses); otherwise it is
        the predicted top-``prefetch_k`` hot experts."""
        if not self.enabled or next_layer_id is None:
            return
        if self.num_layers is not None and next_layer_id >= self.num_layers:
            return
        if self.full_layer:
            # TRUE layer-wise streaming: one batched DMA + dequant for the WHOLE layer (no prediction,
            # no per-expert launch storm).  admit_layer registers all experts as resident.
            self.cache.admit_layer(next_layer_id)
            self._prefetched_for[next_layer_id] = set(range(self.cache.num_experts))
            self.prefetched += self.cache.num_experts
            return
        prefetched: set[int] = set()
        for expert_id in self.predict(next_layer_id, self.prefetch_k):
            self.cache.admit(next_layer_id, expert_id)   # mapping + DMA on swap stream (no sync here)
            prefetched.add(expert_id)
        self._prefetched_for[next_layer_id] = prefetched
        self.prefetched += len(prefetched)

    def prefetch_ahead(self, current_layer: int) -> None:
        """Keep the prefetch pipeline `depth` layers ahead, WRAPPING around the layer stack:
        prefetch ``(current_layer + depth) mod num_layers``.  Near the end of a pass this prefetches
        the FIRST layers, so the next request's/pass's early layers are already primed -- the pipeline
        stays hot across passes instead of going cold at every layer-0.  (The very first pass after a
        cold start is still cold; that is a one-time startup warmup, not a per-request runtime cost.)
        At layer 0 it primes layers 1..depth to fill the initial window."""
        if not self.enabled or self.num_layers is None:
            return
        if current_layer == 0:
            targets = [d % self.num_layers for d in range(1, self.depth + 1)]
        else:
            targets = [(current_layer + self.depth) % self.num_layers]
        for layer_id in targets:
            self.prefetch(layer_id)

    def prefetch_ahead_decode(self, current_layer: int) -> None:
        """decode 版预取管线: 和 prefetch_ahead 一样保持 depth 层前瞻并 wrap,但每层只预取按热度
        (layer_popularity)选的最热 min(N, 每层驻留预算 topk_per_layer) 个 expert(N=decode_prefetch_n),
        predictive top-N,DMA on swap stream 不 sync。相邻 token 路由相似 -> 上一 token 的热度可预测本
        token,降同步 miss 量(非零 miss)。无热度历史(第一个 token)时 predict 返回空 -> 不预取。"""
        if not self.enabled or self.num_layers is None or self.decode_prefetch_n <= 0:
            return
        k = min(self.decode_prefetch_n, self.cache.topk_per_layer)
        if k <= 0:
            return
        if current_layer == 0:
            targets = [d % self.num_layers for d in range(1, self.depth + 1)]
        else:
            targets = [(current_layer + self.depth) % self.num_layers]
        for layer_id in targets:
            prefetched: set[int] = set()
            for expert_id in self.predict(layer_id, k):        # 最热 k 个(按累积路由热度)
                self.cache.admit(layer_id, expert_id)          # mapping + DMA on swap stream (no sync)
                prefetched.add(expert_id)
            self._prefetched_for[layer_id] = prefetched
            self.prefetched += len(prefetched)

    def reset_stats(self) -> None:
        self.prefetched = self.prefetch_useful = self.prefetch_demand = 0

    def useful_rate(self) -> float:
        """Fraction of a layer's needed experts that prefetch had already brought in (prediction hit)."""
        return self.prefetch_useful / self.prefetch_demand if self.prefetch_demand else 0.0


# ----------------------------------------------------------------------------- runtime + experts


# Module-level handle to the current runtime so the Attention layer (which doesn't hold a runtime ref)
# can add an "attention" segment to the same per-segment timer used inside the MoE forward.  Single
# runtime per process, so this is unambiguous.
_ACTIVE_RUNTIME = None

def set_active_runtime(rt) -> None:
    global _ACTIVE_RUNTIME
    _ACTIVE_RUNTIME = rt

def get_active_runtime():
    return _ACTIVE_RUNTIME


class MoERuntime:
    """Shared handle the offloaded layers use: the GPU cache, activation fn, and prefetch hook.

    `coverage` is an optional list; when set, each layer appends the number of unique experts it
    routed to this step (the expert working set) -- the signal for coverage-vs-cap experiments.
    """

    def __init__(self, cache: "ExpertCacheManager", act_fn: "nn.Module",
                 prefetcher: Prefetcher | None = None) -> None:
        self.cache = cache                       # ExpertCacheManager (unified flat slot pool)
        self.act_fn = act_fn
        self.prefetcher = prefetcher
        # When True and the cache is an ExpertCacheManager, each forward selects the phase-specific
        # eviction policy (prefill -> LAYER_STREAMING, decode -> ALL_LAYER_TOPK).  Default False keeps
        # a single ALL_LAYER_TOPK policy, reproducing the old per-layer cache byte-for-byte.
        self.phase_aware_policy: bool = False
        # None -> per-expert loop (default).  int C / bucket-list -> capacity-capped grouped GEMM for
        # hit experts.  "auto" -> C adapts per layer to the token distribution (p90) AND only groups
        # when tokens/expert is small enough that the loop is launch-bound; above `grouped_max_capacity`
        # the per-expert GEMMs are already FLOP-bound (big) so grouping's padding only hurts -> eager.
        self.grouped_capacity = None
        # tokens/expert above which grouped GEMM stops helping (GEMM turns FLOP- from latency-bound).
        # A HARDWARE property (~GEMM efficiency knee), not a workload one -- retune per GPU, not per batch.
        self.grouped_max_capacity: int = 448
        # miss 批量化: True -> 一层内 miss 按空闲 slot 分 chunk admit(发 DMA 不同步),每 chunk 一次
        # sync 后逐个 emit。 实测(decode 小 batch): 纯净收益 ~2-5%, 右臂(hit 高、miss 少)更多。
        # 默认 True; NVLM_BATCH_MISS=0 可关。 (grouped GEMM 在 decode 小 batch 下 padding 爆炸,
        # 已实测为负收益, 移除。)
        self.batch_miss: bool = True
        self.coverage: list[int] | None = None
        self.coverage_by_layer: "dict[int, list[int]] | None" = None   # decode 每层 working set(诊断问题3)
        # cumulative count of (layer, step) expert working-set sizes -- summed across every layer
        # of every forward.  A per-step delta gives that step's total "needed" experts, which paired
        # with the swap-count delta measures hit(cap, W) directly.  Cheap; always on.
        self.needed_total = 0
        self.hit_total = 0        # sum over layers of experts that were RESIDENT when needed (true hit)

        # -- optional per-segment timing of one prefill forward (diagnostic; off by default) ------
        # Sums GPU-timeline elapsed (CUDA events on the COMPUTE stream) for named segments across all
        # layers of a forward: "prefetch_sync" (compute stalling for the layer's prefetch), "miss_fetch"
        # (on-demand admit+sync for un-prefetched experts), "expert_compute" (the MoE GEMMs only -- NO
        # sync inside, so fetch-waits never leak in).  flush_segments() returns {name: ms}.
        self.time_segments: bool = False
        self._seg_events: list = []
        set_active_runtime(self)                # so Attention.forward can time an "attention" segment

    def seg_start(self):
        """Record a CUDA start event on the current (compute) stream; returns it, or None if timing off."""
        if not self.time_segments:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def seg_end(self, name: str, start) -> None:
        """Close a segment opened by seg_start (no-op if `start` is None)."""
        if start is None:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._seg_events.append((name, start, event))

    def flush_segments(self) -> dict:
        """Sum GPU-timeline elapsed per named segment since the last flush (ms).  Synchronizes first."""
        if not self._seg_events:
            return {}
        torch.cuda.synchronize()
        totals: dict = {}
        for name, start, end in self._seg_events:
            totals[name] = totals.get(name, 0.0) + start.elapsed_time(end)
        self._seg_events.clear()
        return totals


class OffloadedExperts(nn.Module):
    """Param-less MoE expert backend: streams experts from the store/cache on demand.

    forward(hidden_states, top_k_index, top_k_weights) matches DenseExperts' interface.  GPU-
    resident experts compute first; misses are swapped in one at a time (computed before the next
    swap can evict its slot).  Compute is plain torch: fused gate+up matmul -> SiLU*up -> down.
    """

    def __init__(self, runtime: MoERuntime, layer_id: int, num_experts: int, hidden: int,
                 moe_inter: int) -> None:
        super().__init__()
        self.runtime = runtime
        self.layer_id = layer_id
        self.num_experts = num_experts

    def _expert_mlp(self, tokens: "torch.Tensor", gate_up: "torch.Tensor",
                    down: "torch.Tensor") -> "torch.Tensor":
        gate, up = F.linear(tokens, gate_up).chunk(2, dim=-1)  # [T, 2*inter] -> gate, up (one cuBLAS GEMM)
        activated = self.runtime.act_fn(gate) * up             # SiLU(gate) * up
        return F.linear(activated, down)                       # down projection

    @staticmethod
    def _auto_capacity(hit_counts: "list[int]", percentile: float = 0.9,
                       align: int = 64, floor: int = 128) -> int:
        """Pick the grouped-GEMM capacity C from THIS layer's per-expert token counts (not a fixed,
        workload-overfit constant): the `percentile`-th count (so ~most experts fit the bmm, the few
        larger ones overflow to the loop), rounded up to a GEMM-friendly multiple of `align`, floored
        at `floor` (sub-128 buckets are latency-bound).  Adapts to any batch/dataset automatically."""
        if not hit_counts:
            return floor
        ordered_counts = sorted(hit_counts)
        percentile_count = ordered_counts[min(len(ordered_counts) - 1, int(percentile * len(ordered_counts)))]
        return max(floor, -(-percentile_count // align) * align)     # ceil(percentile_count/align)*align

    def _bucket_bmm(self, mask: "torch.Tensor", col_base: int, bucket: int, num_groups: int,
                    group_rank: "torch.Tensor", within: "torch.Tensor", token: "torch.Tensor",
                    k_pos: "torch.Tensor", gate_up_all: "torch.Tensor", down_all: "torch.Tensor",
                    hidden: "torch.Tensor", top_k_weights: "torch.Tensor", final: "torch.Tensor") -> None:
        """One bucket: tokens whose within-expert index is in [col_base, col_base+bucket) go through a
        single [W, bucket, hidden] bmm reusing the ONCE-gathered weights (`gate_up_all`/`down_all`);
        experts with no token in this window just get zero-padded rows (output ignored)."""
        group_row = group_rank[mask]                                  # 0..W-1 (all experts, no re-gather)
        bucket_col = within[mask] - col_base                          # 0..bucket-1
        token_idx, k_pos = token[mask], k_pos[mask]
        padded = torch.zeros(num_groups, bucket, hidden.shape[1], dtype=hidden.dtype, device=hidden.device)
        padded[group_row, bucket_col] = hidden[token_idx]
        fused = torch.bmm(padded, gate_up_all.transpose(1, 2))       # [W, bucket, 2I] -- shared weights
        gate, up = fused.chunk(2, dim=-1)
        expert_out = torch.bmm(self.runtime.act_fn(gate) * up, down_all.transpose(1, 2))
        weighted = expert_out[group_row, bucket_col] * top_k_weights[token_idx, k_pos].unsqueeze(-1)
        final.index_add_(0, token_idx, weighted.to(final.dtype))

    def _grouped_emit_capped(self, hits: "list[int]", cache: "ExpertCacheManager",
                             layer: int, hidden: "torch.Tensor",
                             flat: "torch.Tensor", order: "torch.Tensor", sorted_tok: "torch.Tensor",
                             sorted_k_pos: "torch.Tensor", top_k_weights: "torch.Tensor",
                             final: "torch.Tensor", buckets: "int | list[int]") -> None:
        """Compute the RESIDENT (hit) experts with a WINDOWED capacity-bucketed grouped GEMM.  Instead
        of padding every expert to one big capacity, split each expert's tokens into windows sized by
        `buckets` (e.g. [256,64]: first 256 tokens -> a 256-bmm, next 64 -> a 64-bmm) -- padding is only
        the last window's slack (318 -> 256+64=320, waste 2, vs one C=512 wasting 194).  Optimal for
        BALANCED routing (our prefill).  Tokens beyond sum(buckets) overflow to the per-expert loop.
        `buckets` may be an int (single capacity) or a list.  Numerically equal to the loop up to fp
        reorder.  ~3 kernels per bucket instead of ~3*W per-expert launches; peak mem = max(bucket)."""
        if isinstance(buckets, int):
            buckets = [buckets]
        device = hidden.device
        sorted_expert = flat[order]                                   # expert id at each sorted position
        is_hit = torch.zeros(self.num_experts, dtype=torch.bool, device=device)
        is_hit[torch.tensor(hits, device=device)] = True
        hit_pos = is_hit[sorted_expert].nonzero(as_tuple=True)[0]     # sorted positions of hit experts
        group_expert = sorted_expert[hit_pos]                        # contiguous per-expert blocks, increasing
        unique_experts, group_rank = torch.unique_consecutive(group_expert, return_inverse=True)
        num_groups = unique_experts.numel()
        group_counts = torch.bincount(group_rank, minlength=num_groups)
        group_start = torch.zeros(num_groups, dtype=torch.long, device=device)
        group_start[1:] = group_counts.cumsum(0)[:-1]
        within = torch.arange(hit_pos.numel(), device=device) - group_start[group_rank]
        token = sorted_tok[hit_pos]
        k_pos = sorted_k_pos[hit_pos]
        slots_all = torch.tensor([cache.slot_of(layer, int(expert_id)) for expert_id in unique_experts.tolist()],
                                 device=device)
        gate_up_all, down_all = cache.weights_batch(slots_all)        # gather weights ONCE, reuse per bucket

        offset = 0
        for bucket in buckets:                                        # one windowed bmm per bucket
            mask = (within >= offset) & (within < offset + bucket)
            if bool(mask.any()):
                self._bucket_bmm(mask, offset, bucket, num_groups, group_rank, within,
                                 token, k_pos, gate_up_all, down_all, hidden, top_k_weights, final)
            offset += bucket

        tail = within >= offset                                       # beyond sum(buckets) -> per-expert loop
        if bool(tail.any()):
            tail_rank, tail_token, tail_k_pos = group_rank[tail], token[tail], k_pos[tail]
            unique_expert_list = unique_experts.tolist()
            for group_index in torch.unique(tail_rank).tolist():
                group_mask = tail_rank == group_index
                gate_up, down = cache.weights(cache.slot_of(layer, unique_expert_list[group_index]))
                overflow_token, overflow_k_pos = tail_token[group_mask], tail_k_pos[group_mask]
                overflow_out = self._expert_mlp(hidden[overflow_token], gate_up, down)
                weighted = overflow_out * top_k_weights[overflow_token, overflow_k_pos].unsqueeze(-1)
                final.index_add_(0, overflow_token, weighted.to(final.dtype))

    def forward(self, hidden_states: "torch.Tensor", top_k_index: "torch.Tensor",
                top_k_weights: "torch.Tensor") -> "torch.Tensor":
        cache = self.runtime.cache
        layer = self.layer_id
        final = torch.zeros_like(hidden_states)

        # pick the phase-specific eviction policy (prefill->streaming, decode->top-k) when enabled
        is_prefill = get_context().is_prefill
        if self.runtime.phase_aware_policy and hasattr(cache, "set_policy_for_phase"):
            cache.set_policy_for_phase(is_prefill)
        prefetcher = self.runtime.prefetcher
        prefill_prefetch_on = bool(prefetcher is not None and prefetcher.enabled and is_prefill)
        # decode 预取: 同样开启预取流水线,但预取下一层最热 min(N, 驻留预算) 个(见 prefetch_ahead_decode)
        decode_prefetch_on = bool(prefetcher is not None and prefetcher.enabled and not is_prefill
                                  and prefetcher.decode_prefetch_n > 0)
        prefetch_on = prefill_prefetch_on or decode_prefetch_on
        unified_lookup = hasattr(cache, "ensure_compact_slots")
        if unified_lookup:
            prefetch_on = False

        # routing histogram (one GPU->CPU sync) -> the experts this step needs
        top_k = top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        needed = [expert_id for expert_id, count in enumerate(counts) if count]
        self.runtime.needed_total += len(needed)          # for per-step hit(cap,W) measurement
        if self.runtime.coverage is not None:
            self.runtime.coverage.append(len(needed))     # unique experts this layer routed to
        if self.runtime.coverage_by_layer is not None and not is_prefill:   # decode 每层 working set
            self.runtime.coverage_by_layer.setdefault(layer, []).append(len(needed))
        if prefetch_on:
            prefetcher.account(layer, needed)             # score the prefetch we issued for THIS layer
        if not needed:
            return final

        # group each expert's tokens into a contiguous slice via one argsort (no per-expert sync)
        order = torch.argsort(flat)
        sorted_tok = torch.div(order, top_k, rounding_mode="floor")   # flat pos -> token row
        sorted_k_pos = order - sorted_tok * top_k                      # flat pos -> k column
        tok_slice, running_offset = {}, 0
        for expert_id in needed:
            tok_slice[expert_id] = (running_offset, running_offset + counts[expert_id])
            running_offset += counts[expert_id]

        if getattr(cache, "rank_transfer", None):
            relative = top_k_weights / top_k_weights.amax(dim=1, keepdim=True)
            if cache.rank_threshold is None:
                bins = (relative.float() * 100).round().long().clamp_(0, 100).flatten()
                cache.rank_histogram.add_(torch.bincount(bins, minlength=101))
                high = [False] * order.numel()
            else:
                high = (relative >= cache.rank_threshold).reshape(-1)[order].tolist()
            cache.rank_rows[0] += len(high)
            cache.rank_rows[1] += sum(high)
            payloads = cache.expert_payloads
            for expert, (start, end) in tok_slice.items():
                high_rows = [i for i, flag in enumerate(high[start:end]) if flag]
                parts = (0, 1, 2, 3) if high_rows else (0, 1, 3)
                slots = {}
                blocks = {}
                wup_miss = [part for part in parts if part in (1, 2)
                            and not cache.contains(layer, 4 * expert + part)]
                seg = self.runtime.seg_start()
                bytes_before = cache.compressed_payload_bytes
                try:
                    # Pin any hits before admitting misses, preserving the requested prefix.
                    for part in sorted(parts, key=lambda part: not cache.contains(layer, 4 * expert + part)):
                        slot, _ = cache.admit(layer, 4 * expert + part)
                        cache.pin(slot)
                        slots[part] = slot
                        blocks[part] = cache.weights(slot)[0][:payloads.rank_block_sizes[part]]
                    if cache.rank_transfer == "whole" and wup_miss:
                        for part in (1, 2):
                            if part in slots and part not in wup_miss:
                                cache._load_weights(slots[part], layer, 4 * expert + part)
                    cache.rank_compared_bytes += cache.compressed_payload_bytes - bytes_before
                    self.runtime.seg_end("miss_fetch", seg)
                    seg = self.runtime.seg_start()
                    rows, cols = sorted_tok[start:end], sorted_k_pos[start:end]
                    out = payloads.rank_block_mlp(hidden_states[rows], blocks, high_rows)
                    final.index_add_(0, rows, (out * top_k_weights[rows, cols, None]).to(final.dtype))
                    self.runtime.seg_end("expert_compute", seg)
                finally:
                    for slot in slots.values():
                        cache.unpin(slot)
            return final

        protected = None
        if cache.protect_route_ratio is not None:
            seg = self.runtime.seg_start()
            cutoff = top_k_weights.amax(dim=1, keepdim=True) * cache.protect_route_ratio
            protected = (top_k_weights >= cutoff).reshape(-1)[order].tolist()
            self.runtime.seg_end("protection_mask_sync", seg)
            cache.routed_rows += len(protected)
            cache.protected_rows += sum(protected)
            profile = getattr(cache, "protection_profile", None)
            if profile is not None:
                for expert_id, (start, end) in tok_slice.items():
                    flags = protected[start:end]
                    entry = profile[layer][expert_id]
                    entry["dense_steps"] += int(any(flags))
                    entry["compact_steps"] += int(not all(flags))

        def emit(expert_id: int, gate_up: "torch.Tensor", down: "torch.Tensor", *, use_dense=False) -> None:
            start, end = tok_slice[expert_id]
            token_idx, k_pos = sorted_tok[start:end], sorted_k_pos[start:end]
            if protected is not None and not unified_lookup:
                flags = protected[start:end]
                if any(flags):
                    seg = self.runtime.seg_start()
                    fused, dense = cache.protected_weights(layer, expert_id)
                    self.runtime.seg_end("protected_weight_acquire", seg)
                    for flag in (True, False):
                        positions = [i for i, value in enumerate(flags) if value == flag]
                        if not positions:
                            continue
                        seg = self.runtime.seg_start()
                        rows, cols = token_idx[positions], k_pos[positions]
                        inputs = hidden_states[rows]
                        self.runtime.seg_end("row_gather", seg)
                        seg = self.runtime.seg_start()
                        out = (self._expert_mlp(inputs, fused, dense) if flag
                               else cache.expert_payloads.compact_mlp(inputs, gate_up))
                        self.runtime.seg_end("dense_mlp" if flag else "compact_mlp", seg)
                        seg = self.runtime.seg_start()
                        final.index_add_(0, rows, (out * top_k_weights[rows, cols, None]).to(final.dtype))
                        self.runtime.seg_end("row_merge", seg)
                    return
            seg = self.runtime.seg_start()
            inputs = hidden_states[token_idx]
            self.runtime.seg_end("row_gather", seg)
            seg = self.runtime.seg_start()
            use_compact = cache.compact_slot_numel and not use_dense
            if use_compact:
                expert_out = cache.expert_payloads.compact_mlp(inputs, gate_up)
            else:
                expert_out = self._expert_mlp(inputs, gate_up, down)
            self.runtime.seg_end("compact_mlp" if use_compact else "dense_mlp", seg)
            seg = self.runtime.seg_start()
            weight = top_k_weights[token_idx, k_pos].unsqueeze(-1)
            final.index_add_(0, token_idx, (expert_out * weight).to(final.dtype))
            self.runtime.seg_end("row_merge", seg)

        layer_counts = getattr(cache, "layer_route_counts", None)
        if layer_counts is not None:
            swaps_before = cache.swap_ins
            dense_before = cache.dense_protection_loads
        dense_only = []
        dense_hits = []
        if unified_lookup:
            if protected is None:
                raise RuntimeError("unified expert lookup needs a protection rule")
            dense_hits = [expert_id for expert_id in needed if (layer, expert_id) in cache.dense_residents]
            dense_hit_set = set(dense_hits)
            dense_misses = [expert_id for expert_id, (start, end) in tok_slice.items()
                            if expert_id not in dense_hit_set and any(protected[start:end])]
            dense_only = dense_hits + dense_misses
            cache.unified_dense_rows += sum(counts[expert_id] for expert_id in dense_only)
            self.runtime.hit_total += len(dense_hits)
            for expert_id in dense_only:
                seg = self.runtime.seg_start()
                weights = cache.protected_weights(layer, expert_id)
                self.runtime.seg_end("miss_fetch", seg)
                seg = self.runtime.seg_start()
                emit(expert_id, *weights, use_dense=True)
                self.runtime.seg_end("expert_compute", seg)
            if len(dense_only) < len(needed):
                cache.ensure_compact_slots()
        elif getattr(cache, "skip_unused_compact", False) and protected is not None:
            dense_only = [expert_id for expert_id, (start, end) in tok_slice.items()
                          if all(protected[start:end])]
        dense_only_set = set(dense_only)
        hits = [expert_id for expert_id in needed
                if expert_id not in dense_only_set and cache.contains(layer, expert_id)]
        misses = [expert_id for expert_id in needed
                  if expert_id not in dense_only_set and not cache.contains(layer, expert_id)]
        trace = getattr(cache, "dense_access_trace", None)
        if trace is not None and protected is not None:
            compact_misses = set(misses)
            for expert_id, (start, end) in tok_slice.items():
                flags = protected[start:end]
                if any(flags):
                    trace.append((layer, expert_id, is_prefill, (layer, expert_id) in cache.dense_residents,
                                  all(flags) and expert_id in compact_misses))
        self.runtime.hit_total += len(hits)               # true hit count (needed AND resident)

        # prefetched experts are resident but their DMA may still be in flight on the swap stream;
        # one sync here makes the compute stream wait for those copies (this is where the prefetch
        # overlap with the just-finished attention is realized).
        if prefetch_on:
            seg = self.runtime.seg_start()            # SEG 1: compute stalling for THIS layer's prefetch
            cache.sync(layer)          # wait ONLY this layer's stream, not the ahead-prefetch
            self.runtime.seg_end("prefetch_sync", seg)

        # GPU-resident (hit) experts: capacity-capped grouped GEMM if enabled, else per-expert loop.
        if hits:
            for expert_id in hits:
                cache.admit(layer, expert_id)        # hit accounting + LRU touch (no DMA)
            capacity = None if cache.compact_slot_numel else self.runtime.grouped_capacity
            if capacity == "auto":                       # adapt C to THIS layer's token distribution
                capacity = self._auto_capacity([counts[expert_id] for expert_id in hits])
                if capacity > self.runtime.grouped_max_capacity:  # big per-expert GEMMs: eager is efficient
                    capacity = None
            seg = self.runtime.seg_start()            # SEG 3a: hit-expert compute (GEMMs only, no sync)
            if capacity is not None:
                self._grouped_emit_capped(hits, cache, layer, hidden_states, flat, order,
                                          sorted_tok, sorted_k_pos, top_k_weights, final, capacity)
            else:
                for expert_id in hits:
                    emit(expert_id, *cache.weights(cache.slot_of(layer, expert_id)))
            self.runtime.seg_end("expert_compute", seg)

        # stream in the misses; 批量模式: 按空闲 slot 数分 chunk, 每 chunk 一次 sync(旧模式是每 miss 一次)
        if misses and self.runtime.batch_miss:
            chunk_cap = max(1, cache.num_free())              # 一次最多 pin 这么多
            for c0 in range(0, len(misses), chunk_cap):
                chunk = misses[c0:c0 + chunk_cap]
                seg = self.runtime.seg_start()            # SEG 2: on-demand miss fetch (admit+sync, NO compute)
                slots = []
                for expert_id in chunk:
                    slot, _ = cache.admit(layer, expert_id)  # DMA on the stream, no sync yet
                    cache.pin(slot)                          # 防后续 admit 驱逐它
                    slots.append((expert_id, slot))
                cache.sync(layer)                            # 一次同步等本 chunk 全部 miss DMA
                self.runtime.seg_end("miss_fetch", seg)
                seg = self.runtime.seg_start()            # SEG 3b: miss-expert compute (GEMMs only)
                for expert_id, slot in slots:
                    emit(expert_id, *cache.weights(slot))
                    cache.unpin(slot)
                self.runtime.seg_end("expert_compute", seg)
        else:
            for expert_id in misses:
                seg = self.runtime.seg_start()            # SEG 2: on-demand miss fetch (admit+sync, NO compute)
                slot, _ = cache.admit(layer, expert_id)  # miss: reclaim a slot + DMA the weights on the stream
                cache.pin(slot)
                cache.sync(layer)
                self.runtime.seg_end("miss_fetch", seg)
                seg = self.runtime.seg_start()            # SEG 3b: miss-expert compute (GEMMs only)
                emit(expert_id, *cache.weights(slot))
                self.runtime.seg_end("expert_compute", seg)
                cache.unpin(slot)

        if dense_only and not unified_lookup:
            seg = self.runtime.seg_start()
            for expert_id in dense_only:
                emit(expert_id, None, None)
            self.runtime.seg_end("expert_compute", seg)

        # record this layer's routing and speculatively prefetch the NEXT layer (full-layer streaming,
        # DMA on the swap stream, no sync) so it overlaps the next layer's attention/norm compute.
        if prefetch_on:
            prefetcher.record(layer, {expert_id: counts[expert_id] for expert_id in needed})
            if prefill_prefetch_on:
                prefetcher.prefetch_ahead(layer)          # prefill: 整层流式(全取,zero miss)
            else:
                prefetcher.prefetch_ahead_decode(layer)   # decode: 最热 min(N, 驻留预算) 个

        if layer_counts is not None:
            phase = "prefill" if is_prefill is True else "decode" if is_prefill is False else "mixed"
            row = layer_counts[phase][layer]
            row["steps"] += 1
            row["needed"] += len(needed)
            row["hits"] += len(hits) + len(dense_hits)
            row["dense_loads"] += cache.dense_protection_loads - dense_before
            row["compact_loads"] += cache.swap_ins - swaps_before
        return final
