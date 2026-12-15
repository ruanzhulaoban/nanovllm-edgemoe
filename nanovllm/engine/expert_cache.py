"""Unified, block-table-style GPU expert cache for offloaded MoE serving.

This manages ONE flat pool
of `num_slots` GPU expert slots, each of which can map to **any** ``(layer, expert)`` pair -- exactly
like a KV-cache block table maps blocks to any sequence position.  A small metadata table tracks the
slot<->(layer,expert) mapping; a pluggable **eviction policy** decides which slot to reclaim when the
pool is full:

  * ``LAYER_STREAMING`` (prefill):   keep the most-recently-admitted layers resident and roll the
                                     oldest layer out first.  With ``num_slots`` sized to hold a few
                                     layers' worth of experts, each layer can cover its full expert
                                     working set (~all experts) while the next layer prefetches.
  * ``ALL_LAYER_TOPK``  (decode):    keep experts across *all* layers but only the hottest few, and
                                     evict the globally least-recently-used expert.

The same physical pool + table serve both policies; switching phase is just ``set_policy(...)`` (plus
an optional ``flush()`` to drop stale residents).  Because our serving model is fixed-batch/sequential
(prefill the whole batch, then decode the whole batch -- no chunked-prefill interleaving), only ONE
policy is active at a time, so the two never contend for slots.

The class is usable in two modes:
  * **backed** (``device``/``store`` given): owns the GPU weight tensors and streams weights in on
    ``admit``; this is what the model forward uses.
  * **metadata-only** (``device=None``): tracks the mapping/eviction logic with no GPU or weights --
    for unit-testing the policy without a model or a GPU.
"""
from __future__ import annotations

import enum
from collections import OrderedDict
from contextlib import nullcontext as _nullctx
from typing import Callable

import torch

try:                                              # fused dequant kernels (Triton); optional
    from nanovllm.kernel import dequant_fp8_to_bf16, dequant_int4_to_bf16, dequant_fp8_layer
    from nanovllm.kernel.dequant import INT4_GROUP_SIZE
except Exception:                                 # keep the module importable without triton
    dequant_fp8_to_bf16 = None
    dequant_int4_to_bf16 = None
    dequant_fp8_layer = None
    INT4_GROUP_SIZE = 128


class EvictionPolicy(enum.Enum):
    """Which resident expert the pool reclaims when a miss needs a slot and none is free."""

    LAYER_STREAMING = "layer_streaming"   # prefill: evict the oldest-admitted layer first (rolling window)
    ALL_LAYER_TOPK = "all_layer_topk"     # decode:  evict the globally least-recently-used expert


class ExpertCacheManager:
    """A flat pool of `num_slots` GPU expert slots with a slot<->(layer,expert) mapping table.

    Parameters
    ----------
    num_slots : int
        Total number of GPU expert slots in the pool (the cap<->KV knob: more slots => fewer KV
        blocks, via ``KV_blocks = 768 - 0.374 * num_slots`` for this model).  A slot holds exactly
        one expert's fused weights.
    num_layers : int
        Number of MoE layers whose experts may be cached (used only for validation / stats).
    num_experts : int
        Experts per MoE layer (used only for validation / stats).
    policy : EvictionPolicy
        The active eviction policy (see :class:`EvictionPolicy`).  Change later with ``set_policy``.
    window_layers : int | None
        Advisory: for ``LAYER_STREAMING``, how many recent layers the pool is *intended* to hold
        resident at once.  Eviction is always oldest-layer-first regardless; this is a sizing hint
        (need ``num_slots >= window_layers * per_layer_working_set`` for the window to actually fit)
        surfaced in ``stats()``.  Ignored by ``ALL_LAYER_TOPK``.
    topk_per_layer : int | None
        For ``ALL_LAYER_TOPK``: the per-layer residency budget K (each layer keeps at most its K
        hottest experts, evicting *within* the layer so a later layer's admits never steal an earlier
        layer's slots -- essential because decode scans layers 0..L-1 cyclically every step, where a
        global LRU would thrash).  Defaults to ``max(1, num_slots // num_layers)`` so
        ``num_slots = K * num_layers`` reproduces the old per-layer-``capacity`` cache exactly (and
        matches the calibrated ``hit_decode(cap, E)``).  Ignored by ``LAYER_STREAMING``.
    hidden : int | None
        Model hidden size; required in *backed* mode to allocate weight tensors.
    moe_inter : int | None
        MoE intermediate size; required in *backed* mode.
    dtype : torch.dtype | None
        Weight dtype; required in *backed* mode.
    device : torch.device | str | None
        GPU device for the weight pool.  ``None`` => *metadata-only* mode (no tensors, no weight
        loading) for unit tests.
    store : ExpertStore | None
        Source of expert weights (its ``read_expert(layer, expert) -> (gate, up, down)``).  Required
        in *backed* mode; ignored in metadata-only mode.
    use_stream : bool
        In backed mode, DMA weight copies on a dedicated CUDA stream so they can overlap compute
        (call ``sync()`` before using a just-admitted slot).
    """

    def __init__(
        self,
        num_slots: int,
        num_layers: int,
        num_experts: int,
        policy: EvictionPolicy = EvictionPolicy.ALL_LAYER_TOPK,
        window_layers: int | None = None,
        topk_per_layer: int | None = None,
        hidden: int | None = None,
        moe_inter: int | None = None,
        dtype: "torch.dtype | None" = None,
        device: "torch.device | str | None" = None,
        store: "object | None" = None,
        use_stream: bool = True,
        num_streams: int = 4,
        defer_pool: bool = False,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        self.num_slots: int = num_slots       # USABLE slot count (drives capacity sizing)
        self._view_len: int = num_slots        # physical-id space for _slot_key (== num_slots unless unified pager)
        self.num_layers: int = num_layers
        self.num_experts: int = num_experts
        self.policy: EvictionPolicy = policy
        self.window_layers: int | None = window_layers
        # per-layer top-K budget for ALL_LAYER_TOPK (see param docs); K*num_layers == num_slots
        # reproduces the old per-layer cache.
        self.topk_per_layer: int = topk_per_layer if topk_per_layer is not None \
            else max(1, num_slots // max(1, num_layers))

        # -- metadata table (the block-table analogue) ------------------------------------------
        # slot -> (layer, expert) currently in that slot, or None if the slot is free.
        self._slot_key: list[tuple[int, int] | None] = [None] * num_slots
        # (layer, expert) -> slot it currently occupies (reverse index for O(1) residency checks).
        self._key_slot: dict[tuple[int, int], int] = {}
        # free slot ids (LIFO).
        self._free: list[int] = list(range(num_slots))
        # recency of every resident key, oldest-first -- drives ALL_LAYER_TOPK eviction + tie-breaks.
        self._lru: "OrderedDict[tuple[int, int], None]" = OrderedDict()
        # layer -> set of slots that layer currently occupies (for LAYER_STREAMING victim search).
        self._layer_slots: dict[int, set[int]] = {}
        # recency of layers by most-recent admit, oldest-first -- drives LAYER_STREAMING eviction.
        self._layer_lru: "OrderedDict[int, None]" = OrderedDict()
        # slots pinned for the current step (being computed): never evicted until unpinned.
        self._pinned: set[int] = set()

        # -- counters (research metrics) ---------------------------------------------------------
        self.hits: int = 0        # admit() calls that found the expert already resident
        self.misses: int = 0      # admit() calls that had to load the expert
        self.swap_ins: int = 0    # CPU->GPU weight loads issued (== misses in backed mode)
        self.expert_payloads = None
        self.compact_slot_numel = 0
        self.protect_route_ratio = None
        self.protected_rows = 0
        self.routed_rows = 0
        self.dense_protection_bytes = 0
        self.dense_protection_loads = 0
        self.dense_protection_scratch = None
        self.dense_residents = OrderedDict()
        self.dense_free = []
        self.dense_protection_hits = 0
        self.compressed_payload_bytes = 0
        self.evictions: int = 0   # residents dropped to make room

        # -- optional swap-stream fetch timing (diagnostic; off by default) ----------------------
        # When on, each _load_weights brackets its DMA+dequant on the swap stream with a CUDA event
        # pair; flush_swap_time_ms() sums their GPU-busy elapsed time -> S_fetch (total time the swap
        # stream spent fetching this measurement window), to decompose the wall into compute vs fetch.
        self.time_swaps: bool = False
        self._swap_events: list = []
        # When on, sync() brackets its wait_stream with a CUDA event pair ON THE COMPUTE STREAM; the
        # elapsed time between them is exactly how long compute STALLED waiting for the swap stream to
        # finish (the fetch cost that is NOT hidden -- it surfaces as this sync wait).  flush_sync_time_ms.
        self.time_sync: bool = False
        self._sync_events: list = []

        # -- physical weight pool (backed mode only) ---------------------------------------------
        self.device = None if device is None else torch.device(device)
        self.store = store
        self.dtype = dtype
        # Multiple round-robin swap streams (one per in-flight layer): a layer's DMAs go on
        # `streams[layer % N]` and `sync(layer)` waits ONLY on that stream, so computing layer L never
        # waits for the ahead-prefetch of L+1 (which lives on a different stream).  A single stream
        # forces `wait_stream` to block on ALL queued swap work incl. that ahead-prefetch -> no overlap.
        self.num_streams = max(1, num_streams)
        self.streams: "list[torch.cuda.Stream]" = []
        self._gate_up: "torch.Tensor | None" = None
        self._down: "torch.Tensor | None" = None
        self._stage_gu: "list[torch.Tensor] | None" = None   # per-stream quant staging (avoid cross-stream clobber)
        self._stage_dn: "list[torch.Tensor] | None" = None
        self._stage_gu_scale: "list[torch.Tensor] | None" = None   # int4: per-stream group-scale staging
        self._stage_dn_scale: "list[torch.Tensor] | None" = None
        self.quant = getattr(store, "quant", None)
        self.hidden = hidden
        self.moe_inter = moe_inter
        self._spc = None                              # set by attach_external_pool for 4-D pools
        # lazily-allocated per-stream LAYER staging (whole layer's E experts) for batched admit_layer;
        # big (~600MB fp8 each) so only built on first full-layer fetch.  None => not yet allocated.
        self._layer_stage: "list[dict] | None" = None
        if self.device is not None:
            if hidden is None or moe_inter is None or dtype is None or store is None:
                raise ValueError("backed mode needs hidden, moe_inter, dtype, and store")
            # fused gate+up pool [num_slots, 2*moe_inter, hidden]; down pool [num_slots, hidden, moe_inter]
            # A fixed compact arena supplies its own tensors before the first step.
            if not defer_pool:
                self._gate_up = torch.empty(num_slots, 2 * moe_inter, hidden, dtype=dtype, device=self.device)
                self._down = torch.empty(num_slots, hidden, moe_inter, dtype=dtype, device=self.device)
            if use_stream:
                self.streams = [torch.cuda.Stream(device=self.device) for _ in range(self.num_streams)]
            num_staging_buffers = max(1, len(self.streams))
            if self.quant == "fp8":                                   # one fp8 staging buffer PER stream
                self._stage_gu = [torch.empty(2 * moe_inter, hidden, dtype=torch.float8_e4m3fn,
                                               device=self.device) for _ in range(num_staging_buffers)]
                self._stage_dn = [torch.empty(hidden, moe_inter, dtype=torch.float8_e4m3fn,
                                              device=self.device) for _ in range(num_staging_buffers)]
            elif self.quant == "int4":                                # packed nibbles + group-scale staging
                group_size = INT4_GROUP_SIZE
                self._stage_gu = [torch.empty(2 * moe_inter, hidden // 2, dtype=torch.uint8,
                                              device=self.device) for _ in range(num_staging_buffers)]
                self._stage_dn = [torch.empty(hidden, moe_inter // 2, dtype=torch.uint8,
                                              device=self.device) for _ in range(num_staging_buffers)]
                self._stage_gu_scale = [torch.empty(2 * moe_inter, hidden // group_size, dtype=torch.float32,
                                                    device=self.device) for _ in range(num_staging_buffers)]
                self._stage_dn_scale = [torch.empty(hidden, moe_inter // group_size, dtype=torch.float32,
                                                    device=self.device) for _ in range(num_staging_buffers)]

    # ------------------------------------------------------------------ residency queries
    @property
    def backed(self) -> bool:
        """True if this manager owns GPU weight tensors (vs metadata-only for tests)."""
        return self._gate_up is not None

    @property
    def capacity(self) -> int:
        """Per-layer resident cap under ALL_LAYER_TOPK -- the 'cap experts/layer' knob callers know.

        Per-layer resident cap alias for ``topk_per_layer`` (where a per-layer ``capacity``
        was used (e.g. the controller's starting cap)."""
        return self.topk_per_layer

    def contains(self, layer_id: int, expert_id: int) -> bool:
        """Is ``(layer_id, expert_id)`` currently resident in a slot?"""
        return (layer_id, expert_id) in self._key_slot

    def slot_of(self, layer_id: int, expert_id: int) -> int:
        """Slot holding ``(layer_id, expert_id)``.  KeyError if not resident."""
        return self._key_slot[(layer_id, expert_id)]

    def weights(self, slot: int) -> "tuple[torch.Tensor, torch.Tensor]":
        """Fused weights for a slot: ``(gate_up[2*moe_inter, hidden], down[hidden, moe_inter])``.

        Only valid in backed mode; the caller must have ``sync()``'d if the slot was just admitted.
        """
        if not self.backed:
            raise RuntimeError("weights() is unavailable in metadata-only mode")
        return self._slot_views(slot)

    def weights_batch(self, slots: "torch.Tensor") -> "tuple[torch.Tensor, torch.Tensor]":
        """Gather fused weights for many slots at once (for a grouped GEMM):
        (gate_up[len,2*moe_inter,hidden], down[len,hidden,moe_inter])."""
        if not self.backed:
            raise RuntimeError("weights_batch() is unavailable in metadata-only mode")
        if self._spc is not None:
            c, j = torch.div(slots, self._spc, rounding_mode="floor"), slots % self._spc
            return self._gate_up[c, j], self._down[c, j]
        return self._gate_up[slots], self._down[slots]

    # ------------------------------------------------------------------ recency bookkeeping
    def touch(self, layer_id: int, expert_id: int) -> None:
        """Mark ``(layer_id, expert_id)`` as most-recently-used (affects future eviction order)."""
        key = (layer_id, expert_id)
        if key in self._lru:
            self._lru.move_to_end(key)

    def pin(self, slot: int) -> None:
        """Protect ``slot`` from eviction (it is being computed this step)."""
        self._pinned.add(slot)

    def unpin(self, slot: int) -> None:
        """Release the pin on ``slot``."""
        self._pinned.discard(slot)

    def unpin_all(self) -> None:
        """Release every pin (call at end of a step)."""
        self._pinned.clear()

    # ------------------------------------------------------------------ the core: admit
    def admit(self, layer_id: int, expert_id: int) -> "tuple[int, tuple[int, int] | None]":
        """Ensure ``(layer_id, expert_id)`` is resident and return ``(slot, evicted_key)``.

        On a hit: returns the existing slot and ``evicted_key=None``.  On a miss: reclaims a slot
        (a free one, else the policy's victim), installs the mapping, loads the weights (backed mode,
        on the swap stream), and returns the new slot plus the ``(layer, expert)`` it displaced (or
        ``None`` if a free slot was used).  The returned slot is NOT auto-pinned -- pin it if you
        will compute on it before the next admit could evict it.
        """
        key = (layer_id, expert_id)
        slot = self._key_slot.get(key)
        trace = getattr(self, "admit_trace", None)
        if trace is not None:
            trace.append((layer_id, expert_id, slot is not None))
        if slot is not None:                       # ---- hit
            self.hits += 1
            self.touch(layer_id, expert_id)
            return slot, None

        # ---- miss: get a slot (per-layer budget / free / policy victim)
        self.misses += 1
        slot, evicted_key = self._acquire_slot(layer_id)

        # install the new mapping
        self._slot_key[slot] = key
        self._key_slot[key] = slot
        self._lru[key] = None                      # newest
        self._layer_slots.setdefault(layer_id, set()).add(slot)
        self._layer_lru[layer_id] = None
        self._layer_lru.move_to_end(layer_id)      # this layer is now the most-recent

        if self.backed:
            self._load_weights(slot, layer_id, expert_id)
        self.swap_ins += 1
        return slot, evicted_key

    def _install_mapping(self, layer_id: int, expert_id: int, slot: int) -> None:
        """Register (layer, expert) -> slot in all metadata tables (the non-DMA part of a miss admit)."""
        key = (layer_id, expert_id)
        self._slot_key[slot] = key
        self._key_slot[key] = slot
        self._lru[key] = None
        self._layer_slots.setdefault(layer_id, set()).add(slot)
        self._layer_lru[layer_id] = None
        self._layer_lru.move_to_end(layer_id)

    def _alloc_layer_staging(self) -> None:
        """Lazily allocate per-stream WHOLE-LAYER staging (fp8 only): gate_up[E,2I,H], down[E,H,I],
        scale grids, and a slot-index buffer.  ~600MB each, so built on first admit_layer."""
        E, I, H = self.num_experts, self.moe_inter, self.hidden
        num_streams = max(1, len(self.streams))
        self._layer_stage = [{
            "gate_up": torch.empty(E, 2 * I, H, dtype=torch.float8_e4m3fn, device=self.device),
            "down": torch.empty(E, H, I, dtype=torch.float8_e4m3fn, device=self.device),
            "scale_gu": torch.empty(E, 2, dtype=torch.float32, device=self.device),
            "scale_dn": torch.empty(E, dtype=torch.float32, device=self.device),
            "slots": torch.empty(E, dtype=torch.long, device=self.device),
        } for _ in range(num_streams)]

    def admit_layer(self, layer_id: int) -> None:
        """Batched whole-layer fetch (TRUE layer-wise streaming): ensure ALL of `layer_id`'s experts are
        resident using ONE DMA of the contiguous layer block into staging + ONE batched dequant that
        scatters expert e -> its slot -- instead of E per-expert admits (which flooded the CPU with
        memcpy+kernel launches).  fp8 only; other quant falls back to the per-expert admit loop."""
        if not self.backed or self.quant != "fp8" or dequant_fp8_layer is None:
            for expert_id in range(self.num_experts):    # fallback: per-expert (bf16/int4)
                self.admit(layer_id, expert_id)
            return
        if self._layer_stage is None:
            self._alloc_layer_staging()
        stream_index = self._stream_idx(layer_id)
        # allocate/collect a slot per expert (reuse residents; acquire+install for misses)
        slots = []
        for expert_id in range(self.num_experts):
            slot = self._key_slot.get((layer_id, expert_id))
            if slot is not None:                         # already resident
                self.hits += 1
                self.touch(layer_id, expert_id)
            else:
                self.misses += 1
                slot, _ = self._acquire_slot(layer_id)
                self._install_mapping(layer_id, expert_id, slot)
                self.swap_ins += 1
            slots.append(slot)
        gate_up_block, down_block, scale = self.store.read_layer(layer_id)   # contiguous pinned block
        gate_scale, up_scale, down_scale = scale
        stage = self._layer_stage[stream_index]
        stream_ctx = torch.cuda.stream(self.streams[stream_index]) if self.streams else _nullctx()
        with stream_ctx:
            stage["slots"].copy_(torch.tensor(slots, dtype=torch.long, device=self.device), non_blocking=True)
            stage["gate_up"].copy_(gate_up_block, non_blocking=True)     # ONE big DMA (whole layer)
            stage["down"].copy_(down_block, non_blocking=True)
            stage["scale_gu"][:, 0].copy_(gate_scale, non_blocking=True)
            stage["scale_gu"][:, 1].copy_(up_scale, non_blocking=True)
            stage["scale_dn"].copy_(down_scale, non_blocking=True)
            dequant_fp8_layer(stage["gate_up"], stage["scale_gu"], stage["down"], stage["scale_dn"],
                              stage["slots"], self._gate_up, self._down)   # ONE batched dequant

    # ------------------------------------------------------------------ eviction internals
    def _acquire_slot(self, layer_id: int) -> "tuple[int, tuple[int, int] | None]":
        """Return ``(slot, evicted_key)`` for a miss on ``layer_id``.

        ALL_LAYER_TOPK: if the layer is already at its top-K budget, evict *its own* LRU expert
        (keeps every layer's residency independent so the cyclic layer scan doesn't thrash); else
        take a free slot, else fall back to the pool-wide victim.  LAYER_STREAMING: free slot, else
        the oldest-layer victim.
        """
        if self.policy is EvictionPolicy.ALL_LAYER_TOPK:
            if len(self._layer_slots.get(layer_id, ())) >= self.topk_per_layer:
                victim = self._lru_unpinned_slot(lambda key, L=layer_id: key[0] == L)
                if victim is not None:             # evict within this layer to honour its budget
                    return victim, self._evict(victim)
                # else: all of this layer's slots are pinned -> borrow a free/global slot instead
        if self._free:
            return self._free.pop(), None
        victim = self._select_victim(layer_id)
        return victim, self._evict(victim)

    def _select_victim(self, current_layer: int) -> int:
        """Pick an unpinned slot to reclaim, per the active policy.  Raises if all are pinned."""
        if self.policy is EvictionPolicy.ALL_LAYER_TOPK:
            # global LRU: the oldest-touched unpinned expert anywhere.
            slot = self._lru_unpinned_slot(lambda key: True)
            if slot is not None:
                return slot
        else:  # LAYER_STREAMING: reclaim from the oldest-admitted layer that isn't the current one.
            for layer in self._layer_lru:                       # oldest layer first
                if layer == current_layer:
                    continue
                slot = self._lru_unpinned_slot(lambda key, L=layer: key[0] == L)
                if slot is not None:
                    return slot
            # fall back: only the current layer has evictable slots (window smaller than one layer).
            slot = self._lru_unpinned_slot(lambda key: key[0] == current_layer)
            if slot is not None:
                return slot
        raise RuntimeError(
            "expert cache has no evictable slot (all pinned): num_slots too small for the "
            "per-step working set"
        )

    def _lru_unpinned_slot(self, predicate: "Callable[[tuple[int, int]], bool]") -> int | None:
        """Oldest-touched resident slot whose key satisfies ``predicate`` and isn't pinned."""
        for key in self._lru:                      # OrderedDict iterates oldest-first
            if not predicate(key):
                continue
            slot = self._key_slot[key]
            if slot not in self._pinned:
                return slot
        return None

    def _evict(self, slot: int) -> tuple[int, int]:
        """Drop whatever occupies ``slot`` and return its ``(layer, expert)`` key."""
        key = self._slot_key[slot]
        layer_id = key[0]
        del self._key_slot[key]
        self._lru.pop(key, None)
        self._slot_key[slot] = None
        layer_set = self._layer_slots.get(layer_id)
        if layer_set is not None:
            layer_set.discard(slot)
            if not layer_set:                      # layer no longer resident anywhere
                del self._layer_slots[layer_id]
                self._layer_lru.pop(layer_id, None)
        self.evictions += 1
        return key

    def _stream_idx(self, layer_id: int) -> int:
        return layer_id % len(self.streams) if self.streams else 0

    def _load_weights(self, slot: int, layer_id: int, expert_id: int) -> None:
        """Stream one expert's weights CPU->GPU into ``slot`` on THIS LAYER'S swap stream
        (``streams[layer % N]``) so a later ``sync(layer)`` waits only for this layer's DMAs.

        bf16: DMA straight into the bf16 slot.  fp8/int4: DMA the smaller quantized payload (half-size
        fp8, or quarter-size packed int4 + a tiny group-scale grid) into this stream's staging buffer,
        then dequant into the bf16 slot with the fused kernel.  Per-stream staging avoids cross-stream
        clobber; within one stream all ops are ordered so a dequant always finishes before the next load
        on that stream overwrites the staging."""
        gate_up, down_pool = self._slot_views(slot)
        if getattr(self, "rank_transfer", None):
            # The current stream orders both DMA and all readers when a slot is reused.
            self.compressed_payload_bytes += self.expert_payloads.copy_rank_block(
                layer_id, expert_id, gate_up)
            return
        stream_index = self._stream_idx(layer_id)
        stream_ctx = torch.cuda.stream(self.streams[stream_index]) if self.streams else _nullctx()
        timing = self.time_swaps and self.streams
        payloads = self.expert_payloads
        if payloads is None:
            gate, up, down, scale = self.store.read_expert(layer_id, expert_id)
            inter = gate.shape[0]
        with stream_ctx:
            if timing:                                               # bracket this load's swap-stream work
                start_event = torch.cuda.Event(enable_timing=True); start_event.record()
            if self.compact_slot_numel:
                self.compressed_payload_bytes += payloads.copy_compact(layer_id, expert_id, gate_up)
            elif payloads is not None:
                self.compressed_payload_bytes += payloads.copy_into(layer_id, expert_id, gate_up, down_pool)
            elif scale is None:                                        # ---- bf16
                gate_up[:inter].copy_(gate, non_blocking=True)
                gate_up[inter:].copy_(up, non_blocking=True)
                down_pool.copy_(down, non_blocking=True)
            elif self.quant == "int4":                                 # ---- int4: DMA packed+scale -> dequant
                gate_scale, up_scale, down_scale = scale
                stage_gu, stage_dn = self._stage_gu[stream_index], self._stage_dn[stream_index]
                stage_gu_sc, stage_dn_sc = self._stage_gu_scale[stream_index], self._stage_dn_scale[stream_index]
                stage_gu[:inter].copy_(gate, non_blocking=True)        # quarter-size packed-int4 DMA
                stage_gu[inter:].copy_(up, non_blocking=True)
                stage_dn.copy_(down, non_blocking=True)
                stage_gu_sc[:inter].copy_(gate_scale, non_blocking=True)   # tiny group-scale grids
                stage_gu_sc[inter:].copy_(up_scale, non_blocking=True)
                stage_dn_sc.copy_(down_scale, non_blocking=True)
                if dequant_int4_to_bf16 is None:
                    raise RuntimeError("quant='int4' needs the Triton dequant kernel (nanovllm.kernel)")
                dequant_int4_to_bf16(stage_gu[:inter], stage_gu_sc[:inter], gate_up[:inter])
                dequant_int4_to_bf16(stage_gu[inter:], stage_gu_sc[inter:], gate_up[inter:])
                dequant_int4_to_bf16(stage_dn, stage_dn_sc, down_pool)
            else:                                                      # ---- fp8: DMA fp8 -> dequant
                gate_scale, up_scale, down_scale = scale
                stage_gu, stage_dn = self._stage_gu[stream_index], self._stage_dn[stream_index]
                stage_gu[:inter].copy_(gate, non_blocking=True)        # half-size fp8 DMA
                stage_gu[inter:].copy_(up, non_blocking=True)
                stage_dn.copy_(down, non_blocking=True)
                if dequant_fp8_to_bf16 is not None:                    # fused Triton dequant (LUT)
                    dequant_fp8_to_bf16(stage_gu[:inter], gate_up[:inter], gate_scale)
                    dequant_fp8_to_bf16(stage_gu[inter:], gate_up[inter:], up_scale)
                    dequant_fp8_to_bf16(stage_dn, down_pool, down_scale)
                else:                                                  # eager torch fallback
                    gate_up[:inter].copy_(stage_gu[:inter].to(gate_up.dtype) * gate_scale)
                    gate_up[inter:].copy_(stage_gu[inter:].to(gate_up.dtype) * up_scale)
                    down_pool.copy_(stage_dn.to(down_pool.dtype) * down_scale)
            if timing:
                end_event = torch.cuda.Event(enable_timing=True); end_event.record()
                self._swap_events.append((start_event, end_event))

    def flush_swap_time_ms(self) -> float:
        """Sum the GPU-busy elapsed time of every timed swap load since the last flush (S_fetch, ms).
        Requires ``time_swaps`` to have been on; synchronizes so the events are complete, then clears.
        Compare to the window's prefill wall to see how much of it the swap stream actually spent."""
        if not self._swap_events:
            return 0.0
        torch.cuda.synchronize()
        total_ms = sum(start.elapsed_time(end) for start, end in self._swap_events)
        self._swap_events.clear()
        return total_ms

    def flush_sync_time_ms(self) -> float:
        """Sum how long the compute stream STALLED at sync() waiting for the swap stream since the last
        flush (ms) -- the fetch cost that was NOT hidden and surfaced as sync wait.  Needs time_sync on."""
        if not self._sync_events:
            return 0.0
        torch.cuda.synchronize()
        total_ms = sum(start.elapsed_time(end) for start, end in self._sync_events)
        self._sync_events.clear()
        return total_ms

    def sync(self, layer_id: int | None = None) -> None:
        """Make the compute stream wait for outstanding swap copies.  With a `layer_id`, wait ONLY on
        that layer's stream (so compute never blocks on another layer's ahead-prefetch); with None,
        wait on all streams (safe barrier)."""
        if not self.streams:
            return
        current = torch.cuda.current_stream(self.device)
        # bracket the wait on the COMPUTE stream: the gap between these two events is exactly how long
        # compute stalled here waiting for the swap stream (0 if the fetch already finished / was hidden).
        if self.time_sync:
            start_event = torch.cuda.Event(enable_timing=True); start_event.record(current)
        if layer_id is None:
            for stream in self.streams:
                current.wait_stream(stream)
        else:
            current.wait_stream(self.streams[self._stream_idx(layer_id)])
        if self.time_sync:
            end_event = torch.cuda.Event(enable_timing=True); end_event.record(current)
            self._sync_events.append((start_event, end_event))

    # ------------------------------------------------------------------ phase / lifecycle
    def set_policy_for_phase(self, is_prefill: bool) -> None:
        """Select the phase-appropriate policy: LAYER_STREAMING for prefill, ALL_LAYER_TOPK for
        decode.  Cheap + idempotent (just flips the active policy; residents are reclaimed lazily),
        so it is safe to call once per layer forward."""
        want = EvictionPolicy.LAYER_STREAMING if is_prefill else EvictionPolicy.ALL_LAYER_TOPK
        if self.policy is not want:
            self.policy = want

    def set_policy(self, policy: EvictionPolicy, window_layers: int | None = None) -> None:
        """Switch the active eviction policy (e.g. at the prefill->decode boundary).

        Does not move any weights; residents stay put and are reclaimed under the new policy as
        misses arrive.  Pass ``flush()`` first if you want to start the phase with an empty pool.
        """
        self.policy = policy
        if window_layers is not None:
            self.window_layers = window_layers

    # ------------------------------------------------------------------ unified-pager (shared arena)
    def configure_compact(self, rank_transfer=None, rank_threshold=None):
        """Select packed expert or rank-block storage before binding the arena."""
        if rank_transfer:
            if rank_transfer not in ("whole", "incremental") or (
                rank_threshold is not None and not 0 < rank_threshold <= 1
            ):
                raise ValueError("invalid rank transfer mode or threshold")
            self.rank_transfer = rank_transfer
            self.rank_threshold = rank_threshold
            self.rank_histogram = torch.zeros(101, dtype=torch.long, device=self.device)
            self.rank_rows = [0, 0]
            self.rank_compared_bytes = 0
            self.compact_slot_numel = self.expert_payloads.configure_rank_blocks()
        else:
            self.compact_slot_numel = self.expert_payloads.configure_compact()

    def attach_external_pool(self, gate_up: "torch.Tensor", down: "torch.Tensor",
                             free_slot_ids: "list[int]", slots_per_cell: int | None = None) -> None:
        """Unified-pager mode: replace the self-owned weight pool with external VIEWS into the shared
        super-cell arena.  Views may be 3-D [n_slots, ...] (dense, exact-fit cells) or 4-D
        [C, slots_per_cell, ...] (padded cells for non-LCM-friendly geometries -- slot p lives at
        (p//spc, p%spc)); `slots_per_cell` given selects the divmod indexing.  Slot ids are PHYSICAL
        indices; metadata tables are sized to the full view and only the given ids start free."""
        self._spc = slots_per_cell                  # None -> dense 3-D view (slot = flat index)
        if slots_per_cell is not None:
            C, spc = gate_up.shape[0], gate_up.shape[1]
            assert gate_up.shape[:2] == down.shape[:2] and spc == slots_per_cell
            nview = C * spc
        else:
            nview = int(gate_up.shape[0])
        assert all(0 <= s < nview for s in free_slot_ids), "free slot id out of view range"
        self._gate_up = gate_up
        self._down = down
        # _view_len = physical-id space (indexes _slot_key / the weight views); num_slots = USABLE slot
        # count (the expert region) -- the latter drives all capacity sizing (e.g. decode-prefetch's
        # free_experts = num_slots - depth*E in expert_offload).  Conflating them (num_slots = view length
        # = 8*C) made the prefetcher think it had ~12x the real slots -> over-prefetch -> thrash.
        self._view_len = nview
        self.num_slots = len(free_slot_ids)
        self._base_free_ids = list(free_slot_ids)         # the resettable free set (== current expert region)
        self._slot_key = [None] * nview
        self._key_slot.clear()
        self._free = list(free_slot_ids)
        self._lru.clear(); self._layer_slots.clear(); self._layer_lru.clear(); self._pinned.clear()

    def _slot_views(self, slot: int) -> "tuple[torch.Tensor, torch.Tensor]":
        """(gate_up, down) weight views for a physical slot id (divmod for 4-D padded pools)."""
        if self._spc is not None:
            c, j = divmod(slot, self._spc)
            return self._gate_up[c, j], self._down[c, j]
        return self._gate_up[slot], self._down[slot]

    def add_free_slots(self, slot_ids: "list[int]") -> None:
        """Movable boundary: publish newly-available expert slots (bytes freed by flipped KV cells)."""
        self._free.extend(slot_ids)
        self.num_slots += len(slot_ids)                   # usable pool grew
        if hasattr(self, "_base_free_ids"):
            self._base_free_ids.extend(slot_ids)

    def remove_slots(self, slot_ids: "list[int]") -> None:
        """Movable boundary (shrink): drop these slots from the pool entirely -- evict any resident
        (reloadable cache -> lossless) and unlist them from free.  They must NOT be pinned.  Their bytes
        are about to be reinterpreted as KV, so the cache must never touch these ids again (they are
        neither free nor resident afterwards)."""
        sset = set(slot_ids)
        assert not (sset & self._pinned), "cannot remove pinned expert slots"
        for s in slot_ids:
            if self._slot_key[s] is not None:
                self._evict(s)                        # drops residency metadata (reloads on demand later)
        self._free = [s for s in self._free if s not in sset]
        self.num_slots -= len(slot_ids)               # usable pool shrank
        if hasattr(self, "_base_free_ids"):
            self._base_free_ids = [s for s in self._base_free_ids if s not in sset]

    def protected_weights(self, layer: int, expert: int):
        key = layer, expert
        resident = self.dense_residents.pop(key, None)
        if resident is not None:
            self.dense_residents[key] = resident
            self.dense_protection_hits += 1
            return resident[1], resident[2]
        gate, up, down, scale = self.store.read_expert(layer, expert)
        if scale is not None:
            raise RuntimeError("routing protection requires BF16 source weights")
        if self.dense_free or self.dense_residents:
            resident = (self.dense_free.pop() if self.dense_free
                        else self.dense_residents.popitem(last=False)[1])
            self.dense_residents[key] = resident
            _, fused, dense = resident
        else:
            if self.dense_protection_scratch is None:
                self.dense_protection_scratch = (
                    torch.empty_like(gate, device=self.device).repeat(2, 1),
                    torch.empty_like(down, device=self.device),
                )
            fused, dense = self.dense_protection_scratch
        a, b = fused.chunk(2)
        for dst, src in zip((a, b, dense), (gate, up, down)):
            dst.copy_(src, non_blocking=True)
            self.dense_protection_bytes += src.numel() * src.element_size()
        self.dense_protection_loads += 1
        return fused, dense

    def flush(self) -> None:
        """Evict every (unpinned) resident, returning the pool to all-free.  Raises if any pinned."""
        if self._pinned:
            raise RuntimeError("cannot flush while slots are pinned")
        self._slot_key = [None] * getattr(self, "_view_len", self.num_slots)
        self._key_slot.clear()
        self._lru.clear()
        self._layer_slots.clear()
        self._layer_lru.clear()
        # unified pager: reset to the (physical-id) expert region, not the whole view
        self._free = list(self._base_free_ids) if hasattr(self, "_base_free_ids") else list(range(self.num_slots))

    def reset_stats(self) -> None:
        """Zero the hit/miss/swap/evict counters (keeps residents)."""
        self.hits = self.misses = self.swap_ins = self.evictions = 0

    # ------------------------------------------------------------------ introspection
    def occupancy_by_layer(self) -> dict[int, int]:
        """layer_id -> number of its experts currently resident."""
        return {layer: len(slots) for layer, slots in self._layer_slots.items()}

    def num_free(self) -> int:
        """Slots not currently holding an expert."""
        return len(self._free)

    def stats(self) -> dict:
        """Snapshot of counters + occupancy for telemetry / the cost model."""
        looked_up = self.hits + self.misses
        return {
            "num_slots": self.num_slots,
            "policy": self.policy.value,
            "window_layers": self.window_layers,
            "topk_per_layer": self.topk_per_layer,
            "resident": self.num_slots - self.num_free(),
            "free": self.num_free(),
            "resident_layers": len(self._layer_slots),
            "hits": self.hits,
            "misses": self.misses,
            "swap_ins": self.swap_ins,
            "evictions": self.evictions,
            "hit_rate": (self.hits / looked_up) if looked_up else 0.0,
        }
