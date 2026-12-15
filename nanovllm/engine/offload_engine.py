"""Experiment harness for pure-GPU MoE offload serving on nano-vllm.

Reuses nano-vllm's OWN scheduling and attention verbatim -- vanilla `Scheduler` (iteration-level
admission + preemption), `BlockManager` (paged KV blocks), and `Attention` (flash paged KV) -- and
only adds the two research knobs plus expert streaming on top:

  * cap  (gpu_cache_experts)   -- how many experts stay resident on the GPU per layer.  A larger
                                  cap uses more HBM for the expert cache, leaving less for KV.
  * gpu_memory_utilization     -- total HBM budget shared by weights + expert cache + KV.  Fixing
                                  this and sweeping cap gives the iso-HBM expert-cache<->KV trade-off
                                  for free: bigger cap -> less KV -> fewer concurrent seqs.
  * kv_mem_gib (optional)      -- pin the KV pool to an exact GiB instead of "whatever is left",
                                  for controlled experiments.

The KV cache tensor + slot_mapping/context wiring live here (nano-vllm keeps them in ModelRunner,
which is hardcoded to the dense model); the scheduling and attention code paths are unchanged.
"""
import heapq
import time

import torch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.moe_loader import load_moe_model
from nanovllm.engine.super_cell import SuperCellAllocator
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, reset_context, get_context


class _Cfg:
    """Minimal config for vanilla Scheduler (mirrors the fields it reads on nanovllm.config.Config)."""

    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int, block_size: int,
                 num_kvcache_blocks: int, eos: int, chunked_prefill: bool = False,
                 long_prefill_token_threshold: int = 0) -> None:
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.kvcache_block_size = block_size
        self.num_kvcache_blocks = num_kvcache_blocks
        self.eos = eos
        self.chunked_prefill = chunked_prefill
        self.long_prefill_token_threshold = long_prefill_token_threshold


class OffloadEngine:
    """Loads Qwen3-MoE with expert offload and drives batches through vanilla scheduling."""

    def __init__(self, model_path: str, *, gpu_cache_experts: int = 32, num_slots: int | None = None,
                 topk_per_layer: int | None = None, quant: str | None = None,
                 gpu_memory_utilization: float = 0.9, kv_mem_gib: float | None = None,
                 block_size: int = 256, max_num_seqs: int = 512, max_num_batched_tokens: int = 32768,
                 cpu_mem_limit_gib: float | None = None, disk_latency_ms: float = 0.0,
                 chunked_prefill: bool = False, long_prefill_token_threshold: int = 0,
                 kv_block_contiguous: bool = False, unified_pager: bool = False,
                 unified_total_cells: int | None = None, cpu_kv_gib: float | None = None,
                 cpu_lane_min_ctx: int | None = None,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 expert_payload_dir: str | None = None, compact_expert_residency: bool = False,
                 rank_transfer: str | None = None, rank_threshold: float | None = None) -> None:
        """Expert pool: give `num_slots` (flat pool, the native knob) or `gpu_cache_experts`
        (per-layer cap → num_slots = cap * L).  `topk_per_layer` (decode budget) defaults to
        num_slots // L.  `chunked_prefill` (default OFF): when on, one step mixes decode + a prefill
        chunk (see docs/chunked_prefill_plan.md); OFF is byte-equivalent to exclusive scheduling.
        `cpu_kv_gib` (default None): host-KV budget.  With `cpu_lane_min_ctx=None` it just builds a
        paged CPUKVPool (Stage A); with `cpu_lane_min_ctx=N` it instead enables the CPU LANE
        (Stage B): sequences whose prompt is >= N tokens migrate their KV host-side when prefill
        completes (freeing GPU KV for the unified pager) and decode-attend on CPU (AMX)."""
        self.device = device
        self.block_size = block_size
        self.chunked_prefill = chunked_prefill
        self.kv_block_contiguous = kv_block_contiguous   # KV layout: block-first (a block is contiguous) for the pager
        self.unified_pager = unified_pager               # KV blocks & expert slots share ONE super-cell arena (movable boundary)
        self.allocator = None
        # cyclic mini-batch 流水线(默认关,enable_cyclic 开启)。一个周期:
        #   prefill 相位: 打满 KV 聚集一个 wave -> 切 decode
        #   decode  相位: 每步把已完成 seq 释放的 KV 翻成 expert cache 提命中(auto_grow);当本 wave
        #                 完成 reprefill_frac 比例的 batch 后 shrink 回 min-cap,重新 prefill,如此往复
        self.auto_grow_on = False              # decode 中途 grow cap(cyclic 的组成部分)
        self.target_expert_cells = 0           # grow 的名义上限(= 整个 arena;实际由 running 的 KV 需求封顶)
        self.cyclic_on = False
        self.cyclic_phase = "prefill"
        self.cyclic_min_cells = 0              # streaming-prefill 地板(= 起步 min-cap)
        self.cyclic_reprefill_frac = 0.4       # decode 完成这么多比例的 wave batch 后切回 prefill
        self.cyclic_kv_reserve = 0             # grow 时额外预留的 KV blocks(留 buffer 应对负载上升,降 TTFT)
        # expert cache 组织: False=per-layer top-k(每层配额 cap,grow 要攒 L 个 slot 才 +1);
        # True=global shared LRU(topk_per_layer=num_slots,无 per-layer 约束,grow 的 slot 立即全局可用)
        self.global_pool = False
        # ONLINE 连续双向自适应(变负载 rate serving,替代 cyclic 的 wave gate): prefill 随到随进(低 TTFT),
        # 每步按 free KV 水位调 cap↔KV 边界。高负载(KV 紧)-> shrink 保 batch; 低负载(KV 闲)-> grow 提 hit。
        self.adaptive_on = False
        self.adaptive_min_cells = 0
        self.adaptive_buffer = 12
        self.cyclic_wave_peak = 0              # 本 wave 进入 decode 时的 running 数(算完成比例用)
        self.cyclic_events: list = []          # (t_rel, event, expert_cells, running) 相位切换 trace
        self.unified_total_cells = unified_total_cells    # force arena size C (same-HBM comparisons); else derive from KV budget
        # E2E 细粒度拆分(诊断,默认关):按 prefill/decode/mixed 分桶累加 GPU 分段时间
        self.breakdown = False
        self._bd = None
        self._switch_ms = 0.0                              # grow_cap/shrink_cap 的累计 CPU 延迟(手动移动边界)
        self._cap_peak_cells = 0                           # expert_cells 运行峰值
        self.model, self.runtime, self.store, self.cache = load_moe_model(
            model_path, device=device, dtype=dtype, gpu_cache_experts=gpu_cache_experts,
            num_slots=num_slots, topk_per_layer=topk_per_layer, quant=quant,
            cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms,
            expert_payload_dir=expert_payload_dir)
        self.model.eval()
        if compact_expert_residency:
            if not self.unified_pager or self.cache.expert_payloads is None:
                raise ValueError("compact expert residency requires encoded weights and unified paging")
            if rank_transfer:
                if rank_transfer not in ("whole", "incremental") or (
                    rank_threshold is not None and not 0 < rank_threshold <= 1
                ):
                    raise ValueError("invalid rank transfer mode or threshold")
                self.cache.rank_transfer = rank_transfer
                self.cache.rank_threshold = rank_threshold
                self.cache.rank_histogram = torch.zeros(101, dtype=torch.long, device=device)
                self.cache.rank_rows = [0, 0]
                self.cache.rank_compared_bytes = 0
                self.cache.compact_slot_numel = self.cache.expert_payloads.configure_rank_blocks()
            else:
                self.cache.compact_slot_numel = self.cache.expert_payloads.configure_compact()
        elif rank_transfer:
            raise ValueError("rank blocks require compact expert residency")
        self.cfg = self.model.cfg
        self.dtype = dtype
        self.sampler = Sampler()
        self.num_slots = self.cache.num_slots            # flat expert pool size (the cap↔KV knob)

        num_blocks = self._num_kv_blocks(gpu_memory_utilization, kv_mem_gib)
        if self.unified_pager:
            num_blocks = self._alloc_shared_arena(num_blocks)   # arena carves both pools; returns KV blocks
        else:
            self._alloc_kv_cache(num_blocks)
        self.num_kvcache_blocks = num_blocks
        # Empty-pool KV capacity, backed out from this one measured (num_slots, KV_blocks) point (DERIVED,
        # not hardcoded): kv_total = KV_blocks + blocks_per_expert · num_slots.  The controller uses it
        # with cost_model.kv_blocks_from to price any candidate num_slots on THIS device.
        self.blocks_per_expert = self.store.bytes_per_expert() / self._kv_block_bytes()
        self.kv_total_blocks = num_blocks + self.blocks_per_expert * self.num_slots
        Sequence.block_size = block_size
        # vanilla Scheduler builds its own BlockManager from config.num_kvcache_blocks
        self.scheduler = Scheduler(
            _Cfg(max_num_seqs, max_num_batched_tokens, block_size, num_blocks, eos=-1,
                 chunked_prefill=chunked_prefill,
                 long_prefill_token_threshold=long_prefill_token_threshold))
        if self.unified_pager:
            # per-cell allocator: any cell can flip KV<->expert, so shrink may return a HIGH physical block
            # id (an initially-expert cell).  Size the block manager to ALL C*blocks_per_cell physical blocks; free list
            # stays the initial KV cells (bottom, contiguous) -- the top expert-cell blocks are just not free.
            from nanovllm.engine.block_manager import Block
            block_manager = self.scheduler.block_manager
            total = self.allocator.C * self.allocator.blocks_per_cell
            block_manager.blocks += [Block(i) for i in range(len(block_manager.blocks), total)]
        print(f"[harness] expert pool={self.num_slots} slots (decode top-{self.cache.topk_per_layer}"
              f"/layer), KV pool={num_blocks} blocks "
              f"({num_blocks * self._kv_block_bytes() / (1 << 30):.1f} GiB); "
              f"kv_total(empty pool)≈{self.kv_total_blocks:.0f} blocks", flush=True)
        # CPU lane knobs: Stage A = pool only (min_ctx None); Stage B = the live lane.
        self.cpu_kv_pool = None
        self.cpu_lane = None
        self.cpu_lane_min_ctx = cpu_lane_min_ctx
        if cpu_kv_gib is not None and cpu_lane_min_ctx is None:
            from nanovllm.cpu import CPUKVPool
            self.cpu_kv_pool = CPUKVPool.for_gib(
                cpu_kv_gib, self.cfg["num_hidden_layers"], block_size,
                self.cfg["num_key_value_heads"], self.cfg["head_dim"], dtype=self.dtype)
            st = self.cpu_kv_pool.stats()
            print(f"[harness] CPU KV pool={st['num_blocks']} blocks ({st['gib']:.1f} GiB pinned, "
                  f"{st['block_mib']} MiB/block)", flush=True)
        if cpu_kv_gib is not None and cpu_lane_min_ctx is not None:
            assert not chunked_prefill, "cpu lane v1 needs chunked_prefill=False (exclusive steps)"
            from nanovllm.cpu.lane import CPULaneManager
            self.cpu_lane = CPULaneManager(self.cfg["num_hidden_layers"], self.cfg["num_key_value_heads"],
                                           self.cfg["head_dim"], self.cfg["num_attention_heads"],
                                           budget_gib=cpu_kv_gib, dtype=self.dtype, device=device)
            self.runtime.cpu_lane = self.cpu_lane
            print(f"[harness] CPU lane ON: budget={cpu_kv_gib:.1f} GiB, migrate seqs with "
                  f"prompt >= {cpu_lane_min_ctx} tokens", flush=True)

    # -- KV cache sizing + allocation --------------------------------------
    def _kv_block_bytes(self) -> int:
        config = self.cfg
        return (2 * config["num_hidden_layers"] * self.block_size
                * config["num_key_value_heads"] * config["head_dim"] * self.dtype.itemsize)

    def _num_kv_blocks(self, gpu_mem_util: float, kv_mem_gib: float | None) -> int:
        """KV block count: from an explicit kv_mem_gib, else from whatever HBM is left after weights
        and the expert cache (measured live, exactly like nano-vllm's ModelRunner)."""
        block_bytes = self._kv_block_bytes()
        if kv_mem_gib is not None:
            return max(1, int(kv_mem_gib * (1 << 30)) // block_bytes)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_bytes = total_bytes - free_bytes     # weights + expert cache already resident
        kv_budget_bytes = int(total_bytes * gpu_mem_util) - used_bytes
        assert kv_budget_bytes > 0, "no HBM left for KV; lower gpu_cache_experts or gpu_memory_utilization"
        return kv_budget_bytes // block_bytes

    def _alloc_kv_cache(self, num_blocks: int) -> None:
        config = self.cfg
        L, kvh, hd = config["num_hidden_layers"], config["num_key_value_heads"], config["head_dim"]
        if self.kv_block_contiguous:
            # block-first layout: a whole KV block (all layers, K&V) is CONTIGUOUS -> a block is a
            # movable super-cell for the unified pager.  k_cache/v_cache become STRIDED per-layer views
            # (block-dim stride = 2*L*block_size*kvh*hd); flash_attn + store_kvcache handle the stride.
            self.kv_cache = torch.empty(num_blocks, 2, L, self.block_size, kvh, hd,
                                        dtype=self.dtype, device=self.device)
            k_view = lambda lid: self.kv_cache[:, 0, lid]
            v_view = lambda lid: self.kv_cache[:, 1, lid]
        else:
            self.kv_cache = torch.empty(2, L, num_blocks, self.block_size, kvh, hd,
                                        dtype=self.dtype, device=self.device)
            k_view = lambda lid: self.kv_cache[0, lid]
            v_view = lambda lid: self.kv_cache[1, lid]
        self._wire_kv_layers(k_view, v_view)

    def _wire_kv_layers(self, k_view, v_view) -> None:
        self._kv_k_view, self._kv_v_view = k_view, v_view      # kept for CPU-lane migration
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = k_view(layer_id)
                module.v_cache = v_view(layer_id)
                module.layer_id = layer_id                     # the CPU lane's per-layer stores need it
                layer_id += 1
        assert layer_id == self.cfg["num_hidden_layers"], \
            f"wired {layer_id} kv layers, expected {self.cfg['num_hidden_layers']}"

    # -- unified pager: KV blocks & expert slots share ONE super-cell arena --------------------
    def _alloc_shared_arena(self, target_kv_blocks: int) -> int:
        """Carve ONE bf16 arena into super-cells shared by the KV cache (block-contiguous) and the
        expert pool (slot-contiguous).  The expert cache's weight pool is REBOUND to arena views (old
        pool freed first, so no transient double-alloc).  Returns the initial KV block capacity.
        Both pools are bf16 + cell-aligned, so the arena reshapes losslessly to a [C*3,block] KV view
        and a [C*8,slot] expert view that alias the same storage; the movable boundary (grow_cap) then
        flips FREE KV cells into expert slots with zero copy.  See super_cell.SuperCellAllocator."""
        cfg = self.cfg
        L, kvh, hd = cfg["num_hidden_layers"], cfg["num_key_value_heads"], cfg["head_dim"]
        H, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
        gu_numel = 2 * I * H                       # gate_up per slot
        slot_numel = gu_numel + H * I             # + down  == 3*I*H  (9 MiB bf16)
        compact = self.cache.compact_slot_numel
        if compact:
            slot_numel = compact
        block_numel = 2 * L * self.block_size * kvh * hd    # block-contiguous (24 MiB bf16)
        itemsize = self.dtype.itemsize
        geometry = dict(max_cell_bytes=0, padded_blocks_per_cell=3) if compact else {}
        alloc = SuperCellAllocator(num_cells=1, slot_bytes=slot_numel * itemsize,
                                   block_bytes=block_numel * itemsize, **geometry)
        slots_per_cell, blocks_per_cell = alloc.slots_per_cell, alloc.blocks_per_cell
        cell_numel = alloc.cell_bytes // itemsize
        expert_cells = alloc.cells_for_slots(self.num_slots)              # ceil(num_slots/8)
        if self.unified_total_cells is not None:
            C = self.unified_total_cells                                  # forced arena size (same-HBM comparison)
            kv_cells = C - expert_cells
            assert kv_cells >= 1, f"unified_total_cells={C} too small for {expert_cells} expert cells"
        else:
            kv_cells = max(1, target_kv_blocks // blocks_per_cell)                    # floor to whole cells
            C = expert_cells + kv_cells
        self.allocator = SuperCellAllocator(C, slot_numel * itemsize, block_numel * itemsize,
                                            expert_cells=expert_cells, **geometry)
        self._init_expert_cells = expert_cells       # 构造时的边界(min-cap 地板);批次/config 间重置到此
        self.allocator.check_invariants()

        # free the loader's self-owned expert pool BEFORE allocating the arena (no double-alloc peak)
        self.cache._gate_up = None; self.cache._down = None
        torch.cuda.empty_cache()
        self.kv_arena = torch.empty(C * cell_numel, dtype=self.dtype, device=self.device)
        # KV view: block b at b*block_numel ALWAYS (cell = bpc*block by construction) -> contiguous
        self.kv_cache = self.kv_arena.view(C * blocks_per_cell, 2, L, self.block_size, kvh, hd)
        self._wire_kv_layers(lambda lid: self.kv_cache[:, 0, lid], lambda lid: self.kv_cache[:, 1, lid])
        # expert view: [C, spc, ...] — slot p at cell p//spc, row p%spc (dense in cell; tail padding
        # at cell end in padded mode).  Uniform strides per dim; the cache indexes via divmod.
        if compact:
            gate_up = self.kv_arena.as_strided((C, slots_per_cell, compact),
                                                (cell_numel, slot_numel, 1))
            down = gate_up
        else:
            gate_up = self.kv_arena.as_strided((C, slots_per_cell, 2 * I, H), (cell_numel, slot_numel, H, 1))
            down = self.kv_arena.as_strided((C, slots_per_cell, H, I), (cell_numel, slot_numel, I, 1),
                                            gu_numel)
        self.cache.attach_external_pool(gate_up, down, list(self.allocator.expert_slot_ids()),
                                        slots_per_cell=slots_per_cell)
        self.num_slots = self.cache.num_slots            # view length (physical id space)
        print(f"[unified-pager] arena {C} cells×{cell_numel*itemsize>>20}MiB = {C*cell_numel*itemsize/(1<<30):.1f} GiB | "
              f"expert_cells={expert_cells} ({self.allocator.expert_slots} slots) | "
              f"kv_cells={kv_cells} ({self.allocator.kv_blocks} blocks)", flush=True)
        return self.allocator.kv_blocks

    def configure_mixed_residency(self, dense_cells: int, *, unified_lookup: bool = False):
        limit = self.allocator.expert_cells - int(not unified_lookup)
        if not self.cache.compact_slot_numel or not 0 < dense_cells <= limit:
            raise ValueError("mixed residency requires compact weights and both kinds of expert cells")
        self.dense_cells = set()
        self.mixed_trajectory = []
        self._mixed_steps = 0
        self._mixed_previous = (0, 0)
        for cell in self.allocator.expert_cell_list()[-dense_cells:]:
            self._make_dense_cell(cell)
        if unified_lookup:
            self.cache.ensure_compact_slots = self._ensure_compact_slots

    def _ensure_compact_slots(self):
        if self.cache.num_slots:
            return
        cell = max(self.dense_cells)
        torch.cuda.synchronize()
        self._remove_dense_cell(cell)
        self.cache.add_free_slots(self.allocator.cell_slots(cell))
        self.cache.topk_per_layer = (self.cache.num_slots if self.global_pool
                                    else max(1, self.cache.num_slots // self.cfg["num_hidden_layers"]))

    def _make_dense_cell(self, cell):
        cache = self.cache
        cache.remove_slots(self.allocator.cell_slots(cell))
        cfg = self.cfg
        h, i = cfg["hidden_size"], cfg["moe_intermediate_size"]
        cell_numel = self.allocator.cell_bytes // self.dtype.itemsize
        width = 3 * h * i
        count = cell_numel // width
        matrix = self.kv_arena.narrow(0, cell * cell_numel, count * width).view(count, width)
        cache.dense_free.extend((cell, row[:2*h*i].view(2*i, h), row[2*h*i:].view(h, i))
                                for row in matrix)
        self.dense_cells.add(cell)

    def _remove_dense_cell(self, cell):
        cache = self.cache
        cache.dense_free[:] = [slot for slot in cache.dense_free if slot[0] != cell]
        for key in [key for key, slot in cache.dense_residents.items() if slot[0] == cell]:
            del cache.dense_residents[key]
        self.dense_cells.remove(cell)

    def _rebalance_mixed(self):
        self._mixed_steps += 1
        cache = self.cache
        dense = len(self.dense_cells)
        compact = self.allocator.expert_cells - dense
        if self._mixed_steps % 8 == 0:
            previous_dense, previous_compact = self._mixed_previous
            current = cache.dense_protection_bytes, cache.compressed_payload_bytes
            self._mixed_previous = current
            dense_pressure = (current[0] - previous_dense) / max(dense, 1)
            compact_pressure = (current[1] - previous_compact) / max(compact, 1)
            if compact > 1 and dense_pressure > 1.25 * compact_pressure:
                cell = next((c for c in reversed(self.allocator.expert_cell_list())
                             if c not in self.dense_cells and not any(
                                 s in cache._pinned for s in self.allocator.cell_slots(c))), None)
                if cell is not None:
                    torch.cuda.synchronize()
                    self._make_dense_cell(cell)
            elif dense > 1 and compact_pressure > 1.25 * dense_pressure:
                cell = max(self.dense_cells)
                torch.cuda.synchronize()
                self._remove_dense_cell(cell)
                cache.add_free_slots(self.allocator.cell_slots(cell))
            cache.topk_per_layer = (cache.num_slots if self.global_pool
                                    else max(1, cache.num_slots // self.cfg["num_hidden_layers"]))
        row = (self._mixed_steps, len(self.dense_cells),
               self.allocator.expert_cells - len(self.dense_cells), self.allocator.kv_cells)
        self.mixed_trajectory.append(row)

    def grow_cap(self, n_cells: int = 1) -> "tuple[list[int], list[int]]":
        """Flip up to `n_cells` FREE KV super-cells (ANYWHERE -- per-cell state, not just the top) into
        expert slots.  A cell is eligible iff its physical KV blocks are all currently free; picks any
        such cells -> no fragmentation (long seqs pinning the top no longer block us).  Metadata-only
        (zero copy).  Returns (new_expert_slot_ids, freed_kv_block_ids) -- may be fewer than n_cells."""
        assert self.allocator is not None, "grow_cap requires unified_pager=True"
        _t0 = time.perf_counter()
        allocator = self.allocator
        block_manager = self.scheduler.block_manager
        free = set(block_manager.free_block_ids)
        # scan from HIGH cells: min-heap allocation packs occupancy in low ids, so high cells go fully empty
        picked = [c for c in reversed(allocator.kv_cell_list()) if all(b in free for b in allocator.cell_blocks(c))][:n_cells]
        new_slots, freed_blocks = [], []
        for c in picked:
            slots, blocks = allocator.to_expert(c)
            for b in blocks:
                block_manager.free_block_ids.remove(b)                         # no longer allocatable as KV
                blk = block_manager.blocks[b]
                if blk.hash != -1:
                    block_manager.hash_to_block_id.pop(blk.hash, None); blk.hash = -1; blk.token_ids = []
            new_slots += slots; freed_blocks += blocks
        if picked:
            heapq.heapify(block_manager.free_block_ids)                    # removed arbitrary ids -> restore heap
        self.num_kvcache_blocks = allocator.kv_blocks
        self.cache.add_free_slots(new_slots)
        self._cap_peak_cells = max(self._cap_peak_cells, allocator.expert_cells)   # 真实 cap 峰值
        self._switch_ms += (time.perf_counter() - _t0) * 1000       # 动态切换延迟
        return new_slots, freed_blocks

    def shrink_cap(self, n_cells: int = 1) -> "tuple[list[int], list[int]]":
        """Flip up to `n_cells` EXPERT super-cells (whose slots are not pinned) back to KV.  Evicts the
        reclaimed expert slots (reloadable cache -> lossless), returns their bytes to the KV pool, lowers
        topk to match.  Per-cell -> picks any evictable expert cell.  Metadata-only (zero copy).
        Returns (removed_expert_slot_ids, new_kv_block_ids)."""
        assert self.allocator is not None, "shrink_cap requires unified_pager=True"
        _t0 = time.perf_counter()
        allocator = self.allocator
        block_manager = self.scheduler.block_manager
        pinned = self.cache._pinned
        picked = [c for c in allocator.expert_cell_list()
                  if not any(s in pinned for s in allocator.cell_slots(c))
                  and not (hasattr(self.cache, "ensure_compact_slots") and
                           c in self.dense_cells and len(self.dense_cells) == 1)
                  and (c in getattr(self, "dense_cells", ()) or
                       self.cache.num_slots > allocator.slots_per_cell or
                       not hasattr(self, "dense_cells"))][:n_cells]
        removed_slots, new_blocks = [], []
        for c in picked:
            slots, blocks = allocator.to_kv(c)
            if c in getattr(self, "dense_cells", ()):
                torch.cuda.synchronize()
                self._remove_dense_cell(c)
            else:
                self.cache.remove_slots(slots)         # evict residents + delist (reloadable cache)
            for b in blocks:
                blk = block_manager.blocks[b]
                blk.ref_count = 0; blk.hash = -1; blk.token_ids = []
                block_manager.free_block_ids.append(b)            # back into the KV pool
            removed_slots += slots; new_blocks += blocks
        if picked:
            heapq.heapify(block_manager.free_block_ids)                    # appended arbitrary ids -> restore heap
        self.num_kvcache_blocks = allocator.kv_blocks
        L = self.cfg["num_hidden_layers"]
        self.cache.topk_per_layer = (self.cache.num_slots if self.global_pool
                                     else max(1, allocator.expert_slots // L))
        self._switch_ms += (time.perf_counter() - _t0) * 1000       # 动态切换延迟
        return removed_slots, new_blocks

    # -- E2E 细粒度时间拆分 -----------------------------------------------------------------
    def enable_breakdown(self) -> None:
        """开启逐步 GPU 分段计时:每步把 forward 拆成 attention / expert_compute / miss_fetch /
        prefetch_sync / other,按 prefill|decode|mixed 分桶累加;grow/shrink 的切换延迟单独计。"""
        self.breakdown = True
        self._time_model = True                 # CUDA event 计时整步 model forward
        self.runtime.time_segments = True       # 打开 MoE 段 + attention 段
        self._switch_ms = 0.0
        keys = ("forward", "attention", "cpu_attention", "expert_compute", "miss_fetch", "prefetch_sync", "other")
        self._bd = {ph: {"steps": 0, **{k: 0.0 for k in keys}} for ph in ("prefill", "decode", "mixed")}

    def _accum_breakdown(self, is_prefill) -> None:
        torch.cuda.synchronize()
        segs = self.runtime.flush_segments()    # {attention, expert_compute, miss_fetch, prefetch_sync}
        fwd = 0.0
        ev = getattr(self, "_model_events", None)
        if ev is not None:
            fwd = ev[0].elapsed_time(ev[1])
        ph = "mixed" if is_prefill is None else ("prefill" if is_prefill else "decode")
        b = self._bd[ph]; b["steps"] += 1; b["forward"] += fwd
        seg_keys = ("attention", "cpu_attention", "expert_compute", "miss_fetch", "prefetch_sync")
        for k in seg_keys:
            b[k] += segs.get(k, 0.0)
        mask = segs.get("protection_mask_sync", 0.0)
        for name in ("protection_mask_sync", "protected_weight_acquire",
                     "row_gather", "dense_mlp", "compact_mlp", "row_merge"):
            b[name] = b.get(name, 0.0) + segs.get(name, 0.0)
        b["other"] += max(0.0, fwd - mask - sum(segs.get(k, 0.0) for k in seg_keys))

    # ==================== cyclic mini-batch 流水线 ====================
    # 一个周期: prefill 打满 KV 聚一个 wave -> decode(边 decode 边把完成 seq 释放的 KV 变 expert
    # cache 提命中) -> 本 wave 完成 reprefill_frac 的 batch 后 shrink 回 min-cap,重新 prefill。
    # 三个方法: enable_cyclic(开启) / _cyclic_control(相位状态机) / _auto_grow_decode(decode 内 grow)。
    def enable_cyclic(self, reprefill_frac: float = 0.4, kv_reserve_blocks: int = 0) -> None:
        """开启 cyclic 流水线。引擎须从 min-cap 起步(= streaming 地板,构造时的 expert_cells)。
        reprefill_frac: decode 完成本 wave 这个比例的 batch 后,shrink 回 min-cap 重新 prefill。
        kv_reserve_blocks: grow 时额外预留的 KV blocks(留 buffer 给未来到达的 prefill,降 TTFT 代价)。"""
        assert self.allocator is not None, "enable_cyclic requires unified_pager=True"
        self.cyclic_on = True
        self.scheduler.cyclic_on = True
        self.auto_grow_on = True                              # decode 相位: 释放的 KV -> expert cache
        self.target_expert_cells = self.allocator.C          # 无人为上限(实际由 running KV 需求封顶)
        self.cyclic_min_cells = self.allocator.expert_cells  # 起步 cap = streaming 地板
        self.cyclic_reprefill_frac = reprefill_frac
        self.cyclic_kv_reserve = kv_reserve_blocks
        self.cyclic_phase = "prefill"
        self.scheduler.cyclic_prefill_allowed = True
        self.cyclic_wave_peak = 0
        self._cap_peak_cells = self.allocator.expert_cells

    def _cyclic_control(self, is_prefill, t_rel: float = 0.0) -> None:
        """每步后运行的相位状态机(grow 本身由 _auto_grow_decode 在 decode 步做)。
        prefill: wave 聚齐(有 running 且 prefill 已填满/waiting 清空) -> 切 decode。
        decode:  本 wave 完成 reprefill_frac 的 batch 且仍有活干 -> shrink 回 min-cap -> 切 prefill。"""
        sch = self.scheduler
        running, waiting = len(sch.running), len(sch.waiting)
        if self.cyclic_phase == "prefill":
            if running > 0 and (is_prefill is False or waiting == 0):
                self.cyclic_phase = "decode"                 # wave 聚齐,KV 打满 -> decode
                self.cyclic_wave_peak = running
                sch.cyclic_prefill_allowed = False
                self.cyclic_events.append((t_rel, "decode", self.allocator.expert_cells, running))
        else:  # decode
            done_frac = (self.cyclic_wave_peak - running) / max(1, self.cyclic_wave_peak)
            if waiting > 0 and done_frac >= self.cyclic_reprefill_frac:
                self.cache.unpin_all()                       # shrink 会 evict expert(步间安全)
                n = self.allocator.expert_cells - self.cyclic_min_cells
                if n > 0:
                    self.shrink_cap(n)                       # expert -> KV,给新 prefill wave 腾满 KV
                self.cyclic_phase = "prefill"
                sch.cyclic_prefill_allowed = True
                self.cyclic_events.append((t_rel, "prefill", self.allocator.expert_cells, running))

    def _auto_grow_decode(self) -> int:
        """decode 步后: 把已完成 seq 释放的空闲 KV super-cell 翻成 expert slot 提命中,同时给每个
        running seq 保留其完整剩余 KV 需求(不抢正在用的 KV -> 不触发抢占抖动)。同步 bump
        topk_per_layer(每层驻留预算随 cap 涨)。metadata-only 零拷贝。返回本步 grow 的 cell 数。"""
        allocator = self.allocator
        if not self.auto_grow_on or allocator.expert_cells >= self.target_expert_cells:
            return 0
        block_manager = self.scheduler.block_manager
        blocks_per_cell, block_size = allocator.blocks_per_cell, self.block_size
        # 保留每个 running seq 的全部剩余 block 需求(它还会边生成边占 KV);只有 FINISHED seq 释放的 KV
        # 才是真正可回收的。max_tokens 是长度上界 -> 保守,永不过度 grow。
        headroom = sum(max(0, (s.num_prompt_tokens + s.max_tokens + block_size - 1) // block_size - len(s.block_table))
                       for s in self.scheduler.running if not s.cpu_lane)
        n = min(self.target_expert_cells - allocator.expert_cells,
                max(0, len(block_manager.free_block_ids) - headroom - self.cyclic_kv_reserve) // blocks_per_cell)
        if n <= 0:
            return 0
        grown, _ = self.grow_cap(n)                          # 翻任意空闲 cell(可能拿到更少)
        got = len(grown) // allocator.slots_per_cell
        if got:
            L = self.cfg["num_hidden_layers"]
            self.cache.topk_per_layer = (self.cache.num_slots if self.global_pool
                                         else min(self.cache.num_slots // L, allocator.expert_slots // L))
            self._cap_peak_cells = max(self._cap_peak_cells, allocator.expert_cells)
        return got

    # ==================== ONLINE 连续双向自适应(变负载) ====================
    # 无 wave 相位: prefill 走 vanilla scheduler(随到随进,低 TTFT),每步按 free KV 水位调 cap↔KV 边界。
    def enable_adaptive(self, buffer_blocks: int = 12) -> None:
        """开启连续双向自适应。引擎从 min-cap 起步(shrink 地板=构造时 expert_cells)。每步:
        free KV < headroom+buffer -> shrink(KV 让给 admission 保 batch); free KV 富余且无 waiting -> grow(提 hit)。
        ±1 cell/步带滞后带防震荡。适配 rate 流(cyclic 的 wave gate 会挡新请求 prefill 抬 TTFT)。"""
        assert self.allocator is not None, "enable_adaptive requires unified_pager=True"
        self.adaptive_on = True
        self.adaptive_min_cells = self.allocator.expert_cells
        self.adaptive_buffer = buffer_blocks
        self._cap_peak_cells = self.allocator.expert_cells

    def _adaptive_control(self) -> None:
        allocator = self.allocator
        block_manager = self.scheduler.block_manager
        blocks_per_cell, block_size = allocator.blocks_per_cell, self.block_size
        free = len(block_manager.free_block_ids)
        # running 未来还要用的 KV(不能动); low = 这之上再留 buffer 给 admission
        headroom = sum(max(0, (s.num_prompt_tokens + s.max_tokens + block_size - 1) // block_size - len(s.block_table))
                       for s in self.scheduler.running if not s.cpu_lane)   # cpu-lane seqs用 0 GPU KV
        low = headroom + self.adaptive_buffer
        high = low + 3 * blocks_per_cell                     # 滞后带防震荡
        if free < low and allocator.expert_cells > self.adaptive_min_cells:
            self.cache.unpin_all()
            self.shrink_cap(1)                               # KV 紧 -> expert 让位给 admission(保 batch/prefill)
        elif free > high and not self.scheduler.waiting:
            # not waiting 是对的:深过载时 free 水位只在波间瞬时冲高,此时 grow 会在下一个 prefill
            # 波被迫立刻 shrink 回来(thrash)。曾尝试去掉该闸门(F3),adaptive 反而 962→1015。
            # K 实验 hit 不动的真因是池满、无 free KV 可 grow,不是这个闸门。
            grown, _ = self.grow_cap(1)                      # KV 闲 -> 变 expert 提命中
            if grown:
                L = self.cfg["num_hidden_layers"]
                self.cache.topk_per_layer = (self.cache.num_slots if self.global_pool
                                             else min(self.cache.num_slots // L, allocator.expert_slots // L))
                self._cap_peak_cells = max(self._cap_peak_cells, allocator.expert_cells)

    # -- CPU lane: migration + lifecycle hooks -------------------------------
    def _cpu_lane_step_hooks(self, seqs: "list[Sequence]") -> None:
        """Per-step (after postprocess): migrate just-prefilled long seqs to the CPU lane; free
        the stores of finished CPU-lane seqs.  Migration = D2H the seq's GPU KV blocks into a
        pinned contiguous store, then deallocate its GPU blocks (the unified pager / adaptive
        controller can then flip those cells to expert slots)."""
        lane = self.cpu_lane
        for seq in seqs:
            if seq.cpu_lane:
                if seq.is_finished:
                    lane.free_seq(seq.seq_id)
                continue
            if seq.status != SequenceStatus.RUNNING or seq.num_cached_tokens != seq.num_prompt_tokens:
                continue                                   # mid-prefill, or already decoding
            # exactly-once point: num_cached == num_prompt happens right after the prefill step
            # (next decode step it is prompt+1).  Migrate the seq's prompt KV host-side now.
            if seq.num_prompt_tokens < self.cpu_lane_min_ctx:
                continue
            ctx_cap = -(-(seq.num_prompt_tokens + seq.max_tokens + 1) // self.block_size) \
                * self.block_size
            if not lane.can_host(ctx_cap):
                continue                                   # budget exhausted: stay on GPU
            L = self.cfg["num_hidden_layers"]
            lane.migrate(seq.seq_id,
                         [self._kv_k_view(l) for l in range(L)],
                         [self._kv_v_view(l) for l in range(L)],
                         list(seq.block_table), seq.num_prompt_tokens, ctx_cap)
            self.scheduler.block_manager.deallocate(seq)
            seq.num_cached_tokens = seq.num_tokens       # deallocate zeroes the cursor; restore it
            seq.cpu_lane = True

    # -- per-step tensor prep (mirrors ModelRunner.prepare_{prefill,decode}) ---
    def _prepare_prefill(self, seqs: "list[Sequence]") -> "tuple[torch.Tensor, torch.Tensor]":
        input_ids, positions = [], []
        cu_seqlens_q, cu_seqlens_k = [0], [0]
        max_seqlen_q = max_seqlen_k = 0
        slot_mapping = []
        for seq in seqs:
            num_new_tokens = seq.num_scheduled_tokens
            input_ids.extend(seq[seq.num_cached_tokens:seq.num_cached_tokens + num_new_tokens])
            positions.extend(range(seq.num_cached_tokens, seq.num_cached_tokens + num_new_tokens))
            cu_seqlens_q.append(cu_seqlens_q[-1] + num_new_tokens)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seq.num_cached_tokens + num_new_tokens)
            max_seqlen_q = max(max_seqlen_q, num_new_tokens)
            max_seqlen_k = max(max_seqlen_k, seq.num_cached_tokens + num_new_tokens)
            for pos in range(seq.num_cached_tokens, seq.num_cached_tokens + num_new_tokens):
                slot_mapping.append(seq.block_table[pos // self.block_size] * self.block_size
                                    + pos % self.block_size)
        # When ANY seq has cached KV (prefix-cache hit OR chunked continuation), cu_seqlens_k spans
        # more than the just-computed k rows, so attention MUST read the cached KV from the paged
        # cache via block_tables (see model_runner.prepare_prefill).  Without this, a prefill step
        # with num_cached_tokens>0 reads out-of-bounds / garbage KV.
        block_tables = (self._block_tables(seqs)
                        if cu_seqlens_k[-1] > cu_seqlens_q[-1] else None)
        set_context(True,
                    self._cuda(cu_seqlens_q, torch.int32), self._cuda(cu_seqlens_k, torch.int32),
                    max_seqlen_q, max_seqlen_k,
                    self._cuda(slot_mapping, torch.int32), None, block_tables)
        return self._cuda(input_ids, torch.int64), self._cuda(positions, torch.int64)

    def _prepare_decode(self, seqs: "list[Sequence]") -> "tuple[torch.Tensor, torch.Tensor]":
        input_ids, positions, slot_mapping, context_lens = [], [], [], []
        cpu_rows, cpu_seq_ids = [], []
        gpu_seqs = []
        for i, seq in enumerate(seqs):
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            if seq.cpu_lane:
                # CPU lane: no GPU KV store (slot -1 = store_kvcache skips), attention runs
                # host-side; GPU-side block_tables/context_lens cover only GPU rows.
                cpu_rows.append(i)
                cpu_seq_ids.append(seq.seq_id)
                slot_mapping.append(-1)
            else:
                context_lens.append(len(seq))
                slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
                gpu_seqs.append(seq)
        block_tables = self._block_tables(gpu_seqs) if gpu_seqs else None
        set_context(False, slot_mapping=self._cuda(slot_mapping, torch.int32),
                    context_lens=self._cuda(context_lens, torch.int32) if gpu_seqs else None,
                    block_tables=block_tables,
                    cpu_rows=cpu_rows or None, cpu_seq_ids=cpu_seq_ids or None)
        return self._cuda(input_ids, torch.int64), self._cuda(positions, torch.int64)

    def _prepare_mixed(self, seqs: "list[Sequence]") -> "tuple[torch.Tensor, torch.Tensor]":
        """Chunked prefill: build ONE batch mixing prefill chunks and decode tokens.  Same per-seq
        (num_cached, num_scheduled) formula as prefill -- a decode seq is just num_scheduled=1 with
        num_cached=num_tokens-1 (input = its last token).  Always carries block_tables so the varlen
        attention reads each seq's full KV (cached+new) from the paged cache."""
        input_ids, positions = [], []
        cu_seqlens_q, cu_seqlens_k = [0], [0]
        max_seqlen_q = max_seqlen_k = 0
        slot_mapping = []
        for seq in seqs:
            num_new = seq.num_scheduled_tokens
            cached = seq.num_cached_tokens
            input_ids.extend(seq[cached:cached + num_new])
            positions.extend(range(cached, cached + num_new))
            cu_seqlens_q.append(cu_seqlens_q[-1] + num_new)
            cu_seqlens_k.append(cu_seqlens_k[-1] + cached + num_new)
            max_seqlen_q = max(max_seqlen_q, num_new)
            max_seqlen_k = max(max_seqlen_k, cached + num_new)
            for pos in range(cached, cached + num_new):
                slot_mapping.append(seq.block_table[pos // self.block_size] * self.block_size
                                    + pos % self.block_size)
        # is_prefill=True keeps the MoE phase-aware path in its prefill (streaming) policy for mixed
        # steps (initial policy; per-token P/D expert-cache coexistence is future work -- three-way).
        set_context(True,
                    self._cuda(cu_seqlens_q, torch.int32), self._cuda(cu_seqlens_k, torch.int32),
                    max_seqlen_q, max_seqlen_k,
                    self._cuda(slot_mapping, torch.int32), None, self._block_tables(seqs), mixed=True)
        return self._cuda(input_ids, torch.int64), self._cuda(positions, torch.int64)

    def _block_tables(self, seqs: "list[Sequence]") -> "torch.Tensor":
        max_len = max(len(seq.block_table) for seq in seqs)
        rows = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        return self._cuda(rows, torch.int32)

    def _cuda(self, data, dtype: torch.dtype) -> "torch.Tensor":
        return torch.tensor(data, dtype=dtype, pin_memory=True).to(self.device, non_blocking=True)

    # -- one engine step ---------------------------------------------------
    @torch.inference_mode()
    def _step(self) -> "tuple[list[Sequence], bool | None, int, int]":
        seqs, is_prefill = self.scheduler.schedule()   # is_prefill=None -> mixed (chunked prefill) step
        num_tokens = sum(s.num_scheduled_tokens for s in seqs)   # before postprocess resets it to 0
        if is_prefill is None:                          # mixed
            input_ids, positions = self._prepare_mixed(seqs)
        else:
            input_ids, positions = (self._prepare_prefill(seqs) if is_prefill
                                    else self._prepare_decode(seqs))
        if getattr(self, "_time_model", False):      # diagnostic: GPU-time the whole model forward
            start_event = torch.cuda.Event(enable_timing=True); start_event.record()
            hidden = self.model(input_ids, positions)
            end_event = torch.cuda.Event(enable_timing=True); end_event.record()
            self._model_events = (start_event, end_event)
        else:
            hidden = self.model(input_ids, positions)
        if is_prefill is not False:                  # prefill (True) OR mixed (None): one output per seq
            # each sequence's LAST query token yields its next token; slice so lm_head is
            # [num_seqs, vocab] not [total_tokens, vocab] -- avoids a huge matmul/OOM AND correctly
            # pairs one output token per sequence (cu_seqlens_q[i+1]-1 = seq i's last query token).
            hidden = hidden[get_context().cu_seqlens_q[1:] - 1]
        logits = self.model.compute_logits(hidden)
        token_ids = logits.argmax(dim=-1).tolist()
        reset_context()
        before = [seq.num_completion_tokens for seq in seqs]     # snapshot to count real output tokens
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        if self.cpu_lane is not None:
            self._cpu_lane_step_hooks(seqs)
        # tokens actually emitted this step: decode seqs + seqs that just COMPLETED prefill; a
        # partial-prefill chunk emits nothing.  (For exclusive decode this equals len(seqs).)
        produced = sum(seq.num_completion_tokens > b for seq, b in zip(seqs, before))
        if self.breakdown:
            self._accum_breakdown(is_prefill)
        return seqs, is_prefill, num_tokens, produced

    # -- load sampling ------------------------------------------------------
    def _sample_load(self, max_tokens: int) -> "tuple[float, float]":
        """Snapshot of KV-cache pressure right now:
          kv_util     = blocks currently in use / total blocks   (always <= 1)
          demand_util = blocks ALL live requests (running + waiting) would need if batched together
                        / total blocks, using each request's FULL prompt+gen budget (can exceed 1).
        The gap between the two is the backlog the scheduler is waving/queuing."""
        block_manager = self.scheduler.block_manager
        total_blocks = len(block_manager.blocks)
        kv_util = len(block_manager.used_block_ids) / total_blocks
        demand_blocks = 0
        for seq in list(self.scheduler.running) + list(self.scheduler.waiting):
            if seq.cpu_lane:
                continue                               # cpu-lane seqs consume no GPU KV
            demand_blocks += -(-(seq.num_prompt_tokens + max_tokens) // self.block_size)  # ceil(full budget)
        return kv_util, demand_blocks / total_blocks

    # -- run a batch, return per-request timings + system throughput -------
    def run_batch(self, prompts: "list[list[int]]", max_tokens: int, measure_coverage: bool = False,
                  sample_interval: float = 1.0, rate: float | None = None, seed: int = 0,
                  step_log: bool = False, rate_schedule: "list[tuple[float, float]] | None" = None,
                  on_step=None, controller=None, gen_lengths: "list[int] | None" = None,
                  arrival_offsets_s: "list[float] | None" = None) -> dict:
        """Submit prompts and drive to completion, returning timings + a load timeseries.

        `rate` (requests/s) makes arrivals a Poisson process (exponential inter-arrival times); a
        request is admitted to the scheduler only once its arrival time is reached, so the load
        (demand vs KV utilization) rises and falls like a real online serving stream.  rate=None
        keeps the offline burst mode (all requests at t=0).  TTFT is measured from each request's
        OWN arrival time.  Phase throughput is system-level (decode tokens / decode-step wall time).

        `rate_schedule` = sorted [(t_break_s, rate), ...] drives a NON-homogeneous Poisson stream (the
        rate active at each arrival time), so load fluctuates within one run (for the online controller).
        `on_step(step_row, t_rel)` is called after every engine step with the live telemetry row (the
        controller's input); it fires regardless of step_log.
        """
        import math
        import random
        from nanovllm.sampling_params import SamplingParams
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        first_tok, finish, submit, completions = {}, {}, {}, {}
        prefill_start = {}                              # seq -> time it FIRST entered a prefill step
        self.cache.swap_ins = 0
        if hasattr(self, "dense_cells"):
            dense_previous, compact_previous = self._mixed_previous
            self._mixed_previous = dense_previous, compact_previous - self.cache.compressed_payload_bytes
        self.cache.compressed_payload_bytes = 0
        self.store.reset_stats()
        coverage = self.runtime.coverage = [] if measure_coverage else None
        prefill_s = decode_s = mixed_s = 0.0
        decode_tokens = 0
        load = {"t": [], "kv_util": [], "demand_util": []}   # load timeseries (sampled by wall time)
        steps = [] if step_log else None                     # per-step trace for cost-model fitting
        self.runtime.needed_total = 0
        self.runtime.hit_total = 0

        # arrival schedule (relative to t0): burst (all 0), homogeneous Poisson (rate), or a
        # piecewise-rate NON-homogeneous Poisson stream (rate_schedule) so load fluctuates in one run.
        rng = random.Random(seed)
        arrivals, clock = [], 0.0
        def _rate_at(t: float) -> float:
            active_rate = rate_schedule[0][1]
            for break_time, scheduled_rate in rate_schedule:
                if t >= break_time:
                    active_rate = scheduled_rate
            return active_rate
        for _ in prompts:
            arrivals.append(clock)
            if rate_schedule:
                active_rate = _rate_at(clock)
                clock += rng.expovariate(active_rate) if active_rate > 0 else 1e9
            elif rate:
                clock += rng.expovariate(rate)          # exponential inter-arrival (Poisson process)
        if arrival_offsets_s is not None:
            if (rate is not None or rate_schedule is not None
                    or len(arrival_offsets_s) != len(prompts)
                    or any(not math.isfinite(t) or t < 0 for t in arrival_offsets_s)
                    or list(arrival_offsets_s) != sorted(arrival_offsets_s)):
                raise ValueError("supply one sorted, finite, nonnegative arrival offset per prompt")
            arrivals = arrival_offsets_s
        from collections import deque
        pending = deque(zip(arrivals, prompts, range(len(prompts))))

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        def admit_due(now: float) -> None:              # add every request whose arrival has passed
            while pending and pending[0][0] <= now - start_time:
                _, token_ids, idx = pending.popleft()
                # HETEROGENEOUS output lengths: per-request max_tokens when gen_lengths is given, else the
                # shared homogeneous `params` (default -> byte-identical to the original homogeneous path).
                seq_params = (params if gen_lengths is None
                              else SamplingParams(max_tokens=int(gen_lengths[idx]), ignore_eos=True))
                seq = Sequence(list(token_ids), seq_params)
                submit[seq.seq_id] = now if arrival_offsets_s is None else start_time + arrivals[idx]
                self.scheduler.add(seq)

        admit_due(start_time)                           # t=0 arrivals (all of them in burst mode)
        next_sample = start_time
        while pending or not self.scheduler.is_finished():
            if pending and self.scheduler.is_finished():
                time.sleep(max(0.0, pending[0][0] - (time.perf_counter() - start_time)))  # idle until next arrival
                admit_due(time.perf_counter())
                continue
            swaps_before = self.cache.swap_ins
            needed_before = self.runtime.needed_total
            hits_before = self.runtime.hit_total
            t_step = time.perf_counter()
            seqs, is_prefill, num_tokens, produced = self._step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            if is_prefill is None:                    # mixed (chunked prefill) step: decode + prefill chunk
                mixed_s += now - t_step
                decode_tokens += produced             # only seqs that emitted a token (not partial chunks)
            elif is_prefill:
                prefill_s += now - t_step
            else:
                decode_s += now - t_step
                decode_tokens += produced             # == len(seqs) for an exclusive decode step
            if steps is not None or on_step is not None or controller is not None:
                block_manager = self.scheduler.block_manager  # per-step telemetry row (trace + controller)
                row = {
                    "phase": "mixed" if is_prefill is None else ("prefill" if is_prefill else "decode"),
                    "batch": len(seqs),                # concurrent seqs this step (= B for decode)
                    "tokens": num_tokens,              # rows through the MoE this step (= W)
                    "step_s": now - t_step,            # wall time for this step (post-sync)
                    "swaps": self.cache.swap_ins - swaps_before,        # expert loads this step (PCIe)
                    "needed": self.runtime.needed_total - needed_before,  # sum over layers of experts needed
                    "hits": self.runtime.hit_total - hits_before,       # experts resident when needed (true hit)
                    "kv_used": len(block_manager.used_block_ids),  # KV blocks in use right after the step
                    "running": len(self.scheduler.running),
                    "waiting": len(self.scheduler.waiting),
                }
                if steps is not None:
                    steps.append(row)
                if on_step is not None:
                    on_step(row, now - start_time)     # user telemetry hook
                if controller is not None:
                    controller.observe(row, now - start_time)  # feed the built-in online controller
            for seq in seqs:
                # a seq's first appearance is always a prefill (True) or mixed prefill-chunk (None)
                # step, never an exclusive decode -- record its prefill start for TTFT decomposition.
                if is_prefill is not False and seq.seq_id not in prefill_start:
                    prefill_start[seq.seq_id] = t_step   # admission → prefill start (TTFT decomposition)
                # first token = when the request produces its first completion token — that is at
                # PREFILL COMPLETION (the prefill step's postprocess appends it), NOT the first decode
                # step (which is token #2).  Keying on num_completion_tokens fixes the +1-token TTFT
                # bias AND captures max_tokens=1 / prefill-only requests that never reach a decode step.
                if seq.seq_id not in first_tok and seq.num_completion_tokens >= 1:
                    first_tok[seq.seq_id] = now
                    if controller is not None and hasattr(controller, "observe_request") \
                            and seq.seq_id in prefill_start:
                        controller.observe_request(prefill_start[seq.seq_id] - submit[seq.seq_id],
                                                   now - prefill_start[seq.seq_id])
                if seq.is_finished:
                    finish[seq.seq_id] = now
                    completions[seq.seq_id] = list(seq.completion_token_ids)
            if self.auto_grow_on and is_prefill is False:
                self._auto_grow_decode()               # decode 中途: 已释放的 KV -> expert cache 提命中
            if self.cyclic_on:
                self._cyclic_control(is_prefill, now - start_time)   # 相位状态机 prefill<->decode
            if self.adaptive_on:
                self._adaptive_control()                             # 连续双向自适应(每步按 KV 水位调边界)
                if hasattr(self, "dense_cells"):
                    self._rebalance_mixed()
            admit_due(now)                             # bring in any newly-arrived requests
            if now >= next_sample:                     # sample load ~every sample_interval seconds
                kv_util, demand_util = self._sample_load(max_tokens)
                load["t"].append(now - start_time)
                load["kv_util"].append(kv_util)
                load["demand_util"].append(demand_util)
                next_sample = now + sample_interval

        self.runtime.coverage = None
        ttft = {seq_id: first_tok[seq_id] - submit[seq_id] for seq_id in first_tok}
        # TTFT decomposition: queue_delay (arrival→prefill start) + prefill_time (prefill start→first tok)
        queue_delay = {seq_id: prefill_start[seq_id] - submit[seq_id]
                       for seq_id in first_tok if seq_id in prefill_start}
        prefill_time = {seq_id: first_tok[seq_id] - prefill_start[seq_id]
                        for seq_id in first_tok if seq_id in prefill_start}
        makespan = max(finish.values()) - start_time if finish else 0.0
        jct = {seq_id: finish[seq_id] - submit[seq_id] for seq_id in finish}   # per-request completion time
        return {
            "ttft": ttft, "jct": jct, "completions": completions,
            "prefill_s": prefill_s, "decode_s": decode_s, "mixed_s": mixed_s,
            # decode throughput: exclusive steps put decode wall in decode_s; chunked puts it in
            # mixed_s (decode tokens are emitted inside mixed steps).  Use whichever carried the tokens.
            "decode_tp": decode_tokens / (decode_s + mixed_s) if (decode_s + mixed_s) > 0 else 0.0,
            "e2e_tp": decode_tokens / makespan if makespan > 0 else 0.0,      # end-to-end tokens/s
            "swaps": self.cache.swap_ins, "disk_misses": self.store.disk_misses,
            "expert_payload_bytes": (self.cache.compressed_payload_bytes
                                     if self.cache.expert_payloads is not None
                                     else self.cache.swap_ins * self.store.bytes_per_expert()),
            "makespan": makespan,
            "num_blocks": self.num_kvcache_blocks,
            "coverage": (sum(coverage) / len(coverage)) if coverage else None,
            "load": load,
            "steps": steps,
            "triggers": controller.triggers if controller is not None else None,   # cap-change 契机 points
            "queue_delay": queue_delay, "prefill_time": prefill_time,  # TTFT decomposition (per request)
        }
