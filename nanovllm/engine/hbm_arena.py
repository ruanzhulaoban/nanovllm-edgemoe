"""KV allocation and expert cell ownership for OffloadEngine."""
import heapq
import time

import torch

from nanovllm.engine.super_cell import SuperCellAllocator


class HBMArenaMixin:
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
