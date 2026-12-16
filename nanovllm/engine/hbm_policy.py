"""Cyclic and adaptive policies use the same grow/shrink operations."""


class HBMPolicyMixin:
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
            # Avoid growing between waves while requests are queued.
            grown, _ = self.grow_cap(1)                      # KV 闲 -> 变 expert 提命中
            if grown:
                L = self.cfg["num_hidden_layers"]
                self.cache.topk_per_layer = (self.cache.num_slots if self.global_pool
                                             else min(self.cache.num_slots // L, allocator.expert_slots // L))
