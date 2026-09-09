"""CPULaneManager -- the Stage-B CPU attention lane, engine-facing.

Owns the lane state: a byte budget (`cpu_kv_gib`, charged per migrated sequence's contiguous
KV store), per-seq ContiguousSeqKV stores, migration (prefill-completed seq's GPU KV -> pinned
contiguous host store, one D2H per layer), and the per-layer decode attention call for CPU rows.

Design recap (docs/cpu_lane.md):
  * prefill stays on GPU; when a long-ctx seq finishes prefill, its KV is migrated host-side and
    its GPU blocks are freed (the unified pager can then flip them to expert slots);
  * during decode the seq stays IN the batch for everything except the attention core (norms,
    QKV/O projections, MoE experts all run on GPU with the batch); per layer its q/k/v rows are
    D2H'd (a few KB), attention runs on CPU (AMX), and the output row is H2D'd back before o_proj;
  * migration is the controller's knob: `min_ctx` (only long ctx pays) and `budget` (cpu_kv_gib).

v1 is synchronous (CPU attention on the critical path; ~0.35 ms/layer/seq @4k -- ~1% of the
fetch-bound decode step).  Overlap (side thread + layer pipelining) is a later optimization.
"""
from __future__ import annotations

import torch

from nanovllm.cpu.attention import CPUDecodeAttention, ContiguousSeqKV


class CPULaneManager:
    """Budget + stores + migration + per-layer attention for CPU-lane sequences."""

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, num_q_heads: int,
                 budget_gib: float, dtype: torch.dtype = torch.bfloat16, num_threads: int = 16,
                 device: str = "cuda") -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.budget_bytes = int(budget_gib * (1 << 30))
        self.dtype = dtype
        self.device = device
        self.stores: dict[int, ContiguousSeqKV] = {}        # seq_id -> contiguous host KV
        self._used_bytes = 0
        # a throwaway pool object just to carry geometry for CPUDecodeAttention (its pool
        # argument is only used for geometry + workspace sizing on the contig path)
        from nanovllm.cpu.kv_pool import CPUKVPool
        self._geom_pool = CPUKVPool(1, num_layers, 256, num_kv_heads, head_dim,
                                    dtype=dtype, pin_memory=False)
        self.attn = CPUDecodeAttention(self._geom_pool, num_q_heads, num_threads=num_threads)
        # metrics
        self.migrated = 0
        self.migrate_ms_total = 0.0

    # ------------------------------------------------------------------ budget
    def _store_bytes(self, ctx_cap: int) -> int:
        return 2 * self.num_layers * ctx_cap * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    def can_host(self, ctx_cap: int) -> bool:
        return self._used_bytes + self._store_bytes(ctx_cap) <= self.budget_bytes

    # ------------------------------------------------------------------ migration
    @torch.inference_mode()
    def migrate(self, seq_id: int, kv_k_views: list[torch.Tensor], kv_v_views: list[torch.Tensor],
                block_table: list[int], num_tokens: int, ctx_cap: int) -> ContiguousSeqKV:
        """Copy a prefill-completed sequence's GPU KV into a fresh contiguous host store.

        kv_k_views[l] / kv_v_views[l]: the GPU per-layer views [num_blocks, bs, Hkv, hd] (either
        KV layout works -- we index_select the seq's blocks).  Copies layer by layer (one gather
        + one D2H per layer).  ~17 ms for a 4k-ctx seq -- once per sequence, off the hot path.
        """
        import time
        t0 = time.perf_counter()
        store = ContiguousSeqKV(self.num_layers, ctx_cap, self.num_kv_heads, self.head_dim,
                                dtype=self.dtype, pin_memory=True)
        idx = torch.tensor(block_table, dtype=torch.long, device=self.device)
        for layer in range(self.num_layers):
            k_rows = kv_k_views[layer].index_select(0, idx).view(-1, self.num_kv_heads,
                                                                 self.head_dim)[:num_tokens]
            v_rows = kv_v_views[layer].index_select(0, idx).view(-1, self.num_kv_heads,
                                                                 self.head_dim)[:num_tokens]
            store.k[layer, :num_tokens].copy_(k_rows.reshape(num_tokens, -1), non_blocking=True)
            store.v[layer, :num_tokens].copy_(v_rows.reshape(num_tokens, -1), non_blocking=True)
        torch.cuda.synchronize()
        store.ctx_len = num_tokens
        self.stores[seq_id] = store
        self._used_bytes += self._store_bytes(ctx_cap)
        self.migrated += 1
        self.migrate_ms_total += (time.perf_counter() - t0) * 1000
        return store

    def free_seq(self, seq_id: int) -> None:
        store = self.stores.pop(seq_id, None)
        if store is not None:
            self._used_bytes -= self._store_bytes(store.ctx_cap)

    # ------------------------------------------------------------------ per-layer decode
    @torch.inference_mode()
    def attend_rows(self, q_rows: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor,
                    seq_ids: list[int], layer_id: int) -> torch.Tensor:
        """Attention for the CPU-lane rows of one layer's decode step.

        q_rows/k_rows/v_rows: [n_cpu, Hq|Hkv, hd] CUDA slices for this layer's current token.
        Appends k/v to each seq's store, runs the CPU attention per seq, returns [n_cpu, Hq, hd]
        on CUDA (ready to be scattered into o before o_proj).
        """
        outs = []
        for i, sid in enumerate(seq_ids):
            store = self.stores[sid]
            ctx = store.ctx_len + 1                    # this step's row included in the read window
            store.append(layer_id, k_rows[i].reshape(-1), v_rows[i].reshape(-1))
            outs.append(self.attn.forward_contig(q_rows[i], layer_id, store, ctx_len=ctx))
        return torch.stack([o.to(self.device, non_blocking=True) for o in outs])

    # ------------------------------------------------------------------ introspection
    def stats(self) -> dict:
        return {"seqs": len(self.stores), "used_gib": self._used_bytes / (1 << 30),
                "budget_gib": self.budget_bytes / (1 << 30), "migrated": self.migrated,
                "migrate_ms_total": self.migrate_ms_total}
