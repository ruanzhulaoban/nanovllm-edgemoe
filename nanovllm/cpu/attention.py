"""Paged bf16/AMX decode attention over a CPUKVPool (one query token per call).

Kernel design (measured on Xeon 6530, see scripts/bench_cpu_attention.py)
------------------------------------------------------------------------
Naive per-head bmms on token-major gathered K/V are ~10x slower than the physics floor because
batched GEMMs on permuted (strided) operands leave the AMX/oneDNN fast path.  This kernel keeps
EVERY operand a contiguous 2-D GEMM with a block-diagonal trick:

  per token (once):
    gather  -- ONE index_select of the sequence's whole blocks [nblk, 2, L, bs, Hkv, hd]
               (~all layers at once; same total bytes as 96 per-layer gathers, better locality);
    qblk    -- q packed block-diagonally [Hkv*hd, Hq] (each q head multiplies only its own kv
               head's 128-dim slice -> one flat GEMM computes GQA scores for all 32 heads);
  per layer (all contiguous GEMMs):
    S^T [Hq, ctx]  = qblk^T @ K_flat^T      (K_flat [ctx, Hkv*hd], a view of the gather)
    P              = softmax(S^T, -1)  (bf16 -- matches fp32 to 2e-5 on probs, ~80x cheaper)
    O_full [Hq, Hkv*hd] = P @ V_flat        (each output row's valid 128 dims are its own head's)
    out [Hq, hd]   = concat of the per-head diagonal blocks

Measured ~19 ms/token @4k ctx (~52 tok/s; micro-benchmark contiguous-K ceiling ~85).  A fully
paged online-softmax kernel (no gather) is the Level-2 option; Level-3 is IPEX/oneDNN AMX SDPA.

Precision: bf16 GEMMs + bf16 softmax (torch accumulates in fp32 internally; measured max |dp|=2e-5 vs fp32, attention-out cos=1.000003) -- validated against flash_attn (cos > 0.999).
Threading: 16 threads (AMX/DRAM sweet spot on this host) applied per call and restored.
"""
from __future__ import annotations

import torch

from nanovllm.cpu.kv_pool import CPUKVPool


class ContiguousSeqKV:
    """Per-sequence CONTIGUOUS (non-paged) KV store for the CPU attention lane.

    The paged CPUKVPool is the exchange/management format (pager-compatible blocks); attention
    over paged blocks pays a per-layer gather (~50% of kernel time, strided 24 MiB hops).  For
    decode the per-token KV increment is ONE row per layer, so a lane sequence instead keeps a
    contiguous [L, ctx_cap, Hkv*hd] K/V store: per token we append one row (~1 KiB/layer) and
    attention reads contiguous memory with zero gather.  Memory cost: one extra copy of the
    sequence's KV (the pool blocks can be dropped after migration, or kept for pager exchange).

    Both layouts hold the same bytes; migration/prefix-eviction granularity lives in the pool,
    attention execution lives here.  (This mirrors the conclusion vLLM reached with LBHNC:
    attention wants contiguous per-layer K/V; paging is for management, not the read path.)
    """

    def __init__(self, num_layers: int, ctx_cap: int, num_kv_heads: int, head_dim: int,
                 dtype: torch.dtype = torch.bfloat16, pin_memory: bool = True) -> None:
        self.num_layers = num_layers
        self.ctx_cap = ctx_cap
        self.ctx_len = 0
        self.k = torch.empty(num_layers, ctx_cap, num_kv_heads * head_dim, dtype=dtype)
        self.v = torch.empty(num_layers, ctx_cap, num_kv_heads * head_dim, dtype=dtype)
        if pin_memory:
            self.k, self.v = self.k.pin_memory(), self.v.pin_memory()

    @classmethod
    def for_ctx(cls, ctx_len: int, num_layers: int, num_kv_heads: int, head_dim: int,
                dtype: torch.dtype = torch.bfloat16, pin_memory: bool = True) -> "ContiguousSeqKV":
        cap = max(256, -(-ctx_len // 256) * 256) * 2             # headroom, 256-token granularity
        return cls(num_layers, cap, num_kv_heads, head_dim, dtype, pin_memory)

    def append(self, layer_id: int, k_row: torch.Tensor, v_row: torch.Tensor) -> None:
        """Append one token's K/V row ([Hkv*hd] each) for a layer.  (Callers sweep layers.)"""
        self.k[layer_id, self.ctx_len].copy_(k_row)
        self.v[layer_id, self.ctx_len].copy_(v_row)
        if layer_id == self.num_layers - 1:
            self.ctx_len += 1

    def k_view(self, layer_id: int) -> torch.Tensor:
        return self.k[layer_id, : self.ctx_len]                # [ctx, Hkv*hd] contiguous

    def v_view(self, layer_id: int) -> torch.Tensor:
        return self.v[layer_id, : self.ctx_len]


class CPUDecodeAttention:
    """Decode-phase attention for sequences whose KV lives in a CPUKVPool."""

    def __init__(self, pool: CPUKVPool, num_q_heads: int, scale: float | None = None,
                 num_threads: int = 16) -> None:
        self.pool = pool
        self.num_q_heads = num_q_heads
        self.num_kv_heads = pool.num_kv_heads
        self.head_dim = pool.head_dim
        self.groups = num_q_heads // self.num_kv_heads          # q heads per kv head (GQA)
        assert self.groups * self.num_kv_heads == num_q_heads, "Hq must be a multiple of Hkv"
        self.scale = scale if scale is not None else self.head_dim ** -0.5
        self.num_threads = num_threads
        self._ranges = [(h * self.head_dim, (h + 1) * self.head_dim,
                         h * self.groups, (h + 1) * self.groups) for h in range(self.num_kv_heads)]
        # persistent workspace: CPU tensors are malloc'd per op (no caching allocator), and any
        # allocation above glibc's mmap threshold costs fresh page faults EVERY call -- profiling
        # showed gathers spending ~0.5 ms/layer faulting 4 MiB outputs (vs 0.08 ms warm).  All
        # big intermediates therefore live in reused buffers written via out=/copy_.
        self._ws: dict[str, torch.Tensor] = {}

    def _ensure_ws(self, nblk: int) -> None:
        """(Re)allocate the gather/output buffers when the block count grows past capacity.
        Buffers are allocated OUTSIDE inference mode so they are normal tensors (mutating an
        inference-mode-created tensor elsewhere raises)."""
        if self._ws.get("cap", 0) >= nblk:
            return
        bs, Hkv, hd = self.pool.block_size, self.num_kv_heads, self.head_dim
        cap = max(nblk, 2 * self._ws.get("cap", 0), 16)
        with torch.inference_mode(False):
            self._ws = {
                "cap": cap,
                "k": torch.empty(cap * bs, Hkv * hd, dtype=self.pool.dtype),
                "v": torch.empty(cap * bs, Hkv * hd, dtype=self.pool.dtype),
                "qblk": torch.empty(Hkv * hd, self.num_q_heads, dtype=self.pool.dtype),
                "o": torch.empty(self.num_q_heads, Hkv * hd, dtype=self.pool.dtype),
                "out": torch.empty(self.num_q_heads, hd, dtype=self.pool.dtype),
            }

    def _pack_qblk(self, q: torch.Tensor) -> torch.Tensor:
        """q [Hq, hd] -> block-diagonal [Hkv*hd, Hq] (workspace buffer): column j nonzero only in
        its own kv head's 128-row block, so one flat GEMM yields that head's scores (GQA trick)."""
        qblk = self._ws["qblk"]
        qblk.zero_()
        qg = q.to("cpu", self.pool.dtype).view(self.num_kv_heads, self.groups, self.head_dim)
        for d0, d1, q0, q1 in self._ranges:
            qblk[d0:d1, q0:q1] = qg[d0 // self.head_dim].t()
        return qblk

    @torch.inference_mode()
    def forward_layer(self, q: torch.Tensor, layer_id: int,
                      block_table: "list[int] | torch.Tensor", ctx_len: int) -> torch.Tensor:
        """Decode attention for ONE sequence at ONE layer.  q [Hq, hd] (CPU or CUDA) ->
        [Hq, hd] on CPU.  NOTE: the result is a VIEW of the internal workspace, overwritten by
        the next call (copy it out / H2D it immediately)."""
        prev = torch.get_num_threads()
        if self.num_threads != prev:
            torch.set_num_threads(self.num_threads)
        try:
            table = self._as_tensor(block_table)
            self._ensure_ws(table.numel())
            qbt = self._pack_qblk(q).t()
            return self._attn_flat(qbt, layer_id, table, ctx_len)
        finally:
            if self.num_threads != prev:
                torch.set_num_threads(prev)

    @torch.inference_mode()
    def forward_all_layers(self, q_by_layer: torch.Tensor,
                           block_table: "list[int] | torch.Tensor", ctx_len: int) -> torch.Tensor:
        """All L layers (per-layer gathers into the reused workspace).  q_by_layer [L, Hq, hd] ->
        [L, Hq, hd] (fresh tensor).  Thread count is set once for the whole sweep."""
        prev = torch.get_num_threads()
        if self.num_threads != prev:
            torch.set_num_threads(self.num_threads)
        try:
            table = self._as_tensor(block_table)
            self._ensure_ws(table.numel())
            outs = torch.empty(self.pool.num_layers, self.num_q_heads, self.head_dim,
                               dtype=self.pool.dtype)
            for layer in range(self.pool.num_layers):
                qbt = self._pack_qblk(q_by_layer[layer]).t()
                outs[layer].copy_(self._attn_flat(qbt, layer, table, ctx_len))
            return outs
        finally:
            if self.num_threads != prev:
                torch.set_num_threads(prev)

    @torch.inference_mode()
    def forward_contig(self, q: torch.Tensor, layer_id: int, store: ContiguousSeqKV,
                       ctx_len: int | None = None) -> torch.Tensor:
        """Decode attention over a ContiguousSeqKV (NO gather).  q [Hq, hd] -> [Hq, hd] (workspace
        view, overwritten next call).  ctx_len defaults to the store's current length."""
        prev = torch.get_num_threads()
        if self.num_threads != prev:
            torch.set_num_threads(self.num_threads)
        try:
            self._ensure_ws(1)
            ctx = ctx_len if ctx_len is not None else store.ctx_len
            qbt = self._pack_qblk(q).t()
            kf = store.k[layer_id, :ctx]                       # [ctx, Hkv*hd] contiguous
            vf = store.v[layer_id, :ctx]
            scores_t = torch.matmul(qbt, kf.t())               # [Hq, ctx]
            probs = torch.softmax(scores_t * self.scale, dim=-1)   # bf16 softmax: matches fp32 to 2e-5, ~80x cheaper
            torch.matmul(probs, vf, out=self._ws["o"])
            torch.cat([self._ws["o"][q0:q1, d0:d1] for d0, d1, q0, q1 in self._ranges],
                      out=self._ws["out"])
            return self._ws["out"]
        finally:
            if self.num_threads != prev:
                torch.set_num_threads(prev)

    # ------------------------------------------------------------------ internals
    def _as_tensor(self, block_table) -> torch.Tensor:
        return (block_table if isinstance(block_table, torch.Tensor)
                else torch.tensor(block_table, dtype=torch.long))

    def _attn_flat(self, qbt: torch.Tensor, layer_id: int, table: torch.Tensor,
                   ctx_len: int) -> torch.Tensor:
        """Flat-GEMM kernel for one layer: gather K/V into the workspace, then contiguous 2-D
        GEMMs only.  Returns a view of ws["out"] ([Hq, hd])."""
        bs, Hkv, hd = self.pool.block_size, self.num_kv_heads, self.head_dim
        HkvHD = Hkv * hd
        nblk = table.numel()
        kview = self._ws["k"][: nblk * bs].view(nblk, bs, Hkv, hd)
        vview = self._ws["v"][: nblk * bs].view(nblk, bs, Hkv, hd)
        torch.index_select(self.pool.k_view(layer_id), 0, table, out=kview)
        torch.index_select(self.pool.v_view(layer_id), 0, table, out=vview)
        kf = self._ws["k"][:ctx_len]                            # [ctx, Hkv*hd] contiguous
        vf = self._ws["v"][:ctx_len]
        scores_t = torch.matmul(qbt, kf.t())                    # [Hq, ctx] (small alloc)
        probs = torch.softmax(scores_t * self.scale, dim=-1)   # bf16 softmax: matches fp32 to 2e-5, ~80x cheaper
        torch.matmul(probs, vf, out=self._ws["o"])              # [Hq, Hkv*hd]
        torch.cat([self._ws["o"][q0:q1, d0:d1] for d0, d1, q0, q1 in self._ranges],
                  out=self._ws["out"])
        return self._ws["out"]
