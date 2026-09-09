"""Paged host-memory KV cache pool (vLLM-style management, nano-vllm-mm block layout).

Mirrors the management model of vLLM's BlockPool / kv_offload CPU tier: fixed-size blocks
addressed by id, a free list (min-heap, smallest id first -- the same occupancy-packing rationale
as engine/block_manager.py: high ids drain first so a contiguous tail can be repurposed), and
per-block ref counts.  Prefix-hash content addressing (vLLM's OffloadKey / our GPU
BlockManager.hash_to_block_id) is deliberately NOT implemented yet (Stage B candidate).

Physical layout: ONE pinned block-contiguous tensor ``[num_blocks, 2, L, block_size, Hkv, hd]``
in bf16.  This is byte-identical to the GPU unified-arena KV view
(offload_engine._alloc_shared_arena): block b lives at offset b * block_bytes, so moving a block
GPU<->CPU is ONE contiguous 24 MiB DMA (Stage B prefill->CPU-lane migration and any future
GPU<->CPU pager).  Per-layer views ``k_view(layer) = pool[:, 0, layer]`` are strided exactly
like the GPU block-contiguous ``k_view`` in offload_engine._alloc_kv_cache, so attention code is
layout-agnostic between the two tiers.

Slot arithmetic is the same as the GPU side: ``slot = block_id * block_size + pos``.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class CPUBlock:
    """One host KV block: id + ref count (vLLM KVCacheBlock's minimal form)."""
    block_id: int
    ref_count: int = 0


class CPUKVPool:
    """Pinned host-memory KV block pool.

    Parameters
    ----------
    num_blocks : int            total blocks in the pool
    num_layers, block_size, num_kv_heads, head_dim : model geometry (Qwen3-30B-A3B: 48, 256, 4, 128)
    dtype :                     storage dtype (bf16; the pool stores KV exactly as the GPU would)
    pin_memory :                pin the pool (required for async DMA to/from GPU in Stage B;
                                unpin only for metadata-only tests)
    """

    def __init__(self, num_blocks: int, num_layers: int, block_size: int, num_kv_heads: int,
                 head_dim: int, dtype: torch.dtype = torch.bfloat16, pin_memory: bool = True) -> None:
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.pinned = pin_memory
        storage = torch.empty(num_blocks, 2, num_layers, block_size, num_kv_heads, head_dim,
                              dtype=dtype)
        self.kv: torch.Tensor = storage.pin_memory() if pin_memory else storage
        self.blocks: list[CPUBlock] = [CPUBlock(i) for i in range(num_blocks)]
        # min-heap of free block ids (smallest first): packs occupancy into low ids so the high-id
        # tail drains -- the exact invariant the GPU BlockManager relies on for super-cell flips.
        self.free_block_ids: list[int] = list(range(num_blocks))
        self.used_block_ids: set[int] = set()

    # ------------------------------------------------------------------ sizing helpers
    def block_bytes(self) -> int:
        """Bytes of one block (all layers, K&V, block_size tokens) -- 24 MiB for Qwen3-30B bf16."""
        return (2 * self.num_layers * self.block_size * self.num_kv_heads
                * self.head_dim * self.dtype.itemsize)

    @classmethod
    def blocks_for_gib(cls, gib: float, num_layers: int, block_size: int, num_kv_heads: int,
                       head_dim: int, dtype: torch.dtype = torch.bfloat16) -> int:
        """How many blocks fit in `gib` GiB (the cpu_kv_gib knob's arithmetic)."""
        per = (2 * num_layers * block_size * num_kv_heads * head_dim * dtype.itemsize)
        return max(1, int(gib * (1 << 30)) // per)

    @classmethod
    def for_gib(cls, gib: float, num_layers: int, block_size: int, num_kv_heads: int,
                head_dim: int, dtype: torch.dtype = torch.bfloat16,
                pin_memory: bool = True) -> "CPUKVPool":
        """Build a pool sized in GiB (the engine's cpu_kv_gib knob)."""
        n = cls.blocks_for_gib(gib, num_layers, block_size, num_kv_heads, head_dim, dtype)
        return cls(n, num_layers, block_size, num_kv_heads, head_dim, dtype, pin_memory)

    # ------------------------------------------------------------------ layer views
    def k_view(self, layer_id: int) -> torch.Tensor:
        """K for one layer: strided view [num_blocks, block_size, Hkv, hd] (same as GPU k_view)."""
        return self.kv[:, 0, layer_id]

    def v_view(self, layer_id: int) -> torch.Tensor:
        """V for one layer: strided view [num_blocks, block_size, Hkv, hd]."""
        return self.kv[:, 1, layer_id]

    # ------------------------------------------------------------------ allocation
    def alloc_block(self) -> int:
        """Pop the smallest free block id (ref_count -> 1)."""
        block_id = heapq.heappop(self.free_block_ids)
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.ref_count = 1
        self.used_block_ids.add(block_id)
        return block_id

    def free_block(self, block_id: int) -> None:
        """Drop one reference; the block returns to the free heap at zero."""
        block = self.blocks[block_id]
        assert block.ref_count > 0
        block.ref_count -= 1
        if block.ref_count == 0:
            self.used_block_ids.remove(block_id)
            heapq.heappush(self.free_block_ids, block_id)

    def num_free(self) -> int:
        return len(self.free_block_ids)

    # ------------------------------------------------------------------ token IO
    def store_token(self, layer_id: int, block_id: int, pos: int, k: torch.Tensor,
                    v: torch.Tensor) -> None:
        """Write ONE token's K/V ([Hkv, hd] each) into a block.  Accepts CPU or CUDA tensors
        (CUDA -> pinned CPU is a sync copy; Stage B batches these on a dedicated stream)."""
        self.kv[block_id, 0, layer_id, pos].copy_(k)
        self.kv[block_id, 1, layer_id, pos].copy_(v)

    def store_block_layer(self, layer_id: int, block_id: int, k: torch.Tensor,
                          v: torch.Tensor, num_tokens: int | None = None) -> None:
        """Write a whole (prefix of a) block for one layer: k/v [T, Hkv, hd], T <= block_size."""
        t = num_tokens if num_tokens is not None else k.shape[0]
        self.kv[block_id, 0, layer_id, :t].copy_(k[:t])
        self.kv[block_id, 1, layer_id, :t].copy_(v[:t])

    # ------------------------------------------------------------------ introspection
    def stats(self) -> dict:
        return {"num_blocks": self.num_blocks, "used": len(self.used_block_ids),
                "free": self.num_free(), "block_mib": self.block_bytes() >> 20,
                "gib": self.num_blocks * self.block_bytes() / (1 << 30),
                "pinned": self.pinned}
