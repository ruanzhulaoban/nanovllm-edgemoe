"""Per-sequence CPU KV block tables (the BlockManager analogue for host memory).

Mirrors vLLM's KVCacheManager / this repo's GPU BlockManager semantics, minus prefix hashing
(Stage B candidate): each CPU-lane sequence owns an ordered list of pool block ids; a new block
is appended every `block_size` tokens; freeing a sequence drops its refs back into the pool.

The manager is deliberately engine-agnostic: it tracks integer seq_ids and token counts, so the
Stage-B scheduler glue (and today's tests/benchmarks) can drive it without the model loaded.
"""
from __future__ import annotations

from nanovllm.cpu.kv_pool import CPUKVPool


class CPUKVManager:
    """Owns the seq_id -> cpu_block_table mapping on top of a CPUKVPool."""

    def __init__(self, pool: CPUKVPool) -> None:
        self.pool = pool
        self.block_size = pool.block_size
        self._tables: dict[int, list[int]] = {}          # seq_id -> ordered block ids
        self._lens: dict[int, int] = {}                  # seq_id -> tokens stored (ctx len)

    # ------------------------------------------------------------------ lifecycle
    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        """Allocate blocks covering `num_tokens` (e.g. at prefill->CPU-lane migration).
        Returns the new block table.  Raises MemoryError if the pool is short."""
        assert seq_id not in self._tables, f"seq {seq_id} already has a CPU block table"
        need = -(-num_tokens // self.block_size)         # ceil
        if self.pool.num_free() < need:
            raise MemoryError(f"CPU KV pool short: need {need} blocks, "
                              f"have {self.pool.num_free()}")
        table = [self.pool.alloc_block() for _ in range(need)]
        self._tables[seq_id] = table
        self._lens[seq_id] = num_tokens
        return table

    def can_append(self, seq_id: int) -> bool:
        """True if one more token fits (or a free block exists to start a new one)."""
        return (self._lens[seq_id] % self.block_size != 0) or self.pool.num_free() >= 1

    def append_token(self, seq_id: int) -> tuple[int, int]:
        """Account for one new token; allocates a block on a 256-token boundary.
        Returns (block_id, pos) the token should be stored at."""
        length = self._lens[seq_id]
        table = self._tables[seq_id]
        if length % self.block_size == 0:
            table.append(self.pool.alloc_block())
        self._lens[seq_id] = length + 1
        return table[-1], length % self.block_size

    def free_seq(self, seq_id: int) -> None:
        """Drop the sequence's blocks (ref-counted) and forget it."""
        table = self._tables.pop(seq_id)
        self._lens.pop(seq_id)
        for block_id in table:
            self.pool.free_block(block_id)

    # ------------------------------------------------------------------ accessors
    def block_table(self, seq_id: int) -> list[int]:
        return self._tables[seq_id]

    def ctx_len(self, seq_id: int) -> int:
        return self._lens[seq_id]

    def has_seq(self, seq_id: int) -> bool:
        return seq_id in self._tables

    def num_seqs(self) -> int:
        return len(self._tables)

    def stats(self) -> dict:
        return {"seqs": self.num_seqs(),
                "tokens": sum(self._lens.values()),
                **{f"pool_{k}": v for k, v in self.pool.stats().items()}}
