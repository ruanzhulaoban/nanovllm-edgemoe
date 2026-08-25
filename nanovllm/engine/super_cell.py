"""Unified super-cell allocator for the KV<->expert boundary (PER-CELL state).

One HBM arena is carved into equal SUPER-CELLS.  A cell is LCM(slot_bytes, block_bytes) big, so it
holds an integer number of BOTH expert slots and KV blocks (qwen3-30b bf16: slot=9 MiB, block=24 MiB
-> cell=72 MiB = 8 slots = 3 blocks).  Cell c ALWAYS occupies physical block ids [3c, 3c+3) and
physical slot ids [8c, 8c+8) -- these alias the SAME 72 MiB, so flipping a cell KV<->expert is zero-copy.

PER-CELL state (vs the old single moving boundary): each cell is independently KV or EXPERT, so ANY
free KV cell can be flipped to expert -- not just the one at a boundary.  This removes fragmentation:
when a few long-running seqs pin the top blocks, the old single-boundary grow was stuck; here any free
cell anywhere works.  Ids are physical (block id == 3c+j, slot id == 8c+j), so the block manager /
expert cache index the full-arena views directly; the allocator just tracks which cells are which.

Pure arithmetic/bookkeeping (no torch) so it unit-tests without a GPU.
"""

from math import gcd


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


class SuperCellAllocator:
    def __init__(self, num_cells: int, slot_bytes: int, block_bytes: int, expert_cells: int = 0) -> None:
        if num_cells < 1:
            raise ValueError(f"num_cells must be >= 1, got {num_cells}")
        self.slot_bytes = slot_bytes
        self.block_bytes = block_bytes
        self.cell_bytes = _lcm(slot_bytes, block_bytes)
        self.slots_per_cell = self.cell_bytes // slot_bytes
        self.blocks_per_cell = self.cell_bytes // block_bytes
        self.C = num_cells
        if not 0 <= expert_cells <= num_cells:
            raise ValueError(f"expert_cells {expert_cells} out of [0, {num_cells}]")
        # per-cell state: True=expert, False=KV.  Initial expert cells sit at the TOP (compat with the
        # old boundary layout so a fresh arena is byte-identical), but grow/shrink may flip ANY cell.
        self.is_expert = [False] * num_cells
        for c in range(num_cells - expert_cells, num_cells):
            self.is_expert[c] = True

    # ---- capacities -----------------------------------------------------------------------
    @property
    def expert_cells(self) -> int:
        return sum(self.is_expert)

    @property
    def kv_cells(self) -> int:
        return self.C - self.expert_cells

    @property
    def expert_slots(self) -> int:
        return self.expert_cells * self.slots_per_cell

    @property
    def kv_blocks(self) -> int:
        return self.kv_cells * self.blocks_per_cell

    @property
    def total_bytes(self) -> int:
        return self.C * self.cell_bytes

    # ---- physical id maps (cell c owns a fixed contiguous range of each) -------------------
    def cell_blocks(self, c: int) -> "list[int]":
        b0 = c * self.blocks_per_cell
        return list(range(b0, b0 + self.blocks_per_cell))

    def cell_slots(self, c: int) -> "list[int]":
        s0 = c * self.slots_per_cell
        return list(range(s0, s0 + self.slots_per_cell))

    def kv_cell_list(self) -> "list[int]":
        return [c for c in range(self.C) if not self.is_expert[c]]

    def expert_cell_list(self) -> "list[int]":
        return [c for c in range(self.C) if self.is_expert[c]]

    def expert_slot_ids(self) -> "list[int]":
        out: list[int] = []
        for c in self.expert_cell_list():
            out.extend(self.cell_slots(c))
        return out

    def kv_block_ids(self) -> "list[int]":
        out: list[int] = []
        for c in self.kv_cell_list():
            out.extend(self.cell_blocks(c))
        return out

    # ---- flip a single cell (returns its slot ids and block ids -- caller wires the engine) --
    def to_expert(self, c: int) -> "tuple[list[int], list[int]]":
        """Flip KV cell c -> EXPERT.  Returns (new_expert_slot_ids, freed_kv_block_ids)."""
        assert not self.is_expert[c], f"cell {c} already expert"
        self.is_expert[c] = True
        return self.cell_slots(c), self.cell_blocks(c)

    def to_kv(self, c: int) -> "tuple[list[int], list[int]]":
        """Flip EXPERT cell c -> KV.  Returns (removed_expert_slot_ids, new_kv_block_ids)."""
        assert self.is_expert[c], f"cell {c} already KV"
        self.is_expert[c] = False
        return self.cell_slots(c), self.cell_blocks(c)

    # ---- helpers --------------------------------------------------------------------------
    def cells_for_slots(self, num_slots: int) -> int:
        return (num_slots + self.slots_per_cell - 1) // self.slots_per_cell

    def check_invariants(self) -> None:
        assert self.expert_slots * self.slot_bytes + self.kv_blocks * self.block_bytes == self.total_bytes
        assert self.slots_per_cell * self.slot_bytes == self.cell_bytes
        assert self.blocks_per_cell * self.block_bytes == self.cell_bytes

    def __repr__(self) -> str:
        return (f"SuperCellAllocator(C={self.C}, cell={self.cell_bytes>>20}MiB="
                f"{self.slots_per_cell}slots={self.blocks_per_cell}blocks | "
                f"expert_cells={self.expert_cells} -> {self.expert_slots} slots, {self.kv_blocks} kv blocks)")
