"""Unified super-cell allocator for the KV<->expert boundary (PER-CELL state).

One HBM arena is carved into equal SUPER-CELLS.  Two sizing modes, picked automatically from the
MODEL's geometry (nothing is hardcoded to any specific model):

  * EXACT: cell = LCM(slot_bytes, block_bytes) when that's small enough (<= max_cell_bytes) --
    zero waste (e.g. qwen3-30b bf16: slot 9 MiB, block 24 MiB -> cell 72 MiB = 8 slots = 3 blocks).
  * PADDED: when the exact LCM explodes (deepseek-16b: slot 16.5 MiB vs block 56 MiB -> LCM
    1.8 GiB, useless), pad the SMALLER unit up so the cell equals the LARGER unit exactly:
    cell = block_bytes = k x slot_bytes_padded with k = floor(block/slot) (deepseek: cell 56 MiB
    = 3 x 18.7 MiB-padded slots = 1 block, ~12% of expert-region bytes wasted).  Symmetric when
    slot > block.  Padding preserves the per-cell aliasing (cell c is still one contiguous run),
    so flips stay zero-copy and all views stay uniform-stride.

Cell c ALWAYS occupies physical block ids [bpc*c, bpc*c+bpc) and physical slot ids
[spc*c, spc*c+spc) -- these alias the SAME bytes, so flipping a cell KV<->expert is zero-copy.

PER-CELL state (vs the old single moving boundary): each cell is independently KV or EXPERT, so ANY
free KV cell can be flipped to expert -- not just the one at a boundary.  This removes fragmentation:
when a few long-running seqs pin the top blocks, the old single-boundary grow was stuck; here any free
cell anywhere works.  Ids are physical (block id == bpc*c+j, slot id == spc*c+j), so the block manager /
expert cache index the full-arena views directly; the allocator just tracks which cells are which.

Pure arithmetic/bookkeeping (no torch) so it unit-tests without a GPU.
"""

from math import gcd


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


class SuperCellAllocator:
    def __init__(self, num_cells: int, slot_bytes: int, block_bytes: int, expert_cells: int = 0,
                 max_cell_bytes: int = 512 * (1 << 20),
                 padded_blocks_per_cell: int = 1) -> None:
        if num_cells < 1:
            raise ValueError(f"num_cells must be >= 1, got {num_cells}")
        self.slot_bytes = slot_bytes          # exact content bytes per expert slot
        self.block_bytes = block_bytes        # exact content bytes per KV block
        exact = _lcm(slot_bytes, block_bytes)
        if exact <= max_cell_bytes:
            # EXACT mode (e.g. qwen3-30b: 72 MiB = 8 slots = 3 blocks): zero waste.
            self.blocks_per_cell = exact // block_bytes
            self.slots_per_cell = exact // slot_bytes
            self.padded = False
        else:
            # KV-EXACT mode: cell = one KV block (KV strides stay flash-compatible); the cell
            # holds floor(block/slot) expert slots + a dead tail.  Needed when LCM explodes
            # (deepseek-16b: slot 16.5 MiB vs block 56 MiB share no factors -> LCM 1.8 GiB).
            self.blocks_per_cell = padded_blocks_per_cell
            self.slots_per_cell = max(1, block_bytes * padded_blocks_per_cell // slot_bytes)
            self.padded = True
        self.cell_bytes = self.blocks_per_cell * block_bytes     # KV 侧永远精确
        # expert slot addressing: slot p -> cell p//spc, slot row p%spc, address
        # = cell*cell_bytes + row*slot_bytes (dense within the cell; tail padding at cell end).
        # KV block b -> address b*block_bytes ALWAYS (cell_bytes = bpc*block_bytes), so the KV
        # view is contiguous regardless of mode.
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

    def waste_frac(self) -> float:
        """Arena bytes lost to expert-slot padding tails (0 in exact mode)."""
        pad = self.cell_bytes - self.slots_per_cell * self.slot_bytes
        return (self.expert_cells * pad) / self.total_bytes if self.total_bytes else 0.0

    def check_invariants(self) -> None:
        assert self.expert_cells + self.kv_cells == self.C
        assert self.cell_bytes == self.blocks_per_cell * self.block_bytes
        assert self.slots_per_cell * self.slot_bytes <= self.cell_bytes

    def __repr__(self) -> str:
        mode = "exact" if not self.padded else f"padded(waste {self.waste_frac():.0%})"
        return (f"SuperCellAllocator(C={self.C}, cell={self.cell_bytes>>20}MiB="
                f"{self.slots_per_cell}slots={self.blocks_per_cell}blocks {mode} | "
                f"expert_cells={self.expert_cells} -> {self.expert_slots} slots, {self.kv_blocks} kv blocks)")
