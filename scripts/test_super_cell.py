"""Unit tests for SuperCellAllocator (per-cell state, no GPU). Real qwen3-30b bf16 geometry."""
import sys
sys.path.insert(0, "/root/nano-vllm")
from nanovllm.engine.super_cell import SuperCellAllocator

MiB = 1 << 20
SLOT = 9 * MiB          # qwen3-30b: 3*768*2048*2 bytes
BLOCK = 24 * MiB        # block-contiguous: 2*48*256*4*128*2 bytes
n_pass = 0

def ok(cond, msg):
    global n_pass
    assert cond, "FAIL: " + msg
    n_pass += 1
    print("  ok:", msg)

# --- geometry ---
a = SuperCellAllocator(num_cells=10, slot_bytes=SLOT, block_bytes=BLOCK, expert_cells=0)
ok(a.cell_bytes == 72 * MiB, f"cell = 72 MiB (got {a.cell_bytes>>20})")
ok(a.slots_per_cell == 8 and a.blocks_per_cell == 3, "8 slots / 3 blocks per cell")
ok(a.expert_cells == 0 and a.expert_slots == 0 and a.kv_blocks == 30, "e=0 -> 0 slots, 30 blocks")

# --- initial expert cells sit at the TOP (byte-compat with old layout) ---
a = SuperCellAllocator(10, SLOT, BLOCK, expert_cells=2)
ok(a.expert_cells == 2 and a.expert_cell_list() == [8, 9], "initial 2 expert cells = top [8,9]")
ok(a.kv_blocks == 24 and a.expert_slots == 16, "e=2 -> 24 blocks, 16 slots")

# --- memory conservation across the whole range ---
for e in range(a.C + 1):
    b = SuperCellAllocator(10, SLOT, BLOCK, expert_cells=e)
    b.check_invariants()
    ok(b.expert_slots * SLOT + b.kv_blocks * BLOCK == 10 * 72 * MiB, f"e={e} conserves 720 MiB")

# --- cell -> physical id maps (fixed) ---
a = SuperCellAllocator(10, SLOT, BLOCK, expert_cells=0)
ok(a.cell_blocks(5) == [15, 16, 17], "cell 5 blocks = [15,16,17]")
ok(a.cell_slots(5) == [40, 41, 42, 43, 44, 45, 46, 47], "cell 5 slots = [40..47]")

# --- KEY: flip ANY cell (middle, not just a boundary) -> expert ---
a = SuperCellAllocator(10, SLOT, BLOCK, expert_cells=0)   # all KV
slots, blocks = a.to_expert(3)                            # flip a MIDDLE cell
ok(a.is_expert[3] and a.expert_cells == 1 and a.kv_blocks == 27, "to_expert(3): middle cell flipped")
ok(slots == [24, 25, 26, 27, 28, 29, 30, 31] and blocks == [9, 10, 11], "cell-3 slot/block ids")
ok(3 in a.expert_cell_list() and 3 not in a.kv_cell_list(), "cell 3 now expert, not KV")
a.to_kv(3)
ok(not a.is_expert[3] and a.expert_cells == 0, "to_kv(3) restores")

# --- fragmentation scenario: top cells expert, flip a LOW free cell -> expert (the whole point) ---
a = SuperCellAllocator(20, SLOT, BLOCK, expert_cells=2)   # top cells 18,19 expert
a.to_expert(7)                                            # a low free cell becomes expert
ok(a.is_expert[7] and a.is_expert[18] and a.is_expert[19], "low cell 7 flipped while top stays expert")
ok(sorted(a.expert_cell_list()) == [7, 18, 19] and a.expert_cells == 3, "expert cells = {7,18,19}")
ok(set([56, 57, 58, 59, 60, 61, 62, 63]) <= set(a.expert_slot_ids()), "cell-7 slots in expert_slot_ids")
ok(21 not in a.kv_block_ids() and 9 in a.kv_block_ids(), "cell-7 block 21 left KV, cell-3 block 9 still KV")

# --- round-trip on an arbitrary cell is exact ---
a = SuperCellAllocator(20, SLOT, BLOCK, expert_cells=4)
s1, b1 = a.to_expert(0); s2, b2 = a.to_kv(0)              # bottom cell out and back
ok(s1 == s2 and b1 == b2 and a.expert_cells == 4, "flip cell 0 out+back restores ids + count")

# --- many grow/shrink of arbitrary cells conserves memory ---
a = SuperCellAllocator(124, SLOT, BLOCK, expert_cells=48)
base_kv, base_es = a.kv_blocks, a.expert_slots
for _ in range(5):
    for c in a.kv_cell_list()[:36]:      a.to_expert(c)   # grow 36 arbitrary KV cells
    for c in a.expert_cell_list()[:36]:  a.to_kv(c)       # shrink 36 arbitrary expert cells
    a.check_invariants()
ok(a.expert_cells == 48 and a.kv_blocks == base_kv and a.expert_slots == base_es,
   "5x grow(36)/shrink(36) of arbitrary cells conserves boundary")

print(f"\nALL {n_pass} CHECKS PASS")
