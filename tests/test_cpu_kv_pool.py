"""Unit tests for CPUKVPool + CPUKVManager (metadata-only, no GPU needed)."""
import pytest
import torch

from nanovllm.cpu import CPUKVPool, CPUKVManager

L, BS, HKV, HD = 48, 256, 4, 128


def make_pool(n=8, pin=False):
    return CPUKVPool(n, L, BS, HKV, HD, pin_memory=pin)


# ------------------------------------------------------------------ pool arithmetic
def test_block_bytes_matches_gpu():
    pool = make_pool()
    assert pool.block_bytes() == 2 * L * BS * HKV * HD * 2      # 24 MiB bf16
    assert pool.block_bytes() >> 20 == 24


def test_blocks_for_gib():
    n = CPUKVPool.blocks_for_gib(1.0, L, BS, HKV, HD)
    assert n == (1 << 30) // (24 << 20)                         # 42 blocks per GiB


def test_alloc_smallest_first_and_free():
    pool = make_pool(4)
    ids = [pool.alloc_block() for _ in range(3)]
    assert ids == [0, 1, 2]                                     # min-heap, smallest first
    pool.free_block(1)
    assert pool.alloc_block() == 1                              # reused smallest free id
    assert pool.num_free() == 1


def test_alloc_exhaustion():
    pool = make_pool(2)
    pool.alloc_block(); pool.alloc_block()
    with pytest.raises(IndexError):
        pool.alloc_block()


# ------------------------------------------------------------------ manager lifecycle
def test_manager_allocate_covers_tokens():
    mgr = CPUKVManager(make_pool(8))
    table = mgr.allocate(seq_id=1, num_tokens=600)              # ceil(600/256) = 3
    assert len(table) == 3 and mgr.ctx_len(1) == 600


def test_manager_allocate_pool_short():
    mgr = CPUKVManager(make_pool(2))
    with pytest.raises(MemoryError):
        mgr.allocate(seq_id=1, num_tokens=3 * 256)


def test_manager_append_boundary():
    mgr = CPUKVManager(make_pool(8))
    mgr.allocate(seq_id=1, num_tokens=256)                      # exactly one full block
    assert mgr.can_append(1)                                    # next token needs (and has) a free block
    table_before = list(mgr.block_table(1))
    blk, pos = mgr.append_token(1)                              # 257th token -> new block
    assert pos == 0 and blk not in table_before
    blk2, pos2 = mgr.append_token(1)
    assert blk2 == blk and pos2 == 1


def test_manager_free_seq_recycles_blocks():
    mgr = CPUKVManager(make_pool(6))
    mgr.allocate(seq_id=1, num_tokens=600)                      # 3 blocks
    mgr.allocate(seq_id=2, num_tokens=300)                      # 2 blocks
    assert mgr.pool.num_free() == 1
    mgr.free_seq(1)
    assert mgr.pool.num_free() == 4
    assert not mgr.has_seq(1) and mgr.has_seq(2)


# ------------------------------------------------------------------ IO roundtrip
def test_store_token_roundtrip():
    pool = make_pool(4)
    blk = pool.alloc_block()
    k = torch.randn(HKV, HD, dtype=torch.bfloat16)
    v = torch.randn(HKV, HD, dtype=torch.bfloat16)
    pool.store_token(layer_id=7, block_id=blk, pos=42, k=k, v=v)
    assert torch.equal(pool.k_view(7)[blk, 42], k)
    assert torch.equal(pool.v_view(7)[blk, 42], v)
    other = torch.zeros_like(k)
    assert torch.equal(pool.k_view(7)[blk, 41], other)          # neighbors untouched


def test_store_block_layer_prefix():
    pool = make_pool(4)
    blk = pool.alloc_block()
    k = torch.randn(100, HKV, HD, dtype=torch.bfloat16)
    v = torch.randn(100, HKV, HD, dtype=torch.bfloat16)
    pool.store_block_layer(layer_id=3, block_id=blk, k=k, v=v)
    assert torch.equal(pool.k_view(3)[blk, :100], k)
    assert torch.equal(pool.v_view(3)[blk, :100], v)


def test_k_view_shares_storage_with_v_layout():
    pool = make_pool(2)
    # block-contiguous: one block == 24 MiB contiguous run; k/v views are strided over it
    assert pool.k_view(0).stride(0) == 2 * L * BS * HKV * HD
    assert pool.kv[0].is_contiguous()
