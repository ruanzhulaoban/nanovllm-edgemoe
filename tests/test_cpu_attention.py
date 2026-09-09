"""Correctness test: CPUDecodeAttention vs GPU flash_attn_with_kvcache (same KV, same q).

Builds a random sequence's KV, stores it into a CPUKVPool through the pool/manager API, and
compares per-layer outputs against flash_attn on a GPU copy in the same block layout.  GQA
(32 q heads / 4 kv heads, head_dim 128) like Qwen3-30B-A3B.  Runs on GPU (reference) + CPU.
"""
import pytest
import torch

from nanovllm.cpu import CPUKVPool, CPUKVManager, CPUDecodeAttention

L, BS, HKV, HD, HQ = 48, 256, 4, 128, 32
LAYERS_TO_CHECK = [0, 7, 23, 47]                    # subsample layers (full sweep is slow on CPU)


def _gpu_reference(q, k_all, v_all, block_table, ctx_len):
    """flash_attn_with_kvcache over a GPU copy in [nblocks, bs, Hkv, hd] layout."""
    from flash_attn import flash_attn_with_kvcache
    nblk = len(block_table)
    k_cache = k_all.cuda()                          # [nblk, BS, Hkv, hd] contiguous
    v_cache = v_all.cuda()
    out = flash_attn_with_kvcache(
        q.cuda()[None, None], k_cache, v_cache,     # q [1, 1, Hq, hd]
        cache_seqlens=torch.tensor([ctx_len], dtype=torch.int32, device="cuda"),
        block_table=torch.tensor([block_table], dtype=torch.int32, device="cuda"),
        softmax_scale=HD ** -0.5, causal=True)
    return out.squeeze(0).squeeze(0).cpu()          # [Hq, hd]


def _build_seq_kv(ctx_len, seed):
    """Random K/V for one sequence laid out block-major: [nblk, BS, Hkv, hd] (tail zero-padded)."""
    g = torch.Generator().manual_seed(seed)
    nblk = -(-ctx_len // BS)
    k = torch.randn(nblk, BS, HKV, HD, dtype=torch.bfloat16, generator=g)
    v = torch.randn(nblk, BS, HKV, HD, dtype=torch.bfloat16, generator=g)
    tail = ctx_len - (nblk - 1) * BS
    if tail < BS:                                   # zero the padding of the last block
        k[-1, tail:], v[-1, tail:] = 0, 0
    return k, v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for flash_attn reference")
@pytest.mark.parametrize("ctx_len", [700, 2048, 5000])
def test_cpu_attention_matches_flash(ctx_len):
    torch.manual_seed(0)
    pool = CPUKVPool(20, L, BS, HKV, HD, pin_memory=False)
    mgr = CPUKVManager(pool)
    seq = 0
    table = mgr.allocate(seq, ctx_len)
    k_all, v_all = _build_seq_kv(ctx_len, seed=ctx_len)

    # store the sequence's KV into the pool through the public API
    for layer in LAYERS_TO_CHECK:
        for bi, blk in enumerate(table):
            pool.store_block_layer(layer, blk, k_all[bi], v_all[bi],
                                   num_tokens=min(BS, ctx_len - bi * BS))

    attn = CPUDecodeAttention(pool, HQ)
    q = torch.randn(HQ, HD, dtype=torch.bfloat16)
    ref = _gpu_reference(q, k_all, v_all, table, ctx_len)
    for layer in LAYERS_TO_CHECK:
        out = attn.forward_layer(q, layer, table, ctx_len)
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0)
        assert cos > 0.999, f"layer {layer} ctx {ctx_len}: cos={cos:.5f}"
        rel = (out.float() - ref.float()).abs().max() / ref.float().abs().max().clamp(min=1e-6)
        assert rel < 2e-2, f"layer {layer} ctx {ctx_len}: max rel err {rel:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for flash_attn reference")
def test_attention_rate_smoke():
    """Rough rate check through the pool path (guards against pathological slowness; the real
    numbers live in scripts/bench_cpu_attention.py)."""
    import time
    ctx_len, L_full = 4096, 48
    pool = CPUKVPool(24, L_full, BS, HKV, HD, pin_memory=False)
    pool.kv.normal_()                               # fault pages + realistic reads
    mgr = CPUKVManager(pool)
    table = mgr.allocate(0, ctx_len)
    attn = CPUDecodeAttention(pool, HQ)
    q_all = torch.randn(L_full, HQ, HD, dtype=torch.bfloat16)
    for _ in range(2):                              # warmup
        attn.forward_all_layers(q_all, table, ctx_len)
    t0 = time.perf_counter()
    out = attn.forward_all_layers(q_all, table, ctx_len)
    dt = time.perf_counter() - t0
    assert 1 / dt > 10, f"pool-path decode attention too slow: {1/dt:.1f} tok/s"
    print(f"\n[smoke] pool-path attention @4k ctx: {dt*1e3:.1f} ms/token = {1/dt:.0f} tok/s")


# ------------------------------------------------------------------ ContiguousSeqKV path
from nanovllm.cpu.attention import ContiguousSeqKV


def _build_contig_store(ctx_len, seed):
    """ContiguousSeqKV bulk-filled (append() itself is covered by test_contig_store_append_and_views)."""
    g = torch.Generator().manual_seed(seed)
    store = ContiguousSeqKV.for_ctx(ctx_len, L, HKV, HD, pin_memory=False)
    store.k[:, :ctx_len] = torch.randn(L, ctx_len, HKV * HD, dtype=torch.bfloat16, generator=g)
    store.v[:, :ctx_len] = torch.randn(L, ctx_len, HKV * HD, dtype=torch.bfloat16, generator=g)
    store.ctx_len = ctx_len
    return store


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU for flash_attn reference")
@pytest.mark.parametrize("ctx_len", [700, 5000])
def test_contig_attention_matches_flash(ctx_len):
    torch.manual_seed(0)
    store = _build_contig_store(ctx_len, seed=ctx_len)
    # flash reference over the same KV (fold the contiguous store into a [nblk, BS, ...] view)
    nblk = -(-ctx_len // BS)
    pool = CPUKVPool(2 * nblk, L, BS, HKV, HD, pin_memory=False)
    attn = CPUDecodeAttention(pool, HQ)
    q = torch.randn(HQ, HD, dtype=torch.bfloat16)
    for layer in LAYERS_TO_CHECK:
        k_l = store.k[layer, :ctx_len].view(ctx_len, HKV, HD)
        v_l = store.v[layer, :ctx_len].view(ctx_len, HKV, HD)
        k_pad = torch.zeros(nblk, BS, HKV, HD, dtype=torch.bfloat16)
        v_pad = torch.zeros(nblk, BS, HKV, HD, dtype=torch.bfloat16)
        k_pad.view(-1, HKV, HD)[:ctx_len] = k_l
        v_pad.view(-1, HKV, HD)[:ctx_len] = v_l
        ref = _gpu_reference(q, k_pad, v_pad, list(range(nblk)), ctx_len)
        out = attn.forward_contig(q, layer, store)
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0)
        assert cos > 0.999, f"contig layer {layer} ctx {ctx_len}: cos={cos:.5f}"


def test_contig_store_append_and_views():
    store = ContiguousSeqKV.for_ctx(300, L, HKV, HD, pin_memory=False)
    for t in range(300):
        for layer in (0, L - 1):
            store.k[layer, t].fill_(t % 128)                    # bf16 精确表示 0-256
            store.v[layer, t].fill_(-(t % 128))
        store.ctx_len = t + 1
    assert store.ctx_len == 300
    assert store.k_view(0).shape == (300, HKV * HD)
    assert store.k_view(0)[299, 0].item() == 299 % 128
