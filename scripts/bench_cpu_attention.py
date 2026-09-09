"""Benchmark: CPU-pool decode attention rate vs context length (the "CPU lane" physics table).

Measures ONE sequence's per-token decode attention latency through the real CPUKVPool path
(gather blocks -> AMX/bf16 bmm pair per layer, all 48 layers), at several ctx lengths, with
optional background PCIe DMA storm (--dma-storm) to model contention with expert fetching
(the CPU lane and the expert-fetch path share DRAM).

  python scripts/bench_cpu_attention.py                      # clean
  python scripts/bench_cpu_attention.py --dma-storm          # contended
  python scripts/bench_cpu_attention.py --out /tmp/cpu_attn.json
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from nanovllm.cpu import CPUKVPool, CPUKVManager, CPUDecodeAttention

L, BS, HKV, HD, HQ = 48, 256, 4, 128, 32


def start_dma_storm(stop: threading.Event) -> threading.Thread:
    """Background thread blasting pinned H2D copies (worst-case expert-fetch contention)."""
    def _storm():
        src = torch.empty(4 * (1 << 30), dtype=torch.uint8).pin_memory()
        dst = torch.empty(4 * (1 << 30), dtype=torch.uint8, device="cuda")
        while not stop.is_set():
            dst.copy_(src, non_blocking=True)
    t = threading.Thread(target=_storm, daemon=True)
    t.start()
    return t


def bench_ctx(pool, mgr, attn, ctx_len: int, iters: int = 3) -> dict:
    """Paged path (gather from CPUKVPool every layer)."""
    table = mgr.allocate(0, ctx_len)
    q_all = torch.randn(L, HQ, HD, dtype=torch.bfloat16)
    for _ in range(2):                                        # warmup
        attn.forward_all_layers(q_all, table, ctx_len)
    t0 = time.perf_counter()
    for _ in range(iters):
        attn.forward_all_layers(q_all, table, ctx_len)
    dt = (time.perf_counter() - t0) / iters
    mgr.free_seq(0)
    kv_gib = L * 2 * HKV * ctx_len * HD * 2 / (1 << 30)
    return {"ctx": ctx_len, "ms_per_token": dt * 1e3, "tok_per_s": 1 / dt,
            "kv_read_gib": kv_gib, "eff_bw_gibs": kv_gib / dt}


def bench_ctx_contig(attn, ctx_len: int, iters: int = 3) -> dict:
    """Contiguous path (ContiguousSeqKV, no gather) -- the lane's steady-state form."""
    from nanovllm.cpu.attention import ContiguousSeqKV
    store = ContiguousSeqKV.for_ctx(ctx_len, L, HKV, HD, pin_memory=False)
    store.k.normal_(); store.v.normal_()
    store.ctx_len = ctx_len
    q_all = torch.randn(L, HQ, HD, dtype=torch.bfloat16)
    for _ in range(2):
        for layer in range(L):
            attn.forward_contig(q_all[layer], layer, store)
    t0 = time.perf_counter()
    for _ in range(iters):
        for layer in range(L):
            attn.forward_contig(q_all[layer], layer, store)
    dt = (time.perf_counter() - t0) / iters
    kv_gib = L * 2 * HKV * ctx_len * HD * 2 / (1 << 30)
    return {"ctx": ctx_len, "ms_per_token": dt * 1e3, "tok_per_s": 1 / dt,
            "kv_read_gib": kv_gib, "eff_bw_gibs": kv_gib / dt}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctxs", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dma-storm", action="store_true",
                    help="background pinned H2D DMA storm (models expert-fetch DRAM contention)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    max_blocks = -(-max(args.ctxs) // BS) + 2
    pool = CPUKVPool(max_blocks, L, BS, HKV, HD, pin_memory=True)
    mgr = CPUKVManager(pool)
    attn = CPUDecodeAttention(pool, HQ, num_threads=args.threads)
    print(f"pool: {pool.stats()['gib']:.1f} GiB pinned ({max_blocks} blocks) | "
          f"threads={args.threads} | dma_storm={args.dma_storm}")

    stop = threading.Event()
    if args.dma_storm:
        start_dma_storm(stop)
    try:
        rows = [bench_ctx(pool, mgr, attn, c) for c in args.ctxs]
        rows_contig = [bench_ctx_contig(attn, c) for c in args.ctxs]
    finally:
        stop.set()

    hdr = f"{'ctx':>7} | {'paged ms':>9} {'tok/s':>6} {'GiB/s':>6} | {'contig ms':>9} {'tok/s':>6} {'GiB/s':>6}"
    print(hdr + "\n" + "-" * len(hdr))
    for r, rc in zip(rows, rows_contig):
        print(f"{r['ctx']:>7} | {r['ms_per_token']:>9.1f} {r['tok_per_s']:>6.0f} "
              f"{r['eff_bw_gibs']:>6.0f} | {rc['ms_per_token']:>9.1f} {rc['tok_per_s']:>6.0f} "
              f"{rc['eff_bw_gibs']:>6.0f}")
    if any(r['ctx'] == 4096 for r in rows_contig):
        tc = next(r['tok_per_s'] for r in rows_contig if r['ctx'] == 4096)
        print(f"\ncontig @4k vs batch内单序列 ~0.77 tok/s (过载, D2 实测): {tc/0.77:.0f}x")
    if args.out:
        json.dump({"args": vars(args), "paged": rows, "contig": rows_contig},
                  open(args.out, "w"), indent=2)
        print(f"wrote {len(rows)}+{len(rows_contig)} rows -> {args.out}")


if __name__ == "__main__":
    main()
