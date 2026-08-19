"""Prefill breakdown: is per-layer streaming better than top-k, and where does the time go?

Segments one prefill forward (self.model) into four parts with CUDA events on the COMPUTE stream, so
we never use the (invalid) additive "wall = compute + fetch" assumption -- we time each part directly:

  1) prefetch_sync   -- compute stalling at cache.sync() for THIS layer's prefetch (0 = fully hidden)
  2) miss_fetch      -- on-demand admit+sync for un-prefetched (missed) experts, on the critical path
  3) expert_compute  -- the MoE GEMMs only (no sync inside), a cost SHARED by every method
  4) other           -- T_model minus the above = attention + norm + router + launch gaps

Three configs on the same workload (prefill-only, max_tokens=1):
  * top-k         -- ALL_LAYER_TOPK, no prefetch: keeps a small per-layer budget, re-fetches its
                     ~87 missed experts/layer on-demand SERIALLY every step (the baseline to beat)
  * stream-ondemand -- LAYER_STREAMING policy, no prefetch (shows the policy ALONE isn't the win)
  * stream-batched  -- LAYER_STREAMING + full-layer prefetch + BATCHED admit_layer: prefetch the WHOLE
                     next layer (zero miss) via ONE DMA + ONE dequant kernel (no per-expert launch storm)

Reproduces (fp8, RTX 3090, Qwen3-30B-A3B, batch=16 x 512 tok):
  top-k T_model ~3494ms [miss_fetch ~1386 exposed]; stream-ondemand ~3524 (== top-k: policy alone
  does NOT help); stream-BATCHED ~1838ms [sync ~40, miss ~9, compute ~1160] -> 1.9x faster than top-k.
  Expert compute is equal across all (not the differentiator); the win = eliminating top-k's serial
  on-demand miss fetch AND the per-expert fetch launch storm.

Run:  python scripts/measure_prefill_streaming.py --model /root/models/qwen3-30b
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from scripts.bench_common import make_prompt
from nanovllm.engine.offload_harness import OffloadHarness


def measure(harness: OffloadHarness, prompts_of, phase_aware: bool, prefetch: bool, full_layer: bool,
            num_seqs: int, warmups: int = 5, iters: int = 3) -> dict:
    """Return the segment breakdown (ms) of one prefill forward for a config, via CUDA-event timing."""
    runtime = harness.runtime
    runtime.phase_aware_policy = phase_aware
    runtime.prefetcher.enabled = prefetch
    runtime.prefetcher.full_layer = full_layer
    runtime.prefetcher.depth = 2
    runtime.grouped_capacity = None
    runtime.prefetcher.layer_popularity.clear()
    for _ in range(warmups):
        harness.run_batch(prompts_of(num_seqs), max_tokens=6)
    t_model, prefetch_sync, miss_fetch, expert_compute, miss = [], [], [], [], []
    for _ in range(iters):
        runtime.time_segments = True
        runtime._seg_events.clear()
        harness._time_model = True
        harness.run_batch(prompts_of(num_seqs), max_tokens=1)      # one prefill forward, no decode
        segments = runtime.flush_segments()
        start_event, end_event = harness._model_events
        runtime.time_segments = False
        harness._time_model = False
        t_model.append(start_event.elapsed_time(end_event))
        prefetch_sync.append(segments.get("prefetch_sync", 0.0))
        miss_fetch.append(segments.get("miss_fetch", 0.0))
        expert_compute.append(segments.get("expert_compute", 0.0))
        miss.append(runtime.needed_total - runtime.hit_total)
    return {"T_model": float(np.mean(t_model)), "prefetch_sync": float(np.mean(prefetch_sync)),
            "miss_fetch": float(np.mean(miss_fetch)), "expert_compute": float(np.mean(expert_compute)),
            "miss": float(np.mean(miss))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/root/models/qwen3-30b")
    parser.add_argument("--num-slots", type=int, default=768)
    parser.add_argument("--batch", type=int, default=16, help="prefill sequences (512 tokens each)")
    args = parser.parse_args()

    harness = OffloadHarness(args.model, num_slots=args.num_slots, quant="fp8",
                             gpu_memory_utilization=0.92, kv_mem_gib=3,
                             max_num_seqs=max(64, args.batch * 2), max_num_batched_tokens=8192)
    seed = [240000]

    def prompts_of(n: int) -> "list[list[int]]":
        seed[0] += 1
        base = seed[0] * 7919
        return [make_prompt(512, seed=base + 1000 * r) for r in range(n)]

    harness.run_batch(prompts_of(4), max_tokens=4)

    configs = [("top-k (budget, no prefetch)  ", False, False, False),
               ("stream on-demand (no prefetch)", True, False, False),
               ("stream BATCHED (full-layer)  ", True, True, True)]
    results = {}
    for name, phase_aware, prefetch, full_layer in configs:
        r = measure(harness, prompts_of, phase_aware, prefetch, full_layer, args.batch)
        results[name] = r
        other = r["T_model"] - r["prefetch_sync"] - r["miss_fetch"] - r["expert_compute"]
        print(f"{name}: T_model={r['T_model']:6.0f}ms  miss={r['miss']:5.0f}  "
              f"[sync={r['prefetch_sync']:4.0f} miss_fetch={r['miss_fetch']:5.0f} "
              f"compute={r['expert_compute']:5.0f} other={other:5.0f}]", flush=True)
    topk = results["top-k (budget, no prefetch)  "]["T_model"]
    stream = results["stream BATCHED (full-layer)  "]["T_model"]
    print(f"\n=> per-layer streaming (batched) vs top-k: {topk:.0f} -> {stream:.0f} ms  "
          f"= {topk / stream:.2f}x faster (expert_compute is shared; the win is fetch handling)")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
