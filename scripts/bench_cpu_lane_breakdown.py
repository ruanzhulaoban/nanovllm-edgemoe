"""Breakdown: where does decode-step time go, lane OFF vs lane ON, on ONE workload.

Runs the mixed44 pool (8 long ~4.2k + 36 short ~440, nreq=44, cap=32, unified C=230) twice with
engine.enable_breakdown() — segments per phase: attention / cpu_attention / expert_compute /
miss_fetch / prefetch_sync / other.  The "cpu_attention" segment is GPU-timeline time where the
compute stream waits for the CPU rows' attention results (the stall).

Run: python scripts/bench_cpu_lane_breakdown.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import torch

from scripts.bench_serving import clear_prefix_cache
from nanovllm.engine.offload_engine import OffloadEngine

POOL = "/root/data/mixed_pool.json"


def run(engine, min_ctx, label):
    engine.cpu_lane_min_ctx = min_ctx
    clear_prefix_cache(engine)
    pool = json.load(open(POOL))
    engine.enable_breakdown()
    res = engine.run_batch([p[:] for p in pool["prompts"]], max_tokens=max(pool["gen_lengths"]),
                           gen_lengths=pool["gen_lengths"], step_log=False)
    bd = engine._bd
    engine.breakdown = False
    print(f"\n=== {label} ===")
    print(f"makespan={res['makespan']:.1f}s  decode_s={res['decode_s']:.1f}  "
          f"decode_tp={res['decode_tp']:.1f}  ttft_avg={sum(res['ttft'].values())/len(res['ttft']):.2f}s")
    for ph in ("prefill", "decode", "mixed"):
        b = bd[ph]
        if not b["steps"]:
            continue
        print(f"  [{ph}] steps={b['steps']} fwd={b['forward']:.0f}ms | "
              f"attn={b['attention']:.0f} cpu_attn={b.get('cpu_attention', 0):.0f} "
              f"experts={b['expert_compute']:.0f} miss_fetch={b['miss_fetch']:.0f} "
              f"other={b['other']:.0f}")
    return res


def main() -> None:
    engine = OffloadEngine("/root/models/qwen3-30b", num_slots=32 * 48, quant="fp8",
                           gpu_memory_utilization=0.90, unified_pager=True, unified_total_cells=230,
                           cpu_kv_gib=3.0, cpu_lane_min_ctx=2048,
                           max_num_seqs=1024, max_num_batched_tokens=8192)
    pool = json.load(open(POOL))
    engine.run_batch([pool["prompts"][0][:256]], max_tokens=4)      # warm
    run(engine, 10**9, "lane OFF (cap32 static)")
    run(engine, 2048, "lane ON  (min_ctx=2048)")
    print("\n[DONE]")


if __name__ == "__main__":
    main()
    os._exit(0)
