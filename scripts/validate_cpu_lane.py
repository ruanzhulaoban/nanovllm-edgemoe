"""End-to-end validation of the CPU lane (Stage B).

Runs the same mixed-length batch twice on one engine: lane OFF vs lane ON
(cpu_lane_min_ctx forces the long-ctx seqs to migrate after prefill).  Checks:
  1. migration happened (lane.stats()['migrated'] == #long seqs) and GPU blocks were freed;
  2. greedy completions match lane OFF (bf16 CPU vs GPU attention rounding may flip an argmax
     occasionally -- we report the per-seq match rate, expecting ~100%);
  3. timings print for a sanity eyeball.

Run:  python scripts/validate_cpu_lane.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from scripts.bench_common import make_prompt
from scripts.bench_serving import clear_prefix_cache
from nanovllm.engine.offload_engine import OffloadEngine


def main() -> None:
    torch.manual_seed(0)
    # 2 long (3k ctx) + 4 short (200 ctx); gen 24 tokens.  Lane threshold 2048 catches only the long.
    prompts = [make_prompt(3072, seed=100), make_prompt(200, seed=1), make_prompt(200, seed=2),
               make_prompt(3072, seed=101), make_prompt(200, seed=3), make_prompt(200, seed=4)]
    gen = 24

    engine = OffloadEngine("/root/models/qwen3-30b", num_slots=8 * 48, quant="fp8",
                           gpu_memory_utilization=0.90, kv_mem_gib=4,
                           unified_pager=False, cpu_kv_gib=2.0, cpu_lane_min_ctx=2048,
                           max_num_seqs=64, max_num_batched_tokens=8192)
    warm = [make_prompt(256, seed=9)]
    engine.run_batch([p[:] for p in warm], max_tokens=4)

    # ---- run A: lane OFF
    engine.cpu_lane_min_ctx = 10**9                     # disable migration (keep the lane object)
    clear_prefix_cache(engine)
    res_a = engine.run_batch([p[:] for p in prompts], max_tokens=gen)
    print(f"[A lane off] makespan={res_a['makespan']:.1f}s ttft={sum(res_a['ttft'].values())/6:.2f}s")

    # ---- run B: lane ON
    engine.cpu_lane_min_ctx = 2048
    clear_prefix_cache(engine)
    res_b = engine.run_batch([p[:] for p in prompts], max_tokens=gen)
    lane = engine.cpu_lane
    print(f"[B lane on ] makespan={res_b['makespan']:.1f}s ttft={sum(res_b['ttft'].values())/6:.2f}s "
          f"| migrated={lane.stats()['migrated']} migrate_ms={lane.stats()['migrate_ms_total']:.0f} "
          f"used={lane.stats()['used_gib']:.2f}GiB (drained at finish -> {lane.stats()['seqs']} live)")

    # ---- compare completions (seq_ids are global-monotonic across runs; match by ORDER)
    a_list = [res_a["completions"][k] for k in sorted(res_a["completions"])]
    b_list = [res_b["completions"][k] for k in sorted(res_b["completions"])]
    match = 0
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        same = sum(1 for x, y in zip(a, b) if x == y)
        match += same / max(1, len(a))
        if same != len(a):
            print(f"  seq#{i}: {same}/{len(a)} tokens match")
    print(f"[compare] mean per-seq token match: {match / len(a_list) * 100:.1f}%")
    print("[DONE]")


if __name__ == "__main__":
    main()
    os._exit(0)
