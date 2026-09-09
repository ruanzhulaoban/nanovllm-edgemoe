"""Varying-load comparison (real_dataset_baselines.md §8): static caps vs cyclic vs adaptive.

Non-homogeneous Poisson arrivals with a rate ladder (low -> high -> low), burstgpt pool prompts,
per-request gen lengths.  Arms:
  * sCAP    -- static expert pool of cap experts/layer (boundary fixed after construction)
  * cyclic  -- streaming prefill + wave gate + decode grow (enable_cyclic)
  * adaptive-- continuous bidirectional boundary control (enable_adaptive)

All arms run on the SAME unified arena (C cells) so HBM is identical; static arms just never move
the boundary.  Mirrors the 3090 protocol: rate ladder 0.5 -> 3.0 -> 0.5 req/s, 40 s per leg,
burstgpt pool, NREQ=150, unified_total_cells=230, min-cap = 8 experts/layer.

ONE ARM PER PROCESS (the container's 120 GiB cgroup RAM limit kills in-process engine reload
loops).  Results append to --out across invocations.

Run:  python scripts/bench_varying_load.py --arms adaptive --out /root/data/exp/F_varying.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from scripts.bench_common import summarize
from scripts.bench_serving import CONFIGS, apply_config, clear_prefix_cache
from nanovllm.engine.offload_engine import OffloadEngine

RATE_LADDER = [(0.0, 0.5), (40.0, 3.0), (80.0, 0.5)]     # (t_break_s, req/s) — 3090 protocol


def run_arm(engine, pool_prompts, gen_lengths, arm: str, nreq: int) -> dict:
    """One arm: reset cyclic/adaptive state, shrink boundary back to min-cap, apply config, run."""
    eng = engine
    eng.cyclic_on = False
    eng.scheduler.cyclic_on = False
    eng.auto_grow_on = False
    eng.adaptive_on = False
    eng.scheduler.cyclic_prefill_allowed = True
    if eng.allocator is not None:
        extra = eng.allocator.expert_cells - eng._init_expert_cells
        if extra > 0:
            eng.cache.unpin_all()
            eng.shrink_cap(extra)
    if arm.startswith("cyclic"):
        apply_config(eng.runtime, CONFIGS["streaming"])    # dynamic arms build on phase-aware streaming
        clear_prefix_cache(eng)
        eng.enable_cyclic(reprefill_frac=0.4)
    elif arm.startswith("adaptive"):
        apply_config(eng.runtime, CONFIGS["streaming"])
        clear_prefix_cache(eng)
        eng.enable_adaptive(buffer_blocks=12)
    else:                                            # static sCAP: top-k static, no prefetch
        apply_config(eng.runtime, CONFIGS["topk"])
        clear_prefix_cache(eng)
    result = eng.run_batch([p[:] for p in pool_prompts[:nreq]], max_tokens=max(gen_lengths[:nreq]),
                           rate_schedule=RATE_LADDER, step_log=True,
                           gen_lengths=gen_lengths[:nreq], seed=0)
    out = summarize(result)
    out["arm"] = arm
    out["cap_peak"] = eng._cap_peak_cells * eng.allocator.slots_per_cell // eng.cfg["num_hidden_layers"]
    out["switch_ms"] = eng._switch_ms
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/qwen3-30b")
    ap.add_argument("--pool", default="/root/data/burstgpt_pool.json")
    ap.add_argument("--nreq", type=int, default=150)
    ap.add_argument("--cap", type=int, default=8, help="construction cap (min-cap floor for dynamic arms)")
    ap.add_argument("--unified-cells", type=int, default=230)
    ap.add_argument("--cpu-kv-gib", type=float, default=None)
    ap.add_argument("--cpu-lane-min-ctx", type=int, default=None,
                    help="lane 阈值;仅当臂名含 'lane' 时生效(如 adaptive+lane)")
    ap.add_argument("--arms", nargs="+", required=True,
                    help="a SINGLE arm per process: s4/s8/s16/s24/s32/cyclic/adaptive")
    ap.add_argument("--out", default=None, help="JSON path; the arm's result APPENDS to it")
    args = ap.parse_args()
    assert len(args.arms) == 1, "one arm per process (container RAM limit) — --arms s16"
    arm = args.arms[0]

    pool = json.load(open(args.pool))
    prompts_all = [p[:] for p in pool["prompts"][:args.nreq]]
    gen_all = pool["gen_lengths"][:args.nreq]

    construct_cap = int(arm[1:]) if arm.startswith("s") else args.cap
    lane_kw = ({"cpu_kv_gib": args.cpu_kv_gib, "cpu_lane_min_ctx": args.cpu_lane_min_ctx}
               if "lane" in arm else {})
    engine = OffloadEngine(args.model, num_slots=construct_cap * 48, quant="fp8",
                           gpu_memory_utilization=0.90, topk_per_layer=construct_cap,
                           max_num_seqs=1024, max_num_batched_tokens=8192,
                           unified_pager=True, unified_total_cells=args.unified_cells,
                           **lane_kw)
    warm = [prompts_all[i % 4][:] for i in range(4)]
    engine.run_batch(warm, max_tokens=6)
    out = run_arm(engine, prompts_all, gen_all, arm, args.nreq)
    print(f"[{arm}] makespan={out['makespan']:.0f} e2e={out['e2e_tp']:.1f} "
          f"ttft={out['ttft_avg']:.2f} jct={out['jct_avg']:.0f} cap_peak={out['cap_peak']} "
          f"switch_ms={out['switch_ms']:.0f}", flush=True)
    del engine
    torch.cuda.empty_cache()

    if args.out:
        data = {"args": vars(args), "rate_ladder": RATE_LADDER, "results": []}
        if os.path.exists(args.out):
            data = json.load(open(args.out))
        data["results"] = [r for r in data["results"] if r["arm"] != arm] + [out]
        json.dump(data, open(args.out, "w"), indent=2)
        print(f"wrote arm {arm} -> {args.out} ({len(data['results'])} arms total)")


if __name__ == "__main__":
    main()
    os._exit(0)
