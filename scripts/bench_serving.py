"""General offline serving benchmark for the pure-GPU expert-offload engine.

Runs a batch-by-batch workload (one burst of `--nreq` requests drains to completion -- the regime
where TTFT is prefill-compute-bound) under one or more expert-cache CONFIGS, and reports
TTFT / prefill time / decode throughput / e2e.  Optionally sweeps the two HBM knobs:

  * --caps  : experts resident PER LAYER (ALL_LAYER_TOPK budget; num_slots = cap * num_layers)
  * --kv    : KV pool size in GiB (fixed, so cap and KV are swept independently)

Two research configs (select with --configs):
  * topk       -- ALL_LAYER_TOPK for BOTH prefill and decode                      (baseline)
  * streaming  -- phase-aware: LAYER_STREAMING prefill + ALL_LAYER_TOPK decode     (Pillar-1)

Streaming needs its rolling window (depth * experts_per_layer) resident, so it has a CAP FLOOR:
below it streaming thrashes and loses to topk (see docs).  The prefix cache is CLEARED before every
run so arms never share KV (a 2nd arm silently inheriting the 1st arm's prefix cache badly skews TTFT).

Example:
  python scripts/bench_serving.py --caps 4 8 16 --kv 7 --configs topk streaming --nreq 64 \
      --out /tmp/bench.json
  python scripts/bench_serving.py --caps 4 6 8 12 16 --kv 4 6 8 10 --configs streaming \
      --nreq 48 --gen 96 --out /tmp/surface.json      # cap x KV surface for the 3D plot
"""
import argparse
import gc
import json
import random
import sys

sys.path.insert(0, "/root/nano-vllm")
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from scripts.bench_common import make_prompt, summarize
from nanovllm.engine.offload_engine import OffloadEngine

# Each config is a (phase_aware, prefetch, full_layer) triple fed to the MoE runtime.  These three
# flags fully determine the prefill expert-cache policy; decode is always ALL_LAYER_TOPK.
CONFIGS: "dict[str, dict[str, bool]]" = {
    "topk":      dict(phase_aware=False, prefetch=False, full_layer=False, chunked=False),  # topk prefill + topk decode
    "streaming": dict(phase_aware=True,  prefetch=True,  full_layer=True,  chunked=False),  # streaming prefill + topk decode
    "chunked":   dict(phase_aware=False, prefetch=False, full_layer=False, chunked=True),   # chunked (decode-maximal) prefill + topk decode
}


def apply_config(runtime, spec: "dict[str, bool]", depth: int = 2) -> None:
    """Set the MoE runtime to a named config (streaming prefill vs top-k prefill)."""
    runtime.phase_aware_policy = spec["phase_aware"]
    runtime.prefetcher.enabled = spec["prefetch"]
    runtime.prefetcher.full_layer = spec["full_layer"]
    runtime.prefetcher.depth = depth
    runtime.prefetcher.layer_popularity.clear()
    runtime.grouped_capacity = None


def clear_prefix_cache(engine: OffloadEngine) -> None:
    """Drop all KV block hashes so the next run does COLD prefill (no cross-run prefix-cache sharing).

    Without this, running two configs on the same prompts in one process lets the 2nd config inherit
    the 1st's cached prompt blocks -> it barely prefills -> its TTFT/e2e are massively (and falsely)
    inflated.  Safe to call between runs: run_batch drains to completion, so all blocks are free."""
    block_manager = engine.scheduler.block_manager
    block_manager.hash_to_block_id.clear()
    for block in block_manager.blocks:
        block.hash = -1
        block.token_ids = []


def make_gen_lengths(dist: str, nreq: int, gen: int, seed: int = 0) -> "list[int] | None":
    """Per-request output lengths for a heterogeneous workload (None -> homogeneous, all = `gen`).

    Heterogeneous output lengths are what make phase switches frequent (sequences finish scattered ->
    KV frees incrementally -> fine prefill waves) -- the regime where Part 2(a) (switch_p2) pays off."""
    if dist == "homogeneous":
        return None
    rng = random.Random(seed)
    if dist == "longtail":       # 70% short + 30% long (mean ~95): realistic serving mix
        return [(rng.randint(24, 56) if rng.random() < 0.7 else rng.randint(160, 280)) for _ in range(nreq)]
    if dist == "uni16_176":
        return [rng.randint(16, 176) for _ in range(nreq)]
    if dist == "uni40_150":
        return [rng.randint(40, 150) for _ in range(nreq)]
    raise ValueError(f"unknown gen dist: {dist}")


def run_one(engine: OffloadEngine, spec: "dict[str, bool]", prompts: "list[list[int]]", gen: int,
            warm: "list[list[int]]", switch_p1: bool = False, switch_p2: bool = False,
            switch_p2_low: float = 0.5, gen_lengths: "list[int] | None" = None) -> dict:
    """Warm, apply the config + phase-switch knobs, clear the prefix cache, then run the burst.

    switch_p1: prefill->decode boundary prefetch (runtime). switch_p2 / switch_p2_low: fewer/larger
    prefill waves (scheduler) -- only meaningful with the `chunked=False` phase-aware configs, and its
    benefit shows under HETEROGENEOUS output lengths / heavy overload (homogeneous has few switches)."""
    engine.run_batch([p[:] for p in warm], max_tokens=6)
    apply_config(engine.runtime, spec)
    engine.runtime.switch_p1 = switch_p1
    engine.scheduler.switch_p2 = switch_p2
    engine.scheduler.switch_p2_low = switch_p2_low
    engine.scheduler.p2_prefilling = False
    clear_prefix_cache(engine)
    engine.scheduler.chunked_prefill = spec["chunked"]
    result = engine.run_batch([p[:] for p in prompts], max_tokens=gen, step_log=True,
                              gen_lengths=gen_lengths)      # step_log=True -> summarize() can count waves
    return summarize(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/root/models/qwen3-30b")
    parser.add_argument("--caps", type=int, nargs="+", default=[8],
                        help="experts resident per layer (num_slots = cap * num_layers)")
    parser.add_argument("--kv", type=float, nargs="+", default=[7.0],
                        help="KV pool size(s) in GiB, swept independently of cap")
    parser.add_argument("--configs", nargs="+", default=["topk", "streaming"], choices=list(CONFIGS))
    parser.add_argument("--nreq", type=int, default=64, help="requests per burst")
    parser.add_argument("--prompt", type=int, default=768, help="prompt length (tokens)")
    parser.add_argument("--gen", type=int, default=112, help="tokens generated per request (homogeneous)")
    parser.add_argument("--gen-dist", default="homogeneous",
                        choices=["homogeneous", "longtail", "uni16_176", "uni40_150"],
                        help="output-length distribution; heterogeneous ones exercise switch_p2")
    parser.add_argument("--quant", default="fp8")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument("--num-layers", type=int, default=48)
    parser.add_argument("--switch-p1", action="store_true",
                        help="Part 1: prefill->decode boundary prefetch (pool-capped, ~2-4%% ceiling)")
    parser.add_argument("--switch-p2", action="store_true",
                        help="Part 2(a): fewer/larger prefill waves (KV-threshold hysteresis); the win "
                             "under heterogeneous overload")
    parser.add_argument("--switch-p2-low", type=float, default=0.5,
                        help="Part 2(a) threshold: start a prefill wave only when KV used <= this")
    parser.add_argument("--out", default=None, help="write per-(cap,kv,config) results as JSON")
    args = parser.parse_args()

    prompts = [list(make_prompt(args.prompt, seed=1000 + r)) for r in range(args.nreq)]
    warm = [list(make_prompt(args.prompt, seed=r)) for r in range(4)]
    gen_lengths = make_gen_lengths(args.gen_dist, args.nreq, args.gen)   # None if homogeneous
    mean_gen = args.gen if gen_lengths is None else sum(gen_lengths) / len(gen_lengths)

    print(f"workload: prompt={args.prompt} gen_dist={args.gen_dist}(mean={mean_gen:.0f}) nreq={args.nreq} "
          f"burst | configs={args.configs} switch_p1={args.switch_p1} "
          f"switch_p2={args.switch_p2}(low={args.switch_p2_low})")
    header = (f"{'cap':>4} {'kv_gib':>6} {'KVblk':>6} {'config':>10} | {'ttft_avg':>8} {'ttft_p99':>8} "
              f"{'jct_avg':>8} {'dec_tp':>7} {'e2e_tp':>7} {'mkspan':>7} {'waves':>5}")
    print(header)
    print("-" * len(header))

    records: "list[dict]" = []
    for cap in args.caps:
        for kv_gib in args.kv:
            try:
                engine = OffloadEngine(args.model, num_slots=cap * args.num_layers, quant=args.quant,
                                       gpu_memory_utilization=args.gpu_mem_util, kv_mem_gib=kv_gib,
                                       topk_per_layer=cap, max_num_seqs=1024, max_num_batched_tokens=8192)
            except (AssertionError, torch.cuda.OutOfMemoryError) as exc:
                print(f"{cap:>4} {kv_gib:>6.1f}  SKIP (infeasible: {exc})")
                continue
            kv_blocks = engine.num_kvcache_blocks
            engine.run_batch([p[:] for p in warm], max_tokens=6)          # initial warm-up
            for config_name in args.configs:
                try:
                    metrics = run_one(engine, CONFIGS[config_name], prompts, args.gen, warm,
                                      switch_p1=args.switch_p1, switch_p2=args.switch_p2,
                                      switch_p2_low=args.switch_p2_low, gen_lengths=gen_lengths)
                except torch.cuda.OutOfMemoryError as exc:
                    print(f"{cap:>4} {kv_gib:>6.1f} {kv_blocks:>6} {config_name:>10} | OOM ({exc})")
                    torch.cuda.empty_cache()
                    continue
                records.append(dict(cap=cap, kv_gib=kv_gib, kv_blocks=kv_blocks,
                                    config=config_name, **metrics))
                print(f"{cap:>4} {kv_gib:>6.1f} {kv_blocks:>6} {config_name:>10} | "
                      f"{metrics['ttft_avg']:>8.2f} {metrics['ttft_p99']:>8.2f} "
                      f"{metrics['jct_avg']:>8.2f} {metrics['decode_tp']:>7.0f} "
                      f"{metrics['e2e_tp']:>7.0f} {metrics['makespan']:>7.1f} {metrics['waves']:>5}",
                      flush=True)
                torch.cuda.empty_cache()
            del engine
            gc.collect()
            torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"args": vars(args), "records": records}, handle, indent=2)
        print(f"\nwrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
    os._exit(0)      # avoid the slow (and driver-risky) teardown of large pinned DMA maps
