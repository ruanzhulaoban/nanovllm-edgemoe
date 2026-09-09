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
CONFIGS: "dict[str, dict]" = {
    "topk":      dict(phase_aware=False, prefetch=False, full_layer=False, chunked=False, cyclic=False),  # topk prefill + topk decode
    "streaming": dict(phase_aware=True,  prefetch=True,  full_layer=True,  chunked=False, cyclic=False),  # streaming prefill + topk decode
    "chunked":   dict(phase_aware=False, prefetch=False, full_layer=False, chunked=True,  cyclic=False),  # chunked (decode-maximal) prefill + topk decode
    # global pool: 不分阶段全用 ALL_LAYER_TOPK,但 topk_per_layer=num_slots(无每层配额)-> 全局 LRU
    "global":         dict(phase_aware=False, prefetch=False, full_layer=False, chunked=False, cyclic=False, global_pool=True),  # 全局池 (无 chunk)
    "global_chunked": dict(phase_aware=False, prefetch=False, full_layer=False, chunked=True,  cyclic=False, global_pool=True),  # 全局池 + chunk
    # cyclic 流水线: streaming prefill 打满 KV 聚一个 wave -> top-k decode(释放的 KV 逐步变 expert
    # cache 提命中)-> 完成 reprefill_frac 的 batch 后 shrink 回 min-cap 重新 prefill。需 --unified。
    "cyclic":    dict(phase_aware=True,  prefetch=True,  full_layer=True,  chunked=False, cyclic=True,
                      reprefill_frac=0.4),
    # adaptive 连续双向边界(无 wave gate, prefill 随到随进; 每步按 free KV 水位 ±1 cell): 需 --unified。
    "adaptive":  dict(phase_aware=True,  prefetch=True,  full_layer=True,  chunked=False, cyclic=False,
                      adaptive=True),
    # 只开边界 grow/shrink、不开 streaming prefill(分离 boundary 与 pillar-1 的叠加效应)
    "topk_adaptive": dict(phase_aware=False, prefetch=False, full_layer=False, chunked=False,
                          cyclic=False, adaptive=True),
}


def apply_config(runtime, spec: "dict[str, bool]", depth: int = 2) -> None:
    """Set the MoE runtime to a named config (streaming prefill vs top-k prefill)."""
    runtime.phase_aware_policy = spec["phase_aware"]
    runtime.prefetcher.enabled = spec["prefetch"]
    runtime.prefetcher.full_layer = spec["full_layer"]
    runtime.prefetcher.depth = depth
    runtime.prefetcher.layer_popularity.clear()
    runtime.grouped_capacity = None
    # per-layer 配额(topk_per_layer=cap)vs 全局池(=num_slots -> 无每层配额 = 全局 LRU)
    cache = runtime.cache
    cache.topk_per_layer = (cache.num_slots if spec.get("global_pool", False)
                            else max(1, cache.num_slots // cache.num_layers))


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
            warm: "list[list[int]]", switch_p2: bool = False,
            switch_p2_low: float = 0.5, gen_lengths: "list[int] | None" = None, depth: int = 2) -> dict:
    """Warm, apply the config + phase-switch knobs, clear the prefix cache, then run the burst.

    switch_p2 / switch_p2_low: fewer/larger prefill waves (scheduler) -- only meaningful with the
    `chunked=False` phase-aware configs; benefit shows under HETEROGENEOUS output / heavy overload."""
    # 先重置上一个 config 可能留下的 cyclic 状态(必须在 warm 之前:否则 warm 会在旧的 cyclic-on /
    # 已 grow 的边界上跑,把状态搞乱)。再把边界 shrink 回构造时的 min-cap,恢复满 KV。
    engine.cyclic_on = False; engine.scheduler.cyclic_on = False; engine.auto_grow_on = False
    engine.adaptive_on = False
    engine.scheduler.cyclic_prefill_allowed = True
    if getattr(engine, "unified_pager", False) and engine.allocator is not None:
        extra = engine.allocator.expert_cells - engine._init_expert_cells
        if extra > 0:
            engine.cache.unpin_all()
            engine.shrink_cap(extra)             # expert->KV,恢复满 KV
    engine.run_batch([p[:] for p in warm], max_tokens=6)
    apply_config(engine.runtime, spec, depth=depth)
    engine.scheduler.switch_p2 = switch_p2
    engine.scheduler.switch_p2_low = switch_p2_low
    engine.scheduler.p2_prefilling = False
    clear_prefix_cache(engine)
    engine.scheduler.chunked_prefill = spec["chunked"]
    if spec.get("cyclic"):
        assert engine.unified_pager, "cyclic config 需要 --unified(可移动边界的共享 arena)"
        engine.enable_cyclic(reprefill_frac=spec.get("reprefill_frac", 0.4))
    if spec.get("adaptive"):
        assert engine.unified_pager, "adaptive config 需要 --unified(可移动边界的共享 arena)"
        engine.enable_adaptive(buffer_blocks=12)
    result = engine.run_batch([p[:] for p in prompts], max_tokens=gen, step_log=True,
                              gen_lengths=gen_lengths)      # step_log=True -> summarize() can count waves
    out = summarize(result)
    if spec.get("cyclic"):                                 # 记录相位切换次数 + decode 中途真实 cap 峰值
        L = engine.cfg["num_hidden_layers"]; spc = engine.allocator.slots_per_cell
        out["cyc_switches"] = len(engine.cyclic_events)
        out["cyc_cap_min"] = engine._init_expert_cells * spc // L
        out["cyc_cap_max"] = engine._cap_peak_cells * spc // L
    if spec.get("adaptive"):                               # 记录 cap 峰值 + 边界切换累计耗时
        L = engine.cfg["num_hidden_layers"]; spc = engine.allocator.slots_per_cell
        out["ada_cap_max"] = engine._cap_peak_cells * spc // L
        out["ada_switch_ms"] = engine._switch_ms
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/root/models/qwen3-30b")
    parser.add_argument("--caps", type=int, nargs="+", default=[8],
                        help="experts resident per layer (num_slots = cap * num_layers)")
    parser.add_argument("--kv", nargs="+", default=["7"],
                        help="KV pool size(s): a GiB number, or 'auto' = all HBM left after weights+expert "
                             "pool (the CONSTRAINED cap↔KV sweep — grows expert pool, KV shrinks to fit)")
    parser.add_argument("--depth", type=int, default=2,
                        help="streaming prefetch depth; window=(depth+1)*num_experts sets the prefill "
                             "floor (num_slots must be >= it). smaller depth lowers the floor")
    parser.add_argument("--configs", nargs="+", default=["topk", "streaming"], choices=list(CONFIGS))
    parser.add_argument("--nreq", type=int, default=64, help="requests per burst")
    parser.add_argument("--nreqs", type=int, nargs="+", default=None,
                        help="exp-A: sweep burst size B (innermost loop, reuses the engine so the "
                             "30B expert pool is loaded once per (cap,kv) instead of once per B)")
    parser.add_argument("--prompt", type=int, default=768, help="prompt length (tokens)")
    parser.add_argument("--gen", type=int, default=112, help="tokens generated per request (homogeneous)")
    parser.add_argument("--gen-dist", default="homogeneous",
                        choices=["homogeneous", "longtail", "uni16_176", "uni40_150"],
                        help="output-length distribution; heterogeneous ones exercise switch_p2")
    parser.add_argument("--quant", default="fp8")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument("--num-layers", type=int, default=48)
    parser.add_argument("--switch-p2", action="store_true",
                        help="Part 2(a): fewer/larger prefill waves (KV-threshold hysteresis); the win "
                             "under heterogeneous overload")
    parser.add_argument("--switch-p2-low", type=float, default=0.5,
                        help="Part 2(a) threshold: start a prefill wave only when KV used <= this")
    parser.add_argument("--out", default=None, help="write per-(cap,kv,config) results as JSON")
    parser.add_argument("--pool", default=None,
                        help="从 pool json 读真实 prompt+gen_lengths(ShareGPT/longbench/burstgpt);覆盖合成 make_prompt")
    parser.add_argument("--unified", action="store_true",
                        help="expert/KV 共用可移动边界的 super-cell arena(cyclic 必需;静态 config 在其上固定边界跑)")
    parser.add_argument("--unified-cells", type=int, default=None,
                        help="共享 arena 的 super-cell 数 C(--unified 时);None=按 KV 预算自动")
    parser.add_argument("--cpu-kv-gib", type=float, default=None, help="CPU lane KV 预算(GiB)")
    parser.add_argument("--cpu-lane-min-ctx", type=int, default=None,
                        help="CPU lane: prompt >= 此 token 数的序列在 prefill 完成后迁往 CPU attention")
    args = parser.parse_args()
    if "cyclic" in args.configs:
        args.unified = True                  # cyclic 需要可移动边界的共享 arena
    nreqs = args.nreqs or [args.nreq]
    if args.pool:                                     # 真实数据集: prompt+变长 gen 从 pool 读
        import json as _json
        _pool = _json.load(open(args.pool))
        prompts_all = [p[:] for p in _pool["prompts"][:max(nreqs)]]
        gen_all = _pool["gen_lengths"][:max(nreqs)]
        warm = [prompts_all[i % len(prompts_all)][:] for i in range(4)]
    else:                                             # 合成: 固定长度 make_prompt + 可选异构 gen
        prompts_all = [list(make_prompt(args.prompt, seed=1000 + r)) for r in range(max(nreqs))]
        warm = [list(make_prompt(args.prompt, seed=r)) for r in range(4)]
        gen_all = make_gen_lengths(args.gen_dist, max(nreqs), args.gen)      # None if homogeneous
    mean_gen = args.gen if gen_all is None else sum(gen_all) / len(gen_all)

    kvs = [None if str(k).lower() == "auto" else float(k) for k in args.kv]   # None -> auto (remaining HBM)
    if args.pool:                                     # 真实数据集: 显示数据集名 + 真实 prompt/gen 长度分布
        import os as _os
        _pl = sorted(len(p) for p in prompts_all)
        _src = _os.path.basename(args.pool).replace("_pool.json", "")
        print(f"workload: pool={_src} prompt(p50={_pl[len(_pl)//2]} mean={sum(_pl)/len(_pl):.0f}) "
              f"gen(mean={mean_gen:.0f}, per-req ignore_eos) nreq={args.nreq} burst | "
              f"configs={args.configs} depth={args.depth}")
    else:
        print(f"workload: prompt={args.prompt} gen_dist={args.gen_dist}(mean={mean_gen:.0f}) nreq={args.nreq} "
              f"burst | configs={args.configs} depth={args.depth} "
              f"switch_p2={args.switch_p2}(low={args.switch_p2_low})")
    floor_slots = (args.depth + 1) * 128       # streaming window ~ prefill's num_slots floor
    header = (f"{'cap':>4} {'B':>4} {'KVblk':>6} {'config':>8} | {'decB':>5} {'d(B)':>6} {'hit':>6} "
              f"{'swp/st':>7} {'dec_tp':>7} {'e2e_tp':>7} {'ttft':>7} {'mkspan':>7} {'waves':>5}")
    print(header)
    print("-" * len(header))

    records: "list[dict]" = []
    for cap in args.caps:
        slots = cap * args.num_layers
        floor = "" if slots >= floor_slots else "  ⚠<prefill-floor"   # streaming will thrash below the floor
        for kv_gib in kvs:
            kv_lbl = "auto" if kv_gib is None else f"{kv_gib:.1f}"
            try:
                engine = OffloadEngine(args.model, num_slots=slots, quant=args.quant,
                                       gpu_memory_utilization=args.gpu_mem_util, kv_mem_gib=kv_gib,
                                       topk_per_layer=cap, max_num_seqs=1024, max_num_batched_tokens=8192,
                                       unified_pager=args.unified, unified_total_cells=args.unified_cells,
                                       cpu_kv_gib=args.cpu_kv_gib, cpu_lane_min_ctx=args.cpu_lane_min_ctx)
            except (AssertionError, torch.cuda.OutOfMemoryError) as exc:
                print(f"{cap:>4} {slots:>5} {kv_lbl:>6}  SKIP (infeasible: {exc})")
                continue
            kv_blocks = engine.num_kvcache_blocks
            engine.run_batch([p[:] for p in warm], max_tokens=6)          # initial warm-up
            for nreq in nreqs:
              prompts = prompts_all[:nreq]
              gen_lengths = None if gen_all is None else gen_all[:nreq]
              for config_name in args.configs:
                try:
                    metrics = run_one(engine, CONFIGS[config_name], prompts, args.gen, warm,
                                      switch_p2=args.switch_p2, switch_p2_low=args.switch_p2_low,
                                      gen_lengths=gen_lengths, depth=args.depth)
                except torch.cuda.OutOfMemoryError as exc:
                    print(f"{cap:>4} {nreq:>4} {kv_blocks:>6} {config_name:>8} | OOM ({exc})", flush=True)
                    torch.cuda.empty_cache()
                    continue
                records.append(dict(cap=cap, slots=slots, nreq=nreq, kv_gib=kv_gib, kv_blocks=kv_blocks,
                                    depth=args.depth, config=config_name, **metrics))
                print(f"{cap:>4} {nreq:>4} {kv_blocks:>6} {config_name:>8} | "
                      f"{metrics.get('dec_batch', float('nan')):>5.0f} "
                      f"{metrics.get('dec_dB', float('nan')):>6.1f} "
                      f"{metrics.get('dec_hit_rate', float('nan')):>6.3f} "
                      f"{metrics.get('dec_swaps_step', float('nan')):>7.0f} "
                      f"{metrics['decode_tp']:>7.0f} {metrics['e2e_tp']:>7.0f} "
                      f"{metrics['ttft_avg']:>7.2f} {metrics['makespan']:>7.1f} "
                      f"{metrics['waves']:>5}{floor}", flush=True)
                torch.cuda.empty_cache()
            del engine
            from nanovllm.engine.expert_offload import set_active_runtime
            set_active_runtime(None)          # 全局 runtime 句柄会钉住旧引擎的 GPU 池
            gc.collect()
            torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"args": vars(args), "records": records}, handle, indent=2)
        print(f"\nwrote {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
    os._exit(0)      # avoid the slow (and driver-risky) teardown of large pinned DMA maps
