"""Cap × CPU-lane sweep on the mixed44 workload (8 long + 36 short, nreq=44, unified C=230).

Per cap in --caps, three arms on ONE engine (loaded once per cap):
  static      -- topk, no lane
  lane        -- cpu lane on (min_ctx=2048), no grow (freed KV stays KV)
  lane+grow   -- cpu lane on + adaptive boundary (freed KV flips to expert slots -> hit up)

Every arm runs with enable_breakdown() so the decode phase splits into attention / cpu_attention /
expert_compute / miss_fetch / other -- the point is to see hit↑ and miss_fetch↓ as cap×lane vary.

Run:  python -u scripts/bench_cap_lane_sweep.py --caps 8 16 24 32 --out /root/data/exp/sweep.json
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

POOL = "/root/data/mixed_pool.json"
NREQ = None


def run_arm(engine, prompts, gens, arm: str, cap: int) -> dict:
    """static | lane | lane+grow on the mixed pool; breakdown on."""
    engine.cyclic_on = False
    engine.scheduler.cyclic_on = False
    engine.auto_grow_on = False
    engine.adaptive_on = False
    engine.scheduler.cyclic_prefill_allowed = True
    if engine.allocator is not None:
        extra = engine.allocator.expert_cells - engine._init_expert_cells
        if extra > 0:
            engine.cache.unpin_all()
            engine.shrink_cap(extra)
    apply_config(engine.runtime, CONFIGS["topk"])         # 三臂 prefill 统一 topk,隔离变量只有 lane/grow
    import os as _os                                    # MoE 优化旋钮(实验用)
    if _os.environ.get("NVLM_BATCH_MISS") == "0": engine.runtime.batch_miss = False
    engine.cpu_lane_min_ctx = 2048 if "lane" in arm else 10**9
    if "grow" in arm:
        engine.enable_adaptive(buffer_blocks=12)
    clear_prefix_cache(engine)
    engine.enable_breakdown()
    res = engine.run_batch([p[:] for p in prompts], max_tokens=max(gens),
                           gen_lengths=gens, step_log=True)
    engine.breakdown = False
    engine.runtime.time_segments = False
    out = summarize(res)
    out["arm"] = arm
    out["cap"] = cap
    dec = engine._bd["decode"]
    out["dec_steps"] = dec["steps"]
    out["dec_fwd_s"] = dec["forward"] / 1000
    out["dec_miss_fetch_s"] = dec["miss_fetch"] / 1000
    out["dec_expert_compute_s"] = dec["expert_compute"] / 1000
    out["dec_attention_s"] = dec["attention"] / 1000
    out["dec_cpu_attn_s"] = dec.get("cpu_attention", 0.0) / 1000
    out["dec_other_s"] = dec["other"] / 1000
    if engine.cpu_lane is not None:
        st = engine.cpu_lane.stats()
        out["lane_migrated_cum"] = st["migrated"]          # 累计(含前几臂;差分读)
    out["cap_peak"] = (engine._cap_peak_cells * engine.allocator.slots_per_cell
                       // engine.cfg["num_hidden_layers"]) if engine.allocator is not None else 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--pool", default=POOL)
    ap.add_argument("--nreq", type=int, default=None)
    ap.add_argument("--model", default="/root/models/qwen3-30b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arms", nargs="+", default=["static", "lane", "lane+grow"])
    ap.add_argument("--quant", default="fp8")
    ap.add_argument("--unified-cells", type=int, default=230,
                    help="0 = 不开 unified pager(纯静态对照,不走 pager)")
    args = ap.parse_args()

    pool = json.load(open(args.pool))
    prompts = [p[:] for p in pool["prompts"][:args.nreq]]
    gens = pool["gen_lengths"][:args.nreq]
    warm = [prompts[0][:256]]

    print(f"{'cap':>4} {'arm':>10} | {'decB':>4} {'hit':>6} {'swp/st':>6} | "
          f"{'mf_s':>6} {'exp_s':>6} {'attn_s':>6} {'cpu_s':>5} | "
          f"{'dec_tp':>6} {'e2e':>6} {'ttft':>6} {'mksp':>6} | cap峰值")
    results = []
    for cap in args.caps:
        import json as _j, os as _os
        _nl = _j.load(open(_os.path.join(args.model, "config.json")))["num_hidden_layers"]
        engine = OffloadEngine(args.model, num_slots=cap * _nl, quant=args.quant,
                               gpu_memory_utilization=0.90, unified_pager=args.unified_cells > 0,
                               unified_total_cells=args.unified_cells or None,
                               cpu_kv_gib=3.0, cpu_lane_min_ctx=2048,
                               max_num_seqs=1024, max_num_batched_tokens=8192)
        engine.run_batch([p[:] for p in warm], max_tokens=4)
        try:
            for arm in args.arms:
                out = run_arm(engine, prompts, gens, arm, cap)
                results.append(out)
                print(f"{cap:>4} {arm:>10} | {out.get('dec_batch', 0):>4.0f} "
                      f"{out.get('dec_hit_rate', 0):>6.3f} {out.get('dec_swaps_step', 0):>6.0f} | "
                      f"{out['dec_miss_fetch_s']:>6.1f} {out['dec_expert_compute_s']:>6.1f} "
                      f"{out['dec_attention_s']:>6.1f} {out['dec_cpu_attn_s']:>5.1f} | "
                      f"{out['decode_tp']:>6.1f} {out['e2e_tp']:>6.1f} {out['ttft_avg']:>6.2f} "
                      f"{out['makespan']:>6.0f} | {out['cap_peak']}", flush=True)
        finally:
            from nanovllm.engine.expert_offload import set_active_runtime
            set_active_runtime(None)                       # 全局 runtime 句柄会钉住旧引擎的 GPU 池
            del engine
            import gc; gc.collect()                    # 打破 runtime/cache/model 循环引用
            torch.cuda.empty_cache()
    if args.out:
        json.dump({"args": vars(args), "results": results}, open(args.out, "w"), indent=2)
        print(f"wrote {len(results)} -> {args.out}")


if __name__ == "__main__":
    main()
    os._exit(0)
