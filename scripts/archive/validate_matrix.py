"""Dynamic-runtime validation matrix (docs/cost_model.md §8): sweep workload shape (ctx, gen) x
arrival rate x cap, measure E2E performance + the operating point (B, E, step_s), then check whether
the cost model picks the E2E-optimal cap in each cell (regret vs the measured best).

Two prediction modes are scored per cell:
  * measured-B (controller): feed each cap's MEASURED (B,E) -> model step_s -> tp; argmax.  Tests the
    lanes/hit ranking given the true operating point (what an online controller that observes B does).
  * a-priori: predict B from KV capacity (b_offered capped by pool); argmax.  Tests pure prediction.

One warm process per cap runs every (workload,rate) cell -> #caps model loads, not #caps x #cells.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable

CAPS = [4, 12, 20, 28]
# workload shapes (ctx, gen, N) spanning decode-heavy / prefill-heavy / balanced
WORKLOADS = [
    ("decode_heavy",  1024, 192, 64),
    ("prefill_heavy", 4096, 48,  48),
    ("balanced",      2048, 96,  64),
]
# (workload_name -> rates); decode/balanced get under+over, prefill gets under+over, one mid cell
CELLS = [
    ("decode_heavy",  0.4), ("decode_heavy",  2.0),
    ("prefill_heavy", 0.4), ("prefill_heavy", 2.0),
    ("balanced",      0.9),
]
WL = {w[0]: w for w in WORKLOADS}

CALIB = "/root/nano-vllm/experiments/260811_0032_costmodel/calib.json"
# dynamic fluctuating-load scenario (ctx, gen, N, rate_schedule) — light→heavy→light so the online
# controller sees regime transitions and emits cap-change 契机 points (run with --dynamic).
DYNAMIC = (1024, 192, 300, [(0, 0.5), (35, 4.0), (95, 0.5)])


def _steady(steps: list, lo: float = 0.3, hi: float = 0.8) -> dict:
    decode_steps = [s for s in steps if s["phase"] == "decode"]
    if len(decode_steps) < 6:
        return {}
    cumfrac = np.cumsum([step["step_s"] for step in decode_steps]); cumfrac = cumfrac / cumfrac[-1]
    window = [step for step, frac in zip(decode_steps, cumfrac) if lo <= frac <= hi] or decode_steps
    return {"B": float(np.mean([step["batch"] for step in window])),
            "step_s": float(np.mean([step["step_s"] for step in window])),
            "E": float(np.mean([step["needed"] for step in window]) / 48), "n": len(window)}


def worker(cap: int, expdir: str) -> None:
    from nanovllm.engine.offload_harness import OffloadHarness
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    for name, rate in CELLS:
        _, ctx, gen, N = WL[name]
        prompts = [make_prompt(ctx, seed=r) for r in range(N)]
        controller = harness.make_controller(ctx, gen, CALIB)          # built-in shadow controller for this cell
        result = harness.run_batch(prompts, max_tokens=gen, rate=rate, step_log=True, controller=controller)
        ttft_values = list(result["ttft"].values())
        output = {"cap": cap, "workload": name, "rate": rate, "ctx": ctx, "gen": gen, "N": N,
               "num_blocks": harness.num_kvcache_blocks, "e2e_tp": result["e2e_tp"],
               "decode_tp": result["decode_tp"], "makespan": result["makespan"],
               "ttft_avg": float(np.mean(ttft_values)) if ttft_values else 0.0, "steady": _steady(result["steps"]),
               "triggers": result["triggers"]}                # cap-change 契机 points from the controller
        with open(os.path.join(expdir, f"{name}_r{rate}_cap{cap}.json"), "w") as f:
            json.dump(output, f)
        print(f"RESULT cap={cap} {name} rate={rate}: E2E={result['e2e_tp']:.1f} "
              f"B={output['steady'].get('B',0):.0f} mkspan={result['makespan']:.0f}s "
              f"triggers={len(result['triggers'] or [])}", flush=True)
    print(f"[matrix] cap={cap} DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)


def dynamic_worker(cap: int, expdir: str) -> None:
    """Fluctuating-load scenario (folds in the old run_shadow): the online controller watches a
    light→heavy→light stream at a fixed cap and emits the cap-change 契机 timeline (no actuation)."""
    from nanovllm.engine.offload_harness import OffloadHarness
    ctx, gen, N, sched = DYNAMIC
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    controller = harness.make_controller(ctx, gen, CALIB)
    prompts = [make_prompt(ctx, seed=r) for r in range(N)]
    print(f"[dynamic] cap={cap} KV={harness.num_kvcache_blocks} blk schedule={sched}", flush=True)
    result = harness.run_batch(prompts, max_tokens=gen, rate_schedule=sched, step_log=True, controller=controller)
    output = {"cap": cap, "ctx": ctx, "gen": gen, "N": N, "schedule": sched,
           "e2e_tp": result["e2e_tp"], "makespan": result["makespan"],
           "triggers": result["triggers"], "regime_evals": controller.evals}
    with open(os.path.join(expdir, f"dynamic_cap{cap}.json"), "w") as f:
        json.dump(output, f)
    print(f"[dynamic] cap={cap} E2E={result['e2e_tp']:.1f} mkspan={result['makespan']:.0f}s", flush=True)
    for event in result["triggers"]:
        move_str = f"→{event['recommend_cap']} (est {event['est_gain_pct']:+.1f}%)" if event["recommend_cap"] != event["cur_cap"] else "→hold"
        print(f"  TRIGGER t={event['t']:6.1f}s load→{event['regime']:12s} cap {event['cur_cap']} {move_str} "
              f"| kv_util={event['kv_util']} B={event['B']:.0f} demand={event['demand']:.0f}", flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_cap(cap: int, expdir: str, dynamic: bool = False) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", expdir]
    if dynamic:
        cmd.append("--dynamic")
    subprocess.run(cmd, env=env)


def report(expdir: str, calib: str) -> None:
    from nanovllm.planner import CostModel, KV_BLOCKS
    cost_model = CostModel(calib)
    rows = [json.load(open(path)) for path in glob.glob(os.path.join(expdir, "*_cap*.json"))]
    cells = sorted({(row["workload"], row["rate"]) for row in rows})
    regrets_a, regrets_b, hits_a, hits_b, num_cells = [], [], 0, 0, 0
    print(f"\n{'workload':>13} {'rate':>5} | {'measured E2E by cap':>34} | {'best':>5} {'A':>4} {'rA%':>5} {'B':>4} {'rB%':>5}")
    for wl, rate in cells:
        by_cap = {row["cap"]: row for row in rows if row["workload"] == wl and row["rate"] == rate}
        caps = sorted(by_cap)
        if len(caps) < 2:
            continue
        e2e = {c: by_cap[c]["e2e_tp"] for c in caps}
        best = max(e2e, key=e2e.get); best_value = e2e[best]
        ctx, gen = by_cap[caps[0]]["ctx"], by_cap[caps[0]]["gen"]
        blocks_per_seq_val = cost_model.blocks_per_seq(ctx, gen)
        max_offered_batch = max(by_cap[c]["steady"].get("B", 0) for c in caps)
        # mode A: measured B/E -> model step_s -> tp
        tp_measured = {c: (by_cap[c]["steady"].get("B", 1) /
                   cost_model.decode_step_s(c, max(1, by_cap[c]["steady"].get("B", 1)), ctx + gen / 2,
                                    by_cap[c]["steady"].get("E"))) for c in caps if by_cap[c]["steady"]}
        # mode B: a-priori capacity B
        anchor = {"cap": caps[len(caps)//2], "ctx": ctx + gen/2, "blocks_per_seq": blocks_per_seq_val, "b_offered": max_offered_batch}
        tp_apriori = {c: cost_model.predict_decode_tp_from_anchor(anchor, c)["tp"] for c in caps}
        pred_best_a = max(tp_measured, key=tp_measured.get) if tp_measured else best
        pred_best_b = max(tp_apriori, key=tp_apriori.get)
        regret_a = (best_value - e2e[pred_best_a]) / best_value * 100
        regret_b = (best_value - e2e[pred_best_b]) / best_value * 100
        regrets_a.append(regret_a); regrets_b.append(regret_b); num_cells += 1
        hits_a += (pred_best_a == best); hits_b += (pred_best_b == best)
        grid = " ".join(f"c{c}:{e2e[c]:.0f}" for c in caps)
        print(f"{wl:>13} {rate:>5} | {grid:>34} | {best:>5} {pred_best_a:>4} {regret_a:>5.1f} {pred_best_b:>4} {regret_b:>5.1f}")
    if num_cells:
        print(f"\n[SUMMARY over {num_cells} cells]")
        print(f"  measured-B (controller): top-1 {hits_a}/{num_cells}  mean regret {np.mean(regrets_a):.1f}%  max {np.max(regrets_a):.1f}%")
        print(f"  a-priori:                top-1 {hits_b}/{num_cells}  mean regret {np.mean(regrets_b):.1f}%  max {np.max(regrets_b):.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=CAPS)
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/matrix_val")
    parser.add_argument("--calib", default="/root/nano-vllm/experiments/260811_0032_costmodel/calib.json")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--dynamic", action="store_true",
                    help="run the fluctuating-load controller scenario (light→heavy→light) instead of the cap grid")
    args = parser.parse_args()
    if args.worker:
        (dynamic_worker if args.dynamic else worker)(args.cap, args.expdir)
        return
    os.makedirs(args.expdir, exist_ok=True)
    if args.dynamic:                                   # controller trigger timeline (folds in run_shadow)
        for cap in args.caps:
            print(f"===== dynamic cap={cap} =====", flush=True)
            run_cap(cap, args.expdir, dynamic=True)
        return
    if not args.report_only:
        for cap in args.caps:
            print(f"===== matrix cap={cap} =====", flush=True)
            run_cap(cap, args.expdir)
    report(args.expdir, args.calib)


if __name__ == "__main__":
    main()
