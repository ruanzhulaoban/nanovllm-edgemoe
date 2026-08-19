"""Broad cost-model validation on the motivation.md configs (docs/cost_model.md §8).

Sweeps the two motivation workloads (prefill_heavy 4096/64/64, decode_heavy 1024/256/128) x rates x
all 8 caps, each cell averaged over 2 Poisson seeds (TTFT/E2E are noisy — see §7e.2).  For every
(type,rate) it reports the E2E-best and TTFT-best cap and scores the cost model two ways:
  * one-shot  : cost model's argmax(E2E)/argmin(TTFT) from the MEASURED operating point (B, mu)
  * greedy    : single-start measured hill-climb (on the seed-averaged curve)
plus the crossover (best cap vs rate) to compare against motivation.md's reported optima.

One warm process per cap runs every (type,rate,seed) cell -> 8 model loads.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable
CALIB = "/root/nano-vllm/experiments/260811_0032_costmodel/calib.json"
CAP_LADDER = [4, 8, 12, 16, 20, 24, 28, 32]
SEEDS = [0]
TYPES = {"prefill_heavy": (4096, 64, 64), "decode_heavy": (1024, 256, 128)}
RATES = [0.3, 0.9, 2.5]                                   # under / saturated / overloaded


def _steady(steps: list) -> dict:
    decode_steps = [s for s in steps if s["phase"] == "decode"]
    if len(decode_steps) < 6:
        return {}
    cumfrac = np.cumsum([step["step_s"] for step in decode_steps]); cumfrac = cumfrac / cumfrac[-1]
    window = [step for step, frac in zip(decode_steps, cumfrac) if 0.3 <= frac <= 0.8] or decode_steps
    return {"B": float(np.mean([step["batch"] for step in window])),
            "step_s": float(np.mean([step["step_s"] for step in window])),
            "E": float(np.mean([step["needed"] for step in window]) / 48)}


def worker(cap: int, expdir: str) -> None:
    from nanovllm.engine.offload_harness import OffloadHarness
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    num_blocks = harness.num_kvcache_blocks
    for tname, (ctx, gen, N) in TYPES.items():
        prompts = [make_prompt(ctx, seed=r) for r in range(N)]
        for rate in RATES:
            replicates = []
            for seed in SEEDS:
                result = harness.run_batch(prompts, max_tokens=gen, rate=rate, step_log=True, seed=seed)
                ttft_values = list(result["ttft"].values())
                decode_steps = [s for s in result["steps"] if s["phase"] == "decode"]
                replicates.append({"e2e": result["e2e_tp"], "ttft": float(np.mean(ttft_values)) if ttft_values else 0.0,
                             "prefill_s": result["prefill_s"], "decode_s": result["decode_s"],
                             "kv_util": float(np.mean([s["kv_used"] for s in decode_steps]) / num_blocks) if decode_steps else 0.0,
                             "makespan": result["makespan"], "steady": _steady(result["steps"])})
            averaged = {"cap": cap, "type": tname, "rate": rate, "ctx": ctx, "gen": gen, "N": N, "num_blocks": num_blocks,
                   "e2e_tp": float(np.mean([rep["e2e"] for rep in replicates])),
                   "ttft_avg": float(np.mean([rep["ttft"] for rep in replicates])),
                   "prefill_s": float(np.mean([rep["prefill_s"] for rep in replicates])),
                   "decode_s": float(np.mean([rep["decode_s"] for rep in replicates])),
                   "kv_util": float(np.mean([rep["kv_util"] for rep in replicates])),
                   "makespan": float(np.mean([rep["makespan"] for rep in replicates])),
                   "steady": replicates[0]["steady"]}
            with open(os.path.join(expdir, f"{tname}_r{rate}_cap{cap}.json"), "w") as f:
                json.dump(averaged, f)
            print(f"RESULT cap={cap} {tname} r{rate}: E2E={averaged['e2e_tp']:.1f} TTFT={averaged['ttft_avg']:.1f}", flush=True)
    print(f"[motivation] cap={cap} DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _greedy(vals: dict, start: int, maximize: bool) -> tuple[int, int]:
    better = (lambda a, b: a > b) if maximize else (lambda a, b: a < b)
    current = CAP_LADDER.index(start); probed = {current}
    while True:
        moved = False
        for i in (current - 1, current + 1):
            if 0 <= i < len(CAP_LADDER) and CAP_LADDER[i] in vals:
                probed.add(i)
                if better(vals[CAP_LADDER[i]], vals[CAP_LADDER[current]]):
                    current = i; moved = True; break
        if not moved:
            break
    return CAP_LADDER[current], len(probed)


def report(expdir: str) -> None:
    from nanovllm.planner import CostModel
    cost_model = CostModel(CALIB)
    rows = [json.load(open(path)) for path in glob.glob(os.path.join(expdir, "*_cap*.json"))]
    cells = defaultdict(dict)
    for row in rows:
        cells[(row["type"], row["rate"])][row["cap"]] = row
    oneshot_regrets, greedy_regrets, ttft_greedy_regrets = [], [], []
    print(f"\n{'type':>13} {'rate':>4} | {'E2E-best':>8} {'1shot':>6} {'greedy':>7} | {'TTFT-best':>9} {'greedy':>7}")
    best_by = defaultdict(dict)
    for (workload, rate) in sorted(cells, key=str):
        by_cap = cells[(workload, rate)]; caps = sorted(by_cap)
        if len(caps) < 4:
            continue
        e2e = {c: by_cap[c]["e2e_tp"] for c in caps}
        ttft = {c: by_cap[c]["ttft_avg"] for c in caps}
        ctx, gen = by_cap[caps[0]]["ctx"], by_cap[caps[0]]["gen"]
        e2e_best = max(e2e, key=e2e.get); ttft_best = min(ttft, key=ttft.get)
        e2e_pred = {c: (by_cap[c]["steady"].get("B", 1) /
                      cost_model.decode_step_s(c, max(1, by_cap[c]["steady"].get("B", 1)), ctx + gen / 2,
                                       by_cap[c]["steady"].get("E"))) for c in caps if by_cap[c]["steady"]}
        oneshot_best = max(e2e_pred, key=e2e_pred.get) if e2e_pred else e2e_best
        greedy_best, _ = _greedy(e2e, 16, True); ttft_greedy_best, _ = _greedy(ttft, 16, False)
        regret_os = (e2e[e2e_best] - e2e[oneshot_best]) / e2e[e2e_best] * 100
        regret_gr = (e2e[e2e_best] - e2e[greedy_best]) / e2e[e2e_best] * 100
        regret_ttft = (ttft[ttft_greedy_best] - ttft[ttft_best]) / max(ttft[ttft_best], 0.1) * 100
        oneshot_regrets.append(regret_os); greedy_regrets.append(regret_gr); ttft_greedy_regrets.append(regret_ttft)
        best_by[workload][rate] = e2e_best
        print(f"{workload:>13} {rate:>4} | c{e2e_best:<2}{'':4} c{oneshot_best}({regret_os:.0f}%) c{greedy_best}({regret_gr:.0f}%) | "
              f"c{ttft_best}{'':5} c{ttft_greedy_best}({regret_ttft:.0f}%)")
    if oneshot_regrets:
        print(f"\n[SUMMARY over {len(oneshot_regrets)} motivation cells]")
        print(f"  E2E_tp: one-shot regret {np.mean(oneshot_regrets):.1f}%  greedy {np.mean(greedy_regrets):.1f}%")
        print(f"  TTFT  : greedy regret {np.mean(ttft_greedy_regrets):.1f}%")
        print("  E2E-best cap vs rate (crossover):")
        for workload in best_by:
            print(f"    {workload}: " + "  ".join(f"r{rate}->c{best_by[workload][rate]}" for rate in sorted(best_by[workload])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=CAP_LADDER)
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/motivation_val")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.cap, args.expdir)
        return
    os.makedirs(args.expdir, exist_ok=True)
    if not args.report_only:
        for cap in args.caps:
            print(f"===== motivation cap={cap} =====", flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
            subprocess.run([PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", args.expdir], env=env)
    report(args.expdir)


if __name__ == "__main__":
    main()
