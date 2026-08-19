"""Random-config validation of the cost model + greedy cap search (docs/cost_model.md §8).

Sample RANDOM workloads (ctx, gen, N, rate), full cap-sweep each, measure E2E_tp + TTFT + operating
point.  Then two ways to pick the best cap:
  * one-shot: the cost model's argmax(E2E)/argmin(TTFT) using the MEASURED operating point (μ, B).
  * greedy:   hill-climb from a random start cap, stepping one grid at a time, MEASURING at each cap and
              moving to an improving neighbor — robust to one-shot inaccuracy (probes ~half the caps).

One warm process per cap runs all configs → #caps model loads.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable
CALIB = "/root/nano-vllm/experiments/260811_0032_costmodel/calib.json"
CAP_LADDER = [4, 8, 12, 16, 20, 24, 28, 32]


def sample_configs(k: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    configs = []
    for i in range(k):
        ctx = rng.choice([512, 768, 1024, 1536, 2048, 3072, 4096])
        gen = rng.choice([48, 96, 128, 192, 256])
        N = rng.choice([32, 48, 64, 96, 128])
        rate = rng.choice([0.4, 0.9, 1.5, 2.5])
        configs.append({"id": i, "ctx": ctx, "gen": gen, "N": N, "rate": rate})
    return configs


def _steady(steps: list) -> dict:
    decode_steps = [s for s in steps if s["phase"] == "decode"]
    if len(decode_steps) < 6:
        return {}
    cumfrac = np.cumsum([step["step_s"] for step in decode_steps]); cumfrac = cumfrac / cumfrac[-1]
    window = [step for step, frac in zip(decode_steps, cumfrac) if 0.3 <= frac <= 0.8] or decode_steps
    return {"B": float(np.mean([step["batch"] for step in window])),
            "step_s": float(np.mean([step["step_s"] for step in window])),
            "E": float(np.mean([step["needed"] for step in window]) / 48)}


def worker(cap: int, expdir: str, cfgs: list[dict]) -> None:
    from nanovllm.engine.offload_harness import OffloadHarness
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    for config in cfgs:
        prompts = [make_prompt(config["ctx"], seed=r) for r in range(config["N"])]
        result = harness.run_batch(prompts, max_tokens=config["gen"], rate=config["rate"], step_log=True)
        ttft_values = list(result["ttft"].values())
        decode_steps = [s for s in result["steps"] if s["phase"] == "decode"]
        kv_util = float(np.mean([s["kv_used"] for s in decode_steps]) / harness.num_kvcache_blocks) if decode_steps else 0.0
        output = {"cap": cap, **config, "num_blocks": harness.num_kvcache_blocks, "e2e_tp": result["e2e_tp"],
               "decode_tp": result["decode_tp"], "makespan": result["makespan"],
               "prefill_s": result["prefill_s"], "decode_s": result["decode_s"], "kv_util": kv_util,
               "ttft_avg": float(np.mean(ttft_values)) if ttft_values else 0.0, "steady": _steady(result["steps"])}
        with open(os.path.join(expdir, f"cfg{config['id']}_cap{cap}.json"), "w") as f:
            json.dump(output, f)
        print(f"RESULT cap={cap} cfg{config['id']}(ctx{config['ctx']} gen{config['gen']} N{config['N']} r{config['rate']}): "
              f"E2E={result['e2e_tp']:.1f} TTFT={output['ttft_avg']:.1f}s", flush=True)
    print(f"[random] cap={cap} DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _greedy(vals: dict, start: int, maximize: bool) -> tuple[int, int]:
    """Hill-climb on the measured curve; return (final_cap, #caps_probed)."""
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
    rows = [json.load(open(path)) for path in glob.glob(os.path.join(expdir, "cfg*_cap*.json"))]
    from collections import defaultdict
    configs = defaultdict(dict)
    for row in rows:
        configs[row["id"]][row["cap"]] = row
    e2e_oneshot_regrets, ttft_oneshot_regrets, e2e_greedy_regrets, ttft_greedy_regrets, e2e_probe_counts, ttft_probe_counts = [], [], [], [], [], []
    print(f"{'cfg (ctx/gen/N/rate)':>24} | {'E2E: gbest 1shot greedy':>24} | {'TTFT: gbest 1shot greedy':>26}")
    for config_id in sorted(configs):
        by_cap = configs[config_id]; caps = sorted(by_cap)
        base = by_cap[caps[0]]; ctx, gen, N, rate = base["ctx"], base["gen"], base["N"], base["rate"]
        e2e = {c: by_cap[c]["e2e_tp"] for c in caps}
        ttft = {c: by_cap[c]["ttft_avg"] for c in caps}
        # one-shot with MEASURED operating point (μ = N/makespan for ttft; B/E for e2e)
        e2e_pred = {c: (by_cap[c]["steady"].get("B", 1) /
                      cost_model.decode_step_s(c, max(1, by_cap[c]["steady"].get("B", 1)), ctx + gen / 2,
                                       by_cap[c]["steady"].get("E"))) for c in caps if by_cap[c]["steady"]}
        ttft_pred = {c: cost_model.time_to_first_token(c, ctx, gen, N, rate, completion_rate=N / by_cap[c]["makespan"]) for c in caps}
        e2e_best = max(e2e, key=e2e.get); ttft_best = min(ttft, key=ttft.get)
        e2e_oneshot = max(e2e_pred, key=e2e_pred.get) if e2e_pred else e2e_best
        ttft_oneshot = min(ttft_pred, key=ttft_pred.get)
        # greedy from the mid cap
        e2e_greedy, e2e_probed = _greedy(e2e, 16, True)
        ttft_greedy, ttft_probed = _greedy(ttft, 16, False)
        e2e_regret_oneshot = (e2e[e2e_best] - e2e[e2e_oneshot]) / e2e[e2e_best] * 100
        e2e_regret_greedy = (e2e[e2e_best] - e2e[e2e_greedy]) / e2e[e2e_best] * 100
        ttft_regret_oneshot = (ttft[ttft_oneshot] - ttft[ttft_best]) / max(ttft[ttft_best], 0.1) * 100
        ttft_regret_greedy = (ttft[ttft_greedy] - ttft[ttft_best]) / max(ttft[ttft_best], 0.1) * 100
        e2e_oneshot_regrets.append(e2e_regret_oneshot); e2e_greedy_regrets.append(e2e_regret_greedy); e2e_probe_counts.append(e2e_probed)
        ttft_oneshot_regrets.append(ttft_regret_oneshot); ttft_greedy_regrets.append(ttft_regret_greedy); ttft_probe_counts.append(ttft_probed)
        print(f"{f'{ctx}/{gen}/{N}/{rate}':>24} | c{e2e_best} c{e2e_oneshot}({e2e_regret_oneshot:.0f}%) c{e2e_greedy}({e2e_regret_greedy:.0f}%,{e2e_probed}p) | "
              f"c{ttft_best} c{ttft_oneshot}({ttft_regret_oneshot:.0f}%) c{ttft_greedy}({ttft_regret_greedy:.0f}%,{ttft_probed}p)")
    if e2e_oneshot_regrets:
        print(f"\n[SUMMARY over {len(e2e_oneshot_regrets)} random configs]")
        print(f"  E2E_tp : one-shot regret {np.mean(e2e_oneshot_regrets):.1f}%  |  greedy regret {np.mean(e2e_greedy_regrets):.1f}%  "
              f"probing {np.mean(e2e_probe_counts):.1f}/8 caps")
        print(f"  TTFT   : one-shot regret {np.mean(ttft_oneshot_regrets):.1f}%  |  greedy regret {np.mean(ttft_greedy_regrets):.1f}%  "
              f"probing {np.mean(ttft_probe_counts):.1f}/8 caps")


def report_direction(expdir: str) -> None:
    """Validate the structural TTFT direction (decode_s/prefill_s threshold) across every cap of every
    cell: does the direction it gives at cap c point TOWARD the true TTFT-best cap?"""
    from collections import defaultdict
    rows = [json.load(open(path)) for path in glob.glob(os.path.join(expdir, "cfg*_cap*.json"))]
    configs = defaultdict(dict)
    for row in rows:
        configs[row["id"]][row["cap"]] = row
    correct_count = total_count = 0
    print("\n=== structural TTFT direction validation (decode_s/prefill_s > 0.4 -> cap down) ===")
    for config_id in sorted(configs):
        by_cap = configs[config_id]; caps = sorted(by_cap)
        base = by_cap[caps[0]]
        ttft = {c: by_cap[c]["ttft_avg"] for c in caps}
        best = min(ttft, key=ttft.get)
        cell_correct = cell_total = 0
        for c in caps:
            if c == best:
                continue                                  # at the optimum: no move needed
            prefill_s = by_cap[c]["prefill_s"]; decode_s = by_cap[c]["decode_s"]; kv_util = by_cap[c].get("kv_util", 0.0)
            # kv_util-gated: cap↓ only when KV is actually full AND decode-churn drains the queue
            direction = -1 if (kv_util > 0.85 and prefill_s > 0 and decode_s / prefill_s > 0.40) else +1
            toward = (direction < 0 and best < c) or (direction > 0 and best > c)
            cell_correct += toward; cell_total += 1
        correct_count += cell_correct; total_count += cell_total
        print(f"  cfg{config_id} ctx{base['ctx']}/gen{base['gen']}/N{base['N']}/r{base['rate']}: "
              f"TTFT-best c{best}, direction correct {cell_correct}/{cell_total}")
    if total_count:
        print(f"\n  structural direction points toward the TTFT optimum: {correct_count}/{total_count} ({100*correct_count/total_count:.0f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=CAP_LADDER)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/random_val")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cfgs = sample_configs(args.k)
    if args.worker:
        worker(args.cap, args.expdir, cfgs)
        return
    os.makedirs(args.expdir, exist_ok=True)
    print("random configs:", cfgs, flush=True)
    if not args.report_only:
        for cap in args.caps:
            print(f"===== random cap={cap} =====", flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
            subprocess.run([PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", args.expdir,
                            "--k", str(args.k)], env=env)
    report(args.expdir)
    report_direction(args.expdir)


if __name__ == "__main__":
    main()
