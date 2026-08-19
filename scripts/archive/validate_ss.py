"""Steady-state E2E validation (docs/cost_model.md §8, controller regime).

Run a saturating Poisson load per cap with step_log, take the STEADY-STATE window (skip ramp-up and
drain), and compare:
  * measured E2E_tp(cap) + its argmax           -> the loadsweep ground truth (motivation.md)
  * measured steady B(cap)                      -> is steady-state B cleaner/closer to capacity than
                                                    the burst mean? (the ramp-artifact question)
  * model prediction, anchored on ONE cap's measured state (controller-style incremental) + argmax

Default workload = decode_heavy (ctx=1024, gen=256, N=128) at an overloaded rate.  One warm process
per cap.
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


def _steady_window(steps: list, lo: float = 0.3, hi: float = 0.8) -> dict:
    """Mean decode B / step_s / E over the steady window [lo,hi] of decode wall-time (skip ramp+drain)."""
    decode_steps = [s for s in steps if s["phase"] == "decode"]
    if len(decode_steps) < 8:
        return {}
    cumfrac = np.cumsum([step["step_s"] for step in decode_steps]); cumfrac = cumfrac / cumfrac[-1]
    window = [step for step, frac in zip(decode_steps, cumfrac) if lo <= frac <= hi]
    if not window:
        window = decode_steps
    return {"B": float(np.mean([step["batch"] for step in window])),
            "step_s": float(np.mean([step["step_s"] for step in window])),
            "E": float(np.mean([step["needed"] for step in window]) / 48), "n": len(window)}


def worker(cap: int, rate: float, ctx: int, gen: int, N: int, expdir: str) -> None:
    from nanovllm.engine.offload_harness import OffloadHarness
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    prompts = [make_prompt(ctx, seed=r) for r in range(N)]
    result = harness.run_batch(prompts, max_tokens=gen, rate=rate, step_log=True)
    output = {"cap": cap, "rate": rate, "ctx": ctx, "gen": gen, "N": N,
           "num_blocks": harness.num_kvcache_blocks, "e2e_tp": result["e2e_tp"],
           "decode_tp": result["decode_tp"], "makespan": result["makespan"],
           "steady": _steady_window(result["steps"])}
    with open(os.path.join(expdir, f"cap{cap}.json"), "w") as f:
        json.dump(output, f, indent=2)
    steady = output["steady"]
    print(f"RESULT cap={cap} E2E_tp={result['e2e_tp']:.1f} DEC_tp={result['decode_tp']:.0f} "
          f"steadyB={steady.get('B',0):.0f} step_s={steady.get('step_s',0)*1e3:.0f}ms", flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_cap(cap: int, rate: float, ctx: int, gen: int, N: int, expdir: str) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    subprocess.run([PYTHON, __file__, "--worker", "--cap", str(cap), "--rate", str(rate),
                    "--ctx", str(ctx), "--gen", str(gen), "--N", str(N), "--expdir", expdir], env=env)


def report(expdir: str, calib: str) -> None:
    from nanovllm.planner import CostModel, KV_BLOCKS
    cost_model = CostModel(calib)
    files = sorted(glob.glob(os.path.join(expdir, "cap*.json")),
                   key=lambda path: int(path.split("cap")[-1].split(".")[0]))
    data = {json.load(open(path))["cap"]: json.load(open(path)) for path in files}
    caps = sorted(data)
    anchor_cap = caps[len(caps) // 2]
    anchor_steady = data[anchor_cap]["steady"]
    anchor_data = data[anchor_cap]
    blocks_per_seq_val = cost_model.blocks_per_seq(anchor_data["ctx"], anchor_data["gen"])
    b_offered = max(data[c]["steady"]["B"] for c in caps)     # demand ~= batch at the most-KV cap
    anchor = {"cap": anchor_cap, "B": anchor_steady["B"], "E": anchor_steady["E"], "step_s": anchor_steady["step_s"],
              "ctx": anchor_data["ctx"] + anchor_data["gen"] / 2, "blocks_per_seq": blocks_per_seq_val, "b_offered": b_offered}
    print(f"\nanchor cap={anchor_cap} (steady B={anchor_steady['B']:.0f} step_s={anchor_steady['step_s']*1e3:.0f}ms), "
          f"b_offered={b_offered:.0f}, blocks/seq={blocks_per_seq_val}")
    print(f"{'cap':>4} | {'E2E_tp':>7} {'DEC_tp':>7} | {'steadyB':>8} {'capB':>6} | "
          f"{'predB':>6} {'pred_tp':>8}")
    for c in caps:
        row = data[c]; steady = row["steady"]
        capB = KV_BLOCKS[c] // blocks_per_seq_val
        prediction = cost_model.predict_decode_tp_from_anchor(anchor, c)
        print(f"{c:>4} | {row['e2e_tp']:>7.1f} {row['decode_tp']:>7.0f} | {steady.get('B',0):>8.0f} "
              f"{capB:>6} | {prediction['B']:>6.0f} {prediction['tp']:>8.1f}")
    best_measured = max(caps, key=lambda c: data[c]["e2e_tp"])
    best_predicted = max(caps, key=lambda c: cost_model.predict_decode_tp_from_anchor(anchor, c)["tp"])
    print(f"\nE2E-best cap: measured={best_measured}  predicted(anchor cap{anchor_cap})={best_predicted}  "
          f"{'MATCH' if best_measured == best_predicted else 'MISS'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 32])
    parser.add_argument("--rate", type=float, default=0.9)
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--gen", type=int, default=256)
    parser.add_argument("--N", type=int, default=128)
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/ss_val")
    parser.add_argument("--calib", default="/root/nano-vllm/experiments/260811_0032_costmodel/calib.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if args.worker:
        worker(args.cap, args.rate, args.ctx, args.gen, args.N, args.expdir)
        return
    os.makedirs(args.expdir, exist_ok=True)
    if not args.report_only:
        for cap in args.caps:
            print(f"===== ss cap={cap} rate={args.rate} =====", flush=True)
            run_cap(cap, args.rate, args.ctx, args.gen, args.N, args.expdir)
    report(args.expdir, args.calib)


if __name__ == "__main__":
    main()
