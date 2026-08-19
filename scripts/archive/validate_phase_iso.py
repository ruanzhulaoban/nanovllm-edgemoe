"""Phase-isolated cost-model validation (docs/cost_model.md §8, phase-aware).

The user's insight: E2E masks the phase conflict (prefill wants a big cap for TTFT, decode wants a
small cap for DEC_tp; in prefill-heavy they cancel → E2E flat).  So validate the cost model PER PHASE,
in isolation (no cancellation, and burst mode removes the Poisson TTFT noise):

  * prefill-only : ctx=4096, max_tokens=1 (finishes at prefill) — metric prefill_tp = N·ctx/prefill_s.
                   Expect the optimum at a LARGE cap (swap-bound: fewer swaps → faster prefill).
  * decode-only  : ctx=1024, gen=512 — metric DEC_tp.  Expect a SMALL/MID cap (concurrency-bound).

For each phase: does the cost model's argmax cap match the measured one?  One warm process per cap.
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
PF = dict(ctx=4096, N=64)          # prefill-only (max_tokens=1)
DEC = dict(ctx=1024, gen=256, N=128)
DEC_REPEATS = 3                    # different prompt sets -> average DEC_tp (de-noise)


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
    # prefill-only: metric = prefill throughput; TTFT now recorded at prefill completion (first token)
    prefill_result = harness.run_batch([make_prompt(PF["ctx"], seed=r) for r in range(PF["N"])],
                     max_tokens=1, rate=None, step_log=True)
    prefill_tp = PF["N"] * PF["ctx"] / prefill_result["prefill_s"] if prefill_result["prefill_s"] > 0 else 0.0
    ttft_pf = float(np.mean(list(prefill_result["ttft"].values()))) if prefill_result["ttft"] else 0.0
    # decode-only: metric = DEC_tp, averaged over DEC_REPEATS different prompt sets (de-noise)
    decode_tps, first_steady = [], {}
    for rep in range(DEC_REPEATS):
        decode_result = harness.run_batch([make_prompt(DEC["ctx"], seed=100 + rep * 1000 + r) for r in range(DEC["N"])],
                         max_tokens=DEC["gen"], rate=None, step_log=True)
        decode_tps.append(decode_result["decode_tp"])
        if rep == 0:
            first_steady = _steady(decode_result["steps"])
    output = {"cap": cap, "prefill_tp": prefill_tp, "ttft_pf": ttft_pf,
           "dec_tp": float(np.mean(decode_tps)), "dec_tp_std": float(np.std(decode_tps)), "dec_tp_reps": decode_tps,
           "dec_steady": first_steady, "pf_swaps": prefill_result["swaps"], "num_blocks": harness.num_kvcache_blocks}
    with open(os.path.join(expdir, f"cap{cap}.json"), "w") as f:
        json.dump(output, f)
    print(f"RESULT cap={cap}: prefill_tp={prefill_tp:.0f} TTFT_pf={ttft_pf:.2f}s "
          f"DEC_tp={output['dec_tp']:.0f}±{output['dec_tp_std']:.0f} (reps {[round(x) for x in decode_tps]}, "
          f"measB={output['dec_steady'].get('B',0):.0f})", flush=True)
    sys.stdout.flush()
    os._exit(0)


def report(expdir: str) -> None:
    from nanovllm.planner import CostModel
    cost_model = CostModel(CALIB)
    data = {json.load(open(path))["cap"]: json.load(open(path))
            for path in glob.glob(os.path.join(expdir, "cap*.json"))}
    caps = sorted(data)
    # --- prefill phase: prefill_tp vs cap (measured) vs model prefill_tp ---
    pf_meas = {c: data[c]["prefill_tp"] for c in caps}
    pf_pred = {c: cost_model.prefill_tp(c, PF["N"], PF["ctx"], 4096) for c in caps}
    pf_measured_best = max(pf_meas, key=pf_meas.get); pf_model_best = max(pf_pred, key=pf_pred.get)
    # --- decode phase: DEC_tp vs cap (measured) vs model one-shot (measured B) ---
    dec_meas = {c: data[c]["dec_tp"] for c in caps}
    dec_pred = {c: (data[c]["dec_steady"].get("B", 1) /
                    cost_model.decode_step_s(c, max(1, data[c]["dec_steady"].get("B", 1)),
                                     DEC["ctx"] + DEC["gen"] / 2, data[c]["dec_steady"].get("E")))
                for c in caps if data[c]["dec_steady"]}
    dec_measured_best = max(dec_meas, key=dec_meas.get); dec_model_best = max(dec_pred, key=dec_pred.get)

    print("\n=== PREFILL phase (metric prefill_tp; expect LARGE cap) ===")
    print("  measured: " + " ".join(f"c{c}:{pf_meas[c]:.0f}" for c in caps))
    print(f"  measured-best c{pf_measured_best}   model-best c{pf_model_best}   "
          f"{'MATCH' if pf_measured_best == pf_model_best else 'adjacent' if abs(pf_measured_best-pf_model_best)<=4 else 'MISS'}")
    print(f"  prefill TTFT(s): " + " ".join(f"c{c}:{data[c]['ttft_pf']:.1f}" for c in caps)
          + "   (TTFT-best c%d)" % min(caps, key=lambda c: data[c]["ttft_pf"]))
    print("\n=== DECODE phase (metric DEC_tp, 3-seed avg; expect SMALL/MID cap) ===")
    print("  measured: " + " ".join(f"c{c}:{dec_meas[c]:.0f}±{data[c].get('dec_tp_std',0):.0f}" for c in caps))
    regret = (dec_meas[dec_measured_best] - dec_meas[dec_model_best]) / dec_meas[dec_measured_best] * 100
    print(f"  measured-best c{dec_measured_best}   model-best c{dec_model_best}   regret {regret:.1f}%")
    print(f"\n=== PHASE CONFLICT: prefill-best c{pf_measured_best} (large) vs decode-best c{dec_measured_best} (small) — "
          f"gap {pf_measured_best - dec_measured_best} caps ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=CAP_LADDER)
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/phase_iso_val")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.cap, args.expdir)
        return
    os.makedirs(args.expdir, exist_ok=True)
    if not args.report_only:
        for cap in args.caps:
            print(f"===== phase-iso cap={cap} =====", flush=True)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
            subprocess.run([PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", args.expdir], env=env)
    report(args.expdir)


if __name__ == "__main__":
    main()
