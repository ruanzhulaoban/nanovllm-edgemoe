"""End-to-end validation: run the motivation configs per cap, measure B / step_s / swaps / tp with
step_log, and compare to cost_model predictions layer by layer (docs/cost_model.md §8).

  prefill-only : N=64, ctx=4096, mnbt=4096, max_tokens=1  -> prefill_tp(cap)   (validate prefill sub-model)
  decode-val   : N=128, ctx=1024, gen=256 (overloaded)    -> DEC_tp(cap), measured B (validate B(cap))

The point is to see WHERE any error is: measured-vs-predicted B (concurrency layer), decode step_s
(lanes), and DEC_tp (composed).  One warm process per cap.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable
WARM_DEC = 20            # decode warmup steps to drop for steady-state aggregates


def _steady_decode(steps: list) -> dict:
    decode_steps = [s for s in steps if s["phase"] == "decode"][WARM_DEC:]
    if not decode_steps:
        return {}
    return {"B": float(np.mean([step["batch"] for step in decode_steps])),
            "step_s": float(np.mean([step["step_s"] for step in decode_steps])),
            "swaps": float(np.mean([step["swaps"] for step in decode_steps])),
            "E": float(np.mean([step["needed"] for step in decode_steps]) / 48),
            "n": len(decode_steps)}


def worker(cap: int, expdir: str) -> None:
    from nanovllm.engine.offload_harness import OffloadHarness
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=4096)
    num_blocks = harness.num_kvcache_blocks

    # prefill-only (motivation prefill phase)
    harness.scheduler.max_num_seqs = 512
    harness.scheduler.max_num_batched_tokens = 4096
    prefill_result = harness.run_batch([make_prompt(4096, seed=r) for r in range(64)], max_tokens=1, rate=None, step_log=True)
    prefill_tp = 64 * 4096 / prefill_result["prefill_s"] if prefill_result["prefill_s"] > 0 else 0.0

    # decode-val (overloaded burst: N=128 >> B)
    harness.scheduler.max_num_seqs = 512
    harness.scheduler.max_num_batched_tokens = 4096
    decode_result = harness.run_batch([make_prompt(1024, seed=100 + r) for r in range(128)], max_tokens=256,
                     rate=None, step_log=True)
    output = {"cap": cap, "num_blocks": num_blocks, "prefill_tp": prefill_tp,
           "decode_tp": decode_result["decode_tp"], "decode": _steady_decode(decode_result["steps"])}
    with open(os.path.join(expdir, f"cap{cap}.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(f"RESULT cap={cap} prefill_tp={prefill_tp:.0f} DEC_tp={decode_result['decode_tp']:.0f} "
          f"B={output['decode'].get('B',0):.0f} step_s={output['decode'].get('step_s',0)*1e3:.0f}ms", flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_cap(cap: int, expdir: str) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    subprocess.run([PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", expdir], env=env)


def report(expdir: str, calib: str) -> None:
    from nanovllm.planner import CostModel
    cost_model = CostModel(calib)
    files = sorted(__import__("glob").glob(os.path.join(expdir, "cap*.json")),
                   key=lambda path: int(path.split("cap")[-1].split(".")[0]))
    print(f"\n{'cap':>4} | {'DEC_tp meas':>11} {'pred':>6} | {'B meas':>7} {'pred':>6} | "
          f"{'step_s meas':>11} {'pred':>7} | {'prefill_tp meas':>15} {'pred':>6}")
    meas_dec, pred_dec = {}, {}
    for path in files:
        data = json.load(open(path)); cap = data["cap"]; decode = data["decode"]
        predicted_batch = cost_model.max_concurrent_batch(cap, 1024, 256, 128)
        predicted_step_s = cost_model.decode_step_s(cap, decode.get("B", predicted_batch), 1024 + 128, decode.get("E"))   # use measured E if present
        predicted_decode_tp = cost_model.decode_tp(cap, 1024, 256, 128)
        predicted_prefill_tp = cost_model.prefill_tp(cap, 64, 4096, 4096)
        meas_dec[cap] = data["decode_tp"]; pred_dec[cap] = predicted_decode_tp
        print(f"{cap:>4} | {data['decode_tp']:>11.0f} {predicted_decode_tp:>6.0f} | {decode.get('B',0):>7.0f} {predicted_batch:>6.0f} | "
              f"{decode.get('step_s',0)*1e3:>10.0f}m {predicted_step_s*1e3:>6.0f}m | {data['prefill_tp']:>15.0f} {predicted_prefill_tp:>6.0f}")
    if meas_dec:
        best_measured = max(meas_dec, key=meas_dec.get); best_predicted = max(pred_dec, key=pred_dec.get)
        print(f"\nDEC_tp argmax cap:  measured={best_measured}   predicted={best_predicted}   {'MATCH' if best_measured==best_predicted else 'MISS'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 32])
    parser.add_argument("--expdir", default="/root/nano-vllm/experiments/e2e_val")
    parser.add_argument("--calib", default="/root/nano-vllm/experiments/260811_0032_costmodel/calib.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if args.worker:
        worker(args.cap, args.expdir)
        return
    os.makedirs(args.expdir, exist_ok=True)
    if not args.report_only:
        for cap in args.caps:
            print(f"===== validating cap={cap} =====", flush=True)
            run_cap(cap, args.expdir)
    report(args.expdir, args.calib)


if __name__ == "__main__":
    main()
