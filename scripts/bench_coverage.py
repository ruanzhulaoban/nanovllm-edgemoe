"""Coverage x cap scan: does lower expert coverage (a wave's unique experts, set by prompt token
diversity) amplify cap's effect on swaps / prefill latency?

Prompt token-diversity controls coverage (period=8 -> few experts, period=50000 -> nearly all).
At a fixed overloaded load + bounded RAM tier + injected disk latency, sweep cap x diversity and
report coverage, swaps, disk misses, prefill latency (TTFT), decode throughput.

Each (cap, diversity) point runs in its own process (cap fixes the expert-cache pool at load time).
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import summarize, make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable

# diversity label -> token-cycle period (small period -> low coverage)
DIVS = {"8tok": 8, "32tok": 32, "128tok": 128, "50k": 50000}


def worker(args):
    from nanovllm.engine.offload_harness import OffloadHarness
    cpu_limit = None if args.ram >= 54.0 else args.ram
    lat = 0.0 if args.ram >= 54.0 else args.lat
    h = OffloadHarness(MODEL, gpu_cache_experts=args.cap, gpu_memory_utilization=args.gpu_util,
                       cpu_mem_limit_gib=cpu_limit, disk_latency_ms=lat,
                       max_num_seqs=args.R, max_num_batched_tokens=args.ctx)
    prompts = [make_prompt(args.ctx, period=args.period, seed=r) for r in range(args.R)]
    res = h.run_batch(prompts, max_tokens=args.gen, measure_coverage=True)
    print("RESULT_JSON " + json.dumps({"cap": args.cap, "div": args.div, **summarize(res)}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_point(cap, div, period, a):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--cap", str(cap), "--div", div, "--period", str(period),
           "--R", str(a.R), "--ctx", str(a.ctx), "--gen", str(a.gen),
           "--ram", str(a.ram), "--lat", str(a.lat), "--gpu-util", str(a.gpu_util)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    print(f"[coverage]   cap={cap} div={div} no result: {' | '.join(tail)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--div")
    ap.add_argument("--period", type=int)
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--ram", type=float, default=24.0)
    ap.add_argument("--lat", type=float, default=2.0)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 16, 32])
    args = ap.parse_args()

    if args.worker:
        worker(args)
        return

    print(f"[coverage] load R={args.R} ctx={args.ctx} ram={args.ram}GiB lat={args.lat}ms; "
          f"sweeping cap={args.caps} x diversity={list(DIVS)} (one process per point)\n", flush=True)
    print(f"{'div':>7}{'cap':>4}{'cov':>6}{'kv_blk':>8}{'swaps':>9}{'diskMiss':>9}"
          f"{'TTFT_avg':>9}{'DEC_tp':>8}{'E2E_tp':>8}", flush=True)
    res = {}
    for div, period in DIVS.items():
        for cap in args.caps:
            r = run_point(cap, div, period, args)
            if r:
                res[(div, cap)] = r
                cov = f"{r['coverage']:.0f}" if r["coverage"] is not None else "-"
                print(f"{div:>7}{r['cap']:4d}{cov:>6}{r['num_blocks']:8d}{r['swaps']:9d}"
                      f"{r['disk_misses']:9d}{r['ttft_avg']:9.1f}{r['decode_tp']:8.1f}"
                      f"{r['e2e_tp']:8.1f}", flush=True)

    print("\n[coverage] prefill TTFT gap (cap=min vs cap=max) per coverage:", flush=True)
    lo, hi = min(args.caps), max(args.caps)
    for div in DIVS:
        a, b = res.get((div, lo)), res.get((div, hi))
        if not (a and b):
            continue
        gap = 100 * (a["ttft_avg"] - b["ttft_avg"]) / a["ttft_avg"] if a["ttft_avg"] else 0
        cov = a["coverage"]
        print(f"  {div:>6} (cov~{cov:.0f}/128): TTFT gap {gap:+.1f}%  "
              f"(cap{lo}={a['ttft_avg']:.0f}s cap{hi}={b['ttft_avg']:.0f}s)", flush=True)
    print("[COVERAGE DONE]", flush=True)


if __name__ == "__main__":
    main()
