"""Wave-size scan (pure GPU, batch >> HBM): sweep the expert-cache size `cap` under a fixed
OVERLOADED load and see how the iso-HBM expert-cache<->KV split trades off.

Bigger cap -> larger expert cache but (automatically, via nano-vllm's live HBM accounting) a
smaller KV pool -> fewer sequences fit per wave -> more, smaller waves.  We report expert swaps
(PCIe loads), prefill latency (TTFT), decode throughput, and makespan.

`cap` is fixed at model-load time (the GpuExpertCache pool is sized to it), so each cap point runs
in its OWN process (the driver forks one worker per cap).  Run a single point directly:
    python bench_wave.py --worker --cap 16 --R 64 --ctx 4096 --gen 16
The bare `python bench_wave.py` forks the whole sweep.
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


def worker(args):
    import torch
    from nanovllm.engine.offload_harness import OffloadHarness
    h = OffloadHarness(MODEL, gpu_cache_experts=args.cap, gpu_memory_utilization=args.gpu_util,
                       max_num_seqs=args.R, max_num_batched_tokens=args.ctx)
    prompts = [make_prompt(args.ctx, seed=r) for r in range(args.R)]
    res = h.run_batch(prompts, max_tokens=args.gen)
    out = {"cap": args.cap, **summarize(res)}
    print("RESULT_JSON " + json.dumps(out), flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_point(cap, R, ctx, gen, gpu_util):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--cap", str(cap), "--R", str(R), "--ctx", str(ctx),
           "--gen", str(gen), "--gpu-util", str(gpu_util)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    print(f"[wave]   cap={cap} no result: {' | '.join(tail)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 16, 24, 32])
    args = ap.parse_args()

    if args.worker:
        worker(args)
        return

    print(f"[wave] load R={args.R} ctx={args.ctx} gen={args.gen}; sweeping cap={args.caps} "
          f"(one process per cap)\n", flush=True)
    print(f"{'cap':>4}{'kv_blk':>8}{'swaps':>9}{'PF_s':>8}{'TTFT_avg':>9}{'DEC_s':>8}"
          f"{'DEC_tp':>8}{'E2E_tp':>8}{'mkspan':>8}", flush=True)
    rows = []
    for cap in args.caps:
        r = run_point(cap, args.R, args.ctx, args.gen, args.gpu_util)
        if r:
            rows.append(r)
            print(f"{r['cap']:4d}{r['num_blocks']:8d}{r['swaps']:9d}{r['prefill_s']:8.1f}"
                  f"{r['ttft_avg']:9.1f}{r['decode_s']:8.1f}{r['decode_tp']:8.1f}"
                  f"{r['e2e_tp']:8.1f}{r['makespan']:8.1f}", flush=True)
    print("[WAVE DONE]", flush=True)


if __name__ == "__main__":
    main()
