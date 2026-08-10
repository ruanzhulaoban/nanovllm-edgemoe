"""Double-overload scan: HBM overloaded (batch KV >> pool -> waves) AND host RAM overloaded (RAM
tier < experts -> expert reads fault to a slow 'disk').  Sweep cap x cpu_mem_limit_gib at a fixed
overloaded load, injecting disk_latency_ms per RAM-miss (page cache masks real disk).  Report swaps,
disk misses, prefill latency (TTFT), decode throughput.

Each (cap, ram) point runs in its own process (cap fixes the expert-cache pool at load time).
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
    from nanovllm.engine.offload_harness import OffloadHarness
    # ram >= 54 GiB holds all experts (no disk); smaller leaves the rest on the disk_latency path.
    cpu_limit = None if args.ram >= 54.0 else args.ram
    lat = 0.0 if args.ram >= 54.0 else args.lat
    h = OffloadHarness(MODEL, gpu_cache_experts=args.cap, gpu_memory_utilization=args.gpu_util,
                       cpu_mem_limit_gib=cpu_limit, disk_latency_ms=lat,
                       max_num_seqs=args.R, max_num_batched_tokens=args.ctx)
    prompts = [make_prompt(args.ctx, seed=r) for r in range(args.R)]
    res = h.run_batch(prompts, max_tokens=args.gen)
    print("RESULT_JSON " + json.dumps({"cap": args.cap, "ram": args.ram, **summarize(res)}), flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_point(cap, ram, a):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--cap", str(cap), "--ram", str(ram),
           "--R", str(a.R), "--ctx", str(a.ctx), "--gen", str(a.gen),
           "--lat", str(a.lat), "--gpu-util", str(a.gpu_util)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    print(f"[overload]   cap={cap} ram={ram} no result: {' | '.join(tail)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--ram", type=float)
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--lat", type=float, default=2.0)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--rams", type=float, nargs="+", default=[6.0, 12.0, 24.0, 54.0])
    args = ap.parse_args()

    if args.worker:
        worker(args)
        return

    print(f"[overload] load R={args.R} ctx={args.ctx} gen={args.gen} lat={args.lat}ms; "
          f"sweeping cap={args.caps} x ram={args.rams} GiB (one process per point)\n", flush=True)
    print(f"{'cap':>4}{'ram':>5}{'kv_blk':>8}{'swaps':>9}{'diskMiss':>9}{'TTFT_avg':>9}"
          f"{'DEC_tp':>8}{'E2E_tp':>8}{'mkspan':>8}", flush=True)
    rows = []
    for cap in args.caps:
        for ram in args.rams:
            r = run_point(cap, ram, args)
            if r:
                rows.append(r)
                print(f"{r['cap']:4d}{r['ram']:5.0f}{r['num_blocks']:8d}{r['swaps']:9d}"
                      f"{r['disk_misses']:9d}{r['ttft_avg']:9.1f}{r['decode_tp']:8.1f}"
                      f"{r['e2e_tp']:8.1f}{r['makespan']:8.1f}", flush=True)
    print("[OVERLOAD DONE]", flush=True)


if __name__ == "__main__":
    main()
