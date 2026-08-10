"""Load-sweep: how does the optimal expert-cache `cap` move as the load goes from underloaded
(KV fits, spare HBM should go to the expert cache -> big cap) to overloaded (need a big KV pool
-> small cap)?  Run for TWO load types -- prefill_heavy (long prompt, short gen) and decode_heavy
(short prompt, long gen) -- so we can see the crossover shift with the phase mix.

For each (type, R) we sweep cap and report the three throughput views (TTFT, decode-phase DEC_tp,
end-to-end E2E_tp), then pick the E2E-optimal cap.  Each (type, R, cap) point is its own process
(cap is fixed at model-load time).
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

# load type -> ctx, gen, fixed request count N, and a list of arrival rates (req/s) spanning
# underloaded (rate << service rate ~0.3) to overloaded (rate >> service rate).
TYPES = {
    "prefill_heavy": dict(ctx=4096, gen=64,  N=64,  rates=[0.3, 0.6, 0.9, 1.5, 2.5]),
    "decode_heavy":  dict(ctx=1024, gen=256, N=128, rates=[0.3, 0.6, 0.9, 1.5, 2.5]),
}


def worker(a):
    from nanovllm.engine.offload_harness import OffloadHarness
    from nanovllm.engine.exp_logger import RunDir
    h = OffloadHarness(MODEL, gpu_cache_experts=a.cap, gpu_memory_utilization=a.gpu_util,
                       max_num_seqs=a.N, max_num_batched_tokens=a.ctx)
    prompts = [make_prompt(a.ctx, seed=r) for r in range(a.N)]
    res = h.run_batch(prompts, max_tokens=a.gen, rate=a.rate)
    summary = {"type": a.type, "rate": a.rate, "N": a.N, "cap": a.cap, **summarize(res)}
    config = {"type": a.type, "rate": a.rate, "N": a.N, "ctx": a.ctx, "gen": a.gen, "cap": a.cap,
              "gpu_util": a.gpu_util}
    # log this run: config + metrics + auto load plot
    run = RunDir(os.path.join(a.expdir, f"{a.type}_rate{a.rate}_cap{a.cap}"))
    run.log(config, {**summary, "load": res["load"]},
            title=f"{a.type} rate={a.rate} N={a.N} ctx={a.ctx} gen={a.gen} cap={a.cap} "
                  f"(KV {res['num_blocks']} blk)")
    print("RESULT_JSON " + json.dumps(summary), flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_point(load_type, ctx, gen, N, rate, cap, gpu_util, expdir):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--type", load_type, "--cap", str(cap), "--N", str(N),
           "--rate", str(rate), "--ctx", str(ctx), "--gen", str(gen),
           "--gpu-util", str(gpu_util), "--expdir", expdir]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    print(f"[loadsweep]   {load_type} rate={rate} cap={cap} no result: {' | '.join(tail)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--type")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--N", type=int)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--gen", type=int)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--caps", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--types", nargs="+", default=list(TYPES))
    ap.add_argument("--expdir", default=None)   # worker: run dir root (set by the main process)
    args = ap.parse_args()

    if args.worker:
        worker(args)
        return

    from nanovllm.engine.exp_logger import ExperimentDir
    exp = ExperimentDir.new("loadsweep")
    print(f"[loadsweep] experiment dir: {exp.path}", flush=True)

    res = {}
    for load_type in args.types:
        spec = TYPES[load_type]
        ctx, gen, N = spec["ctx"], spec["gen"], spec["N"]
        print(f"\n===== {load_type} (ctx={ctx} gen={gen} N={N}) =====", flush=True)
        print(f"{'rate':>6}{'cap':>4}{'kv_blk':>8}{'swaps':>9}{'TTFT':>8}{'DEC_tp':>8}"
              f"{'E2E_tp':>8}{'mkspan':>8}", flush=True)
        for rate in spec["rates"]:
            for cap in args.caps:
                r = run_point(load_type, ctx, gen, N, rate, cap, args.gpu_util, exp.path)
                if r:
                    res[(load_type, rate, cap)] = r
                    print(f"{rate:6.2f}{cap:4d}{r['num_blocks']:8d}{r['swaps']:9d}"
                          f"{r['ttft_avg']:8.1f}{r['decode_tp']:8.1f}{r['e2e_tp']:8.1f}"
                          f"{r['makespan']:8.1f}", flush=True)

    # summary: E2E-optimal cap per (type, rate) -- does it move big->small as arrival rate rises?
    print("\n===== E2E-optimal cap per arrival rate (shifts big->small as rate rises?) =====", flush=True)
    for load_type in args.types:
        print(f"  {load_type}:", flush=True)
        for rate in TYPES[load_type]["rates"]:
            row = {c: res.get((load_type, rate, c)) for c in args.caps}
            row = {c: v for c, v in row.items() if v}
            if not row:
                continue
            best = max(row, key=lambda c: row[c]["e2e_tp"])
            e2es = " ".join(f"c{c}:{v['e2e_tp']:.0f}" for c, v in row.items())
            print(f"    rate={rate:5.2f}: E2E-best cap={best:2d}  [{e2es}]", flush=True)
    print("[LOADSWEEP DONE]", flush=True)


if __name__ == "__main__":
    main()
