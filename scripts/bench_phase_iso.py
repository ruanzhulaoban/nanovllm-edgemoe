"""Phase-isolation benchmark (motivation §A): measure the OPTIMAL expert-cache `cap` for the
prefill phase and the decode phase SEPARATELY, so the two optima can be compared with no cross-phase
coupling.

  * prefill-only  : requests with max_tokens=1 -> each finishes right after its prefill, so no
                    request ever enters decode.  Metric = prefill throughput = total prompt tokens
                    / total prefill-step wall time.  cap only affects expert swapping here.
  * decode-heavy  : short prompt, long gen -> the decode phase dominates.  Metric = DEC_tp (decode
                    tokens / decode-step wall time), which isolates decode-step time and reflects
                    the concurrency the KV pool allows.  Overload is fine: DEC_tp measures the
                    STEADY-STATE decode throughput under the KV constraint, it does not require all
                    requests to be resident at once.

Sweep cap for each phase; the two E2E/phase-throughput-optimal caps being different is the clean,
uncoupled evidence that prefill and decode want different configs.  One process per (phase, cap).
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

# phase -> ctx, gen, N (overloaded for both: peak KV demand > smallest pool of 193 blocks)
# phase -> ctx, gen, and a list of N (request counts) spanning underload..overload.
PHASES = {
    "prefill_only": dict(ctx=4096, gen=1,   Ns=[16, 32, 48, 64]),    # 16 blk/req; peak 272..1088
    "decode_only":  dict(ctx=1024, gen=512, Ns=[32, 64, 96, 128]),   # 6 blk/req; peak 192..768
}


def worker(a):
    from nanovllm.engine.offload_harness import OffloadHarness
    from nanovllm.engine.exp_logger import RunDir
    h = OffloadHarness(MODEL, gpu_cache_experts=a.cap, gpu_memory_utilization=a.gpu_util,
                       max_num_seqs=a.N, max_num_batched_tokens=a.ctx)
    prompts = [make_prompt(a.ctx, seed=r) for r in range(a.N)]
    res = h.run_batch(prompts, max_tokens=a.gen)           # burst arrivals (rate=None)
    s = summarize(res)
    # prefill throughput = total prompt tokens / prefill-step wall time (the prefill-phase metric)
    prompt_tokens = a.N * a.ctx
    prefill_tp = prompt_tokens / res["prefill_s"] if res["prefill_s"] > 0 else 0.0
    summary = {"phase": a.phase, "cap": a.cap, "prefill_tp": prefill_tp, **s}
    config = {"phase": a.phase, "cap": a.cap, "ctx": a.ctx, "gen": a.gen, "N": a.N,
              "gpu_util": a.gpu_util}
    run = RunDir(os.path.join(a.expdir, f"{a.phase}_N{a.N}_cap{a.cap}"))
    run.log(config, {**summary, "load": res["load"]},
            title=f"{a.phase} N={a.N} ctx={a.ctx} gen={a.gen} cap={a.cap} (KV {res['num_blocks']} blk)")
    print("RESULT_JSON " + json.dumps(summary), flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_point(phase, ctx, gen, N, cap, gpu_util, expdir):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--phase", phase, "--cap", str(cap), "--N", str(N),
           "--ctx", str(ctx), "--gen", str(gen), "--gpu-util", str(gpu_util), "--expdir", expdir]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
    print(f"[phase-iso]   {phase} cap={cap} no result: {' | '.join(tail)}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--phase")
    ap.add_argument("--cap", type=int)
    ap.add_argument("--N", type=int)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--gen", type=int)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--caps", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--phases", nargs="+", default=list(PHASES))
    ap.add_argument("--expdir", default=None)
    args = ap.parse_args()

    if args.worker:
        worker(args)
        return

    from nanovllm.engine.exp_logger import ExperimentDir
    exp = ExperimentDir.new("phase_iso")
    print(f"[phase-iso] experiment dir: {exp.path}", flush=True)

    res = {}
    for phase in args.phases:
        spec = PHASES[phase]
        ctx, gen = spec["ctx"], spec["gen"]
        metric = "prefill_tp" if phase == "prefill_only" else "decode_tp"
        for N in spec["Ns"]:
            print(f"\n===== {phase} (ctx={ctx} gen={gen} N={N}) — phase metric = {metric} =====",
                  flush=True)
            print(f"{'cap':>4}{'kv_blk':>8}{'swaps':>9}{'prefill_s':>10}{'decode_s':>9}"
                  f"{'prefill_tp':>11}{'DEC_tp':>8}{'mkspan':>8}", flush=True)
            for cap in args.caps:
                r = run_point(phase, ctx, gen, N, cap, args.gpu_util, exp.path)
                if r:
                    res[(phase, N, cap)] = r
                    print(f"{cap:4d}{r['num_blocks']:8d}{r['swaps']:9d}{r['prefill_s']:10.1f}"
                          f"{r['decode_s']:9.1f}{r['prefill_tp']:11.1f}{r['decode_tp']:8.1f}"
                          f"{r['makespan']:8.1f}", flush=True)

    # the key result: does each phase's optimal cap move with load (N)?
    print("\n===== phase-optimal cap per load (does it shift with N?) =====", flush=True)
    for phase in args.phases:
        m = "prefill_tp" if phase == "prefill_only" else "decode_tp"
        print(f"  {phase} (by {m}):", flush=True)
        for N in PHASES[phase]["Ns"]:
            row = {c: res[(phase, N, c)] for c in args.caps if (phase, N, c) in res}
            if not row:
                continue
            best = max(row, key=lambda c: row[c][m])
            vals = " ".join(f"c{c}:{row[c][m]:.0f}" for c in sorted(row))
            print(f"    N={N:3d}: BEST cap={best:2d}  [{vals}]", flush=True)
    print("[PHASE-ISO DONE]", flush=True)


if __name__ == "__main__":
    main()
