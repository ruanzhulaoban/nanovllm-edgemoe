"""Cost-model calibration sweep: collect clean per-step traces to fit the prefill + decode cost
models (see docs/cost_model.md).

What it measures, and why the grid is shaped this way:

  * hit(cap, W)   -- the expert-cache hit rate depends only on cap and W = tokens routed through the
                     MoE per step (coupon-collector + routing skew; INDEPENDENT of ctx).  We span W
                     from both ends: DECODE points set W via the concurrent batch (small W, 4..128),
                     PREFILL points set W via max_num_batched_tokens (large W, 256..4096).  needed/L
                     per step measures E(W) directly; 1 - swaps/needed measures the hit.
  * lane timings  -- each step logs (step_s, swaps, batch, tokens, kv_used), so the offline fit can
                     separate the swap lane (t_swap * swaps) from the compute/attention lanes.

Efficiency: cap is fixed at model-load time (the GPU cache pool is sized then), but W is a
run_batch-time knob (batch via max_num_seqs, prefill tokens via max_num_batched_tokens).  So we load
the model ONCE per cap and sweep every W point inside that one warm process -- 8 model loads, not ~96.

Steady state: every point runs long enough to reach a warm resident set; the collector dumps ALL
steps (tagged phase + index) and the offline fitter discards the warmup head.  Nothing is averaged
here -- raw per-step rows are the product, one JSON per (cap, mode, W) point.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, "/root/nano-vllm")
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
PYTHON = sys.executable

CAPS = [4, 8, 12, 16, 20, 24, 28, 32]

# DECODE points: (ctx, batch) pairs spanning BOTH the concurrent batch B (=W) AND the context length
# ctx -- ctx MUST vary to identify the attention lane c_attn*B*ctx (a ctx-fixed grid leaves c_attn
# unidentified and it extrapolates ~2x off; found via end-to-end validation).  Chosen so B*blocks/seq
# fits the smallest pool (193 blk @ cap32) where possible; per-cap skip handles the rest.  B measured.
DECODE_POINTS = [
    (128, 8), (128, 32), (128, 128),
    (512, 8), (512, 32), (512, 64),
    (1024, 8), (1024, 32),
    (2048, 8), (2048, 16),
]
DEC_GEN = 48

# PREFILL points: W = tokens per prefill step = max_num_batched_tokens.  max_tokens=1 -> pure prefill
# (no decode contamination).  N sized so each point yields >=~12 prefill steps (warmup + steady).
PREFILL_W = [256, 512, 1024, 2048, 4096]
PF_CTX = 512


def _dump(expdir: str, cap: int, mode: str, W: int | str, meta: dict, steps: list) -> None:
    directory = os.path.join(expdir, f"cap{cap}")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"{mode}_W{W}.json"), "w") as f:
        json.dump({"cap": cap, "mode": mode, "target_W": W, **meta, "steps": steps}, f)


def worker(cap: int, expdir: str) -> None:
    """One warm process for a fixed cap: sweep every decode + prefill W point, dump per-step traces."""
    from nanovllm.engine.offload_harness import OffloadHarness
    # load once; mnbt high enough for the biggest prefill W, max_num_seqs high enough for the biggest batch
    harness = OffloadHarness(MODEL, gpu_cache_experts=cap, gpu_memory_utilization=0.9,
                       max_num_seqs=512, max_num_batched_tokens=max(PREFILL_W))
    num_blocks = harness.num_kvcache_blocks

    # ---- decode points: (ctx, batch) grid so both B and ctx vary (identifies c_attn) ----
    for ctx, W in DECODE_POINTS:
        needed_blocks = W * (-(-(ctx + DEC_GEN) // harness.block_size))
        if needed_blocks > num_blocks:                       # batch can't fit this pool -> skip
            print(f"[costmodel] cap={cap} decode ctx={ctx} W={W} needs {needed_blocks}>{num_blocks} blk, skip", flush=True)
            continue
        harness.scheduler.max_num_seqs = W
        harness.scheduler.max_num_batched_tokens = max(max(PREFILL_W), ctx)
        prompts = [make_prompt(ctx, seed=1000 + r) for r in range(W)]
        result = harness.run_batch(prompts, max_tokens=DEC_GEN, rate=None, step_log=True)
        _dump(expdir, cap, "decode", f"{ctx}_{W}",
              {"ctx": ctx, "gen": DEC_GEN, "N": W, "num_blocks": num_blocks,
               "max_num_seqs": W, "mnbt": max(max(PREFILL_W), ctx)}, result["steps"])
        decode_steps = [s for s in result["steps"] if s["phase"] == "decode"]
        print(f"[costmodel] cap={cap} decode ctx={ctx} W={W}: {len(decode_steps)} decode steps, "
              f"batch~{decode_steps[-1]['batch'] if decode_steps else 0}", flush=True)

    # ---- prefill points: control W via max_num_batched_tokens; max_tokens=1 -> pure prefill ----
    for W in PREFILL_W:
        N = max(24, (14 * W) // PF_CTX)                    # >=~12 prefill steps of W tokens each
        harness.scheduler.max_num_seqs = 512
        harness.scheduler.max_num_batched_tokens = W
        prompts = [make_prompt(PF_CTX, seed=2000 + r) for r in range(N)]
        result = harness.run_batch(prompts, max_tokens=1, rate=None, step_log=True)
        _dump(expdir, cap, "prefill", W,
              {"ctx": PF_CTX, "gen": 1, "N": N, "num_blocks": num_blocks,
               "max_num_seqs": 512, "mnbt": W}, result["steps"])
        prefill_steps = [s for s in result["steps"] if s["phase"] == "prefill"]
        print(f"[costmodel] cap={cap} prefill W={W}: {len(prefill_steps)} prefill steps, N={N}", flush=True)

    print(f"[costmodel] cap={cap} DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)


def run_cap(cap: int, expdir: str) -> int:
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONPATH="/root/nano-vllm")
    cmd = [PYTHON, __file__, "--worker", "--cap", str(cap), "--expdir", expdir]
    process = subprocess.run(cmd, env=env)
    return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--caps", type=int, nargs="+", default=CAPS)
    parser.add_argument("--expdir", default=None)
    args = parser.parse_args()

    if args.worker:
        worker(args.cap, args.expdir)
        return

    from nanovllm.engine.exp_logger import ExperimentDir
    experiment = ExperimentDir.new("costmodel")
    print(f"[costmodel] experiment dir: {experiment.path}", flush=True)
    manifest = {"caps": args.caps, "decode_points": DECODE_POINTS, "prefill_W": PREFILL_W,
                "dec_gen": DEC_GEN, "pf_ctx": PF_CTX}
    with open(os.path.join(experiment.path, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    for cap in args.caps:
        print(f"\n===== cap={cap} =====", flush=True)
        return_code = run_cap(cap, experiment.path)
        if return_code != 0:
            print(f"[costmodel] cap={cap} worker exited {return_code}", flush=True)
    print(f"[COSTMODEL DONE] traces in {exp.path}", flush=True)


if __name__ == "__main__":
    main()
