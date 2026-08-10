"""Smoke test for the pure-GPU offload stack: load Qwen3-30B-A3B, run a few requests through the
vanilla scheduler + flash attention + streamed experts, print output + timings.  Confirms the
whole rewrite (loader -> OffloadHarness -> vanilla Scheduler/Attention -> OffloadedExperts) works.
"""
import os
import sys

sys.path.insert(0, "/root/nano-vllm")
import torch
from transformers import AutoTokenizer

from nanovllm.engine.offload_harness import OffloadHarness

MODEL = "/root/models/qwen3-30b"


def main():
    print("[smoke] loading ...", flush=True)
    h = OffloadHarness(MODEL, gpu_cache_experts=32, gpu_memory_utilization=0.9)
    tok = AutoTokenizer.from_pretrained(MODEL)

    prompts = ["The capital of France is", "List three primary colors:"]
    ids = [tok.encode(p) for p in prompts]
    print(f"[smoke] running {len(ids)} requests ...", flush=True)
    res = h.run_batch(ids, max_tokens=16)

    print(f"[smoke] swaps={res['swaps']} disk_misses={res['disk_misses']} "
          f"makespan={res['makespan']:.1f}s", flush=True)
    print(f"[smoke] TTFT={[round(v, 2) for v in res['ttft'].values()]}  "
          f"prefill_s={res['prefill_s']:.1f} decode_s={res['decode_s']:.1f} "
          f"decode_tp={res['decode_tp']:.1f} e2e_tp={res['e2e_tp']:.1f} tok/s", flush=True)
    for sid, comp in sorted(res["completions"].items()):
        print(f"[smoke] OUTPUT: {tok.decode(comp)!r}", flush=True)
    print("[SMOKE DONE]", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip torch teardown of large pinned/DMA maps (nvidia driver soft-lockup guard)
