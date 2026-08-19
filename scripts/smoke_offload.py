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


def main() -> None:
    print("[smoke] loading ...", flush=True)
    harness = OffloadHarness(MODEL, gpu_cache_experts=32, gpu_memory_utilization=0.9)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    prompts = ["The capital of France is", "List three primary colors:"]
    prompt_ids = [tokenizer.encode(prompt) for prompt in prompts]
    print(f"[smoke] running {len(prompt_ids)} requests ...", flush=True)
    result = harness.run_batch(prompt_ids, max_tokens=16)

    print(f"[smoke] swaps={result['swaps']} disk_misses={result['disk_misses']} "
          f"makespan={result['makespan']:.1f}s", flush=True)
    print(f"[smoke] TTFT={[round(v, 2) for v in result['ttft'].values()]}  "
          f"prefill_s={result['prefill_s']:.1f} decode_s={result['decode_s']:.1f} "
          f"decode_tp={result['decode_tp']:.1f} e2e_tp={result['e2e_tp']:.1f} tok/s", flush=True)
    for seq_id, completion in sorted(result["completions"].items()):
        print(f"[smoke] OUTPUT: {tokenizer.decode(completion)!r}", flush=True)
    print("[SMOKE DONE]", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip torch teardown of large pinned/DMA maps (nvidia driver soft-lockup guard)
