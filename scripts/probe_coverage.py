"""Probe: does prompt token-diversity control expert coverage (unique experts routed per layer)?
Coverage is set by the router from prompt content, independent of cache size.  Run one short batch
per diversity level and report the mean prefill coverage.  Cheap sanity check for the coverage
experiments; one process (a single small model load)."""
import os
import sys

sys.path.insert(0, "/root/nano-vllm")
from nanovllm.engine.offload_harness import OffloadHarness
from scripts.bench_common import make_prompt

MODEL = "/root/models/qwen3-30b"
DIVS = {"1tok": 1, "8tok": 8, "128tok": 128, "50k": 50000}
NUM_EXPERTS = 128


def main():
    print("[probe] loading (cap=8, coverage is cache-independent) ...", flush=True)
    h = OffloadHarness(MODEL, gpu_cache_experts=8, gpu_memory_utilization=0.9,
                       max_num_seqs=8, max_num_batched_tokens=4096)
    print(f"\n{'variant':>10}{'period':>8}{'mean_cov':>10}{'cov%':>7}", flush=True)
    for name, period in DIVS.items():
        prompts = [make_prompt(512, period=period, seed=r) for r in range(8)]
        res = h.run_batch(prompts, max_tokens=1, measure_coverage=True)
        cov = res["coverage"] or 0.0
        print(f"{name:>10}{period:>8}{cov:>10.1f}{100 * cov / NUM_EXPERTS:>6.0f}%", flush=True)
    print("\n[probe] if mean_cov rises with diversity, prompt content controls coverage.", flush=True)
    print("[PROBE DONE]", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
