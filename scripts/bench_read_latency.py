"""Microbenchmark: real per-expert read latency, CPU-MEM (page-cache warm) vs DISK (cold).

The RAM-tier "hit" just returns a cached tensor ref (~us); the number that matters for modeling a
small-CPU-MEM edge box is reading one expert's 3 projections from the safetensors shard when the
file IS in page cache (warm) vs NOT (cold, forced via posix_fadvise(DONTNEED)).  The warm-vs-cold
delta is the physically-motivated value to inject as disk_latency_ms in the sweeps.
"""
import os
import sys
import time

sys.path.insert(0, "/root/nano-vllm")
import torch

from nanovllm.engine.expert_offload import ExpertStore
from nanovllm.models.qwen3_moe_causal import config_from_hf

MODEL = "/root/models/qwen3-30b"
N = 24
DTYPE = torch.bfloat16


def evict_pages(store):
    """Drop OS page cache for every safetensors shard the store touches (no root needed)."""
    shards = set(store._key2shard.values()) or {store._single_shard}
    for sh in shards:
        try:
            fd = os.open(os.path.join(store.model_path, sh), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass


def main():
    cfg = config_from_hf(MODEL)
    store = ExpertStore(MODEL, cfg["num_experts"], cfg["num_hidden_layers"],
                        cfg["hidden_size"], cfg["moe_intermediate_size"], DTYPE, pin_memory=False)
    bpe = store.bytes_per_expert() / (1 << 20)
    print(f"[read-lat] bytes/expert = {bpe:.1f} MiB ({DTYPE})", flush=True)

    pairs = [(l, e) for l in range(0, cfg["num_hidden_layers"], 2) for e in range(4)][:N]

    for (l, e) in pairs:                          # warm the page cache
        store._read_disk(l, e)
    tw = []
    for (l, e) in pairs:
        t0 = time.perf_counter(); store._read_disk(l, e); tw.append(time.perf_counter() - t0)

    tc = []
    for (l, e) in pairs:
        evict_pages(store)
        t0 = time.perf_counter(); store._read_disk(l, e); tc.append(time.perf_counter() - t0)

    warm_ms = 1000 * sum(tw) / len(tw)
    cold_ms = 1000 * sum(tc) / len(tc)
    print(f"\n[read-lat] CPU-MEM READ (page-cache warm): {warm_ms:6.2f} ms/expert", flush=True)
    print(f"[read-lat] DISK READ    (cold, fadvise) : {cold_ms:6.2f} ms/expert", flush=True)
    print(f"[read-lat] DELTA (disk penalty)         : {cold_ms - warm_ms:6.2f} ms/expert "
          f"({cold_ms / warm_ms:.1f}x)", flush=True)
    print("[read-lat] -> inject DELTA as disk_latency_ms to model real disk (page cache masks it)",
          flush=True)
    print("[READLAT DONE]", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
