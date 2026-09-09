"""CPU-side serving components for nano-vllm-mm (the "CPU lane").

Host-memory counterparts of the GPU serving pieces, designed to mirror vLLM's management model
(paged blocks + per-sequence block tables + free list + ref counts) while keeping block layout
byte-compatible with this repo's GPU unified arena so a block moves GPU<->CPU with ONE DMA:

  * CPUKVPool        (kv_pool.py)   -- pinned block-contiguous [num_blocks, 2, L, bs, Hkv, hd]
                                       host KV storage; free min-heap + ref counts.
  * CPUKVManager     (manager.py)   -- per-sequence CPU block tables + allocate/append/free
                                       (the BlockManager analogue for host memory).
  * CPUDecodeAttention (attention.py) -- paged bf16/AMX decode attention over pool views
                                       (online-softmax, no full-KV gather).

Stage A scope: standalone pool/manager/kernel + tests + bench.  The scheduler-level CPU lane
(migrate a sequence's KV to host after prefill, splice CPU rows into Attention.forward, flip the
freed GPU KV to expert slots via the unified pager) is Stage B -- see docs and module docstrings.
"""
from nanovllm.cpu.kv_pool import CPUKVPool
from nanovllm.cpu.manager import CPUKVManager
from nanovllm.cpu.attention import CPUDecodeAttention

__all__ = ["CPUKVPool", "CPUKVManager", "CPUDecodeAttention"]
