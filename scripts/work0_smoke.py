"""One deterministic input through all Qwen3 layers, including adaptive HBM."""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from nanovllm.engine.offload_engine import OffloadEngine

model = Path.home() / "models/Qwen3-30B-A3B"
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
prompt = tok.encode("The capital of France is", add_special_tokens=False).ids
engine = OffloadEngine(str(model), gpu_cache_experts=8, kv_mem_gib=2,
                       unified_pager=True, unified_total_cells=76,
                       kv_block_contiguous=True, dtype=torch.bfloat16)
engine.enable_adaptive()
arena = engine.allocator
before = arena.expert_cells
arena.check_invariants()
print("loaded", before, "expert cells", flush=True)
with torch.inference_mode():
    result = engine.run_batch([prompt], max_tokens=4, step_log=True)
torch.cuda.synchronize()
arena.check_invariants()
ids, = result["completions"].values()
assert len(ids) == 4 and result["swaps"] > 0
assert arena.expert_cells > before
assert all(0 <= i < tok.get_vocab_size() for i in ids)
after = arena.expert_cells
engine.cache.unpin_all()
engine.shrink_cap(after - before)
arena.check_invariants()
assert arena.expert_cells == before
record = dict(prompt=prompt, output=ids, text=tok.decode(ids), swaps=result["swaps"],
              cells=[before, after, arena.expert_cells], ttft_s=result["ttft"])
Path("smoke.tmp").write_text(json.dumps(record))
Path("smoke.tmp").replace("smoke.json")
print(record)
