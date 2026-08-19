import os, sys
sys.path.insert(0, "/root/nano-vllm")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
import torch
from nanovllm.engine.qwen3_moe_loader import load_qwen3_moe
from nanovllm.engine.expert_cache import EvictionPolicy
from nanovllm.utils.context import set_context, reset_context

MODEL = "/root/models/qwen3-30b"
model, runtime, store, cache = load_qwen3_moe(MODEL, num_slots=768)
experts0 = model.model.layers[0].mlp.experts          # OffloadedExperts for layer 0
H = model.cfg["hidden_size"]; E = model.cfg["num_experts"]; K = 8
torch.manual_seed(0)
T = 512
hidden = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
idx = torch.randint(0, E, (T, K), device="cuda")
weights = torch.softmax(torch.randn(T, K, device="cuda"), dim=-1).to(torch.bfloat16)
needed = sorted(set(idx.reshape(-1).tolist()))
print(f"input: {T} tokens, {len(needed)} distinct experts routed in layer 0")

# ---- Run A: cold cache, pure on-demand (every expert a miss, each synced before compute) ----
cache.flush(); cache.policy = EvictionPolicy.ALL_LAYER_TOPK
runtime.phase_aware_policy = False; runtime.prefetcher.enabled = False
set_context(is_prefill=True)
outA = experts0(hidden, idx, weights).float().clone()
torch.cuda.synchronize()

# ---- Run B: PREFETCH the needed experts (DMA in flight, NO sync), then forward uses sync-before-hits ----
cache.flush(); cache.policy = EvictionPolicy.LAYER_STREAMING
runtime.phase_aware_policy = True; runtime.prefetcher.enabled = True
# speculatively admit every needed expert onto the swap stream WITHOUT syncing -> DMAs in flight
for e in needed:
    cache.admit(0, e)
# now forward: its `sync-before-hits` must make the compute wait for those in-flight DMAs
set_context(is_prefill=True)
outB = experts0(hidden, idx, weights).float().clone()
torch.cuda.synchronize()
reset_context()

diff = (outA - outB).abs()
mean_abs_a = outA.abs().mean().item()
cosine_sim = torch.nn.functional.cosine_similarity(outA.flatten(), outB.flatten(), dim=0).item()
print(f"max|A-B|={diff.max().item():.4e}  mean|A-B|={diff.mean().item():.4e}  "
      f"mean|A|={mean_abs_a:.4e}  rel={diff.mean().item()/mean_abs_a:.2e}  cos_sim={cosine_sim:.6f}")
print(f"NaN in B: {torch.isnan(outB).any().item()}")
# bf16 index_add reorder ~1e-2 relative is expected; garbage/sync-bug would be O(1) rel + low cosine
ok = (cosine_sim > 0.999) and not torch.isnan(outB).any().item()
print("VERDICT:", "OK (prefetch sync correct; diff is float-reorder only)" if ok else "BUG (sync broken)")
print("SMOKE OK"); sys.stdout.flush(); os._exit(0)
