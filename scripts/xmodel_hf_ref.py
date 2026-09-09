"""Cross-check our engine's greedy completions against the HF reference (CPU, bf16) for a
MoE checkpoint.  Usage: python scripts/xmodel_hf_ref.py <model_path> [max_new]
Note: our engine quantizes offloaded experts to fp8, so expect small divergence; this checks the
model implementation (attention/router/norms) rather than quantization error.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch


def _shim_legacy_remote_code() -> None:
    """deepseek-moe-16b (2024 remote code) imports/uses symbols removed in transformers 5.x."""
    import transformers.utils.import_utils as iu
    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: False
    import transformers.utils as tu
    if not hasattr(tu, "is_torch_fx_available"):
        tu.is_torch_fx_available = lambda: False
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, new_length=0, layer_idx=0: self.get_seq_length()
    if not hasattr(DynamicCache, "from_legacy_cache"):
        DynamicCache.from_legacy_cache = classmethod(
            lambda cls, past=None: DynamicCache() if past is None else DynamicCache(past))


def main() -> None:
    _shim_legacy_remote_code()
    model_path = sys.argv[1]
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if getattr(cfg, "rope_scaling", None) is not None and "type" not in (cfg.rope_scaling or {}):
        cfg.rope_scaling = None        # 5.x standardizes null -> {"rope_type":...}; 2024 code wants None
    model = AutoModelForCausalLM.from_pretrained(model_path, config=cfg, dtype=torch.bfloat16,
                                                 trust_remote_code=True)
    model.eval()
    prompts = ["The capital of France is", "List three primary colors:"]
    for p in prompts:
        ids = tok.encode(p, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
        print(f"PROMPT {p!r}\n  HF: {tok.decode(out[0, ids.shape[1]:])!r}", flush=True)


if __name__ == "__main__":
    main()
