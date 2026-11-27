"""Calibrate and benchmark static Qwen3-MoE expert placement.

Run from the project root. Both prompt files contain JSON arrays of token ID arrays.

    python -m scripts.bench_static_experts calibrate --model MODEL --prompts CALIB.json --gpu-experts 8 --placement placement.json
    python -m scripts.bench_static_experts serve --model MODEL --prompts EVAL.json --placement placement.json --out result.json

Calibration counts all scheduled prefill and decode routes. Ties favor lower expert IDs.
Use a separate evaluation set and the same model checkpoint in both commands.
"""

import argparse
import json
from pathlib import Path

import torch

from nanovllm.engine.offload_engine import OffloadEngine


def calibrate(engine, prompts, gen, gpu_experts):
    layers = engine.model.model.layers
    num_experts = engine.cfg["num_experts"]
    counts = [
        torch.zeros(num_experts, dtype=torch.long, device=engine.device) for _ in layers
    ]

    def collect(layer_counts):
        def hook(module, args):
            ids = args[1].flatten()
            layer_counts.scatter_add_(0, ids, torch.ones_like(ids))
        return hook

    hooks = [
        layer.mlp.experts.register_forward_pre_hook(collect(count))
        for layer, count in zip(layers, counts)
    ]
    try:
        engine.run_batch(prompts, gen)
    finally:
        for hook in hooks:
            hook.remove()
    histograms = [count.tolist() for count in counts]
    placement = [
        sorted(range(num_experts), key=lambda expert: (-histogram[expert], expert))[:gpu_experts]
        for histogram in histograms
    ]
    return {"placement": placement, "routing_counts": histograms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "serve"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True, type=Path, help="JSON array of token ID arrays")
    parser.add_argument("--placement", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpu-experts", type=int)
    parser.add_argument("--calibration-cache-experts", type=int, default=4)
    parser.add_argument("--gen", type=int, default=16)
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument("--cpu-group-tokens", type=int, default=128)
    parser.add_argument("--gpu-mem-util", type=float, default=0.9)
    parser.add_argument("--chunked-prefill", action="store_true")
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--online-window-steps", type=int)
    parser.add_argument("--online-decay", type=float)
    parser.add_argument("--online-decode-weight", type=float)
    parser.add_argument("--online-min-heat", type=float)
    parser.add_argument("--online-min-gain", type=float)
    parser.add_argument("--online-min-residency-steps", type=int, default=8)
    parser.add_argument("--online-spare-slot", action="store_true")
    args = parser.parse_args()
    online_parameters = (args.online_window_steps, args.online_decay, args.online_decode_weight,
                         args.online_min_heat, args.online_min_gain)
    online_config = None
    if any(value is not None for value in online_parameters) or args.online_spare_slot:
        if args.mode != "serve" or any(value is None for value in online_parameters):
            parser.error("online serving requires all five online policy parameters")
        from nanovllm.engine.online_experts import OnlineExpertConfig
        try:
            online_config = OnlineExpertConfig(
                *online_parameters, min_residency_steps=args.online_min_residency_steps,
                spare_slot=args.online_spare_slot,
            )
        except ValueError as error:
            parser.error(str(error))
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not prompts or any(not prompt for prompt in prompts) or args.gen <= 0:
        parser.error("provide nonempty calibration or serving prompts and a positive --gen")
    if args.max_batched_tokens <= 0 or args.cpu_group_tokens <= 0:
        parser.error("batch and CPU group token budgets must be positive")
    if not args.chunked_prefill and max(map(len, prompts)) > args.max_batched_tokens:
        parser.error("a prompt exceeds the batch token budget; enable --chunked-prefill")
    model_cfg = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    if "Qwen3MoeForCausalLM" not in model_cfg["architectures"]:
        parser.error("this harness requires a Qwen3-MoE checkpoint")
    options = dict(max_num_batched_tokens=args.max_batched_tokens,
                   gpu_memory_utilization=args.gpu_mem_util, chunked_prefill=args.chunked_prefill)
    if args.mode == "calibrate":
        if args.gpu_experts is None or not 0 <= args.gpu_experts <= model_cfg["num_experts"]:
            parser.error("--gpu-experts must be between zero and the model's expert count")
        engine = OffloadEngine(args.model, gpu_cache_experts=args.calibration_cache_experts, **options)
        result = calibrate(engine, prompts, args.gen, args.gpu_experts)
        result["model_config"] = model_cfg
        args.placement.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    profile = json.loads(args.placement.read_text(encoding="utf-8"))
    if profile["model_config"] != model_cfg:
        parser.error("placement was calibrated against a different model config")
    engine = OffloadEngine(args.model, static_placement=profile["placement"],
                           cpu_group_tokens=args.cpu_group_tokens,
                           online_expert_config=online_config, **options)
    if args.breakdown:
        engine.enable_breakdown()
    result = engine.run_batch(prompts, args.gen, measure_coverage=True, step_log=True)
    result["static_experts"] = dict(engine.runtime.static_metrics)
    if args.breakdown:
        result["breakdown_ms"] = engine._bd
    report = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
