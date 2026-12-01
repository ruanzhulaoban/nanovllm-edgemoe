"""Prepare expert payloads, measure matrix sensitivity, and replay a serving workload."""

import argparse
from collections import defaultdict
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading

import torch
from torch.nn import functional as F

from nanovllm.engine.expert_offload import ExpertStore
from nanovllm.engine.expert_payload import encode_weight, payload_bytes, reconstruct_
from nanovllm.engine.offload_engine import OffloadEngine
from nanovllm.models.qwen3_moe_causal import config_from_hf


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def configure_protection(engine, args):
    if args.protect_route_ratio is not None:
        if not args.compact or not 0 < args.protect_route_ratio <= 1:
            raise ValueError("route protection requires compact residency and a ratio in (0, 1]")
        engine.cache.protect_route_ratio = args.protect_route_ratio


def expert_store(model):
    cfg = config_from_hf(str(model))
    layers, experts, hidden, intermediate = (
        cfg[k] for k in ("num_hidden_layers", "num_experts", "hidden_size", "moe_intermediate_size")
    )
    return ExpertStore(str(model), experts, layers, hidden, intermediate,
                       torch.bfloat16, pin_memory=False), [layers, experts, hidden, intermediate]


@torch.inference_mode()
def prepare(args):
    store, geometry = expert_store(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    spec = dict(format=1, geometry=geometry, modes=args.modes, ratios=args.ratios,
                block_size=args.block_size,
                config_sha256=hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
                checkpoint=str(args.model.resolve()))
    config = args.out / "build_config.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        raise ValueError("existing payload directory was prepared with different settings")
    write_json(config, spec)
    for layer in range(store.num_layers):
        path = args.out / f"layer_{layer:03d}.pt"
        if path.exists():
            continue
        encoded = []
        for expert in range(store.num_experts):
            weights = store._read_disk(layer, expert)[:3]
            encoded.append(tuple(
                encode_weight(weight.to(args.device) if mode == "svd" and ratio < 1 else weight,
                              mode, ratio, args.block_size)
                for weight, mode, ratio in zip(weights, args.modes, args.ratios)
            ))
            encoded[-1] = tuple((mode, block, tuple(t.cpu() for t in tensors))
                                for mode, block, tensors in encoded[-1])
        temp = path.with_suffix(".tmp")
        torch.save(encoded, temp)
        temp.replace(path)
        print(f"layer {layer}: {sum(map(payload_bytes, encoded))} payload bytes", flush=True)
    write_json(manifest, spec)


@torch.inference_mode()
def sensitivity(args):
    store, geometry = expert_store(args.model)
    prompts = json.loads(args.calibration.read_text())
    if not prompts or any(not row for row in prompts):
        raise ValueError("calibration must be a JSON array of nonempty token ID arrays")
    observed = defaultdict(list)
    engine = OffloadEngine(str(args.model), gpu_cache_experts=8, kv_mem_gib=2)

    def hook_for(layer):
        def collect(module, inputs):
            hidden, ids, weights = inputs
            for expert in ids.unique().tolist():
                key = (layer, expert)
                remaining = args.rows - sum(len(x) for x, _ in observed[key])
                if remaining > 0:
                    rows, positions = (ids == expert).nonzero(as_tuple=True)
                    rows, positions = rows[:remaining], positions[:remaining]
                    observed[key].append((hidden[rows].cpu(), weights[rows, positions].cpu()))
        return collect

    hooks = [engine.model.model.layers[i].mlp.experts.register_forward_pre_hook(hook_for(i))
             for i in args.layers]
    try:
        engine.run_batch(prompts, 1)
    finally:
        for hook in hooks:
            hook.remove()

    def ffn(inputs, weights):
        gate, up, down = weights
        return F.linear(F.silu(F.linear(inputs, gate)) * F.linear(inputs, up), down)

    results = []
    for (layer, expert), samples in sorted(observed.items()):
        inputs = torch.cat([x for x, _ in samples]).float()
        route = torch.cat([w for _, w in samples]).float().unsqueeze(1)
        weights = [w.float() for w in store._read_disk(layer, expert)[:3]]
        reference = ffn(inputs, weights)
        for index, name in enumerate(("gate", "up", "down")):
            for mode in ("block", "element", "svd"):
                source = weights[index]
                factors = None
                if mode == "svd" and min(args.ratios) < 1:
                    source = source.cuda()
                    factors = torch.linalg.svd(source, full_matrices=False)
                for ratio in args.ratios:
                    payload = encode_weight(source, mode, ratio, args.block_size, factors)
                    kind, block, tensors = payload
                    revised = list(weights)
                    approx = torch.empty_like(weights[index], dtype=torch.bfloat16)
                    reconstruct_(approx, kind, block, tuple(t.cpu() for t in tensors))
                    revised[index] = approx.float()
                    value = ffn(inputs, revised)
                    error = value - reference
                    results.append(dict(layer=layer, expert=expert, projection=name, mode=mode,
                        ratio=ratio, bytes=payload_bytes([payload]), rows=len(inputs),
                        relative_l2=(error.norm() / reference.norm().clamp_min(1e-12)).item(),
                        weighted_relative_l2=((error * route).norm() /
                                              (reference * route).norm().clamp_min(1e-12)).item(),
                        cosine=F.cosine_similarity(reference, value, dim=-1).mean().item()))
        write_json(args.out, dict(geometry=geometry, trials=results))


def replay(args):
    data = json.loads(args.workload.read_text())
    prompts, arrivals, lengths = (data[k] for k in ("prompts", "arrival_offsets_s", "gen_lengths"))
    engine = OffloadEngine(str(args.model), gpu_cache_experts=args.cap, kv_mem_gib=args.kv_gib,
                           max_num_seqs=len(prompts), max_num_batched_tokens=args.token_budget,
                           unified_pager=True, expert_payload_dir=args.payload,
                           compact_expert_residency=args.compact, unified_total_cells=args.arena_cells)
    initial_layout = dict(slots=engine.allocator.expert_slots, kv_blocks=engine.num_kvcache_blocks,
                          arena_bytes=engine.allocator.total_bytes)
    configure_protection(engine, args)
    if args.adaptive:
        engine.enable_adaptive()
    timestamps = defaultdict(list)
    seqs = []
    step = engine._step

    def capture_step():
        result = step()
        seqs[:] = result[0]
        return result

    def observe(row, timestamp):
        for seq in seqs:
            marks = timestamps[seq.seq_id]
            if seq.num_completion_tokens > len(marks):
                marks.append(timestamp)

    engine._step = capture_step
    prefix_rows = {}
    if args.prefix_logits:
        reference_path = args.prefix_logits
        reference = torch.load(reference_path, map_location="cpu", weights_only=True) if args.compare_prefix else None
        compute_logits = engine.model.compute_logits
        postprocess = engine.scheduler.postprocess
        logits = None

        def capture_logits(hidden):
            nonlocal logits
            logits = compute_logits(hidden)
            return logits

        def score_and_force(sequences, tokens, phase):
            keys = [(seq.seq_id, seq.num_completion_tokens) for seq in sequences]
            if reference is not None:
                tokens = [reference[key][0] if key in reference else token
                          for key, token in zip(keys, tokens)]
            postprocess(sequences, tokens, phase)
            for index, (seq, key) in enumerate(zip(sequences, keys)):
                if seq.num_completion_tokens == key[1]:
                    continue
                candidate = logits[index].detach().cpu()
                if reference is None:
                    prefix_rows[key] = (tokens[index], candidate)
                    continue
                token, baseline = reference[key]
                a = baseline.float().log_softmax(dim=-1)
                b = candidate.float().log_softmax(dim=-1)
                prefix_rows[key] = dict(kl=(a.exp() * (a - b)).sum().item(),
                                        top1=int(candidate.argmax()) == token,
                                        probability_delta=(b[token].exp() - a[token].exp()).item())

        engine.model.compute_logits = capture_logits
        engine.scheduler.postprocess = score_and_force
    if args.breakdown:
        engine.enable_breakdown()
        if engine.cache.expert_payloads is not None:
            engine.cache.expert_payloads.profile = True
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    readings = []
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    monitor = subprocess.Popen(["nvidia-smi", "-i", gpu, "-lms", "100",
        "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, text=True)

    def collect_vram():
        for line in monitor.stdout:
            if line.strip().isdigit():
                readings.append(int(line.strip()))

    worker = threading.Thread(target=collect_vram, daemon=True)
    worker.start()
    try:
        result = engine.run_batch(prompts, max(lengths), gen_lengths=lengths, step_log=True,
                                  on_step=observe, arrival_offsets_s=arrivals)
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        worker.join(timeout=10)
    if sorted(map(len, timestamps.values())) != sorted(lengths):
        raise RuntimeError("one or more requests did not emit the requested number of tokens")

    def summary(values):
        ordered = sorted(values)
        if not ordered:
            return None
        return dict(p50=statistics.median(ordered), p95=ordered[math.ceil(len(ordered) * .95) - 1])

    result["ttft_summary_s"] = summary(result["ttft"].values())
    result["tbt_summary_s"] = summary([b - a for marks in timestamps.values()
                                      for a, b in zip(marks, marks[1:])])
    result["token_timestamps_s"] = timestamps
    result["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["initial_layout"] = initial_layout
    if args.protect_route_ratio is not None:
        cache = engine.cache
        result["route_protection"] = dict(ratio=args.protect_route_ratio, protected_rows=cache.protected_rows,
                                          routed_rows=cache.routed_rows, dense_bytes=cache.dense_protection_bytes,
                                          dense_loads=cache.dense_protection_loads)
        result["expert_payload_bytes"] += cache.dense_protection_bytes
    result["peak_vram_mib"] = max(readings)
    if args.breakdown:
        result["breakdown_ms"] = engine._bd
        if engine.cache.expert_payloads is not None:
            events = engine.cache.expert_payloads.events
            result["payload_stream_ms"] = dict(
                h2d=sum(a.elapsed_time(b) for a, b, _ in events),
                reconstruct=sum(b.elapsed_time(c) for _, b, c in events),
            )
    if args.prefix_logits:
        if reference is None:
            temp = reference_path.with_suffix(".tmp")
            torch.save(prefix_rows, temp)
            temp.replace(reference_path)
        else:
            if prefix_rows.keys() != reference.keys():
                raise RuntimeError("fixed-prefix comparison did not cover every baseline position")
            rows = list(prefix_rows.values())
            result["fixed_prefix"] = dict(
                positions=len(rows),
                kl_mean=statistics.mean(row["kl"] for row in rows),
                kl_summary=summary([row["kl"] for row in rows]),
                top1_agreement=statistics.mean(row["top1"] for row in rows),
                probability_delta_mean=statistics.mean(row["probability_delta"] for row in rows),
                probability_delta_abs_mean=statistics.mean(abs(row["probability_delta"]) for row in rows),
                positions_by_request=[[seq, pos, row] for (seq, pos), row in sorted(prefix_rows.items())],
            )
    write_json(args.out, result)


def quality(args):
    """Evaluate tokenized MMLU multiple choice and GSM8K numeric answers."""
    from decimal import Decimal
    from transformers import AutoTokenizer

    rows = json.loads(args.workload.read_text())
    engine = OffloadEngine(str(args.model), gpu_cache_experts=args.cap, kv_mem_gib=args.kv_gib,
                           max_num_seqs=8, unified_pager=True, expert_payload_dir=args.payload,
                           compact_expert_residency=args.compact, unified_total_cells=args.arena_cells)
    configure_protection(engine, args)
    if args.adaptive:
        engine.enable_adaptive()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    scores = []
    original = engine.model.compute_logits
    def save_scores():
        summary = {task: dict(n=len(group), correct=sum(group), accuracy=sum(group) / len(group))
                   for task in {s["task"] for s in scores}
                   if (group := [s["correct"] for s in scores if s["task"] == task])}
        write_json(args.out, dict(summary=summary, per_request=scores, complete=len(scores) == len(rows)))

    for task, batch in groupby(rows, key=lambda row: row["task"]):
        batch = list(batch)
        if task == "gsm8k":
            for offset in range(0, len(batch), 8):
                chunk = batch[offset:offset + 8]
                lengths = [row.get("max_tokens", 256) for row in chunk]
                result = engine.run_batch([row["prompt_ids"] for row in chunk],
                                          max(lengths), gen_lengths=lengths)
                for row, output in zip(chunk, (v for _, v in sorted(result["completions"].items())), strict=True):
                    if tokenizer.eos_token_id in output:
                        output = output[:output.index(tokenizer.eos_token_id)]
                    prediction = tokenizer.decode(output, skip_special_tokens=True)
                    answer_text = prediction.rsplit("####", 1)[-1]
                    numbers = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", answer_text.replace(",", ""))
                    correct = bool(numbers) and Decimal(numbers[-1]) == Decimal(str(row["answer"]).replace(",", ""))
                    scores.append(dict(task=task, row_idx=row.get("row_idx"), correct=correct))
                save_scores()
            continue
        if task != "mmlu":
            raise ValueError(f"unknown quality task: {task}")
        for row in batch:
            rating = []

            def capture(hidden):
                logits = original(hidden)
                rating.extend(logits[0, row["choice_ids"]].tolist())
                return logits

            engine.model.compute_logits = capture
            try:
                engine.run_batch([row["prompt_ids"]], 1)
            finally:
                engine.model.compute_logits = original
            prediction = max(range(len(rating)), key=rating.__getitem__)
            correct = prediction == row["answer_index"]
            scores.append(dict(task=task, row_idx=row.get("row_idx"), correct=correct))
            save_scores()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "sensitivity", "replay", "quality"):
        command = commands.add_parser(name)
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
        if name in ("prepare", "sensitivity"):
            command.add_argument("--ratios", nargs="+", type=float, required=True)
            command.add_argument("--block-size", type=int, default=16)
    build = commands.choices["prepare"]
    build.add_argument("--modes", nargs=3, choices=("dense", "block", "element", "svd"), required=True)
    build.add_argument("--device", default="cuda")
    local = commands.choices["sensitivity"]
    local.add_argument("--layers", nargs="+", type=int, required=True)
    local.add_argument("--calibration", type=Path, required=True)
    local.add_argument("--rows", type=int, default=32)
    for name in ("replay", "quality"):
        command = commands.choices[name]
        command.add_argument("--payload", type=Path)
        command.add_argument("--workload", required=True, type=Path)
        command.add_argument("--cap", type=int, default=8)
        command.add_argument("--kv-gib", type=float, default=2)
        command.add_argument("--adaptive", action="store_true")
        command.add_argument("--compact", action="store_true")
        command.add_argument("--arena-cells", type=int)
        command.add_argument("--protect-route-ratio", type=float)
    serving = commands.choices["replay"]
    serving.add_argument("--token-budget", type=int, default=8192)
    serving.add_argument("--breakdown", action="store_true")
    serving.add_argument("--prefix-logits", type=Path)
    serving.add_argument("--compare-prefix", action="store_true")
    args = parser.parse_args()
    if args.command == "replay" and args.compare_prefix and not args.prefix_logits:
        parser.error("--compare-prefix requires --prefix-logits")
    if args.command == "prepare" and len(args.ratios) != 3:
        parser.error("prepare requires three ratios in gate/up/down order")
    torch.set_num_threads(8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "sensitivity": sensitivity, "replay": replay, "quality": quality}[args.command](args)


if __name__ == "__main__":
    main()
