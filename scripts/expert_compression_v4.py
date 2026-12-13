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


def configure_residency(engine, args, initial_layout):
    preload = None
    if args.unified_expert_lookup:
        if args.initial_dense_cells or not args.preload_profile:
            raise ValueError("unified lookup starts with a fully dense preloaded expert region")
        args.initial_dense_cells = engine.allocator.expert_cells
        engine.cache.unified_dense_rows = 0
    if args.initial_dense_cells:
        if args.protect_route_ratio is None or not args.adaptive:
            raise ValueError("mixed residency requires protection and adaptive partitioning")
        engine.configure_mixed_residency(args.initial_dense_cells, unified_lookup=args.unified_expert_lookup)
        initial_layout.update(slots=engine.cache.num_slots, dense_slots=len(engine.cache.dense_free),
                              dense_cells=args.initial_dense_cells)
    if args.preload_profile:
        import time
        profile = json.loads(args.preload_profile.read_text())["protection_profile"]
        started = time.perf_counter()
        entries = [(int(layer), int(expert), counts) for layer, experts in profile.items()
                   for expert, counts in experts.items()]
        dense_capacity = len(engine.cache.dense_free)
        compact_capacity = engine.cache.num_slots
        for metric, capacity, load in (
            ("dense_steps", dense_capacity, engine.cache.protected_weights),
            ("compact_steps", compact_capacity, engine.cache.admit),
        ):
            ranked = sorted(entries, key=lambda row: (-row[2][metric], -row[2]["compact_steps"], row[0], row[1]))
            for layer, expert, counts in ranked[:capacity]:
                if counts[metric]:
                    load(layer, expert)
        torch.cuda.synchronize()
        preload = dict(seconds=time.perf_counter() - started,
                       dense_bytes=engine.cache.dense_protection_bytes,
                       compact_bytes=engine.cache.compressed_payload_bytes)
        engine.cache.dense_protection_bytes = 0
        engine.cache.dense_protection_loads = 0
    return preload


def replay(args):
    data = json.loads(args.workload.read_text())
    prompts, arrivals, lengths = (data[k] for k in ("prompts", "arrival_offsets_s", "gen_lengths"))
    engine = OffloadEngine(str(args.model), gpu_cache_experts=args.cap, kv_mem_gib=args.kv_gib,
                           max_num_seqs=min(len(prompts), args.max_seqs) if args.max_seqs else len(prompts),
                           max_num_batched_tokens=args.token_budget, chunked_prefill=args.chunked_prefill,
                           unified_pager=True, expert_payload_dir=args.payload,
                           compact_expert_residency=args.compact, unified_total_cells=args.arena_cells,
                           rank_transfer=args.rank_transfer, rank_threshold=args.rank_threshold)
    initial_layout = dict(slots=engine.allocator.expert_slots, kv_blocks=engine.num_kvcache_blocks,
                          arena_bytes=engine.allocator.total_bytes)
    configure_protection(engine, args)
    if args.skip_unused_compact:
        if args.protect_route_ratio is None:
            raise ValueError("skipping unused factors requires route protection")
        engine.cache.skip_unused_compact = True
    if args.trace_admits:
        if args.payload is not None:
            raise ValueError("admission tracing is intended for the original dense baseline")
        engine.cache.admit_trace = []
    if args.trace_dense_access:
        if args.protect_route_ratio is None:
            raise ValueError("dense access tracing requires a protection ratio")
        engine.cache.dense_access_trace = []
    preload = configure_residency(engine, args, initial_layout)
    if args.profile_protection:
        if args.protect_route_ratio is None:
            raise ValueError("expert profiling requires a protection ratio")
        engine.cache.protection_profile = defaultdict(
            lambda: defaultdict(lambda: dict(dense_steps=0, compact_steps=0))
        )
    if args.layer_route_counts:
        if not args.compact:
            raise ValueError("layer route counts require compact residency")
        engine.cache.layer_route_counts = {
            phase: defaultdict(lambda: dict(steps=0, needed=0, hits=0, dense_loads=0, compact_loads=0))
            for phase in ("prefill", "decode", "mixed")
        }
    if args.adaptive:
        engine.enable_adaptive()
    timestamps = defaultdict(list)
    progress_path = args.out.with_name(args.out.stem + ".progress.json")
    completed = set()
    steps_done = 0
    last_checkpoint = 0.0
    seqs = []
    step = engine._step

    def capture_step():
        result = step()
        seqs[:] = result[0]
        return result

    def observe(row, timestamp):
        nonlocal steps_done, last_checkpoint
        steps_done += 1
        for seq in seqs:
            marks = timestamps[seq.seq_id]
            if seq.num_completion_tokens > len(marks):
                marks.append(timestamp)
            if seq.is_finished:
                completed.add(seq.seq_id)
        if steps_done == 1 or timestamp - last_checkpoint >= args.progress_interval_s:
            write_json(progress_path, dict(
                complete=False, elapsed_s=timestamp, steps=steps_done,
                total_requests=len(prompts), completed_requests=len(completed),
                generated_tokens=sum(map(len, timestamps.values())),
                requests_with_output=sum(bool(marks) for marks in timestamps.values()),
                last_step=row, peak_vram_mib=max(readings, default=None),
                expert_cache_loads=engine.cache.swap_ins,
                dense_protection_loads=engine.cache.dense_protection_loads,
            ))
            last_checkpoint = timestamp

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
    write_json(progress_path, dict(complete=False, elapsed_s=0, steps=0,
                                  completed_requests=0, total_requests=len(prompts), generated_tokens=0))
    try:
        result = engine.run_batch(prompts, max(lengths), gen_lengths=lengths, step_log=not args.summary_only,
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
    if args.trace_admits:
        result["admit_trace"] = engine.cache.admit_trace
        if sum(not hit for _, _, hit in engine.cache.admit_trace) != result["swaps"]:
            raise RuntimeError("admission trace does not account for all swaps")
    if args.trace_dense_access:
        result["dense_access_trace"] = engine.cache.dense_access_trace
    if preload is not None:
        result["preload"] = preload
    if args.initial_dense_cells:
        result["mixed_trajectory"] = engine.mixed_trajectory
    if args.unified_expert_lookup:
        result["unified_dense_rows"] = engine.cache.unified_dense_rows
    if args.profile_protection:
        result["protection_profile"] = engine.cache.protection_profile
    if args.layer_route_counts:
        result["layer_route_counts"] = engine.cache.layer_route_counts
    if args.protect_route_ratio is not None:
        cache = engine.cache
        result["route_protection"] = dict(ratio=args.protect_route_ratio, protected_rows=cache.protected_rows,
                                          routed_rows=cache.routed_rows, dense_bytes=cache.dense_protection_bytes,
                                          dense_loads=cache.dense_protection_loads,
                                          dense_hits=cache.dense_protection_hits)
        result["expert_payload_bytes"] += cache.dense_protection_bytes
    if args.rank_transfer:
        cache = engine.cache
        result["rank_blocks"] = dict(mode=args.rank_transfer, threshold=args.rank_threshold,
                                     routed_rows=cache.rank_rows[0], high_rows=cache.rank_rows[1],
                                     histogram=cache.rank_histogram.tolist(),
                                     h2d_bytes=cache.rank_compared_bytes,
                                     slot_bytes=cache.compact_slot_numel * engine.dtype.itemsize)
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
    if args.summary_only:
        for field in ("steps", "token_timestamps_s", "completions"):
            result.pop(field, None)
    write_json(args.out, result)
    write_json(progress_path, dict(complete=True, elapsed_s=result["makespan"], steps=steps_done,
                                  total_requests=len(prompts), completed_requests=len(completed),
                                  generated_tokens=sum(map(len, timestamps.values())),
                                  peak_vram_mib=result["peak_vram_mib"]))


def quality(args):
    """Evaluate tokenized MMLU multiple choice and GSM8K numeric answers."""
    from decimal import Decimal
    from transformers import AutoTokenizer

    rows = json.loads(args.workload.read_text())
    engine = OffloadEngine(str(args.model), gpu_cache_experts=args.cap, kv_mem_gib=args.kv_gib,
                           max_num_seqs=8, unified_pager=True, expert_payload_dir=args.payload,
                           compact_expert_residency=args.compact, unified_total_cells=args.arena_cells)
    configure_protection(engine, args)
    initial_layout = {}
    preload = configure_residency(engine, args, initial_layout)
    if args.adaptive:
        engine.enable_adaptive()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    scores = []
    original = engine.model.compute_logits
    def save_scores():
        summary = {task: dict(n=len(group), correct=sum(group), accuracy=sum(group) / len(group))
                   for task in {s["task"] for s in scores}
                   if (group := [s["correct"] for s in scores if s["task"] == task])}
        write_json(args.out, dict(summary=summary, per_request=scores, complete=len(scores) == len(rows),
                                      initial_layout=initial_layout, preload=preload))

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
        command.add_argument("--preload-profile", type=Path)
        command.add_argument("--unified-expert-lookup", action="store_true")
        command.add_argument("--initial-dense-cells", type=int, default=0)
    serving = commands.choices["replay"]
    serving.add_argument("--rank-transfer", choices=("whole", "incremental"))
    serving.add_argument("--rank-threshold", type=float)
    serving.add_argument("--token-budget", type=int, default=8192)
    serving.add_argument("--max-seqs", type=int, help="cap active sequences independently of trace length")
    serving.add_argument("--chunked-prefill", action="store_true")
    serving.add_argument("--summary-only", action="store_true", help="omit engine step and token traces")
    serving.add_argument("--progress-interval-s", type=float, default=30,
                         help="minimum elapsed seconds between atomic progress snapshots")
    serving.add_argument("--breakdown", action="store_true")
    serving.add_argument("--prefix-logits", type=Path)
    serving.add_argument("--compare-prefix", action="store_true")
    serving.add_argument("--profile-protection", action="store_true")
    serving.add_argument("--trace-dense-access", action="store_true")
    serving.add_argument("--trace-admits", action="store_true")
    serving.add_argument("--skip-unused-compact", action="store_true")
    serving.add_argument("--layer-route-counts", action="store_true")
    args = parser.parse_args()
    if args.command == "replay" and args.compare_prefix and not args.prefix_logits:
        parser.error("--compare-prefix requires --prefix-logits")
    if args.command == "replay" and args.max_seqs is not None and args.max_seqs < 1:
        parser.error("--max-seqs must be positive")
    if args.command == "replay" and (not math.isfinite(args.progress_interval_s)
                                     or args.progress_interval_s <= 0):
        parser.error("--progress-interval-s must be finite and positive")
    if args.command == "prepare" and len(args.ratios) != 3:
        parser.error("prepare requires three ratios in gate/up/down order")
    torch.set_num_threads(8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "sensitivity": sensitivity, "replay": replay, "quality": quality}[args.command](args)


if __name__ == "__main__":
    main()
