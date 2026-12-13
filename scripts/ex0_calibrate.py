"""Resumable ex0.0 expert calibration on a single CUDA device."""
import argparse
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from ex0_freeze import freeze
from ex0_tree_codebook import decode_tree, encode_tree
from expert_compression_v4 import OffloadEngine, expert_store, write_json

MODES = ("svd", "group_quant", "bitplane")
BITS = range(1, 9)
GROUP = 128
BLOCK = 131072


def ffn(inputs, weights):
    gate, up, down = weights
    return F.linear(F.silu(F.linear(inputs, gate)) * F.linear(inputs, up), down)


def levels(mode, shape):
    rows, cols = shape
    count = rows * cols
    if mode == "svd":
        return [(rank, 2 * rank * (rows + cols)) for rank in range(1, min(shape) + 1)]
    if mode == "group_quant":
        groups = math.ceil(count / GROUP)
        return [(b, groups * (math.ceil(GROUP * b / 8) + 4)) for b in BITS]
    return [(b, b * math.ceil(count / 8) + math.ceil(count / BLOCK) * 1020) for b in BITS]


def closest(table, target):
    return min(table, key=lambda item: (abs(item[1] - target), item[1]))


def projector(mode, original):
    """Cache the shared fit across all legal depths for one matrix."""
    if mode == "svd":
        left, singular, right = torch.linalg.svd(original.float(), full_matrices=False)
        left = (left * singular).bfloat16()
        right = right.bfloat16()
        return lambda rank: (left[:, :rank].float() @ right[:rank].float()).bfloat16()
    if mode == "group_quant":
        flat = original.flatten().float()
        groups = F.pad(flat, (0, -flat.numel() % GROUP)).view(-1, GROUP)
        low = groups.amin(1, keepdim=True).bfloat16().float()
        span = groups.amax(1, keepdim=True) - low

        def reconstruct(bits):
            maximum = (1 << bits) - 1
            scale = (span / maximum).bfloat16().float()
            codes = ((groups - low) / scale.clamp_min(1e-30)).round().clamp_(0, maximum)
            return (codes * scale + low).flatten()[:flat.numel()].reshape_as(original).bfloat16()

        return reconstruct
    planes, fp32_tables = encode_tree(original.float().cpu().numpy(), block_size=BLOCK)
    tables = tuple(torch.from_numpy(t).bfloat16().float().numpy() for t in fp32_tables)

    def reconstruct(bits):
        weight = decode_tree(planes, tables, original.numel(), BLOCK, bits)
        return torch.from_numpy(weight).reshape(original.shape).to(original)

    return reconstruct


def position_configs(geometry):
    _, _, hidden, intermediate = geometry
    shapes = [(intermediate, hidden)] * 2 + [(hidden, intermediate)]
    tables = {mode: [levels(mode, shape) for shape in shapes] for mode in MODES}
    dense_bytes = 2 * sum(math.prod(shape) for shape in shapes)
    # Start at exact 2-, 4-, and 6-bit tree payload sizes, including codebooks.
    budgets = [sum(dict(table)[b] for table in tables["bitplane"]) for b in (2, 4, 6)]
    base = (4, 4, 4)
    neighbors = {base}
    for source, target in itertools.permutations(range(3), 2):
        for step in (1, 2):
            candidate = list(base)
            candidate[source] -= step
            candidate[target] += step
            neighbors.add(tuple(candidate))
    plans = []
    for mode in MODES:
        for budget in budgets:
            for shares in sorted(neighbors):
                chosen = [closest(table, budget * share / sum(shares))
                          for table, share in zip(tables[mode], shares)]
                plans.append(dict(mode=mode, budget=budget, shares=shares,
                                  levels=[a for a, _ in chosen], bytes=sum(b for _, b in chosen)))
    return dense_bytes, budgets, plans


def collect(args, layers, experts, prompts):
    engine = OffloadEngine(str(args.model), gpu_cache_experts=8, kv_mem_gib=2,
                           max_num_seqs=len(prompts), max_num_batched_tokens=8192)
    rows = {}
    handles = []
    for layer in layers:
        def hook(module, inputs, layer=layer):
            hidden, ids, _ = inputs
            for expert in experts[layer]:
                key = (layer, expert)
                previous = rows.get(key)
                remaining = 128 - (len(previous) if previous is not None else 0)
                if remaining:
                    token_ids, _ = (ids == expert).nonzero(as_tuple=True)
                    value = hidden[token_ids[:remaining]].cpu()
                    if value.numel():
                        rows[key] = value if previous is None else torch.cat((previous, value))
        handles.append(engine.model.model.layers[layer].mlp.experts.register_forward_pre_hook(hook))
    try:
        engine.run_batch(prompts, 1)
    finally:
        for handle in handles:
            handle.remove()
    return rows


@torch.inference_mode()
def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    freeze(args.trace, out / "formal")
    formal = json.loads((out / "formal/manifest.json").read_text())["source_indices"]
    trace = json.loads(args.trace.read_text())
    excluded = {tuple(trace["prompts"][i]) for i in formal}
    pool = list(dict.fromkeys(tuple(row) for row in trace["prompts"] if tuple(row) not in excluded))
    prompts = random.Random(20261212).sample(pool, 8)
    store, geometry = expert_store(args.model)
    layers = [geometry[0] // 6, geometry[0] // 2, 5 * geometry[0] // 6]
    rng = random.Random(12)
    experts = {layer: sorted(rng.sample(range(geometry[1]), 12)) for layer in layers}
    dense_bytes, budgets, plans = position_configs(geometry)
    write_json(out / "bytes.json", dict(dense_bytes=dense_bytes, budgets=budgets, plans=plans))
    activation_file = out / "activations.pt"
    if not activation_file.exists():
        rows = collect(args, layers, experts, prompts)
        if not rows:
            raise RuntimeError("no sampled expert received tokens")
        torch.save(rows, activation_file.with_suffix(".tmp"))
        activation_file.with_suffix(".tmp").replace(activation_file)
        torch.cuda.empty_cache()
    rows = torch.load(activation_file, weights_only=True)
    for (layer, expert), activation in sorted(rows.items()):
        target = out / f"expert_{layer:02d}_{expert:03d}.json"
        if target.exists():
            continue
        weights = [w.cuda() for w in store._read_disk(layer, expert)[:3]]
        inputs = activation.cuda()
        reference = ffn(inputs, weights).float()
        norm = reference.norm(dim=-1).clamp_min(1e-12)
        scores = {}
        for mode in MODES:
            functions = [projector(mode, w) for w in weights]
            for plan in (p for p in plans if p["mode"] == mode):
                key = (mode, *plan["levels"])
                if key in scores:
                    continue
                revised = [fn(level) for fn, level in zip(functions, plan["levels"])]
                scores[key] = ((ffn(inputs, revised).float() - reference).norm(dim=-1) / norm).tolist()
        write_json(target, dict(layer=layer, expert=expert,
                                errors={"/".join(map(str, k)): v for k, v in scores.items()}))
        print(target.name, flush=True)
    reports = [json.loads(path.read_text()) for path in sorted(out.glob("expert_*.json"))]
    for plan in plans:
        key = "/".join(map(str, [plan["mode"], *plan["levels"]]))
        errors = [x for report in reports for x in report["errors"][key]]
        plan.update(p50=float(np.median(errors)), p95=float(np.percentile(errors, 95)))
    chosen = []
    for _ in range(3):
        unused = [p for p in plans if p["shares"] not in chosen]
        # Greedy coverage: first favor a robust point, then cover conditions
        # where the previously selected allocations incur more error.
        def objective(shares):
            total = 0
            for mode, budget in itertools.product(MODES, budgets):
                group = [p for p in plans if p["mode"] == mode and p["budget"] == budget]
                candidates = [p for p in group if p["shares"] in (*chosen, shares)]
                best = min(p["p50"] for p in group)
                total += min(p["p50"] for p in candidates) / max(best, 1e-12)
            return total

        shares = sorted({p["shares"] for p in unused}, key=lambda x: (objective(x), x))
        selected = next((share for share in shares if not any(
            all(a["levels"] == b["levels"] for a, b in zip(
                (p for p in plans if p["shares"] == share),
                (p for p in plans if p["shares"] == prior)))
            for prior in chosen)), None)
        if selected is None:
            raise RuntimeError("fewer than three realizable allocation candidates")
        chosen.append(selected)
    write_json(out / "calibration.json", dict(budgets=budgets, allocations=dict(zip("ABC", chosen)),
                                              experts=len(reports), plans=plans))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "trace", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(parser.parse_args())
