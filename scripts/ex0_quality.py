"""Run one verified ex0 fixed-prefix quality configuration."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

from ex0_calibrate import BLOCK, projector
from ex0_tree_codebook import decode_tree, encode_tree
from expert_compression_v4 import ExpertStore, main as replay_main, write_json


def tree_projection(weight, level, path, density=False, encoder=encode_tree, grouping=None):
    if not path.exists():
        values = weight.float().numpy()
        extra = {}
        if grouping:
            values, scale = grouping.normalize(values)
            extra["scale"] = scale.view(torch.uint16).numpy()
        planes, tables = encoder(values, block_size=BLOCK, density=density)
        bf16 = [torch.from_numpy(t).bfloat16().view(torch.uint16).numpy() for t in tables]
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, *planes, *bf16, **extra)
        temp.replace(path)
    with np.load(path, allow_pickle=False) as artifact:
        planes = [artifact[f"arr_{i}"] for i in range(level)]
        tables = [None] * (level - 1) + [
            torch.from_numpy(artifact[f"arr_{7+level}"]).view(torch.bfloat16).float().numpy()]
        decoded = decode_tree(planes, tables, weight.numel(), BLOCK, level)
        if grouping:
            scale = torch.from_numpy(artifact["scale"]).view(torch.bfloat16).float().numpy()
            decoded = (decoded.reshape(-1, grouping.size) * scale).reshape(-1)
    return torch.from_numpy(decoded).reshape(weight.shape).bfloat16()


def run(args, *, encoder=encode_tree, initializer="density512", experiment="ex0.2-1", grouping=None):
    config = json.loads(args.config.read_text())
    case, mode = config["id"], config["encoding"]
    if args.density:
        if mode != "bitplane" or args.out.name != experiment:
            raise ValueError("encoder and output directory must match the experiment")
        config["initializer"] = initializer
    if grouping:
        config = grouping.config(config)
    result = args.out / f"{case}.json"
    reference = args.out / "reference.pt"
    if result.exists() and reference.is_file():
        if json.loads(result.read_text()).get("verified_config") == config:
            return
    raw = args.out / f"{case}.replay.json"
    flags = []
    if mode != "bf16":
        read_original = ExpertStore.read_expert
        tree_cache = args.out / ("tree_cache_density" if args.density else "tree_cache")
        tree_cache.mkdir(exist_ok=True)

        @lru_cache(maxsize=6144)
        def read(store, layer, expert):
            weights = read_original(store, layer, expert)[:3]
            if mode == "bitplane":
                revised = tuple(tree_projection(w, level, tree_cache / f"{layer}_{expert}_{i}.npz", args.density, encoder, grouping)
                                for i, (w, level) in enumerate(zip(weights, config["levels"])))
            else:
                revised = tuple(projector(mode, w.cuda())(level).cpu().contiguous()
                                for w, level in zip(weights, config["levels"]))
            return (*revised, None)

        ExpertStore.read_expert = read
        flags.append("--compare-prefix")
    original_argv = sys.argv
    sys.argv = [sys.argv[0], "replay", "--model", str(args.model), "--out", str(raw),
                "--workload", str(args.workload), "--prefix-logits", str(reference),
                "--arena-cells", "76", "--cap", "8", "--max-seqs", "16",
                "--token-budget", "8192", "--chunked-prefill", "--summary-only", *flags]
    try:
        replay_main()
    finally:
        if mode != "bf16":
            ExpertStore.read_expert = read_original
            read.cache_clear()
        sys.argv = original_argv
    scores = json.loads(raw.read_text())
    expected = sum(json.loads(args.workload.read_text())["gen_lengths"])
    if mode != "bf16" and scores["fixed_prefix"]["positions"] != expected:
        raise RuntimeError(f"{case} did not cover {expected} positions")
    if mode == "bf16" and len(torch.load(reference, weights_only=True)) != expected:
        raise RuntimeError("BF16 reference has incomplete position coverage")
    scores.update(verified_config=config, quality_positions=expected,
                  runtime_weight_format="bf16", quality_only=True)
    write_json(result, scores)


def main(**options):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "workload", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--density", action="store_true")
    run(parser.parse_args(), **options)


if __name__ == "__main__":
    main()
