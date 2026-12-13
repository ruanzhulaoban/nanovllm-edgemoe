"""Freeze the ex0 workload and factorial experiment identifiers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random

FIELDS = ("prompts", "arrival_offsets_s", "gen_lengths")


def freeze(source, directory):
    raw = source.read_bytes()
    trace = json.loads(raw)
    unique = {}
    for i, prompt in enumerate(trace["prompts"]):
        if prompt and trace["gen_lengths"][i] > 0:
            unique.setdefault(tuple(prompt), i)
    indices = random.Random(20261211).sample(list(unique.values()), 24)
    workload = {field: [trace[field][i] for i in indices] for field in FIELDS}
    workload["arrival_offsets_s"] = [0] * len(indices)
    workload["gen_lengths"] = [min(256, n) for n in workload["gen_lengths"]]
    cases = [{"id": "ex0_00", "encoding": "bf16"}]
    for i, (budget, encoding, allocation) in enumerate(itertools.product(
        ("low", "medium", "high"), ("svd", "group_quant", "bitplane"), "ABC"
    ), 1):
        cases.append(dict(id=f"ex0_{i:02d}", encoding=encoding,
                          budget=budget, allocation=allocation))
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "workload.json": workload,
        "manifest.json": dict(seed=20261211, source_sha256=hashlib.sha256(raw).hexdigest(),
                              source_indices=indices, cases=cases),
    }
    for name, data in files.items():
        path = directory / name
        if path.exists():
            if json.loads(path.read_text()) != data:
                raise ValueError(f"frozen file differs: {path}")
            continue
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    freeze(args.source, args.directory)
