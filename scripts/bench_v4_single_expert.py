"""Measure dense and compact residency with real Qwen3 expert weights."""

import argparse
import json
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from nanovllm.engine.expert_payload import encode_weight, payload_bytes, reconstruct_
from scripts.expert_compression_v4 import expert_store, write_json


def direct_weights(payload, shape):
    mode, block, tensors = payload
    if mode != "element":
        return mode, block, tensors
    indices, values = tensors
    indices = indices.long()
    sparse = torch.sparse_coo_tensor(
        torch.stack((indices // shape[1], indices % shape[1])), values.float(), shape
    ).coalesce().to_sparse_csr()
    return "csr", 0, (sparse,)


def project(x, shape, payload):
    mode, block, tensors = payload
    if mode == "dense":
        return F.linear(x, tensors[0])
    if mode == "svd":
        left, right = tensors
        return F.linear(F.linear(x, right), left)
    if mode == "csr":
        return torch.sparse.mm(tensors[0], x.T.float().contiguous()).T.to(x.dtype)
    indices, values = tensors
    indices = indices.long()
    columns = shape[1] // block
    inputs = x.reshape(len(x), columns, block).transpose(0, 1)[indices % columns]
    parts = torch.bmm(inputs, values.transpose(1, 2))
    output = x.new_zeros((shape[0] // block, len(x), block), dtype=torch.float32)
    output.index_add_(0, indices // columns, parts.float())
    return output.transpose(0, 1).reshape(len(x), shape[0]).to(x.dtype)


def resident_bytes(payloads):
    count = 0
    for mode, _, tensors in payloads:
        if mode == "csr":
            sparse, = tensors
            tensors = (sparse.crow_indices(), sparse.col_indices(), sparse.values())
        count += sum(t.numel() * t.element_size() for t in tensors)
    return count


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(17)
    store, _ = expert_store(args.model)
    weights = store._read_disk(0, 0)[:3]
    shapes = [w.shape for w in weights]
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {(r["mode"], r["ratio"], r["tokens"], r["residency"]) for r in results}

    def move(payloads):
        return [(mode, block, tuple(t.to("cuda", non_blocking=True) for t in ts))
                for mode, block, ts in payloads]

    def forward(x, resident):
        gate = project(x, shapes[0], resident[0])
        up = project(x, shapes[1], resident[1])
        return project(F.silu(gate) * up, shapes[2], resident[2])

    def summary(values):
        ordered = sorted(values)
        return dict(p50=statistics.median(ordered),
                    p95=ordered[(95 * len(ordered) + 99) // 100 - 1])

    for mode in ("dense", "block", "element", "svd"):
        ratios = (1.0,) if mode == "dense" else (.75, .5, .25)
        factors = [None] * 3
        if mode == "svd":
            factors = [torch.linalg.svd(w.cuda().float(), full_matrices=False) for w in weights]
        for ratio in ratios:
            payload = [
                (kind, block, tuple(t.cpu().pin_memory() for t in tensors))
                for kind, block, tensors in (
                    encode_weight(w.cuda() if mode == "svd" else w, mode, ratio, 16, factor)
                    for w, factor in zip(weights, factors)
                )
            ]
            for tokens in (1, 10, 50, 128):
                x = torch.randn((tokens, shapes[0][1]), device="cuda", dtype=torch.bfloat16)
                reference = forward(x, move([encode_weight(w, "dense", 1) for w in weights]))
                for residency in (("dense",) if mode == "dense" else ("dense", "compact")):
                    if (mode, ratio, tokens, residency) in done:
                        continue
                    samples = {k: [] for k in ("h2d", "prepare", "cold", "hot", "gate", "up", "down")}
                    try:
                        for i in range(args.samples + 5):
                            marks = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
                            marks[0].record()
                            moved = move(payload)
                            marks[1].record()
                            if residency == "compact":
                                resident = [direct_weights(p, shape) for p, shape in zip(moved, shapes)]
                            elif mode == "dense":
                                resident = moved
                            else:
                                resident = []
                                for (kind, block, tensors), shape in zip(moved, shapes):
                                    target = x.new_empty(shape)
                                    reconstruct_(target, kind, block, tensors)
                                    resident.append(("dense", 0, (target,)))
                            marks[2].record()
                            cold = forward(x, resident)
                            marks[3].record()
                            gate = project(x, shapes[0], resident[0])
                            marks[4].record()
                            up = project(x, shapes[1], resident[1])
                            marks[5].record()
                            activated = F.silu(gate) * up
                            marks[6].record()
                            hot = project(activated, shapes[2], resident[2])
                            marks[7].record()
                            marks[7].synchronize()
                            if i >= 5:
                                for key, a, b in (("h2d",0,1),("prepare",1,2),("cold",0,3),
                                                  ("hot",3,7),("gate",3,4),("up",4,5),("down",6,7)):
                                    samples[key].append(marks[a].elapsed_time(marks[b]))
                        agreement = (cold.float() - hot.float()).norm() / hot.float().norm().clamp_min(1e-12)
                        if agreement.item() > 0.005:
                            raise RuntimeError(f"unstable repeat output, relative L2 {agreement.item():.6f}")
                        error = (hot.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-12)
                        result = dict(payload_bytes=payload_bytes(payload), resident_bytes=resident_bytes(resident),
                                      relative_l2=error.item(), milliseconds={k: summary(v) for k,v in samples.items()})
                    except RuntimeError as error:
                        result = dict(error=str(error))
                    result.update(mode=mode, ratio=ratio, tokens=tokens, residency=residency)
                    results.append(result)
                    write_json(args.out, results)
                    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
