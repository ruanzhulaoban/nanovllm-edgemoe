"""Compact host-to-device encodings for the three BF16 expert projections."""

import json
import math
from pathlib import Path

import torch


def encode_weight(weight, mode, ratio, block_size=16, svd_factors=None):
    """Target payload bytes, including index metadata, relative to BF16."""
    if not 0 < ratio <= 1:
        raise ValueError("payload ratio must be in (0, 1]")
    weight = weight.to(torch.bfloat16).contiguous()
    if mode == "dense" or ratio == 1:
        return "dense", 0, (weight.clone(),)
    rows, cols = weight.shape
    budget = math.floor(weight.numel() * weight.element_size() * ratio)
    if mode == "svd":
        rank = min(rows, cols, budget // (2 * (rows + cols)))
        if not rank:
            raise ValueError("payload budget is below the cost of rank one")
        if svd_factors is None:
            svd_factors = torch.linalg.svd(weight.float(), full_matrices=False)
        left, singular, right = svd_factors
        return mode, 0, ((left[:, :rank] * singular[:rank]).to(weight).contiguous(),
                         right[:rank].to(weight).contiguous())
    if mode == "element":
        flat = weight.flatten()
        keep = min(flat.numel(), budget // 6)
        ids = flat.abs().float().topk(keep).indices
        return mode, 0, (ids.to(torch.int32), flat[ids])
    if mode == "block":
        if block_size < 1 or rows % block_size or cols % block_size:
            raise ValueError("block size must divide both projection dimensions")
        blocks = weight.view(rows // block_size, block_size, cols // block_size, block_size)
        blocks = blocks.permute(0, 2, 1, 3).reshape(-1, block_size, block_size)
        keep = min(len(blocks), budget // (4 + 2 * block_size**2))
        ids = blocks.float().square().sum(dim=(1, 2)).topk(keep).indices
        return mode, block_size, (ids.to(torch.int32), blocks[ids])
    raise ValueError(f"unsupported projection encoding: {mode}")


def payload_bytes(payload):
    return sum(t.numel() * t.element_size() for _, _, tensors in payload for t in tensors)


def reconstruct_(target, mode, block_size, tensors):
    """Reconstruct in the existing dense destination slot on the current stream."""
    if mode == "dense":
        target.copy_(tensors[0])
    elif mode == "svd":
        torch.mm(*tensors, out=target)
    else:
        ids, values = tensors
        ids = ids.long()
        target.zero_()
        if mode == "element":
            target.view(-1).index_copy_(0, ids, values)
        elif mode == "block":
            rows, cols = target.shape
            columns = cols // block_size
            blocks = target.view(rows // block_size, block_size, columns, block_size)
            blocks.permute(0, 2, 1, 3)[ids // columns, ids % columns] = values
        else:
            raise ValueError(f"unsupported projection encoding: {mode}")


class ExpertPayloads:
    """All encoded projections stay in pinned RAM after startup."""

    def __init__(self, directory, num_layers, num_experts, hidden, intermediate):
        directory = Path(directory)
        metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        geometry = [num_layers, num_experts, hidden, intermediate]
        if metadata["geometry"] != geometry or metadata["format"] != 1:
            raise ValueError("expert payload format or geometry does not match the model")
        self.layers = []
        self.profile = False
        self.events = []
        for layer_id in range(num_layers):
            layer = torch.load(directory / f"layer_{layer_id:03d}.pt",
                               map_location="cpu", weights_only=True)
            if len(layer) != num_experts or any(len(expert) != 3 for expert in layer):
                raise ValueError(f"incomplete expert payload layer {layer_id}")
            self.layers.append([
                tuple((mode, block, tuple(t.pin_memory() for t in tensors))
                      for mode, block, tensors in expert)
                for expert in layer
            ])

    def copy_into(self, layer, expert, gate_up, down):
        gate, up = gate_up.chunk(2)
        payload = self.layers[layer][expert]
        for target, (mode, block, tensors) in zip((gate, up, down), payload):
            if self.profile:
                start = torch.cuda.Event(enable_timing=True)
                copied = torch.cuda.Event(enable_timing=True)
                done = torch.cuda.Event(enable_timing=True)
                start.record()
            if mode == "dense":
                target.copy_(tensors[0], non_blocking=True)
                if self.profile:
                    copied.record()
            else:
                device_tensors = tuple(t.to(target.device, non_blocking=True) for t in tensors)
                if self.profile:
                    copied.record()
                reconstruct_(target, mode, block, device_tensors)
            if self.profile:
                done.record()
                self.events.append((start, copied, done))
        return payload_bytes(payload)

    def configure_compact(self):
        reference = self.layers[0][0]
        shapes = tuple(tuple(t.shape for t in tensors)
                       for mode, _, tensors in reference if mode == "svd")
        if len(shapes) != 3 or any(
            len(expert) != 3 or any(mode != "svd" or tuple(t.shape for t in tensors) != shape
                                   for (mode, _, tensors), shape in zip(expert, shapes))
            for layer in self.layers for expert in layer
        ):
            raise ValueError("compact serving requires uniform SVD factor shapes across experts")
        self.factor_shapes = tuple(shape for pair in shapes for shape in pair)
        self.factor_sizes = tuple(math.prod(shape) for shape in self.factor_shapes)
        return sum(self.factor_sizes)

    def copy_compact(self, layer, expert, slot):
        if self.profile:
            start = torch.cuda.Event(enable_timing=True)
            copied = torch.cuda.Event(enable_timing=True)
            start.record()
        weights = (tensor for _, _, pair in self.layers[layer][expert] for tensor in pair)
        for destination, weight in zip(slot.split(self.factor_sizes), weights):
            destination.copy_(weight.flatten(), non_blocking=True)
        if self.profile:
            copied.record()
            self.events.append((start, copied, copied))
        return slot.numel() * slot.element_size()

    def compact_mlp(self, inputs, slot):
        a, b, c, d, e, f = (t.view(shape) for t, shape in
                            zip(slot.split(self.factor_sizes), self.factor_shapes))
        gate = torch.nn.functional.linear(torch.nn.functional.linear(inputs, b), a)
        up = torch.nn.functional.linear(torch.nn.functional.linear(inputs, d), c)
        return torch.nn.functional.linear(
            torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, f), e)
