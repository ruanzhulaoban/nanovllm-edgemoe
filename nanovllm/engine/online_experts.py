"""Online admission policy and asynchronous replacement for fixed expert slots."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class OnlineExpertConfig:
    window_steps: int
    decay: float
    decode_weight: float
    min_heat: float
    min_gain: float
    min_residency_steps: int = 8
    spare_slot: bool = False

    def __post_init__(self):
        if (self.window_steps < 1 or self.min_residency_steps < 0
                or not 0 <= self.decay < 1 or not math.isfinite(self.decode_weight)
                or self.decode_weight <= 0 or not math.isfinite(self.min_heat)
                or self.min_heat < 0 or not math.isfinite(self.min_gain) or self.min_gain <= 0):
            raise ValueError("invalid online expert admission parameters")


def select_replacement(layers, config, step):
    """Rank every expert and select the best swap within the per-layer quotas."""
    ranked = sorted(
        ((-heat, layer_id, expert) for layer_id, layer in enumerate(layers)
         for expert, heat in enumerate(layer.heat))
    )
    hottest_missing = {}
    coldest_resident = {}
    for negative_heat, layer_id, expert in ranked:
        layer = layers[layer_id]
        if expert not in layer.gpu_ids:
            if -negative_heat >= config.min_heat:
                hottest_missing.setdefault(layer_id, expert)
        elif step - layer.resident_since[expert] >= config.min_residency_steps:
            coldest_resident[layer_id] = expert

    best_gain = 0.0
    replacement = None
    for layer_id, new in hottest_missing.items():
        old = coldest_resident.get(layer_id)
        if old is None:
            continue
        layer = layers[layer_id]
        gain = layer.heat[new] - layer.heat[old]
        if gain >= config.min_gain and gain > best_gain:
            best_gain = gain
            replacement = (layer, old, new)
    return replacement


class OnlineExpertController:
    """Inspect routing at step boundaries and keep at most one weight DMA outstanding."""

    def __init__(self, config, device):
        self.config = config
        self.stream = torch.cuda.Stream(device=device)
        self.layers = []
        self.step = 0
        self.decode_rows = 0
        self.pending = None
        self.staging = None
        self.spare = None

    def add_layer(self, layer):
        self.layers.append(layer)
        if self.staging is not None or not layer.gpu_ids:
            return
        weights = next(iter(layer.gpu_weights.values()))
        self.staging = tuple(torch.empty_like(w, device="cpu", pin_memory=True) for w in weights)
        if self.config.spare_slot:
            self.spare = tuple(torch.empty_like(w, device=layer.on_gpu.device) for w in weights)

    def advance(self, metrics):
        """Called after the serving step has completed all reads of resident weights."""
        self.step += 1
        if self.pending is not None:
            ready, layer, old, new, target = self.pending
            if ready.query():
                if self.config.spare_slot:
                    self.spare = layer.remove_gpu_expert(old)
                layer.install_gpu_expert(new, target, self.step)
                metrics["expert_replacements"] += 1
                self.pending = None
        if self.step % self.config.window_steps:
            return

        for layer in self.layers:
            layer.update_heat(self.config.decay)
        if self.pending is not None:
            return
        replacement = select_replacement(self.layers, self.config, self.step)
        if replacement is None:
            return

        layer, old, new = replacement
        target = self.spare if self.config.spare_slot else layer.remove_gpu_expert(old)
        for host, weight in zip(self.staging, layer.cpu_weights[new]):
            host.copy_(weight)
        with torch.cuda.stream(self.stream):
            for destination, host in zip(target, self.staging):
                destination.copy_(host, non_blocking=True)
            ready = self.stream.record_event()
        self.pending = (ready, layer, old, new, target)
        metrics["weight_h2d_bytes"] += sum(w.numel() * w.element_size() for w in target)
