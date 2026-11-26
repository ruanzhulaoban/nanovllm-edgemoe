"""Compute routed expert contributions for statically placed weights."""

from collections import Counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class ActivationTransfer:
    """One workspace shared by sequential MoE layers."""

    def __init__(self, max_tokens, hidden, dtype, device, group_tokens):
        self.stream = torch.cuda.Stream(device=device)
        self.inputs = torch.empty((max_tokens, hidden), dtype=dtype, pin_memory=True)
        self.outputs = [
            torch.empty((group_tokens, hidden), dtype=dtype, pin_memory=True)
            for _ in range(2)
        ]
        self.device_outputs = [
            torch.empty((group_tokens, hidden), dtype=dtype, device=device)
            for _ in range(2)
        ]
        self.group_tokens = group_tokens
        self.metrics = Counter()


def build_static_runtime(model_path, cfg, dtype, device, placement, max_tokens, group_tokens):
    from nanovllm.engine.expert_offload import ExpertStore, MoERuntime

    layers = cfg["num_hidden_layers"]
    experts = cfg["num_experts"]
    if len(placement) != layers or any(
        len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < experts for i in ids)
        for ids in placement
    ):
        raise ValueError("static placement needs one list of unique, valid expert IDs per layer")
    store = ExpertStore(model_path, experts, layers, cfg["hidden_size"],
                        cfg["moe_intermediate_size"], dtype, pin_memory=False)
    # Serving counters shared with OffloadEngine. Static placement has no eviction or cache slots.
    stats = SimpleNamespace(num_slots=sum(map(len, placement)), swap_ins=0)
    runtime = MoERuntime(stats, nn.SiLU())
    transfer = ActivationTransfer(max_tokens, cfg["hidden_size"], dtype, device, group_tokens)
    runtime.static_metrics = transfer.metrics
    return runtime, store, stats, transfer


def accumulate_expert(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    token_rows: torch.Tensor,
    routing_weights: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> None:
    """Execute one expert's token batch on the device holding its weights."""
    gate, up = F.linear(hidden_states.index_select(0, token_rows), gate_up).chunk(2, dim=-1)
    values = F.linear(F.silu(gate) * up, down)
    weighted = values.to(output.dtype) * routing_weights.to(output.dtype).unsqueeze(-1)
    output.index_add_(0, token_rows, weighted)


class StaticExperts(nn.Module):
    def __init__(self, runtime, store, layer, gpu_ids, device, transfer):
        super().__init__()
        self.runtime = runtime
        self.transfer = transfer
        self.gpu_ids = frozenset(gpu_ids)
        self.weights = []
        for expert in range(store.num_experts):
            gate, up, down, _ = store._read_disk(layer, expert)
            target = device if expert in self.gpu_ids else "cpu"
            # Own the weights independently of the checkpoint mmap.
            self.weights.append((torch.cat((gate, up)).to(target), down.to(target, copy=True)))
        self.on_gpu = torch.tensor(
            [e in self.gpu_ids for e in range(store.num_experts)], device=device
        )

    def forward(self, hidden, top_ids, top_weights):
        output = torch.zeros_like(hidden)
        cpu_mask = ~self.on_gpu[top_ids]
        cpu_rows = cpu_mask.any(dim=1).nonzero(as_tuple=True)[0]
        counts = torch.bincount(top_ids.flatten(), minlength=len(self.weights)).tolist()
        needed = [expert for expert, count in enumerate(counts) if count]
        top_k = top_ids.shape[1]
        order = torch.argsort(top_ids.flatten())
        sorted_rows = order // top_k
        sorted_weights = top_weights.flatten()[order]
        self.runtime.needed_total += len(needed)
        self.runtime.hit_total += sum(expert in self.gpu_ids for expert in needed)
        if self.runtime.coverage is not None:
            self.runtime.coverage.append(len(needed))

        transfer = self.transfer
        compute = torch.cuda.current_stream(hidden.device)
        num_cpu_rows = cpu_rows.numel()
        if num_cpu_rows:
            if num_cpu_rows > transfer.inputs.shape[0]:
                raise RuntimeError("static expert transfer exceeded the configured token budget")
            packed = hidden.index_select(0, cpu_rows)
            ids = top_ids[cpu_rows].masked_fill(~cpu_mask[cpu_rows], -1)
            weights = top_weights[cpu_rows]
            host_ids = torch.empty_like(ids, device="cpu", pin_memory=True)
            host_weights = torch.empty_like(weights, device="cpu", pin_memory=True)
            activation_bytes = packed.numel() * packed.element_size()
            transfer.metrics["cpu_token_rows"] += num_cpu_rows
            transfer.metrics["activation_d2h_bytes"] += activation_bytes
            transfer.metrics["activation_h2d_bytes"] += activation_bytes
            transfer.metrics["routing_d2h_bytes"] += (
                ids.numel() * ids.element_size() + weights.numel() * weights.element_size()
            )
            transfer.stream.wait_stream(compute)
            with torch.cuda.stream(transfer.stream):
                transfer.inputs[:num_cpu_rows].copy_(packed, non_blocking=True)
                host_ids.copy_(ids, non_blocking=True)
                host_weights.copy_(weights, non_blocking=True)
                inputs_ready = transfer.stream.record_event()

        gpu_segment = self.runtime.seg_start()
        start = 0
        for expert in needed:
            end = start + counts[expert]
            if expert in self.gpu_ids:
                accumulate_expert(output, hidden, sorted_rows[start:end], sorted_weights[start:end],
                                  *self.weights[expert])
            start = end
        self.runtime.seg_end("expert_compute", gpu_segment)
        if not num_cpu_rows:
            return output

        inputs_ready.synchronize()
        cpu_experts = [expert for expert in needed if expert not in self.gpu_ids]
        copy_events = [None, None]
        merge_events = [None, None]
        merge_segment = self.runtime.seg_start()
        for group, start in enumerate(range(0, num_cpu_rows, transfer.group_tokens)):
            end = min(start + transfer.group_tokens, num_cpu_rows)
            index = group % 2
            if copy_events[index] is not None:
                copy_events[index].synchronize()
            partial = transfer.outputs[index][:end - start]
            partial.zero_()
            for expert in cpu_experts:
                rows, slots = (host_ids[start:end] == expert).nonzero(as_tuple=True)
                if rows.numel():
                    transfer.metrics["cpu_expert_batches"] += 1
                    transfer.metrics["cpu_expert_tokens"] += rows.numel()
                    accumulate_expert(partial, transfer.inputs[start:end], rows,
                                      host_weights[start:end][rows, slots], *self.weights[expert])
            with torch.cuda.stream(transfer.stream):
                if merge_events[index] is not None:
                    transfer.stream.wait_event(merge_events[index])
                device_partial = transfer.device_outputs[index][:end - start]
                device_partial.copy_(partial, non_blocking=True)
                copy_events[index] = transfer.stream.record_event()
            compute.wait_event(copy_events[index])
            output.index_add_(0, cpu_rows[start:end], device_partial)
            merge_events[index] = compute.record_event()
        self.runtime.seg_end("static_cpu_return_and_merge", merge_segment)
        # The shared host staging buffers must be free before the next layer can write to them.
        transfer.stream.synchronize()
        return output
