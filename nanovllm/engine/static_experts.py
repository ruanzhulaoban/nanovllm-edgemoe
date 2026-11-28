"""Compute routed expert contributions for CPU and GPU resident weights."""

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


def build_static_runtime(model_path, cfg, dtype, device, placement, max_tokens, group_tokens,
                         online_config=None):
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
    if online_config is not None:
        from nanovllm.engine.online_experts import OnlineExpertController
        runtime.online_experts = OnlineExpertController(online_config, device)
        if online_config.spare_slot and stats.num_slots:
            stats.num_slots += 1
    return runtime, store, stats, transfer


def expert_contributions(
    hidden_states: torch.Tensor,
    token_rows: torch.Tensor,
    routing_weights: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> torch.Tensor:
    inputs = hidden_states.index_select(0, token_rows).to(gate_up.dtype)
    gate, up = F.linear(inputs, gate_up).chunk(2, dim=-1)
    values = F.linear(F.silu(gate) * up, down)
    return values * routing_weights.to(values.dtype).unsqueeze(-1)


def accumulate_expert(output, hidden_states, token_rows, routing_weights, gate_up, down):
    values = expert_contributions(hidden_states, token_rows, routing_weights, gate_up, down)
    output.index_add_(0, token_rows, values.to(output.dtype))


class StaticExperts(nn.Module):
    def __init__(self, runtime, store, layer, gpu_ids, device, transfer, online=None):
        super().__init__()
        self.runtime = runtime
        self.transfer = transfer
        self.gpu_ids = set(gpu_ids)
        self.weights = []
        for expert in range(store.num_experts):
            gate, up, down, _ = store._read_disk(layer, expert)
            target = device if online is None and expert in self.gpu_ids else "cpu"
            dtype = torch.float32 if online is not None else gate.dtype
            # Own the weights independently of the checkpoint mmap.
            self.weights.append((torch.cat((gate, up)).to(device=target, dtype=dtype),
                                 down.to(device=target, dtype=dtype, copy=True)))
        self.on_gpu = torch.tensor(
            [e in self.gpu_ids for e in range(store.num_experts)], device=device
        )
        self.online = online
        if online is not None:
            self.cpu_weights = self.weights
            self.gpu_weights = {
                expert: tuple(weight.to(device=device, dtype=transfer.inputs.dtype)
                              for weight in self.cpu_weights[expert])
                for expert in gpu_ids
            }
            self.resident_since = dict.fromkeys(gpu_ids, 0)
            self.heat = [0.0] * store.num_experts
            self.prefill_counts = [0] * store.num_experts
            self.decode_counts = [0] * store.num_experts
            online.add_layer(self)

    def remove_gpu_expert(self, expert):
        self.gpu_ids.remove(expert)
        self.on_gpu[expert] = False
        del self.resident_since[expert]
        return self.gpu_weights.pop(expert)

    def install_gpu_expert(self, expert, weights, step):
        self.gpu_weights[expert] = weights
        self.resident_since[expert] = step
        self.on_gpu[expert] = True
        self.gpu_ids.add(expert)

    def update_heat(self, decay):
        decode_weight = self.online.config.decode_weight
        for expert, (prefill, decode) in enumerate(zip(self.prefill_counts, self.decode_counts)):
            self.heat[expert] = decay * self.heat[expert] + prefill + decode_weight * decode
        self.prefill_counts = [0] * len(self.heat)
        self.decode_counts = [0] * len(self.heat)

    def _stream_expert_outputs(self, output, counts, sorted_rows, host_ids, host_weights, compute):
        transfer = self.transfer
        copy_events = [None, None]
        merge_events = [None, None]
        buffer = 0
        offset = 0
        for expert, count in enumerate(counts):
            end = offset + count
            if count and expert not in self.gpu_ids:
                rows, slots = (host_ids == expert).nonzero(as_tuple=True)
                values = expert_contributions(
                    transfer.inputs[:host_ids.shape[0]], rows, host_weights[rows, slots],
                    *self.cpu_weights[expert],
                )
                transfer.metrics["cpu_expert_batches"] += 1
                transfer.metrics["cpu_expert_tokens"] += count
                transfer.metrics["activation_h2d_bytes"] += values.numel() * output.element_size()
                # Stable sorting gives the same token order as the CPU nonzero above.
                for start in range(0, count, transfer.group_tokens):
                    stop = min(start + transfer.group_tokens, count)
                    if copy_events[buffer] is not None:
                        copy_events[buffer].synchronize()
                    host = transfer.outputs[buffer][:stop - start]
                    host.copy_(values[start:stop])
                    with torch.cuda.stream(transfer.stream):
                        if merge_events[buffer] is not None:
                            transfer.stream.wait_event(merge_events[buffer])
                        device = transfer.device_outputs[buffer][:stop - start]
                        device.copy_(host, non_blocking=True)
                        copy_events[buffer] = transfer.stream.record_event()
                    compute.wait_event(copy_events[buffer])
                    output.index_add_(0, sorted_rows[offset + start:offset + stop], device)
                    merge_events[buffer] = compute.record_event()
                    buffer ^= 1
            offset = end

    def forward(self, hidden, top_ids, top_weights):
        output = torch.zeros_like(hidden)
        cpu_mask = ~self.on_gpu[top_ids]
        cpu_rows = cpu_mask.any(dim=1).nonzero(as_tuple=True)[0]
        counts = torch.bincount(top_ids.flatten(), minlength=len(self.weights)).tolist()
        if self.online is not None:
            decode_rows = self.online.decode_rows
            if 0 < decode_rows < top_ids.shape[0]:
                decode = torch.bincount(top_ids[:decode_rows].flatten(),
                                        minlength=len(counts)).tolist()
            else:
                decode = counts if decode_rows else [0] * len(counts)
            for expert, (total, decoding) in enumerate(zip(counts, decode)):
                self.prefill_counts[expert] += total - decoding
                self.decode_counts[expert] += decoding
            self.transfer.metrics["expert_routes"] += sum(counts)
            self.transfer.metrics["gpu_expert_routes"] += sum(counts[e] for e in self.gpu_ids)
        needed = [expert for expert, count in enumerate(counts) if count]
        top_k = top_ids.shape[1]
        order = torch.argsort(top_ids.flatten(), stable=self.online is not None)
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
            if self.online is None:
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
        gpu_weights = self.weights if self.online is None else self.gpu_weights
        for expert in needed:
            end = start + counts[expert]
            if expert in self.gpu_ids:
                accumulate_expert(output, hidden, sorted_rows[start:end], sorted_weights[start:end],
                                  *gpu_weights[expert])
            start = end
        self.runtime.seg_end("expert_compute", gpu_segment)
        if not num_cpu_rows:
            return output

        inputs_ready.synchronize()
        if self.online is not None:
            merge_segment = self.runtime.seg_start()
            self._stream_expert_outputs(output, counts, sorted_rows, host_ids, host_weights, compute)
            self.runtime.seg_end("static_cpu_return_and_merge", merge_segment)
            transfer.stream.synchronize()
            return output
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
