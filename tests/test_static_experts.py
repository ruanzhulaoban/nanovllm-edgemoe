"""Check mixed routes and shared transfer-buffer reuse against dense experts."""

from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.static_experts import ActivationTransfer, StaticExperts
from nanovllm.engine.online_experts import OnlineExpertConfig, OnlineExpertController
from nanovllm.models.qwen3_moe import DenseExperts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gpu_ids", [[], [0, 2], [0, 1, 2, 3]])
@pytest.mark.parametrize("online", [False, True])
@torch.inference_mode()
def test_static_expert_routes(gpu_ids, online):
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn((7, 8), generator=generator).cuda()
    weights = [
        tuple(torch.randn(shape, generator=generator) / 4 for shape in ((6, 8), (6, 8), (8, 6)))
        for _ in range(4)
    ]
    store = SimpleNamespace(num_experts=4, _read_disk=lambda layer, expert: (*weights[expert], None))
    runtime = SimpleNamespace(needed_total=0, hit_total=0, coverage=None,
                              seg_start=lambda: None, seg_end=lambda *args: None)
    transfer = ActivationTransfer(7, 8, torch.float32, "cuda", 2)
    controller = OnlineExpertController(OnlineExpertConfig(4, 0.5, 2, 4, 2), "cuda") if online else None
    static = StaticExperts(runtime, store, 0, gpu_ids, "cuda", transfer, controller)
    dense = DenseExperts(4, 8, 6).cuda()
    for expert, (gate, up, down) in enumerate(weights):
        dense.gate_up[expert].copy_(torch.cat((gate, up)))
        dense.down[expert].copy_(down)
    ids = torch.tensor([[0, 1], [1, 3], [0, 2], [3, 2], [3, 0], [0, 1], [1, 2]], device="cuda")
    coefficients = torch.tensor([[0.7, 0.3]] * 7, device="cuda")
    expected = dense(hidden, ids, coefficients)
    first = static(hidden, ids, coefficients)
    second = static(hidden, ids, coefficients)
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    cpu_rows = sum(any(expert not in gpu_ids for expert in row) for row in ids.tolist())
    assert transfer.metrics["cpu_token_rows"] == 2 * cpu_rows
    cpu_routes = sum(expert not in gpu_ids for row in ids.tolist() for expert in row)
    returned_rows = cpu_routes if online else cpu_rows
    assert transfer.metrics["activation_h2d_bytes"] == 2 * returned_rows * 8 * hidden.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("spare_slot", [False, True])
@torch.inference_mode()
def test_online_replace_preserves_routes(spare_slot):
    config = OnlineExpertConfig(1, 0.5, 2, 2, 1, min_residency_steps=0,
                                spare_slot=spare_slot)
    controller = OnlineExpertController(config, "cuda")
    runtime = SimpleNamespace(needed_total=0, hit_total=0, coverage=None,
                              seg_start=lambda: None, seg_end=lambda *args: None)
    def read(layer, expert):
        return *(torch.full((4, 4), 0.025 * (expert + 1)) for _ in range(3)), None
    store = SimpleNamespace(num_experts=2, _read_disk=read)
    transfer = ActivationTransfer(4, 4, torch.bfloat16, "cuda", 2)
    experts = StaticExperts(runtime, store, 0, [0], "cuda", transfer, controller)
    hidden = torch.ones((4, 4), device="cuda", dtype=torch.bfloat16)
    ids = torch.ones((4, 1), dtype=torch.long, device="cuda")
    coefficients = torch.ones((4, 1), device="cuda", dtype=torch.bfloat16)
    assert all(w.dtype == torch.float32 for w in experts.cpu_weights[0])
    assert all(w.dtype == torch.bfloat16 for w in controller.staging)
    controller.decode_rows = 4

    expected = experts(hidden, ids, coefficients)
    torch.cuda.current_stream().synchronize()
    controller.advance(transfer.metrics)
    assert experts.gpu_ids == ({0} if spare_slot else set())
    torch.testing.assert_close(experts(hidden, ids, coefficients), expected, rtol=0.02, atol=0)
    controller.stream.synchronize()
    torch.cuda.current_stream().synchronize()
    controller.advance(transfer.metrics)
    assert experts.gpu_ids == {1}
    assert all(w.dtype == torch.bfloat16 for w in experts.gpu_weights[1])
    torch.testing.assert_close(experts(hidden, ids, coefficients), expected, rtol=0.02, atol=0)
    assert transfer.metrics["expert_replacements"] == 1
