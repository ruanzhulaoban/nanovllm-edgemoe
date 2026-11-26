"""Check mixed routes and shared transfer-buffer reuse against dense experts."""

from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.static_experts import ActivationTransfer, StaticExperts
from nanovllm.models.qwen3_moe import DenseExperts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gpu_ids", [[], [0, 2], [0, 1, 2, 3]])
@torch.inference_mode()
def test_static_expert_routes(gpu_ids):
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
    static = StaticExperts(runtime, store, 0, gpu_ids, "cuda", transfer)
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
