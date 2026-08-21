"""No-GPU tests for the cost model's iso-HBM memory accounting (kv_blocks_from & friends).

Verifies the expert-pool<->KV relation is DERIVED from model geometry + one measured anchor (no
hardcoded 768 / 0.374), reproduces the measured KV_BLOCKS table, and re-derives correctly when the
geometry changes (portability across GPU/model/dtype).

Run:  /root/miniconda3/envs/mllm_moe/bin/python /root/nano-vllm/scripts/test_kv_accounting.py
"""
import copy
import sys

sys.path.insert(0, "/root/nano-vllm")
from nanovllm.planner.cost_model import CostModel, KV_BLOCKS

CALIB = "/root/nano-vllm/experiments/260811_0032_costmodel/calib.json"


def test_blocks_per_expert_from_geometry() -> None:
    cost_model = CostModel(CALIB)
    # bf16 Qwen3-30B-A3B: (2*768*2048 + 2048*768)*2 / (2*48*256*4*128*2) = 9,437,184 / 25,165,824
    assert abs(cost_model.blocks_per_expert() - 0.375) < 1e-6, cost_model.blocks_per_expert()
    print("ok test_blocks_per_expert_from_geometry ->", round(cost_model.blocks_per_expert(), 4))


def test_reproduces_measured_table() -> None:
    cost_model = CostModel(CALIB)
    L = cost_model.num_layers
    # back out kv_total from ONE measured anchor, then predict every other cap
    kv_total = cost_model.kv_total_blocks_from_anchor(num_slots_ref=8 * L, kv_blocks_ref=KV_BLOCKS[8])
    assert abs(kv_total - 768) < 1.0, kv_total
    for cap, measured in KV_BLOCKS.items():
        predicted = cost_model.kv_blocks_from(cap * L, kv_total)
        assert abs(predicted - measured) <= 1, (cap, predicted, measured)
    print("ok test_reproduces_measured_table (max err <= 1 block over all caps)")


def test_portable_when_geometry_changes() -> None:
    cost_model = CostModel(CALIB)
    base_blocks_per_expert = cost_model.blocks_per_expert()
    # dtype_bytes CANCELS (scales expert bytes and KV bytes equally) under a shared dtype -> unchanged.
    cost_model_fp8 = CostModel(CALIB)
    cost_model_fp8.geometry = copy.deepcopy(cost_model.geometry)
    cost_model_fp8.geometry["dtype_bytes"] = 1
    assert abs(cost_model_fp8.blocks_per_expert() - base_blocks_per_expert) < 1e-9
    # doubling KV heads doubles the KV block (denominator) -> halves blocks_per_expert.
    cost_model_kv = CostModel(CALIB)
    cost_model_kv.geometry = copy.deepcopy(cost_model.geometry)
    cost_model_kv.geometry["num_kv_heads"] *= 2
    assert abs(cost_model_kv.blocks_per_expert() - base_blocks_per_expert / 2) < 1e-9
    # doubling moe_intermediate doubles the expert (numerator) -> doubles blocks_per_expert.
    cost_model_moe = CostModel(CALIB)
    cost_model_moe.geometry = copy.deepcopy(cost_model.geometry)
    cost_model_moe.geometry["moe_intermediate"] *= 2
    assert abs(cost_model_moe.blocks_per_expert() - base_blocks_per_expert * 2) < 1e-9
    print("ok test_portable_when_geometry_changes")


def test_kv_blocks_from_monotone_and_floored() -> None:
    cost_model = CostModel(CALIB)
    kv_total = 768.0
    previous = 10 ** 9
    for num_slots in range(0, 3000, 137):
        kv_blocks = cost_model.kv_blocks_from(num_slots, kv_total)
        assert kv_blocks >= 0 and kv_blocks <= previous, (num_slots, kv_blocks, previous)   # non-increasing, never negative
        previous = kv_blocks
    assert cost_model.kv_blocks_from(10 ** 6, kv_total) == 0            # floored at 0, no negatives
    print("ok test_kv_blocks_from_monotone_and_floored")


if __name__ == "__main__":
    test_functions = [func for name, func in sorted(globals().items()) if name.startswith("test_")]
    for test_fn in test_functions:
        test_fn()
    print(f"\nALL {len(test_functions)} TESTS PASSED")
