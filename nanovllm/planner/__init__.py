"""Planner package: the calibrated cost model + the online cap controller.

Public API (docs/cost_model.md):
  * CostModel      -- composed prefill/decode predictor loaded from a calib.json.
  * KV_BLOCKS      -- the iso-HBM cap -> KV-pool-blocks table.
  * CapController  -- online monitor + regime-transition trigger (the 契机 detector), cap-ladder.
  * TwoKnobController -- num_slots (live) + window_layers (scaffolded) controller for the unified pool.

This lives inside the package (not scripts/) so the engine harness can attach a controller as a
built-in capability -- any experiment that calls OffloadHarness.run_batch can opt into it.
"""
from nanovllm.planner.cost_model import CostModel, KV_BLOCKS
from nanovllm.planner.controller import (
    CapController, TwoKnobController, CAP_LADDER, greedy_cap_search,
)

__all__ = ["CostModel", "KV_BLOCKS", "CapController", "TwoKnobController",
           "CAP_LADDER", "greedy_cap_search"]
