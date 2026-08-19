"""Composed cost model for the expert-cache↔KV trade-off (docs/cost_model.md).

Given a fixed HBM budget shared by the GPU expert cache (`cap` experts/layer) and the KV pool, this
predicts serving performance as a function of `cap`, so a controller can choose the split.  It loads
`calib.json` (constants fitted offline by `scripts/fit_costmodel.py`) and composes three fitted
sub-models into the user-facing metrics:

    decode_tp(cap)   -- decode throughput   (tokens/s)  -> inverted-U in cap (concurrency-bound)
    time_to_first_token(cap) -- TTFT (s)                -> prefill service + admission queue
    prefill_tp(cap)  -- prefill throughput  (tokens/s)  -> monotone ↑ in cap (swap-bound)

Layers (bottom → top):
    expert_working_set(phase, tokens_per_step)   -> distinct experts/layer touched in one step
    hit_rate(phase, cap, working_set)            -> fraction of needed experts already GPU-resident
    swaps_per_step(phase, cap, working_set)      -> expert loads = L·E·(1−hit) (the cost cap reduces)
    decode_step_s / prefill_step_s               -> per-step wall time (compute + attention + swap lanes)
    max_concurrent_batch(cap, …)                 -> sequences the KV pool admits at once
    decode_tp / prefill_tp / time_to_first_token -> composed metrics

Every step-time lane accepts a MEASURED `working_set` (what the online controller observes) instead of
the calibrated `expert_working_set` prediction — measured is more accurate (docs §7c).
"""
from __future__ import annotations

import json
import math

import numpy as np

# Iso-HBM cap→KV table: at gpu_memory_utilization=0.9 & block=256, sizing the expert cache to `cap`
# experts/layer leaves this many KV blocks (measured, docs/motivation.md).  Bigger cap ⇒ fewer KV
# blocks ⇒ less decode concurrency — the whole trade-off in one table.
KV_BLOCKS: dict[int, int] = {4: 696, 8: 624, 12: 553, 16: 480, 20: 409, 24: 336, 28: 264, 32: 193}


class CostModel:
    """Predictor built from a fitted `calib.json`.  Stateless w.r.t. any run — every method is a pure
    function of its arguments plus the loaded calibration constants."""

    def __init__(self, calib_path: str) -> None:
        """Load the fitted constants.  `calib.json` (from fit_costmodel.py) provides:
            L                    number of transformer layers (48 for Qwen3-30B-A3B)
            block                KV block size in tokens (256)
            lanes                step-time coefficients: c0, c_attn, t_swap_dec (decode);
                                 c0p, c_cmp, t_swap_pf (prefill)
            hit_decode/hit_prefill   {a, cap_exp, g} for the hit-rate curve, per phase
            E_decode/E_prefill   measured [[tokens_per_step, working_set], …] tables, per phase
        """
        self.calib: dict = json.load(open(calib_path))
        self.num_layers: int = self.calib["L"]                 # L in the formulas below
        self.block_size: int = self.calib["block"]             # KV block size (tokens)
        self.lanes: dict[str, float] = self.calib["lanes"]     # fitted step-time coefficients
        # model geometry for the memory-accounting math (kv_blocks_from); portable across GPUs because
        # it is derived, not hardcoded.  {hidden, moe_intermediate, num_kv_heads, head_dim, dtype_bytes}.
        self.geometry: dict | None = self.calib.get("geometry")
        self.working_set_table: dict[str, np.ndarray] = {
            phase: np.array(self.calib[f"E_{phase}"], float) for phase in ("decode", "prefill")
        }

    # -- level 1: routing / cache sub-models -------------------------------
    def expert_working_set(self, phase: str, tokens_per_step: float) -> float:
        """E(W): expected number of DISTINCT experts one layer routes to in a step of `tokens_per_step`.

        Depends on: the measured `E_{phase}` table (interpolated).  Independent of `cap` (routing is a
        property of the tokens, not the cache).  `tokens_per_step` = tokens through the MoE that step
        (= batch for decode, = tokens/step for prefill).  Returns experts/layer (0..num_experts)."""
        table = self.working_set_table[phase]
        return float(np.interp(tokens_per_step, table[:, 0], table[:, 1]))   # clamps at the table ends

    def hit_rate(self, phase: str, cap: int, working_set: float) -> float:
        """Fraction of the `working_set` needed experts already resident in the `cap`-slot GPU cache.

        Depends on: the fitted `hit_{phase}` params (a, cap_exp, g).  Form 1−exp(−a·cap^cap_exp/E^g):
        rises with cap (bigger cache), falls with working set.  Returns a fraction in (0, 1)."""
        hit_params = self.calib[f"hit_{phase}"]
        exponent = hit_params["a"] * cap ** hit_params["cap_exp"] / working_set ** hit_params["g"]
        return float(1 - math.exp(-exponent))

    def swaps_per_step(self, phase: str, cap: int, working_set: float) -> float:
        """Expert loads (CPU→GPU streams) per step = num_layers · working_set · (1 − hit_rate).  This is
        the PCIe cost a bigger `cap` reduces (via a higher hit rate).  Depends on: num_layers, hit_rate."""
        return self.num_layers * working_set * (1 - self.hit_rate(phase, cap, working_set))

    # -- level 2: per-step wall-time lanes ---------------------------------
    def decode_step_s(self, cap: int, batch: float, ctx_len: float,
                      working_set: float | None = None) -> float:
        """Wall time (s) of one DECODE step with `batch` sequences at avg context length `ctx_len`.

        = c0 (fixed overhead) + c_attn·batch·ctx_len (paged-attention KV read) + t_swap_dec·swaps.
        Depends on: decode lanes (c0, c_attn, t_swap_dec) + swaps_per_step.  `working_set` may be passed
        in (measured, preferred) or defaults to expert_working_set('decode', batch)."""
        if working_set is None:
            working_set = self.expert_working_set("decode", batch)
        lanes = self.lanes
        return (lanes["c0"] + lanes["c_attn"] * batch * ctx_len
                + lanes["t_swap_dec"] * self.swaps_per_step("decode", cap, working_set))

    def prefill_step_s(self, cap: int, tokens_per_step: float,
                       working_set: float | None = None) -> float:
        """Wall time (s) of one PREFILL step processing `tokens_per_step` tokens.

        = c0p (fixed) + c_cmp·tokens_per_step (dense compute, cap-independent) + t_swap_pf·swaps.
        Depends on: prefill lanes (c0p, c_cmp, t_swap_pf) + swaps_per_step.  `working_set` may be passed
        in (measured) or defaults to expert_working_set('prefill', tokens_per_step)."""
        if working_set is None:
            working_set = self.expert_working_set("prefill", tokens_per_step)
        lanes = self.lanes
        return (lanes["c0p"] + lanes["c_cmp"] * tokens_per_step
                + lanes["t_swap_pf"] * self.swaps_per_step("prefill", cap, working_set))

    # -- level 3a: iso-HBM memory accounting (expert pool ↔ KV pool) -------
    # The unified expert cache holds `num_slots` experts (num_slots = cap · num_layers).  Every expert
    # slot it takes costs `blocks_per_expert` KV blocks, so KV shrinks linearly with the pool:
    #     KV_blocks(num_slots) = kv_total_blocks − blocks_per_expert · num_slots
    # Both coefficients are DERIVED, never hardcoded, so the code ports to any GPU / model / dtype:
    #   * blocks_per_expert = expert_weight_bytes / kv_block_bytes  — pure model geometry (below).
    #   * kv_total_blocks   = KV blocks when the expert pool is empty — hardware-specific (depends on
    #     HBM size, gpu_memory_utilization, base-weight bytes), so it is MEASURED on the target device
    #     (back it out of one observed (num_slots, KV_blocks) point via `kv_total_blocks_from_anchor`).

    @staticmethod
    def expert_weight_bytes(hidden: int, moe_intermediate: int, dtype_bytes: int) -> int:
        """Bytes of one expert's fused weights: gate+up [2·I, H] plus down [H, I] = (2·I·H + H·I)·dtype."""
        return (2 * moe_intermediate * hidden + hidden * moe_intermediate) * dtype_bytes

    @staticmethod
    def kv_block_bytes(num_layers: int, block_size: int, num_kv_heads: int, head_dim: int,
                       dtype_bytes: int) -> int:
        """Bytes of one KV block: K and V, per layer, `block_size` tokens, num_kv_heads·head_dim each."""
        return 2 * num_layers * block_size * num_kv_heads * head_dim * dtype_bytes

    def blocks_per_expert(self) -> float:
        """KV blocks freed per expert slot removed = expert_weight_bytes / kv_block_bytes.

        Pure model geometry (Qwen3-30B-A3B on bf16 → ≈0.375), so it is exact and GPU-independent.
        Requires `geometry` in calib.json (or set `self.geometry`)."""
        if self.geometry is None:
            raise ValueError("cost model has no `geometry`; add it to calib.json "
                             "(hidden, moe_intermediate, num_kv_heads, head_dim, dtype_bytes)")
        g = self.geometry
        expert_bytes = self.expert_weight_bytes(g["hidden"], g["moe_intermediate"], g["dtype_bytes"])
        block_bytes = self.kv_block_bytes(self.num_layers, self.block_size,
                                          g["num_kv_heads"], g["head_dim"], g["dtype_bytes"])
        return expert_bytes / block_bytes

    def kv_total_blocks_from_anchor(self, num_slots_ref: int, kv_blocks_ref: int) -> float:
        """Empty-pool KV capacity, backed out from ONE measured (num_slots, KV_blocks) point on the
        target device: kv_total = KV_blocks_ref + blocks_per_expert · num_slots_ref.  Re-measure the
        anchor per GPU (e.g. the harness's `num_kvcache_blocks` at its configured `num_slots`)."""
        return kv_blocks_ref + self.blocks_per_expert() * num_slots_ref

    def kv_blocks_from(self, num_slots: int, kv_total_blocks: float) -> int:
        """KV blocks left when the flat expert pool holds `num_slots` experts, given the device's
        empty-pool capacity `kv_total_blocks` (from `kv_total_blocks_from_anchor`).  This is the
        portable replacement for the measured `KV_BLOCKS` table (which it reproduces within ±1)."""
        return max(0, round(kv_total_blocks - self.blocks_per_expert() * num_slots))

    # -- level 3: KV concurrency layer -------------------------------------
    def blocks_per_seq(self, ctx_len: int, gen_len: int) -> int:
        """KV blocks one sequence occupies on average over its decode phase
        = ceil((ctx_len + gen_len/2)/block_size).  Uses the mid-decode length (prompt + half the
        generation).  Depends on: block_size."""
        return max(1, math.ceil((ctx_len + gen_len / 2) / self.block_size))

    def resident_capacity(self, cap: int, ctx_len: int, gen_len: int) -> int:
        """C(cap): how many sequences fit in the KV pool AT ONCE = KV_blocks(cap) / blocks_per_seq.
        Bigger cap ⇒ fewer KV blocks ⇒ smaller capacity.  This is the admission limit for TTFT and the
        concurrency ceiling for decode.  Depends on: KV_BLOCKS, blocks_per_seq.  Returns a count."""
        return max(1, KV_BLOCKS[cap] // self.blocks_per_seq(ctx_len, gen_len))

    def max_concurrent_batch(self, cap: int, ctx_len: int, gen_len: int, num_requests: int) -> int:
        """B(cap): decode batch actually run = min(offered load num_requests, resident_capacity(cap)).
        Under overload the KV pool binds it; under light load the arrivals bind it.  This is the
        a-priori estimate — the online controller MEASURES the batch instead (more accurate).
        Depends on: resident_capacity."""
        return min(num_requests, self.resident_capacity(cap, ctx_len, gen_len))

    # -- level 4a: composed throughput metrics -----------------------------
    def decode_tp(self, cap: int, ctx_len: int, gen_len: int, num_requests: int,
                  working_set: float | None = None) -> float:
        """decode_tp(cap): decode throughput (tokens/s) = batch(cap) / decode_step_s.  Inverted-U in cap:
        bigger cap → smaller batch (numerator ↓) but fewer swaps → faster step (denominator ↓); the KV
        (concurrency) effect usually wins under load → decode prefers a SMALL/MID cap.
        Depends on: max_concurrent_batch, decode_step_s."""
        batch = self.max_concurrent_batch(cap, ctx_len, gen_len, num_requests)
        avg_ctx_len = ctx_len + gen_len / 2                    # attention reads grow as decode proceeds
        return batch / self.decode_step_s(cap, batch, avg_ctx_len, working_set)

    def prefill_tp(self, cap: int, num_requests: int, ctx_len: int, max_batched_tokens: int,
                   working_set: float | None = None) -> float:
        """prefill_tp(cap): prefill throughput (tokens/s) = total prompt tokens / total prefill time.
        Monotone ↑ in cap (swap-bound: bigger cache → fewer swaps → faster prefill) → prefill prefers a
        LARGE cap.  `max_batched_tokens` = max tokens batched per prefill step.  Depends on: prefill_step_s."""
        tokens_per_step = min(max_batched_tokens, ctx_len)     # tokens processed per prefill step
        num_prefill_steps = num_requests * math.ceil(ctx_len / max_batched_tokens)
        return (num_requests * ctx_len) / (num_prefill_steps
                                           * self.prefill_step_s(cap, tokens_per_step, working_set))

    # -- level 4b: TTFT = prefill service + admission queue ----------------
    def pipeline_request_rate(self, cap: int, ctx_len: int, gen_len: int,
                              max_batched_tokens: int = 4096) -> float:
        """μ(cap): sustained request-completion rate (req/s) = min(prefill stage, decode stage) — the
        pipeline bottleneck.  The two stages move OPPOSITELY with cap: prefill_stage_rate ↑ with cap
        (fewer swaps → faster prefill), decode_stage_rate ↓ with cap (smaller KV → smaller capacity).
        Whichever is the bottleneck sets μ, and it drains the TTFT admission queue — so prefill-bound
        loads want a BIG cap and decode-bound loads a SMALL cap.
        Depends on: resident_capacity, prefill_step_s, decode_step_s."""
        resident_cap = self.resident_capacity(cap, ctx_len, gen_len)
        reqs_per_prefill_step = ((max_batched_tokens / ctx_len) if ctx_len <= max_batched_tokens
                                 else (1.0 / math.ceil(ctx_len / max_batched_tokens)))
        prefill_stage_rate = reqs_per_prefill_step / self.prefill_step_s(cap, min(max_batched_tokens, ctx_len))
        decode_stage_rate = resident_cap / (gen_len * self.decode_step_s(cap, resident_cap, ctx_len + gen_len / 2))
        return min(prefill_stage_rate, decode_stage_rate)

    def time_to_first_token(self, cap: int, ctx_len: int, gen_len: int, num_requests: int,
                            arrival_rate: float, max_batched_tokens: int = 4096,
                            completion_rate: float | None = None) -> float:
        """TTFT(cap): predicted time-to-first-token (s) = prefill service + admission-queue delay.

        A request queues only when BOTH (a) the KV pool can't hold the offered count
        (num_requests > resident_capacity(cap), admission-blocked) AND (b) the pipeline can't keep up
        (completion_rate(cap) < arrival_rate).  Then the transient-overload average wait is
        ≈ ½·num_requests·(1/μ − 1/λ).  cap enters oppositely (faster prefill vs smaller KV) →
        prefill-heavy minimizes TTFT at a LARGE cap, decode/KV-heavy at a SMALL cap.

        Args: `arrival_rate` = λ (req/s); `completion_rate` = μ may be passed in (MEASURED completion
        rate, preferred — the a-priori μ is unreliable, docs §7e.2) else uses pipeline_request_rate.
        Depends on: resident_capacity, prefill_step_s, pipeline_request_rate."""
        resident_cap = self.resident_capacity(cap, ctx_len, gen_len)
        prefill_service_time = self.prefill_step_s(cap, min(max_batched_tokens, ctx_len))
        if num_requests <= resident_cap:                       # KV holds everyone → admitted at once
            return prefill_service_time
        if completion_rate is None:
            completion_rate = self.pipeline_request_rate(cap, ctx_len, gen_len, max_batched_tokens)
        if completion_rate >= arrival_rate:                    # pipeline keeps up → no sustained queue
            return prefill_service_time
        transient_queue_wait = 0.5 * num_requests * (1.0 / completion_rate - 1.0 / arrival_rate)
        return prefill_service_time + transient_queue_wait

    # -- level 5: cap selection helpers ------------------------------------
    def argmax_cap(self, metric_fn, caps: tuple[int, ...] = tuple(KV_BLOCKS)) -> tuple[int, dict[int, float]]:
        """Cap maximizing `metric_fn(cap)` (e.g. throughput).  Returns (best_cap, {cap: value})."""
        values_by_cap = {cap: metric_fn(cap) for cap in caps}
        return max(values_by_cap, key=values_by_cap.get), values_by_cap

    def argmin_cap(self, metric_fn, caps: tuple[int, ...] = tuple(KV_BLOCKS)) -> tuple[int, dict[int, float]]:
        """Cap minimizing `metric_fn(cap)` (e.g. TTFT — lower is better).  Returns (best_cap, {cap: value})."""
        values_by_cap = {cap: metric_fn(cap) for cap in caps}
        return min(values_by_cap, key=values_by_cap.get), values_by_cap

    # -- controller-style incremental prediction (measure, don't predict, the batch) ----
    def predict_decode_tp_from_anchor(self, anchor: dict, target_cap: int) -> dict:
        """Predict decode throughput at `target_cap` from a MEASURED operating point `anchor`, the way
        an online controller does — anchoring on the measured offered load instead of predicting
        concurrency from scratch (which is inaccurate, docs §7c).

        `anchor` keys: `ctx` (avg context length), `blocks_per_seq`, `b_offered` (the measured demand,
        ≈ the batch seen at the most-KV cap).  Concurrency at target_cap = min(b_offered, capacity);
        step time and working set come from the validated lanes.  Returns {cap, B, step_s, tp}.
        Depends on: KV_BLOCKS, expert_working_set, decode_step_s."""
        capacity_at_target = KV_BLOCKS[target_cap] // anchor["blocks_per_seq"]
        batch_at_target = max(1.0, min(anchor["b_offered"], capacity_at_target))
        working_set_at_target = self.expert_working_set("decode", batch_at_target)
        step_time_at_target = self.decode_step_s(target_cap, batch_at_target, anchor["ctx"],
                                                 working_set_at_target)
        return {"cap": target_cap, "B": batch_at_target, "step_s": step_time_at_target,
                "tp": batch_at_target / step_time_at_target}

    def best_cap_from_anchor(self, anchor: dict,
                             caps: tuple[int, ...] = tuple(KV_BLOCKS)) -> tuple[int, dict[int, float]]:
        """Cap maximizing predicted decode throughput from the measured `anchor`.  Returns (best_cap,
        {cap: throughput})."""
        throughput_by_cap = {cap: self.predict_decode_tp_from_anchor(anchor, cap)["tp"] for cap in caps}
        return max(throughput_by_cap, key=throughput_by_cap.get), throughput_by_cap


if __name__ == "__main__":
    import sys
    cm = CostModel(sys.argv[1] if len(sys.argv) > 1 else "experiments/260811_0032_costmodel/calib.json")
    print("predicted decode_tp(cap) decode-only ctx=1024 gen=512 N=128:")
    best, vals = cm.argmax_cap(lambda cap: cm.decode_tp(cap, 1024, 512, 128))
    print("  " + "  ".join(f"c{c}:{v:.0f}" for c, v in vals.items()) + f"   -> best cap={best}")
    print("predicted prefill_tp(cap) prefill-only ctx=4096 N=64 mnbt=4096:")
    best, vals = cm.argmax_cap(lambda cap: cm.prefill_tp(cap, 64, 4096, 4096))
    print("  " + "  ".join(f"c{c}:{v:.0f}" for c, v in vals.items()) + f"   -> best cap={best}")
