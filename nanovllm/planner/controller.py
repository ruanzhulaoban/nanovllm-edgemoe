"""Online cap controller — the MONITOR + DECIDE half (docs/cost_model.md §7d).

Watches live per-step telemetry, keeps a smoothed operating point, and every eval interval asks the
cost model which cap is best RIGHT NOW.  It emits a *trigger event* (the "契机" / opportunity point)
whenever the measured load REGIME shifts enough to reconsider cap, held for a few consecutive evals
(hysteresis + confirmation, to avoid thrashing on noise).

It does NOT actuate — `cap` stays the run's real cap, so the anchor always uses the true measured
operating point.  Actuation (reload-free cap/KV resize) is deferred; this class only exposes WHEN a
change is warranted and to WHAT.
"""
from __future__ import annotations

from typing import Callable

from nanovllm.planner.cost_model import CostModel, KV_BLOCKS

CAP_LADDER: list[int] = sorted(KV_BLOCKS)                 # [4, 8, ..., 32]


def greedy_cap_search(probe: Callable[[int], float], maximize: bool = True,
                      starts: tuple[int, ...] = (4, 16, 28)) -> tuple[int, dict[int, float]]:
    """Continuous greedy cap search: hill-climb over the cap ladder using `probe(cap) -> metric` that
    MEASURES the objective at a cap (throughput → maximize / TTFT → minimize).  Multi-start to escape
    local optima — validated (docs §7e.2): the throughput landscape is unimodal (single start suffices),
    but a noisy TTFT landscape can trap single-start greedy; multi-start reaches the optimum.  Robust to
    one-shot cost-model inaccuracy since every step measures reality.
    Returns (best_cap, {cap: measured_metric})."""
    measured_by_cap: dict[int, float] = {}
    is_better = (lambda a, b: a > b) if maximize else (lambda a, b: a < b)

    def measure(cap: int) -> float:
        if cap not in measured_by_cap:
            measured_by_cap[cap] = probe(cap)
        return measured_by_cap[cap]

    best_cap = None
    for start_cap in starts:
        current_index = CAP_LADDER.index(start_cap)
        while True:
            stepped = False
            for neighbor_index in (current_index - 1, current_index + 1):
                if 0 <= neighbor_index < len(CAP_LADDER) and \
                        is_better(measure(CAP_LADDER[neighbor_index]), measure(CAP_LADDER[current_index])):
                    current_index = neighbor_index
                    stepped = True
                    break
            if not stepped:
                break
        if best_cap is None or is_better(measure(CAP_LADDER[current_index]), measure(best_cap)):
            best_cap = CAP_LADDER[current_index]
    return best_cap, measured_by_cap


class TwoKnobController:
    """Two-knob online controller for the UNIFIED flat expert pool (docs/design_three_way.md).

    Knob 1 — `num_slots` (LIVE): the flat expert-pool size, the real cap↔KV lever.  Every slot costs
      `blocks_per_expert` KV blocks, so num_slots sets KV concurrency via cost_model.kv_blocks_from
      (portable — no hardcoded table).  The controller recommends num_slots moves at load-regime shifts.
    Knob 2 — `window_layers` (SCAFFOLDED, currently INERT): the prefill LAYER_STREAMING depth.  It has
      no effect until speculative prefetch is wired (Prefetcher is a stub), so its recommendation is
      ADVISORY only; it is plumbed here so the controller API is complete.

    Like CapController this MONITORs + DECIDEs but does not ACTUATE: `num_slots`/`window_layers` stay
    the run's real values so the anchor uses the true measured operating point.  It reuses the same
    validated regime machinery (EWMA smoothing + hysteresis + confirmation)."""

    def __init__(self, calib_path: str, current_num_slots: int, kv_total_blocks: float,
                 ctx_len: int, gen_len: int, window_layers: int = 2, slot_step: int | None = None,
                 eval_interval_s: float = 2.0, min_gain: float = 0.08, confirm_evals: int = 2,
                 ewma_alpha: float = 0.25, objective: str = "throughput") -> None:
        """Args:
            calib_path         fitted calib.json (must include `geometry` for kv_blocks_from)
            current_num_slots  the run's real flat-pool size (anchor; never mutated here)
            kv_total_blocks    empty-pool KV capacity on THIS device (harness.kv_total_blocks)
            ctx_len, gen_len   workload lengths (for blocks_per_seq)
            window_layers      prefill streaming depth (knob 2; advisory until prefetch exists)
            slot_step          num_slots move granularity per trigger (default = num_layers, i.e. 1
                               expert/layer); moves are single-rung because resizing reallocates HBM
            eval_interval_s/min_gain/confirm_evals/ewma_alpha/objective  as in CapController
        """
        self.cost_model = CostModel(calib_path)
        self.num_layers = self.cost_model.num_layers
        self.num_slots = current_num_slots               # anchor; NOT actuated
        self.window_layers = window_layers               # knob 2 anchor
        self.kv_total_blocks = kv_total_blocks
        self.blocks_per_expert = self.cost_model.blocks_per_expert()
        self.ctx_len = ctx_len
        self.gen_len = gen_len
        self.kv_blocks_per_seq = self.cost_model.blocks_per_seq(ctx_len, gen_len)
        self.slot_step = slot_step if slot_step is not None else self.num_layers
        # feasible num_slots range: ≥ 1 expert/layer, ≤ the size that still leaves KV for one sequence
        self.max_slots = max(self.num_layers,
                             int((kv_total_blocks - self.kv_blocks_per_seq) / self.blocks_per_expert))
        self.eval_interval_s = eval_interval_s
        self.min_gain = min_gain
        self.confirm_evals = confirm_evals
        self.ewma_alpha = ewma_alpha
        self.objective = objective
        self.operating_point: dict[str, float] = {}
        self.prefill_time_total = 0.0
        self.decode_time_total = 0.0
        self._last_eval_time = -1e9
        self._committed_regime = "warmup"
        self._candidate_regime: str | None = None
        self._candidate_count = 0
        self.triggers: list[dict] = []
        self.evals: list[dict] = []

    # -- operating-point tracking (identical machinery to CapController) ----
    def _update_ewma(self, key: str, value: float) -> None:
        if key not in self.operating_point:
            self.operating_point[key] = value
        else:
            self.operating_point[key] = ((1 - self.ewma_alpha) * self.operating_point[key]
                                         + self.ewma_alpha * value)

    def observe(self, telemetry_row: dict, timestamp: float) -> None:
        """Feed one live step telemetry row (harness on_step/controller hook)."""
        if telemetry_row["phase"] == "prefill":
            self.prefill_time_total += telemetry_row["step_s"]
            self._update_ewma("prefill_step_s", telemetry_row["step_s"])
            self._update_ewma("kv_util", telemetry_row["kv_used"] / max(self.kv_total_blocks, 1))
            self._update_ewma("demand", telemetry_row["running"] + telemetry_row["waiting"])
            return
        self.decode_time_total += telemetry_row["step_s"]
        self._update_ewma("batch", telemetry_row["batch"])
        self._update_ewma("working_set", telemetry_row["needed"] / self.num_layers)
        self._update_ewma("step_s", telemetry_row["step_s"])
        self._update_ewma("kv_util", telemetry_row["kv_used"] / max(self._current_kv_blocks(), 1))
        self._update_ewma("demand", telemetry_row["running"] + telemetry_row["waiting"])
        if timestamp - self._last_eval_time >= self.eval_interval_s and "batch" in self.operating_point:
            self._evaluate(timestamp)
            self._last_eval_time = timestamp

    # -- num_slots ↔ KV ↔ throughput pricing (portable via kv_blocks_from) -
    def _current_kv_blocks(self) -> int:
        return self.cost_model.kv_blocks_from(self.num_slots, self.kv_total_blocks)

    def _resident_capacity(self, num_slots: int) -> int:
        return max(1, self.cost_model.kv_blocks_from(num_slots, self.kv_total_blocks)
                   // self.kv_blocks_per_seq)

    def _predict_decode_tp(self, num_slots: int, batch: float) -> float:
        """Model decode throughput at a candidate `num_slots` (converted to cap = num_slots/L for the
        cost model's hit/swap lanes), using the measured working set."""
        cap = num_slots / self.num_layers
        working_set = self.cost_model.expert_working_set("decode", batch)
        avg_ctx = self.ctx_len + self.gen_len / 2
        return batch / self.cost_model.decode_step_s(cap, batch, avg_ctx, working_set)

    def _classify_regime(self) -> str:
        kv_util = self.operating_point["kv_util"]
        backlog = self.operating_point["demand"] - self.operating_point["batch"]
        if kv_util > 0.85 or backlog > 2:
            return "overloaded"
        if kv_util < 0.55 and backlog < 1:
            return "underloaded"
        return self._committed_regime if self._committed_regime in ("overloaded", "underloaded") else "transitional"

    def _recommend_num_slots(self, regime: str) -> tuple[int, float]:
        """One-rung num_slots move for the regime, anchored on the MEASURED point.  Overloaded →
        SMALLER pool (frees KV → batch scales up); underloaded → LARGER pool (fewer swaps).
        Returns (target_num_slots, estimated_relative_gain_percent)."""
        batch = self.operating_point["batch"]
        demand = self.operating_point["demand"]
        direction = -1 if regime == "overloaded" else +1 if regime == "underloaded" else 0
        if direction == 0:
            return self.num_slots, 0.0
        candidate = max(self.num_layers, min(self.max_slots, self.num_slots + direction * self.slot_step))
        if candidate == self.num_slots:
            return self.num_slots, 0.0
        kv_cur = self.cost_model.kv_blocks_from(self.num_slots, self.kv_total_blocks)
        kv_new = self.cost_model.kv_blocks_from(candidate, self.kv_total_blocks)
        if direction < 0:                                # KV-bound: concurrency grows with the bigger KV pool
            candidate_batch = min(demand, batch * kv_new / max(kv_cur, 1))
        else:                                            # arrival-bound: batch stays, capped by smaller KV
            candidate_batch = min(batch, kv_new // self.kv_blocks_per_seq)
        current_tp = self._predict_decode_tp(self.num_slots, batch)
        gain = (self._predict_decode_tp(candidate, candidate_batch) - current_tp) / max(current_tp, 1e-9) * 100
        return candidate, round(gain, 1)

    def _recommend_window_layers(self) -> int:
        """ADVISORY prefill-streaming depth from the phase mix (INERT until prefetch is wired): a
        prefill-heavy mix wants a deeper window (cover more layers ahead); a decode-heavy mix wants a
        shallow one (return slots to decode)."""
        total = self.prefill_time_total + self.decode_time_total
        decode_frac = self.decode_time_total / total if total > 0 else 1.0
        return 4 if decode_frac < 0.4 else 2 if decode_frac < 0.7 else 1

    def _evaluate(self, now: float) -> None:
        batch = self.operating_point["batch"]
        kv_util = self.operating_point["kv_util"]
        demand = self.operating_point["demand"]
        regime = self._classify_regime()
        self.evals.append({"t": now, "regime": regime, "kv_util": kv_util, "batch": batch, "demand": demand})
        if regime != self._committed_regime and regime != "transitional":
            if self._candidate_regime == regime:
                self._candidate_count += 1
            else:
                self._candidate_regime = regime
                self._candidate_count = 1
            if self._candidate_count >= self.confirm_evals:
                previous_regime = self._committed_regime
                self._committed_regime = regime
                self._candidate_regime = None
                self._candidate_count = 0
                if previous_regime != "warmup":
                    self._emit_trigger(now, regime)
        else:
            self._candidate_regime = None
            self._candidate_count = 0

    def _emit_trigger(self, now: float, regime: str) -> None:
        """Record a resize opportunity (does NOT actuate — num_slots/window_layers unchanged)."""
        target_slots, gain = self._recommend_num_slots(regime)
        window = self._recommend_window_layers()
        total_time = self.prefill_time_total + self.decode_time_total
        event = {
            "t": round(now, 1), "regime": regime, "objective": self.objective,
            "reason": f"{regime} → DEC_tp (num_slots {self.num_slots}→{target_slots})",
            "cur_num_slots": self.num_slots, "recommend_num_slots": target_slots,
            "est_gain_pct": gain,
            "cur_window_layers": self.window_layers, "recommend_window_layers": window,
            "window_note": "advisory; inert until prefetch is wired",
            "cur_kv_blocks": self._current_kv_blocks(),
            "recommend_kv_blocks": self.cost_model.kv_blocks_from(target_slots, self.kv_total_blocks),
            "kv_util": round(self.operating_point["kv_util"], 2),
            "B": round(self.operating_point.get("batch", 0), 0),
            "demand": round(self.operating_point.get("demand", 0), 0),
            "decode_frac": round(self.decode_time_total / max(total_time, 1e-9), 2),
        }
        self.triggers.append(event)


class CapController:
    """Feedback controller that reads live telemetry and recommends cap changes at load-regime shifts."""

    def __init__(self, calib_path: str, current_cap: int, ctx_len: int, gen_len: int,
                 total_kv_blocks: int, eval_interval_s: float = 2.0, min_gain: float = 0.08,
                 confirm_evals: int = 2, ewma_alpha: float = 0.25,
                 objective: str = "throughput") -> None:
        """Args:
            calib_path        path to the fitted calib.json (loaded into a CostModel)
            current_cap       the run's real cap (used as the anchor cap; never mutated here)
            ctx_len, gen_len  workload prompt / generation lengths (for blocks_per_seq)
            total_kv_blocks   size of the KV pool (to turn kv_used into kv_util)
            eval_interval_s   how often (wall seconds) to re-evaluate the regime
            min_gain          minimum predicted relative throughput gain to justify a change
            confirm_evals     consecutive evals that must agree before a trigger fires (hysteresis)
            ewma_alpha        smoothing factor for the operating-point EWMAs (0..1)
            objective         "throughput" (DEC_tp regime move) or "ttft" (structural direction)
        """
        self.cost_model = CostModel(calib_path)
        self.cap = current_cap                           # anchor cap; NOT actuated
        self.ctx_len = ctx_len
        self.gen_len = gen_len
        self.kv_blocks_per_seq = self.cost_model.blocks_per_seq(ctx_len, gen_len)
        self.total_kv_blocks = total_kv_blocks
        self.eval_interval_s = eval_interval_s
        self.min_gain = min_gain
        self.confirm_evals = confirm_evals
        self.ewma_alpha = ewma_alpha
        self.objective = objective
        self.operating_point: dict[str, float] = {}      # smoothed live measurements
        # cumulative GPU-time split (bottleneck stage) — used by the structural TTFT direction
        self.prefill_time_total = 0.0
        self.decode_time_total = 0.0
        self._last_eval_time = -1e9
        self._committed_regime = "warmup"                # the regime we currently believe we are in
        self._candidate_regime: str | None = None        # a new regime awaiting confirmation
        self._candidate_count = 0
        self.triggers: list[dict] = []                   # emitted trigger events (契机 points)
        self.evals: list[dict] = []                      # every evaluation (for the timeline)

    def _update_ewma(self, key: str, value: float) -> None:
        """Exponentially-weighted moving average update for one operating-point signal."""
        if key not in self.operating_point:
            self.operating_point[key] = value
        else:
            self.operating_point[key] = (1 - self.ewma_alpha) * self.operating_point[key] + self.ewma_alpha * value

    def observe(self, telemetry_row: dict, timestamp: float) -> None:
        """Feed one live step telemetry row (from run_batch's on_step / controller hook).  Tracks BOTH
        phases: decode steps give the concurrency operating point; prefill steps give the bottleneck-
        stage time split and prefill swap-heaviness (compute-vs-swap) for the structural TTFT direction."""
        if telemetry_row["phase"] == "prefill":
            self.prefill_time_total += telemetry_row["step_s"]
            self._update_ewma("prefill_step_s", telemetry_row["step_s"])
            # swap time fraction of this prefill step: t_swap·swaps vs the whole step (compute vs swap)
            self._update_ewma("prefill_swap_s", self.cost_model.lanes["t_swap_pf"] * telemetry_row["swaps"])
            self._update_ewma("kv_util", telemetry_row["kv_used"] / self.total_kv_blocks)
            self._update_ewma("demand", telemetry_row["running"] + telemetry_row["waiting"])
            return
        self.decode_time_total += telemetry_row["step_s"]
        self._update_ewma("batch", telemetry_row["batch"])
        self._update_ewma("working_set", telemetry_row["needed"] / self.cost_model.num_layers)
        self._update_ewma("step_s", telemetry_row["step_s"])
        self._update_ewma("kv_util", telemetry_row["kv_used"] / self.total_kv_blocks)
        self._update_ewma("demand", telemetry_row["running"] + telemetry_row["waiting"])  # want-to-run seqs
        if timestamp - self._last_eval_time >= self.eval_interval_s and "batch" in self.operating_point:
            self._evaluate(timestamp)
            self._last_eval_time = timestamp

    def observe_request(self, queue_delay: float, prefill_time: float) -> None:
        """Per-request TTFT decomposition (from run_batch at first-token): `queue_delay` = admission
        wait, `prefill_time` = own prefill compute.  These help distinguish a KV-admission queue
        (queue_delay large, prefill_time small → cap↓) from a prefill-rate bottleneck (prefill_time
        large → cap↑)."""
        self._update_ewma("queue_delay", queue_delay)
        self._update_ewma("prefill_time", prefill_time)

    def _classify_regime(self) -> str:
        """Hysteretic load regime from MEASURED signals (robust; no a-priori concurrency).  A band
        between the two thresholds means 'stay in the current regime' → avoids flapping on the boundary.
        Returns one of {'overloaded', 'underloaded', 'transitional'}."""
        kv_util = self.operating_point["kv_util"]
        backlog = self.operating_point["demand"] - self.operating_point["batch"]
        if kv_util > 0.85 or backlog > 2:
            return "overloaded"
        if kv_util < 0.55 and backlog < 1:
            return "underloaded"
        return self._committed_regime if self._committed_regime in ("overloaded", "underloaded") else "transitional"

    def _predict_decode_tp(self, cap: int, batch: float) -> float:
        """Model-predicted decode throughput (tokens/s) at `cap` for a given `batch`, using the measured
        working set — the ranking basis for the throughput recommendation."""
        working_set = self.cost_model.expert_working_set("decode", batch)
        return batch / self.cost_model.decode_step_s(cap, batch, self.ctx_len + self.gen_len / 2, working_set)

    def decompose_ttft(self) -> tuple[str, int]:
        """EXPLANATORY decomposition of the current TTFT bottleneck (a HINT, not a reliable standalone
        direction — broad validation showed the single-point signal does NOT generalize, docs §7e.1).
        Use it to EXPLAIN why a cap is bad and to order greedy probes; let MEASURED greedy make the
        actual TTFT decision.  Signals: decode_time/prefill_time GPU-time ratio, prefill swap fraction,
        kv_util.  Returns (human_readable_label, hint_direction ∈ {-1 smaller, 0 hold, +1 bigger})."""
        if self.prefill_time_total <= 0:
            return "warmup", 0
        kv_util = self.operating_point.get("kv_util", 0.0)
        decode_to_prefill_ratio = self.decode_time_total / self.prefill_time_total
        swap_fraction = (self.operating_point.get("prefill_swap_s", 0.0)
                         / max(self.operating_point.get("prefill_step_s", 1e-9), 1e-9))
        # when TTFT has real structure it is usually a KV-admission cliff (TTFT rises with cap) → smaller
        # cap; the prefill-rate-bound (bigger-cap) case is rarer.  Weak — confirm by probing.
        if decode_to_prefill_ratio > 0.40:
            return (f"likely KV-admission-bound (decode/prefill={decode_to_prefill_ratio:.2f}, "
                    f"kv_util={kv_util:.2f}) → try smaller cap"), -1
        if swap_fraction > 0.35:
            return f"likely prefill-swap-bound (swap {swap_fraction:.0%}) → try bigger cap", +1
        return f"prefill-compute-bound (swap {swap_fraction:.0%}) → cap likely won't help", 0

    def _recommend_throughput_move(self, regime: str) -> tuple[int, float]:
        """Cost-model one-step throughput recommendation for the new regime, anchored on the MEASURED
        point.  Overloaded → step to a SMALLER cap (KV-bound: batch scales UP with the bigger pool);
        underloaded → LARGER cap (arrival-bound: batch unchanged, fewer swaps).
        Returns (target_cap, estimated_relative_gain_percent)."""
        batch = self.operating_point["batch"]
        demand = self.operating_point["demand"]
        direction = -1 if regime == "overloaded" else +1 if regime == "underloaded" else 0
        if direction == 0 or self.cap not in CAP_LADDER:
            return self.cap, 0.0
        neighbor_index = CAP_LADDER.index(self.cap) + direction
        if not (0 <= neighbor_index < len(CAP_LADDER)):
            return self.cap, 0.0
        neighbor_cap = CAP_LADDER[neighbor_index]
        if direction < 0:                                # KV-bound: concurrency grows with the bigger pool
            neighbor_batch = min(demand, batch * KV_BLOCKS[neighbor_cap] / KV_BLOCKS[self.cap])
        else:                                            # arrival-bound: batch stays, capped by smaller pool
            neighbor_batch = min(batch, KV_BLOCKS[neighbor_cap] // self.kv_blocks_per_seq)
        current_tp = self._predict_decode_tp(self.cap, batch)
        estimated_gain_percent = (self._predict_decode_tp(neighbor_cap, neighbor_batch) - current_tp) / current_tp * 100
        return neighbor_cap, round(estimated_gain_percent, 1)

    def _evaluate(self, now: float) -> None:
        """One evaluation tick: classify the regime and, on a confirmed regime TRANSITION, fire a trigger."""
        batch = self.operating_point["batch"]
        kv_util = self.operating_point["kv_util"]
        demand = self.operating_point["demand"]
        regime = self._classify_regime()
        self.evals.append({"t": now, "regime": regime, "kv_util": kv_util, "batch": batch, "demand": demand})
        # TRIGGER = a confirmed REGIME TRANSITION (the 契机): load shifted enough to reconsider cap
        if regime != self._committed_regime and regime != "transitional":
            if self._candidate_regime == regime:
                self._candidate_count += 1
            else:
                self._candidate_regime = regime
                self._candidate_count = 1
            if self._candidate_count >= self.confirm_evals:
                previous_regime = self._committed_regime
                self._committed_regime = regime
                self._candidate_regime = None
                self._candidate_count = 0
                if previous_regime != "warmup":          # don't fire on the initial regime settle
                    self._emit_trigger(now, regime)
        else:
            self._candidate_regime = None
            self._candidate_count = 0

    def _emit_trigger(self, now: float, regime: str) -> None:
        """Record a cap-change opportunity (does NOT actuate — `self.cap` is unchanged)."""
        if self.objective == "ttft":                     # structure-aware TTFT direction (measured decomp)
            reason, direction = self.decompose_ttft()
            neighbor_index = CAP_LADDER.index(self.cap) + direction if self.cap in CAP_LADDER else -1
            target_cap = CAP_LADDER[neighbor_index] if 0 <= neighbor_index < len(CAP_LADDER) and direction != 0 else self.cap
            estimated_gain_percent = 0.0
        else:                                            # throughput (DEC_tp) regime direction
            target_cap, estimated_gain_percent = self._recommend_throughput_move(regime)
            reason = f"{regime} → DEC_tp"
        event = {"t": round(now, 1), "regime": regime, "objective": self.objective, "reason": reason,
                 "cur_cap": self.cap, "recommend_cap": target_cap, "est_gain_pct": estimated_gain_percent,
                 "kv_util": round(self.operating_point["kv_util"], 2),
                 "B": round(self.operating_point.get("batch", 0), 0),
                 "demand": round(self.operating_point.get("demand", 0), 0),
                 "decode_frac": round(self.decode_time_total
                                      / max(self.prefill_time_total + self.decode_time_total, 1e-9), 2)}
        self.triggers.append(event)
