"""No-GPU tests for TwoKnobController: num_slots (live) recommendation direction + kv_blocks_from
wiring, and the advisory window_layers knob.  Run with the mllm_moe python."""
import sys

sys.path.insert(0, "/root/nano-vllm")
from nanovllm.planner import TwoKnobController

CALIB = "/root/nano-vllm/experiments/260811_0032_costmodel/calib.json"
KV_TOTAL = 768.0                                  # 3090 empty-pool capacity (derived from an anchor)


def _ctrl(num_slots: int = 960) -> TwoKnobController:
    return TwoKnobController(CALIB, current_num_slots=num_slots, kv_total_blocks=KV_TOTAL,
                             ctx_len=512, gen_len=128, window_layers=2)


def test_kv_blocks_wiring() -> None:
    controller = _ctrl(960)
    # 768 - 0.375*960 = 408
    assert controller._current_kv_blocks() == 408, controller._current_kv_blocks()
    assert controller.blocks_per_expert == 0.375
    assert controller.max_slots > 960 and controller._resident_capacity(960) >= 1
    print("ok test_kv_blocks_wiring -> kv_blocks(960)=408, max_slots=", controller.max_slots)


def test_overloaded_shrinks_pool() -> None:
    controller = _ctrl(960)
    controller.operating_point = {"batch": 20.0, "demand": 40.0, "kv_util": 0.92, "working_set": 15.0}
    target, gain = controller._recommend_num_slots("overloaded")
    assert target < 960, target                  # smaller pool -> more KV -> more concurrency
    assert target == 960 - controller.slot_step
    # a smaller pool gives more KV blocks
    assert controller.cost_model.kv_blocks_from(target, KV_TOTAL) > controller._current_kv_blocks()
    print(f"ok test_overloaded_shrinks_pool -> 960->{target} (gain {gain:+.1f}%)")


def test_underloaded_grows_pool() -> None:
    controller = _ctrl(960)
    controller.operating_point = {"batch": 8.0, "demand": 8.0, "kv_util": 0.30, "working_set": 12.0}
    target, gain = controller._recommend_num_slots("underloaded")
    assert target > 960, target                  # bigger pool -> fewer swaps (arrival-bound, batch fixed)
    assert target == 960 + controller.slot_step
    print(f"ok test_underloaded_grows_pool -> 960->{target} (gain {gain:+.1f}%)")


def test_clamped_at_bounds() -> None:
    controller = _ctrl(c_min := 48)              # already at 1 expert/layer
    controller.operating_point = {"batch": 20.0, "demand": 40.0, "kv_util": 0.95, "working_set": 15.0}
    target, gain = controller._recommend_num_slots("overloaded")
    assert target == 48 and gain == 0.0          # cannot shrink below num_layers
    print("ok test_clamped_at_bounds")


def test_window_advisory_from_phase_mix() -> None:
    controller = _ctrl(960)
    controller.prefill_time_total, controller.decode_time_total = 8.0, 1.0     # prefill-heavy -> deeper window
    assert controller._recommend_window_layers() == 4
    controller.prefill_time_total, controller.decode_time_total = 1.0, 9.0     # decode-heavy -> shallow
    assert controller._recommend_window_layers() == 1
    print("ok test_window_advisory_from_phase_mix")


def test_trigger_fires_on_confirmed_transition() -> None:
    controller = _ctrl(960)
    controller.eval_interval_s = 0.0             # evaluate every decode step
    # settle into UNDERLOADED (no trigger on the initial warmup settle)
    for t in range(6):
        controller.observe({"phase": "decode", "step_s": 0.05, "kv_used": 100, "running": 6,
                   "waiting": 0, "batch": 6, "needed": 15 * 48}, timestamp=float(t))
    assert controller._committed_regime == "underloaded" and not controller.triggers
    # now flip to OVERLOADED: high kv_util + backlog -> confirmed transition fires a trigger
    for t in range(6, 12):
        controller.observe({"phase": "decode", "step_s": 0.05, "kv_used": 400, "running": 20,
                   "waiting": 25, "batch": 20, "needed": 15 * 48}, timestamp=float(t))
    assert controller.triggers, "expected a trigger on the underloaded->overloaded transition"
    event = controller.triggers[-1]
    assert event["regime"] == "overloaded" and event["recommend_num_slots"] < event["cur_num_slots"]
    assert event["recommend_kv_blocks"] > event["cur_kv_blocks"]
    assert event["window_note"].startswith("advisory")
    print(f"ok test_trigger_fires_on_confirmed_transition -> {event['reason']}, "
          f"KV {event['cur_kv_blocks']}->{event['recommend_kv_blocks']}")


if __name__ == "__main__":
    test_functions = [func for name, func in sorted(globals().items()) if name.startswith("test_")]
    for test_fn in test_functions:
        test_fn()
    print(f"\nALL {len(test_functions)} TESTS PASSED")
