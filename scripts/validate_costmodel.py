"""Held-out cap cross-validation of the fitted cost model (docs/cost_model.md §8).

Fit the hit surfaces + step-time lanes on HALF the caps, predict the other half, report per-point
error on the held-out caps -- the honest test that the surfaces generalize along the cap axis (the
controller's knob).  No GPU; pure trace analysis.  Run: python scripts/validate_costmodel.py <expdir>
"""
import argparse
import numpy as np

from fit_costmodel import load_steps, fit_hit, fit_lanes, read_geometry


def hit_pred(hit_params: dict, cap, E) -> np.ndarray:
    return 1 - np.exp(-hit_params["a"] * np.power(cap, hit_params["cap_exp"]) / np.power(E, hit_params["g"]))


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    nonzero_mask = np.abs(y) > 1e-9
    return float(np.mean(np.abs((y[nonzero_mask] - yhat[nonzero_mask]) / y[nonzero_mask])) * 100)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("expdir")
    parser.add_argument("--model", default="/root/models/qwen3-30b",
                        help="model dir (read for L so E = needed/L is portable, no hardcoded L)")
    args = parser.parse_args()
    _, num_layers = read_geometry(args.model)      # L (num layers); portable, not a module global
    rows = load_steps(args.expdir, num_layers)
    caps = sorted({row["cap"] for row in rows})
    fit_caps = caps[::2]            # {4,12,20,28}
    test_caps = caps[1::2]         # {8,16,24,32}
    print(f"[val] fit on caps {fit_caps}  ->  predict held-out caps {test_caps}")

    fit_rows = [row for row in rows if row["cap"] in fit_caps]
    test_rows = [row for row in rows if row["cap"] in test_caps]

    # fit on fit_caps only
    hit_fits = {p: fit_hit(fit_rows, p) for p in ("prefill", "decode")}
    lanes = fit_lanes(fit_rows)

    # predict held-out
    for phase in ("prefill", "decode"):
        phase_test_rows = [row for row in test_rows if row["phase"] == phase]
        if phase == "prefill":
            phase_test_rows = [row for row in phase_test_rows if row["E"] >= 20.0]
        cap = np.array([row["cap"] for row in phase_test_rows], float)
        E = np.array([row["E"] for row in phase_test_rows], float)
        hit = np.array([row["hit"] for row in phase_test_rows], float)
        predicted = hit_pred(hit_fits[phase], cap, E)
        print(f"[val] hit_{phase:<7} held-out: MAPE={mape(hit, predicted):5.1f}%  "
              f"MAE={np.mean(np.abs(hit-predicted)):.3f}  (n={len(phase_test_rows)})")

    # step-time held-out
    for phase in ("decode", "prefill"):
        phase_test_rows = [row for row in test_rows if row["phase"] == phase]
        if phase == "prefill":
            phase_test_rows = [row for row in phase_test_rows if row["E"] >= 20.0]
            yhat = np.array([lanes["c0p"] + lanes["c_cmp"] * row["tokens"] + lanes["t_swap_pf"] * row["swaps"] for row in phase_test_rows])
        else:
            yhat = np.array([lanes["c0"] + lanes["c_attn"] * row["batch"] * row["ctx"] + lanes["t_swap_dec"] * row["swaps"] for row in phase_test_rows])
        y = np.array([row["step_s"] for row in phase_test_rows])
        print(f"[val] step_s {phase:<7} held-out: MAPE={mape(y, yhat):5.1f}%  (n={len(phase_test_rows)})")

    # decode DEC_tp(cap) shape check: per (cap, target batch) predicted vs measured decode tokens/s
    print("\n[val] decode DEC_tp(cap) at fixed W (measured vs predicted tok/s, held-out caps):")
    from collections import defaultdict
    cells = defaultdict(list)
    for row in test_rows:
        if row["phase"] == "decode":
            cells[(row["cap"], row["batch"])].append(row)
    for (cap_val, batch_val) in sorted(cells):
        cell_rows = cells[(cap_val, batch_val)]
        measured_tp = batch_val / np.mean([row["step_s"] for row in cell_rows])
        mean_e = np.mean([row["E"] for row in cell_rows])
        decode_hit = hit_pred(hit_fits["decode"], cap_val, mean_e)
        swaps_pred = num_layers * mean_e * (1 - decode_hit)
        mean_ctx = np.mean([row["ctx"] for row in cell_rows])
        step_pred = lanes["c0"] + lanes["c_attn"] * batch_val * mean_ctx + lanes["t_swap_dec"] * swaps_pred
        if batch_val in (8, 64, 128):
            print(f"    cap={cap_val:2d} B={batch_val:3d}: meas {measured_tp:6.1f}  pred {batch_val/step_pred:6.1f} tok/s")


if __name__ == "__main__":
    main()
