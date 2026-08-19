"""Offline fit of the cost model from a costmodel calibration dir (see docs/cost_model.md §7).

Reads the per-step traces dumped by bench_costmodel.py, drops the warmup head per point, then fits:

  1. hit_{phase}(cap, E)  -- 1 - exp(-a*cap/E^g), E = needed/L measured; one (a,g) per phase.
  2. swap lane t_swap      -- per-swap PCIe time, from step_s regressed on swaps.
  3. decode lanes c0,c_attn-- residual step time vs (batch, ctx).
  4. prefill lane c_cmp    -- prefill step_s vs tokens (after removing the swap term).

Nothing here touches the GPU; it is pure trace analysis + least squares.  Emits calib.json and a
readable fit report (per-fit R^2 / MAPE).  Run:  python scripts/fit_costmodel.py <expdir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

BLOCK = 256                               # KV block size in tokens (a serving choice, not a model param)
WARM = {"prefill": 3, "decode": 16}       # warmup steps to drop per point (steady-state convergence)
# torch_dtype string -> bytes per element, for the memory-accounting geometry.
_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "half": 2, "float32": 4, "float": 4,
                "float8_e4m3fn": 1, "float8_e5m2": 1, "int8": 1}


def read_geometry(model_path: str) -> tuple[dict, int]:
    """Read the model geometry the cost model's memory accounting needs, straight from config.json
    (no torch), so re-calibrating on any GPU/model emits a self-contained calib.json.  Returns
    ``(geometry_dict, num_hidden_layers)``."""
    config = json.load(open(os.path.join(model_path, "config.json")))
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    geometry = {
        "hidden": config["hidden_size"],
        "moe_intermediate": config["moe_intermediate_size"],
        "num_kv_heads": config["num_key_value_heads"],
        "head_dim": head_dim,
        "dtype_bytes": _DTYPE_BYTES.get(config.get("torch_dtype", "bfloat16"), 2),
    }
    return geometry, config["num_hidden_layers"]


def load_steps(expdir: str, num_layers: int) -> list[dict]:
    """Return a flat list of steady-state step rows, each tagged with its cap + point metadata.

    `num_layers` (the model's L, read from its config via `read_geometry`) turns the per-step total
    `needed` expert count into the per-layer working set E = needed / L.  It is passed in rather than
    read from a module global so the fitter stays portable across models (no hardcoded L)."""
    rows = []
    for path in glob.glob(os.path.join(expdir, "cap*", "*.json")):
        point = json.load(open(path))
        cap, phase = point["cap"], point["mode"]
        steady_steps = [s for s in point["steps"] if s["phase"] == phase][WARM[phase]:]
        for step in steady_steps:
            if step["needed"] <= 0:
                continue
            ctx = step["kv_used"] * BLOCK / max(1, step["batch"])   # avg context length per seq this step
            rows.append({"cap": cap, "phase": phase, "E": step["needed"] / num_layers,
                         "hit": 1 - step["swaps"] / step["needed"], "batch": step["batch"],
                         "tokens": step["tokens"], "swaps": step["swaps"], "step_s": step["step_s"],
                         "ctx": ctx})
    return rows


def e_table(rows: list[dict], phase: str) -> list:
    """Measured working-set E(W) per phase: E = needed/L binned by measured tokens W (E is a routing
    property, independent of cap, so average over all caps).  Returns sorted [[W, E], ...]."""
    from collections import defaultdict
    by_tokens = defaultdict(list)
    for row in rows:
        if row["phase"] == phase and not (phase == "prefill" and row["E"] < 20.0):
            by_tokens[row["tokens"]].append(row["E"])
    return [[int(W), float(np.mean(v))] for W, v in sorted(by_tokens.items())]


def _r2(y, yhat) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    total_sum_squares = np.sum((y - y.mean()) ** 2)
    return 1 - np.sum((y - yhat) ** 2) / total_sum_squares if total_sum_squares > 0 else float("nan")


def fit_hit(rows: list[dict], phase: str) -> dict:
    """hit = 1 - exp(-a*cap^c/E^g).  Linearize: m = -ln(1-hit) = a*cap^c*E^-g, so
    ln m = ln a + c*ln cap - g*ln E  -> ordinary least squares on [1, ln cap, ln E] (no scipy)."""
    phase_rows = [row for row in rows if row["phase"] == phase]
    if phase == "prefill":
        # drop degenerate ramp points (mnbt==ctx overlap collapses the working set to E/L~10, a
        # leverage outlier); real prefill touches E/L>=~40.  Decode E ranges lower so this is prefill-only.
        phase_rows = [row for row in phase_rows if row["E"] >= 20.0]
    cap = np.array([row["cap"] for row in phase_rows], float)
    E = np.array([row["E"] for row in phase_rows], float)
    hit = np.clip(np.array([row["hit"] for row in phase_rows], float), 1e-4, 1 - 1e-4)
    m = -np.log(1 - hit)
    X = np.column_stack([np.ones_like(cap), np.log(cap), np.log(E)])
    (ln_a, c, neg_g), *_ = np.linalg.lstsq(X, np.log(m), rcond=None)
    a, g = float(np.exp(ln_a)), float(-neg_g)

    def pred(cap, E):
        return 1 - np.exp(-a * np.power(cap, c) / np.power(E, g))

    return {"a": a, "cap_exp": float(c), "g": g,
            "r2": float(_r2(hit, pred(cap, E))), "n": len(phase_rows)}


def fit_lanes(rows: list[dict]) -> dict:
    """Each phase fits its OWN linear step-time model (its swap lane differs: decode swaps are exposed,
    prefill swaps overlap the big dense matmul, so the effective per-swap time is not shared)."""
    # decode: step_s ~ c0 + c_attn*(batch*ctx) + t_swap_dec*swaps
    decode_rows = [row for row in rows if row["phase"] == "decode"]
    A = np.array([[1.0, row["batch"] * row["ctx"], row["swaps"]] for row in decode_rows])
    y = np.array([row["step_s"] for row in decode_rows])
    (c0, c_attn, t_swap_dec), *_ = np.linalg.lstsq(A, y, rcond=None)
    dec_r2 = _r2(y, A @ np.array([c0, c_attn, t_swap_dec]))

    # prefill: step_s ~ c0p + c_cmp*tokens + t_swap_pf*swaps  (own swap lane)
    prefill_rows = [row for row in rows if row["phase"] == "prefill" and row["E"] >= 20.0]
    Ap = np.array([[1.0, row["tokens"], row["swaps"]] for row in prefill_rows])
    yp = np.array([row["step_s"] for row in prefill_rows])
    (c0p, c_cmp, t_swap_pf), *_ = np.linalg.lstsq(Ap, yp, rcond=None)
    pf_r2 = _r2(yp, Ap @ np.array([c0p, c_cmp, t_swap_pf]))
    return {"t_swap_dec": float(t_swap_dec), "c0": float(c0), "c_attn": float(c_attn),
            "t_swap_pf": float(t_swap_pf), "c0p": float(c0p), "c_cmp": float(c_cmp),
            "decode_r2": float(dec_r2), "prefill_r2": float(pf_r2),
            "n_decode": len(decode_rows), "n_prefill": len(prefill_rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("expdir")
    parser.add_argument("--model", default="/root/models/qwen3-30b",
                    help="model dir (read for L + geometry so calib.json is self-contained)")
    args = parser.parse_args()
    geometry, L = read_geometry(args.model)        # read L (num layers) BEFORE load_steps needs it
    rows = load_steps(args.expdir, L)
    caps = sorted({row["cap"] for row in rows})
    print(f"[fit] {len(rows)} steady steps across caps {caps}")

    calib = {"L": L, "block": BLOCK, "geometry": geometry}
    print(f"[fit] geometry: {geometry}  (L={L})")
    for phase in ("prefill", "decode"):
        hit_fit = fit_hit(rows, phase)
        calib[f"hit_{phase}"] = hit_fit
        calib[f"E_{phase}"] = e_table(rows, phase)
        print(f"[fit] hit_{phase}: a={hit_fit['a']:.3f} cap_exp={hit_fit['cap_exp']:.3f} g={hit_fit['g']:.3f}  "
              f"R2={hit_fit['r2']:.3f}  (n={hit_fit['n']})")
    lanes = fit_lanes(rows)
    calib["lanes"] = lanes
    print(f"[fit] decode : t_swap={lanes['t_swap_dec']*1e6:.1f}us/swap  c0={lanes['c0']*1e3:.1f}ms  "
          f"c_attn={lanes['c_attn']*1e9:.2f}ns/(seq*tok)   R2={lanes['decode_r2']:.3f}")
    print(f"[fit] prefill: t_swap={lanes['t_swap_pf']*1e6:.1f}us/swap  c0p={lanes['c0p']*1e3:.1f}ms  "
          f"c_cmp={lanes['c_cmp']*1e6:.2f}us/tok   R2={lanes['prefill_r2']:.3f}")

    out_path = os.path.join(args.expdir, "calib.json")
    with open(out_path, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"[fit] wrote {out_path}")


if __name__ == "__main__":
    main()
