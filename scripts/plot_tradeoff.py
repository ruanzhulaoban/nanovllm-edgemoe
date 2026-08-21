"""Plot the cap <-> KV <-> TTFT tradeoff surface from a bench_serving --out JSON.

Left panel: 3D surface of streaming-prefill TTFT over (cap, KV), with the top-k baseline drawn as a
translucent reference plane -- streaming dips BELOW top-k once cap clears its rolling-window floor, and
rises ABOVE it when cap is too small (streaming thrashes).  Right panel: 2D heatmap of streaming TTFT.

Usage:  python scripts/plot_tradeoff.py --in /tmp/surface.json --out /tmp/tradeoff.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def grid(records: "list[dict]", config: str, metric: str):
    """Return (caps, kvs, Z[kv, cap]) with NaN where a (cap, kv) point is missing."""
    rows = [r for r in records if r["config"] == config]
    caps = sorted({r["cap"] for r in rows})
    kvs = sorted({r["kv_gib"] for r in rows})
    Z = np.full((len(kvs), len(caps)), np.nan)
    for r in rows:
        Z[kvs.index(r["kv_gib"]), caps.index(r["cap"])] = r[metric]
    return np.array(caps, float), np.array(kvs, float), Z


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default="/tmp/surface.json")
    parser.add_argument("--out", default="/tmp/tradeoff.png")
    parser.add_argument("--metric", default="ttft_avg")
    args = parser.parse_args()

    records = json.load(open(args.inp))["records"]
    caps, kvs, Zs = grid(records, "streaming", "ttft_avg")     # TTFT (cap-driven)
    _, _, Zt = grid(records, "topk", "ttft_avg")
    _, _, Ze = grid(records, "streaming", "e2e_tp")            # throughput (KV-driven)
    CAP, KV = np.meshgrid(caps, kvs)

    fig = plt.figure(figsize=(16, 6.5))

    # -- LEFT: 3D TTFT surface, streaming vs top-k plane -> TTFT needs CAP (streaming floor) --
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax.plot_surface(CAP, KV, Zs, cmap="viridis_r", edgecolor="k", linewidth=0.3,
                           antialiased=True, alpha=0.95)
    if not np.all(np.isnan(Zt)):
        ax.plot_surface(CAP, KV, Zt, color="tomato", alpha=0.22, edgecolor="none")  # topk baseline
    ax.set_xlabel("cap (experts/layer)")
    ax.set_ylabel("KV pool (GiB)")
    ax.set_zlabel("TTFT (s)")
    ax.set_title("TTFT surface — wants CAP\nstreaming (color) vs top-k (red plane);"
                 " cap-floor cliff at 4->8")
    ax.view_init(elev=22, azim=-125)
    fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.1, label="TTFT (s)")

    # -- RIGHT: e2e throughput heatmap -> throughput wants KV --
    ax2 = fig.add_subplot(1, 2, 2)
    im = ax2.imshow(Ze, origin="lower", aspect="auto", cmap="magma",
                    extent=[caps.min(), caps.max(), kvs.min(), kvs.max()])
    for i, kv in enumerate(kvs):
        for j, cap in enumerate(caps):
            if not np.isnan(Ze[i, j]):
                ax2.text(cap, kv, f"{Ze[i, j]:.0f}", ha="center", va="center",
                         color="w", fontsize=9, fontweight="bold")
    ax2.set_xlabel("cap (experts/layer)")
    ax2.set_ylabel("KV pool (GiB)")
    ax2.set_title("e2e throughput (tok/s)\n(streaming; rises with BOTH cap and KV)")
    fig.colorbar(im, ax=ax2, label="e2e_tp (tok/s)")

    fig.suptitle("cap<->KV<->TTFT: TTFT gated by CAP (streaming floor, KV-independent); throughput rises "
                 "with BOTH -> under shared HBM (cap+KV=budget) the phase optima differ", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"caps={list(caps)}  kvs={list(kvs)}")
    print(f"streaming TTFT:\n{np.array2string(Zs, precision=2)}")
    print(f"topk TTFT:\n{np.array2string(Zt, precision=2)}")
    print(f"streaming e2e_tp:\n{np.array2string(Ze, precision=0)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
