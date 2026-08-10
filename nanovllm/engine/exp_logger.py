"""Experiment logging for offload benchmarks.

Layout:
    experiments/<time>_<experiment_type>/     one big experiment (timestamped at launch)
        <run_label>/                           one run (e.g. prefill_heavy_R32_cap8)
            config.json                        the run's configuration
            metrics.json                       performance numbers (TTFT/DEC_tp/E2E/swaps/...)
            load.png                           KV-cache utilization vs demand over time

`ExperimentDir.new(experiment_type)` makes the top folder once; `.run(label)` returns a RunDir the
worker fills in with save_config / save_metrics / plot_load.  Every run auto-plots the load figure.
"""
from __future__ import annotations

import json
import os
import time

EXPERIMENTS_ROOT = "/root/nano-vllm/experiments"


def _stamp():
    # wall-clock label for the experiment folder: 2-digit year + MMDD_HHMM (no seconds).
    return time.strftime("%y%m%d_%H%M", time.localtime())


class RunDir:
    """One run's folder; holds its config, metrics, and figures."""

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def save_config(self, config: dict):
        with open(os.path.join(self.path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    def save_metrics(self, metrics: dict):
        # drop bulky per-request dicts / raw timeseries; keep scalars + summaries
        slim = {k: v for k, v in metrics.items()
                if k not in ("ttft", "completions", "load")}
        if isinstance(metrics.get("ttft"), dict):
            import statistics
            vals = list(metrics["ttft"].values())
            slim["ttft_avg"] = statistics.mean(vals) if vals else None
        with open(os.path.join(self.path, "metrics.json"), "w") as f:
            json.dump(slim, f, indent=2)

    def plot_load(self, load: dict, title: str = ""):
        """Plot KV-cache utilization (<=1) and demand utilization (can exceed 1) over time."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = load.get("t", [])
        if not t:
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, load["demand_util"], color="#c44", lw=1.6,
                label="demand KV util (all running+waiting, full budget)")
        ax.plot(t, load["kv_util"], color="#268", lw=1.6, label="KV util (in use)")
        ax.axhline(1.0, color="#888", ls="--", lw=0.8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("KV-cache utilization")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.path, "load.png"), dpi=110)
        plt.close(fig)

    def log(self, config: dict, metrics: dict, title: str = ""):
        """Convenience: save config + metrics + auto-plot the load figure in one call."""
        self.save_config(config)
        self.save_metrics(metrics)
        self.plot_load(metrics.get("load", {}), title=title or json.dumps(config))


class ExperimentDir:
    """The top-level <time>_<experiment_type> folder holding all runs of one experiment."""

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)

    @classmethod
    def new(cls, experiment_type: str):
        return cls(os.path.join(EXPERIMENTS_ROOT, f"{_stamp()}_{experiment_type}"))

    def run(self, label: str) -> RunDir:
        return RunDir(os.path.join(self.path, label))
