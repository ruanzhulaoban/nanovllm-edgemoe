"""Shared helpers for the pure-GPU offload benchmarks: percentile + a run summary that turns an
OffloadHarness.run_batch result into the metrics we report (TTFT avg/p90/p99, decode throughput)."""
import statistics


def percentile(values, q):
    """Linear-interpolation percentile (q in [0, 100]); nan on empty input."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = (q / 100.0) * (len(vals) - 1)
    lo = int(pos)
    frac = pos - lo
    return vals[-1] if lo + 1 >= len(vals) else vals[lo] + frac * (vals[lo + 1] - vals[lo])


def summarize(res):
    """Reduce a run_batch result to reportable scalars."""
    ttfts = list(res["ttft"].values())
    return {
        "num_blocks": res["num_blocks"],
        "swaps": res["swaps"],
        "disk_misses": res["disk_misses"],
        "coverage": res.get("coverage"),
        "makespan": res["makespan"],
        "prefill_s": res["prefill_s"],
        "decode_s": res["decode_s"],
        "ttft_avg": statistics.mean(ttfts) if ttfts else float("nan"),
        "ttft_p90": percentile(ttfts, 90),
        "ttft_p99": percentile(ttfts, 99),
        "decode_tp": res["decode_tp"],       # decode-phase tokens/s (isolates decode)
        "e2e_tp": res["e2e_tp"],             # end-to-end tokens/s (total gen / makespan)
    }


def make_prompt(ctx, period=50000, seed=0):
    """A ctx-length synthetic prompt; `period` controls token diversity (expert coverage)."""
    return [100 + ((seed + i) % period) for i in range(ctx)]
