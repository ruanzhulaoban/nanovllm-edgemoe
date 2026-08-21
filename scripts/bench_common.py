"""Shared helpers for the pure-GPU offload benchmarks: percentile + a run summary that turns an
OffloadEngine.run_batch result into the metrics we report (TTFT avg/p90/p99, decode throughput)."""
import statistics


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 100]); nan on empty input."""
    sorted_values = sorted(v for v in values if v is not None)
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (q / 100.0) * (len(sorted_values) - 1)
    lower_index = int(position)
    fraction = position - lower_index
    return sorted_values[-1] if lower_index + 1 >= len(sorted_values) else \
        sorted_values[lower_index] + fraction * (sorted_values[lower_index + 1] - sorted_values[lower_index])


def summarize(result: dict) -> dict:
    """Reduce a run_batch result to reportable scalars."""
    ttft_values = list(result["ttft"].values())
    jct_values = list(result.get("jct", {}).values())
    steps = result.get("steps") or []
    waves = sum(1 for a, b in zip(steps, steps[1:])
                if a.get("phase") == "prefill" and b.get("phase") == "decode")  # prefill->decode switches
    return {
        "num_blocks": result["num_blocks"],
        "swaps": result["swaps"],
        "disk_misses": result["disk_misses"],
        "coverage": result.get("coverage"),
        "makespan": result["makespan"],
        "prefill_s": result["prefill_s"],
        "decode_s": result["decode_s"],
        "ttft_avg": statistics.mean(ttft_values) if ttft_values else float("nan"),
        "ttft_p90": percentile(ttft_values, 90),
        "ttft_p99": percentile(ttft_values, 99),
        "jct_avg": statistics.mean(jct_values) if jct_values else float("nan"),   # mean job completion time
        "jct_p99": percentile(jct_values, 99),
        "waves": waves,                          # prefill->decode phase switches (only if step_log=True)
        "decode_tp": result["decode_tp"],       # decode-phase tokens/s (isolates decode)
        "e2e_tp": result["e2e_tp"],             # end-to-end tokens/s (total gen / makespan)
    }


def make_prompt(ctx: int, period: int = 50000, seed: int = 0) -> list[int]:
    """A ctx-length synthetic prompt; `period` controls token diversity (expert coverage)."""
    return [100 + ((seed + i) % period) for i in range(ctx)]
