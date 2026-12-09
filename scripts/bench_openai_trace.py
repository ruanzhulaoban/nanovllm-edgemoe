"""Replay an open-loop JSONL workload against a streaming completions endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen


def replay_request(url, model, row, origin, timeout, ignore_eos=False):
    arrival = origin + row["arrival_s"]
    started = time.monotonic()
    marks = []
    tokens = None
    finish_reason = None
    error = None
    payload = {
        "model": model, "prompt": row["prompt"], "max_tokens": row["max_tokens"],
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    request = Request(url, headers={"Content-Type": "application/json"}, data=json.dumps(payload).encode())
    try:
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                usage = event.get("usage")
                if usage:
                    tokens = usage.get("completion_tokens")
                for choice in event.get("choices", []):
                    if choice.get("text"):
                        marks.append(time.monotonic())
                    finish_reason = choice.get("finish_reason") or finish_reason
        if not marks or not finish_reason:
            raise ValueError("stream did not return content and a finish reason")
    except (OSError, ValueError) as exc:
        error = str(exc)
    return dict(id=row["id"], arrival_s=row["arrival_s"], dispatch_delay_s=started-arrival,
                finish_s=time.monotonic()-origin, first_chunk_s=marks[0]-arrival if marks else None,
                chunk_gaps_s=[b-a for a,b in zip(marks, marks[1:])],
                completion_tokens=tokens, finish_reason=finish_reason, error=error)


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)} if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--url", required=True, help="full streaming /v1/completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--ignore-eos", action="store_true", help="request vLLM fixed-length generation")
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or args.workers < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("expected a nonempty trace and positive workers and timeout")
    seen = set()
    for index, row in enumerate(rows):
        row.setdefault("id", str(index))
        if (not isinstance(row["id"], str) or row["id"] in seen
                or not isinstance(row["prompt"], str) or not row["prompt"]
                or type(row["max_tokens"]) is not int or row["max_tokens"] < 1
                or type(row["arrival_s"]) not in (float, int)
                or not math.isfinite(row["arrival_s"]) or row["arrival_s"] < 0):
            parser.error(f"invalid trace row {index + 1}")
        seen.add(row["id"])
    rows.sort(key=lambda row: row["arrival_s"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out.with_suffix(".requests.jsonl")
    from threading import Lock
    output_lock = Lock()
    with partial_path.open("w", encoding="utf-8", buffering=1) as partial, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def run(row):
            result = replay_request(args.url, args.model, row, origin, args.timeout, args.ignore_eos)
            with output_lock:
                partial.write(json.dumps(result) + "\n")
            return result

        origin = time.monotonic()
        jobs = []
        for row in rows:
            time.sleep(max(0, origin + row["arrival_s"] - time.monotonic()))
            jobs.append(pool.submit(run, row))
        results = [job.result() for job in jobs]
    success = [row for row in results if row["error"] is None]
    elapsed = max(row["finish_s"] for row in results)
    complete_usage = bool(success) and all(row["completion_tokens"] is not None for row in success)
    data = dict(requests=len(results), successful=len(success), failed=len(results)-len(success),
                model=args.model, trace=str(args.trace), workers=args.workers,
                duration_s=elapsed, dispatch_delay_s=percentiles(row["dispatch_delay_s"] for row in results),
                first_chunk_s=percentiles(row["first_chunk_s"] for row in success),
                inter_chunk_s=percentiles(gap for row in success for gap in row["chunk_gaps_s"]),
                output_tokens_s=sum(row["completion_tokens"] for row in success)/elapsed if complete_usage else None,
                results=results)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(args.out)
    return int(len(success) != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
