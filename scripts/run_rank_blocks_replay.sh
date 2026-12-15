#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$HOME/data/edgemoe_v4_compression"
out="${1:?result directory required}"
python="${2:?Python executable required}"
mkdir -p "$out"
exec 9>"$out/replay.lock"
flock -n 9
trap 'rc=$?; printf "%s exit=%s\n" "$(date -Is)" "$rc" >> "$out/status.log"' EXIT
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
"$python" - "$root/wildchat_eval512/engine.json" "$out" <<'PY'
import json
import random
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
trace = json.loads(source.read_text())
indices = random.Random(20261209).sample(range(len(trace["prompts"])), 44)
for name, selected in (("eval", indices[:36]), ("calibration", indices[36:])):
    selected.sort(key=trace["arrival_offsets_s"].__getitem__)
    data = {field: [trace[field][i] for i in selected]
            for field in ("prompts", "arrival_offsets_s", "gen_lengths")}
    origin = min(data["arrival_offsets_s"])
    data["arrival_offsets_s"] = [round(t - origin, 8) for t in data["arrival_offsets_s"]]
    if name == "calibration":
        data["arrival_offsets_s"] = [0] * len(selected)
        data["gen_lengths"] = [min(length, 4) for length in data["gen_lengths"]]
    data["source_indices"] = selected
    (out / f"{name}.trace.json").write_text(json.dumps(data))
PY

replay() {
    local name="$1" limit="$2" trace="$3"
    shift 3
    if [[ -s "$out/$name.json" ]]; then return; fi
    printf '%s start %s\n' "$(date -Is)" "$name" >> "$out/status.log"
    timeout -k 30s "$limit" "$python" scripts/expert_compression_v4.py replay \
        --model "$HOME/models/Qwen3-30B-A3B" \
        --payload "$root/stage5_online/svd_40_50_60" \
        --workload "$out/$trace.trace.json" --out "$out/$name.json" \
        --compact --arena-cells 76 --cap 8 --max-seqs 16 --adaptive --chunked-prefill \
        --breakdown "$@" > "$out/$name.log" 2>&1
    printf '%s done %s\n' "$(date -Is)" "$name" >> "$out/status.log"
}

replay calibrated 30m calibration --rank-transfer incremental
threshold=$("$python" - "$out/calibrated.json" <<'PY'
import json
import sys

counts = json.load(open(sys.argv[1]))["rank_blocks"]["histogram"]
if not sum(counts):
    raise SystemExit("empty calibration histogram")
running = 0
for bucket, count in enumerate(counts):
    running += count
    if 2 * running >= sum(counts):
        print(max(bucket, 1) / 100)
        break
PY
)
printf '%s\n' "$threshold" > "$out/threshold.txt"
replay whole 4h eval --rank-transfer whole --rank-threshold "$threshold"
replay incremental 4h eval --rank-transfer incremental --rank-threshold "$threshold"
