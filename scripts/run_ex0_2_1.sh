#!/usr/bin/env bash
set -euo pipefail
out="${1:?result directory}"
python="${2:?Python executable}"
workload="${3:?frozen workload}"
model="${4:?model checkpoint}"
configs="${5:?verified configuration directory}"
cd "$(dirname "$0")/.."
mkdir -p "$out"
exec 9>"$out/ex0.lock"
flock -n 9
trap 'rc=$?; printf "%s exit=%s\n" "$(date -Is)" "$rc" >> "$out/status.log"' EXIT
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
test -s "$out/reference.pt"
for i in 03 06 09; do
    id="ex0_$i"
    printf '%s check %s\n' "$(date -Is)" "$id" >> "$out/status.log"
    timeout -k 60s 96h "$python" -u scripts/ex0_quality.py --density --out "$out" --workload "$workload" \
        --model "$model" --config "$configs/$id.json" >>"$out/$id.log" 2>&1
    printf '%s done %s\n' "$(date -Is)" "$id" >> "$out/status.log"
done
