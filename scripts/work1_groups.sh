#!/bin/bash
set -euo pipefail
root=$HOME/data/work1_groups
cd "$root/code"
exec 9>"$root/lock"
flock -n 9
log=$root/status.log
trap 'rc=$?; echo "$(date -Is) exit=$rc" >>"$log"' EXIT
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=$HOME/projects/edge-moe/nanovllm-edgemoe-wsy/.venv-torch27/bin/python
model=$HOME/models/Qwen3-30B-A3B
work=$HOME/data/ex0.0/formal/workload.json
cfg=$HOME/data/ex0.0-5
ref=$HOME/data/ex0/reference.pt
echo "$(date -Is) checking" >>"$log"
sha256sum scripts/*.py scripts/work1_groups.sh "$work" "$ref" "$cfg"/ex0_0{3,6,9}.json "$model"/model.safetensors.index.json >"$root/new"
find "$model" -name '*.safetensors' -printf '%p %s %T@\n' | sort >>"$root/new"
if test -f "$root/manifest"; then cmp "$root/new" "$root/manifest"; fi
mv "$root/new" "$root/manifest"
for GROUP_CASE in absmax_128 rms_128 absmax_256 rms_256; do
    export GROUP_CASE
    out=$root/$GROUP_CASE
    cache=/data/$USER/work1_groups/zero_exact/$GROUP_CASE
    mkdir -p "$out" "$cache"
    ln -sfn "$ref" "$out/reference.pt"
    ln -sfn "$cache" "$out/tree_cache_density"
    for id in ex0_03 ex0_06 ex0_09; do
        echo "$(date -Is) $GROUP_CASE $id check" >>"$log"
        if test -f "$out/$id.replay.progress.json" && ! test -f "$out/$id.json"; then
            cp "$out/$id.replay.progress.json" "$out/$id.interrupted.$(date +%s)"
            echo "$(date -Is) restart replay" >>"$log"
        fi
        timeout -k 120 96h "$py" -u scripts/work1_groups.py --density --model "$model" --workload "$work" --out "$out" --config "$cfg/$id.json" >>"$out/$id.log" 2>&1
        "$py" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["fixed_prefix"]["positions"]==4570 and d["verified_config"]["scale_bytes"]>0' "$out/$id.json"
        echo "$(date -Is) $GROUP_CASE $id done" >>"$log"
    done
done
