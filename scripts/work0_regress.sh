#!/bin/bash
set -euo pipefail
exec 9>run.lock
flock -n 9
trap 'rc=$?; echo "$(date -Is) exit=$rc" >>status' EXIT
export CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$PWD"
py=$HOME/projects/edge-moe/nanovllm-edgemoe-wsy/.venv-torch27/bin/python
model=$HOME/models/Qwen3-30B-A3B
sha256sum source.tar.gz run.sh "$model"/{config.json,tokenizer.json,model.safetensors.index.json} >keys.new
stat -c '%n %s %y' "$model"/*.safetensors >>keys.new
if test -f keys; then cmp keys.new keys;fi
mv keys.new keys
tar xzf source.tar.gz
for f in tests/test_expert_cache.py tests/test_qwen3_moe.py scripts/work0_arena.py scripts/work0_smoke.py; do
 id=$(basename "$f")
 if test -s "$id.ok" && sha256sum -c "$id.ok"; then continue; fi
 echo "$(date -Is) $id start" >>status
 timeout -k 60 96h "$py" -u "$f" >>"$id.log" 2>&1
 files=("$id.log")
 if [[ "$id" == work0_smoke.py ]]; then files+=(smoke.json); fi
 sha256sum "${files[@]}" >"$id.tmp"; mv "$id.tmp" "$id.ok"
 echo "$(date -Is) $id done" >>status
done
