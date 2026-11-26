# 2026-09-15：远端 LongBench / DeepSeek 实验池准备

## 状态

已在远端生成 `/root/data/longbench_pool.json` 和 `/root/data/longbench_pool_ds.json`，各 200 条。可用于 `docs/small_model_sweeps.md` 第 2 节验证。构建过程使用仓库原始 `scripts/build_pools.py longbench`，未修改脚本。

前 48 条 prompt 平均长度为 **4160.25**，按 `ceil((prompt_len + gen_len) / 256)` 累计需求为 **812 块**，与文档吻合。原始历史池不在仓库，因此不能用历史文件 hash 验证字节一致性。

## 固定来源

- 数据：[官方 zai-org/LongBench，revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)。原 `THUDM/LongBench` 路径会跳转到该组织。
- Tokenizer：[官方 Qwen/Qwen3-30B-A3B，revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39)。仅下载 `tokenizer.json`，没有下载 Qwen 权重。
- DeepSeek 取模词表大小 **102400**，来自[官方模型 config.json](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json)。此处取模是遵循实验文档的负载构造方式，不表示对文本语义重新分词。
- 文件由远端直接访问 `hf-mirror.com` 对应固定 revision 下载。LongBench `data.zip` 的 SHA256 已与响应 `x-linked-etag` 校验一致。

## 可复用步骤

远端 Python 为 `/root/nvmm-env/bin/python`，本次 `tokenizers==0.22.2`。

```bash
mkdir -p /root/data/longbench /root/models/qwen3-30b
curl -fL --retry 3 https://hf-mirror.com/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip -o /root/data/longbench/data.zip
curl -fL --retry 3 https://hf-mirror.com/Qwen/Qwen3-30B-A3B/resolve/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/tokenizer.json -o /root/models/qwen3-30b/tokenizer.json
/root/nvmm-env/bin/python -m zipfile -e /root/data/longbench/data.zip /root/data/longbench
cd /root/nano-vllm
/root/nvmm-env/bin/python scripts/build_pools.py longbench
/root/nvmm-env/bin/python - <<'PY'
import json
pool = json.load(open('/root/data/longbench_pool.json'))
out = {
    'prompts': [[token_id % 102400 for token_id in row] for row in pool['prompts']],
    'gen_lengths': pool['gen_lengths'],
}
with open('/root/data/longbench_pool_ds.json', 'w') as f:
    json.dump(out, f)
PY
```

脚本排除 `*_e.jsonl`，读取 4750 条，按固定随机种子 0 打乱；用 Qwen tokenizer 编码 `context + "\n\n" + input`，保留长度 2048–6144 的前 200 条；生成长度取最长答案的 token 数，至少为 1。

## 统计

| 指标 | 前 48 条（此次实验输入） | 全部 200 条 |
|---|---:|---:|
| Prompt 最小 / 最大 | 2059 / 5986 | 2054 / 6094 |
| Prompt 中位数 | 4285.5 | 4162.5 |
| Prompt 均值 | 4160.25 | 4125.525 |
| Gen 中位数 | 12 | 11.5 |
| Gen 均值 | 37.7291667 | 47.515 |
| Gen 最大值 | 379 | 922 |
| Gen token 合计 | 1811 | 9503 |
| 需求块数（block=256） | 812 | 3361 |

文档的 `gen=48(数据集原长)` 对应全池均值四舍五入；前 48 条实际平均输出约 37.73。`bench_serving.py --pool` 使用各请求原始 `gen_lengths`，不会采用 `--gen` 覆盖它。

## 文件 SHA256

| 远端文件 | 字节数 | SHA256 |
|---|---:|---|
| `/root/data/longbench/data.zip` | 113932529 | `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64` |
| `/root/models/qwen3-30b/tokenizer.json` | 11422654 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `/root/data/longbench_pool.json` | 4911405 | `999bca627b8e23b23e0449e02fa2ea60c36b9ffdba5e66bc7435de9cce0d728c` |
| `/root/data/longbench_pool_ds.json` | 4809787 | `d3d1dc58b34c8ed9e271aff8f3567fcacad3f2e1813ec9e85ddfbbd63ffb4244` |
| `/root/nano-vllm/scripts/build_pools.py` | 4607 | `502f034ed160a1f301d450fa00889e5b46f11a12c3766a5c2495a77505ff330a` |

## 网络观察

Python urllib 请求 HF 镜像 API 返回 HTTP 403；curl 的文件 resolve 路径可正常下载并跳转 Xet CDN。LongBench 下载约 26 秒（平均约 4.2 MiB/s），tokenizer 约 4 秒，没有持续低速或 HTTP 429；无需为此次数据准备调整 VPN。
