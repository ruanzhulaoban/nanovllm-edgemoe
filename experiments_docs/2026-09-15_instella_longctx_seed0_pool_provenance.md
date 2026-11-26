# 2026-09-15 Instella 长上下文 seed-0 重建池溯源

## 结论与边界

为核验 `docs/small_model_sweeps.md` 第 3 节，构建名称明确含 `reconstructed` 的数据池。原 `longctx_is_pool.json`、原池 hash 和原始构建命令未找到，因此**无法确认重建池与历史池的 token 内容及顺序一致**。重建池前 48 条在 gen=48/256/512 下的需求分别为 2280/2320/2368 个 256-token 块，均与文档相应配置的总需求吻合。这是支持证据，不能替代原文件的内容校验。

其中 gen512 比 gen256 多 48 块，是 48 条请求每条增加 256 tokens、恰好多一个 block 的数学必然，并非额外的独立证据。

本文件记录数据构建；GPU 运行结果由主实验记录另行报告。

后续[实际调度器 CPU 诊断](2026-09-15_instella_seed0_scheduler_cpu_diagnostic.md)发现：重建池在原表全部 9 个 KV 容量下的 decode 步数、prefill 波数、最大并发精确匹配原表，平均并发取整也一致。这显著增强调度层面的一致性证据，但仍不能证明原池字节一致或 GPU 性能指标可复现。

## 原池查找范围

- 本地代码、文档和全部可见 git 历史；`git log --all -S'longctx_is_pool'` 只找到首次加入结果文档的提交 `26f2cfd`。
- `scripts/build_pools.py` 只实现 2048–6144 tokens 的 LongBench 池与 BurstGPT 池，没有长上下文构建入口。
- 远端 `/root/data`、`/root` 和 `/tmp` 深度 5 的文件名搜索，以及根目录脚本与 shell 历史。
- `scripts/bench_serving.py` 直接取池前 nreq 条，没有数据采样 seed 参数；文档中的 seed-0 不能仅靠 benchmark 参数恢复。

## 所有测试候选及选择过程

只测试下面三个明确窗口，之后停止窗口搜索。三次均沿用同一数据、tokenizer 和行打乱顺序；这是按观察到的约束选择的重建过程，并非独立于历史结果的盲测。

| 顺序 | 含端点长度窗口 | 前 48 均长 | 前 48 最短–最长 | gen256 块数 | 测试原因 |
|---|---|---:|---:|---:|---|
| 1 | 10240–14336 | 12170.667 | 10310–14175 | 2353 | 初始自然的 10–14 Ki token 窗口 |
| 2 | 10000–14000 | 11892.396 | 10006–13923 | 2301 | 检查“约 12k”的十进制解释 |
| 3，采用 | 8192–16384 | 11979.25 | 8502–15901 | 2320 | 围绕 12 Ki 放宽至 8–16 Ki，允许文档中的并发 8 |

第三候选的机制动机：原表 cap2 的 KV 池为 326 块，最大 decode 并发为 8；第一候选每条至少占 `ceil(10310/256)=41` 个 prompt 块，在不共享前缀的情况下，8 条至少需要 328 块，难以解释该并发。宽窗候选前 48 中最短 8 条共占 284 个 prompt 块。该检查仅说明窗口允许较高并发，不证明实际调度必然达到 8。

## 固定输入与构建算法

- LongBench：`zai-org/LongBench@5e628be450b7e67fb7ae6e201bd6d8f7056f7672`；已有 `data.zip` SHA256 为 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`。
- Qwen tokenizer：`Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`；已有 `tokenizer.json` SHA256 为 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`。
- 两个 hash 在构建脚本中强制校验；所有实际读取的非 `_e` JSONL 文件单独记录 hash。
- Instella 词表大小直接从远端 `/root/models/Instella-MoE-16B-A3B-DPO/config.json` 读取并记录该文件 hash。

步骤：按文件名排序读取非 `_e.jsonl` 文件，保持文件内行顺序，检查共 4750 行；用 `random.Random(0).shuffle` 打乱全部行；Qwen tokenizer 编码 `context + "\n\n" + input`；保留长度 8192–16384 的前 200 条；token id 对 Instella 词表大小取模；所有 `gen_lengths` 固定为 256。

取模沿用原文负载比较约定，不代表使用 Instella tokenizer 对文本重新分词。源记录的文件名、从 1 开始的行号、打乱后的索引和原记录 `_id` 均写入 manifest，便于逐条追踪。

## 重建统计

| 范围 | 条数 | Prompt 均长 | 中位数 | 最短–最长 | gen256 需求块数 |
|---|---:|---:|---:|---:|---:|
| benchmark 使用前 48 | 48 | 11979.25 | 11708.5 | 8502–15901 | 2320 |
| 全池 | 200 | 11885.805 | 11795.5 | 8198–16226 | 9585 |

前 48 prompt 总长度 575004 tokens；所有完整长度及三种 gen 的块数见 manifest。需求公式为 `sum(ceil((prompt_len + gen)/256))`，未扣除前缀共享，属于静态需求统计。

## 文件与复建

- 本地脚本：`experiments_docs/artifacts/2026-09-15_instella_seed0_repro/build_longctx_pool.py`。
- 远端脚本：`/root/data/exp/2026-09-15_instella_repro_setup/build_longctx_pool.py`。
- 远端池：`/root/data/longctx_is_pool_reconstructed_seed0.json`。
- 远端 manifest：`/root/data/exp/2026-09-15_instella_repro_setup/pool_manifest.json`。
- 本地 manifest 副本：`experiments_docs/artifacts/2026-09-15_instella_seed0_repro/pool_manifest.json`。

构建成功，实际 `vocab_size=128896`，运行时 Python 3.12.3、tokenizers 0.22.2；manifest 已通过 rsync 拉回并校验 hash。

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| 重建池 | 13856114 | `33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c` |
| manifest | 63013 | `0702cd75096a89c95a02c358f0947dacdf540e749c1d68e21a1cea5da8bd8eff` |
| 构建脚本 | 5798 | `79c339c4f44e7969d61ebedc4b7e91876c0a3be352fc63c064709f2c84048bd5` |
| Instella config.json | 1693 | `d5e1f9f410a835a86a61648a0f246f656181b2724ea97826f40b63f261c9c62b` |

池内容另存为[本地 gzip 快照](artifacts/2026-09-15_instella_seed0_repro/longctx_is_pool_reconstructed_seed0.json.gz)：远端通过 `gzip -n -c` 压缩后用 rsync 拉回，未改动原池或 manifest。压缩文件大小 3,627,564 bytes，SHA256 为 `254799cae55b6037bbfe8ea5e7f13939a0492be11982b58479b75c9c4f120691`。已在本地解压验证得到 13,856,114 bytes，SHA256 为 `33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c`，与原重建池一致。

脚本通过 rsync 上传，CPU 构建命令：

```bash
/root/nvmm-env/bin/python /root/data/exp/2026-09-15_instella_repro_setup/build_longctx_pool.py
```

重新执行会覆盖明确命名的重建池与 manifest；manifest 时间戳会变化，池内容在固定输入与运行时下应保持一致。
