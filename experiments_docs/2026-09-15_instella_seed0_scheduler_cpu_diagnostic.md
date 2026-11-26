# 2026-09-15 Instella seed-0：实际调度器 CPU 诊断

## 结论

在原表的全部 9 个 KV 容量下，使用已披露重建池运行仓库实际 `Scheduler`、`Sequence`、`BlockManager`，得到的 **decode 步数、prefill→decode 波数和最大 decode 并发均逐项精确匹配 `docs/small_model_sweeps.md` 的 fp8,seed-0 表**；平均并发按原表取整也全部一致。

这提供了比总需求块数相等更强的调度一致性证据：重建池的长度、顺序及前缀共享足以解释原表调度列。不过 CPU 模拟没有执行模型，**不能验证 makespan、prefill 秒数、decode 吞吐、专家命中率，也不能证明原池 token 内容的字节一致性**。

## 方法

- 输入：[已归档的重建池](artifacts/2026-09-15_instella_seed0_repro/longctx_is_pool_reconstructed_seed0.json.gz) 前 48 条，gen=256，所有请求同时到达。
- 保留实际仓库实现的分配、前缀 hash、抢占、重入和 postprocess；仅以轻量子类记录操作，不改调度决策。
- `max_num_batched_tokens=8192`，`max_num_seqs=1024`，block=256，exclusive 模式；关闭 switch_p2、cyclic，初始 prefix cache 为空，与 benchmark 的清缓存流程对应。
- partial prefill 不产生 token，完整 prefill 产生第一个 token；后续 postprocess 与引擎相同，`ignore_eos=True`，到 256 输出停止。
- 用两种 dummy 输出分别执行完整容量列表：所有请求固定输出 token 0；每个请求固定输出不同 token（请求索引+1）。**两组所有记录，包括逐次分配轨迹，完全一致**。
- 用模块加载器跳过 `nanovllm/__init__.py` 的 GPU 初始化；Config 仅用于类型标注，以相同属性的 `SimpleNamespace` 代替。实际执行的四个源文件与本地仓库 SHA256 一致，记录在 JSON 中。程序断言没有导入 torch。
- 远端使用 `nice -n 19`、单线程 BLAS 执行；无 GPU 操作。

## 原表容量逐项对照

下面三组“原表 / 模拟”均精确一致；平均并发给出模拟未取整值。

| cap | KV 块 | decode 步数：原表 / 模拟 | waves：原表 / 模拟 | 最大 B：原表 / 模拟 | 模拟平均 B | 原表平均 B |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 326 | 2040 / 2040 | 12 / 12 | 8 / 8 | 5.998529 | 6 |
| 4 | 307 | 2041 / 2041 | 15 / 15 | 8 / 8 | 5.996080 | 6 |
| 8 | 274 | 2436 / 2436 | 12 / 12 | 7 / 7 | 5.024220 | 5 |
| 12 | 241 | 2805 / 2805 | 21 / 21 | 5 / 5 | 4.362923 | 4 |
| 16 | 208 | 3315 / 3315 | 13 / 13 | 4 / 4 | 3.692308 | 4 |
| 20 | 175 | 3825 / 3825 | 15 / 15 | 4 / 4 | 3.199739 | 3 |
| 24 | 142 | 4897 / 4897 | 23 / 23 | 4 / 4 | 2.499081 | 2 |
| 28 | 109 | 6549 / 6549 | 27 / 27 | 2 / 2 | 1.868682 | 2 |
| 32 | 76 | 11696 / 11696 | 47 / 47 | 2 / 2 | 1.046341 | 1 |

`waves` 使用 `scripts/bench_common.py` 相同定义：相邻步骤由 prefill 转 decode 的次数，不是所有 prefill step 数。

## 当前自动容量 323 与原表 326

| 指标 | 原表容量 326 的模拟 | 当前容量 323 的模拟 |
|---|---:|---:|
| decode 步数 | 2040 | 2040 |
| waves | 12 | 12 |
| 最大 B | 8 | 8 |
| 平均 B | 5.998529 | 5.998039 |
| prefill 步数 | 99 | 102 |
| prefill 总调度 tokens，含重算 | 594011 | 612133 |
| 抢占次数 | 3 | 4 |
| decode 阶段输出 tokens | 12237 | 12236 |

323 块比 326 块多调度 18122 个 prefill tokens（约 3.05%），同时主要调度列不变。**这能解释一部分 prefill 工作量变化，不能把它直接换算为实际耗时差。** 每次抢占后重做 prefill 的最后一步也会产生输出，因此 decode 阶段输出 token 总数略少于无抢占时的 `48×255=12240`；两组最终仍各输出 `48×256=12288` tokens。

## 前缀共享与 dummy 输出的限制

重建池确实存在跨请求前缀共享：在 142 块及以上的这些配置，第 7 条请求首次入场可命中 43 个 prompt 块；109/76 块时该前缀未保留到可复用时刻。仅凭长度列表模拟且关闭 prefix cache，会丢失这一行为。本诊断使用实际 token ids 和实际 hash 实现，保留了它。

326/142/109/76 块的模拟各出现一次重入缓存前缀延伸到已生成 token 的情况。固定 dummy 会改变这些块的 hash；本次两种 dummy 策略结果完全相同，说明所检查输出策略没有改变调度。它们主要是在同一请求被抢占后复用自己的前缀，重复输出的确定性使重入缓存保持一致。该检查不能穷尽实际模型输出可能导致的跨请求前缀重合，也不覆盖实际推理和专家路由。

## 文件与重跑

- [CPU 模拟脚本](artifacts/2026-09-15_instella_seed0_repro/simulate_scheduler_cpu.py)
- [完整结果与分配轨迹](artifacts/2026-09-15_instella_seed0_repro/scheduler_cpu_simulation.json)
- 结果 JSON：147055 bytes，SHA256 `0093054425e42e0d9db2661c21dafc25d70abf7ed561add202b6fb75c0b27ff5`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 \
  /root/nvmm-env/bin/python \
  /root/data/exp/2026-09-15_instella_repro_setup/simulate_scheduler_cpu.py \
  --out /root/data/exp/2026-09-15_instella_repro_setup/scheduler_cpu_simulation.json
```

`--blocks` 可指定逗号分隔容量；默认是原表 9 个容量加当前 323 块。该诊断按固定 KV 块数模拟，不模拟 expert cap 对 GPU 显存可用量的测量过程。
