# Instella cap 性能差异：当前困惑与下一步实验

本文件记录 side conversation 的讨论要点，重点为 4k × 256 的 cap 2、4、8、12。以下区分观测事实与待验证解释，不将单次运行的最优点视为稳定结论。

## 1. 当前证据

| cap | 第一轮总用时（s） | 第二轮总用时（s） | 第一轮 decode steps | 第二轮 decode steps |
|---:|---:|---:|---:|---:|
| 2 | 337.10 | 349.74 | 765 | 765 |
| 4 | 346.67 | 398.62 | 765 | 765 |
| 8 | 376.26 | 346.91 | 1,020 | 838 |
| 12 | 378.40 | 378.32 | 1,020 | 1,020 |

- 两轮 prompt 不同，执行 seed 均为 0；短输入平均长度从 4,160.25 变为 4,039.94 token。GPU 均为 RTX 4090，但物理 UUID 不同，时钟未锁定，不能视为严格同条件重复测量。
- 第一轮 cap 2/4、8/12 的平均 batch 与步数成对相同，但 batch 分布不同。固定输出长度使步数呈现约 255 步的台阶；平均 batch 又近似等于 decode token 总数除以步数，因此两者不是独立证据。
- 第一轮 cap 8 最后 255 步平均 batch 仅 1.81，cap 12 对应为 8.22。相同平均 batch 掩盖了大 batch 与小尾部的分配差异。
- 专家需求 D 是每步、每层请求专家去重后跨步跨层求和；miss M = D − hit H。第一轮 cap 2→4，D 增加 29,785，H 增加 30,135，M 仅减少 350：命中收益几乎被新增需求抵消。
- 按实际 batch 分组后，cap 2/4 在 batch=18 时平均需求分别为 1,047.68/1,045.06，差约 0.25%。这支持分配方式影响需求的假设，但两组只有这个 batch 重叠，不能据此完成归因。
- 橙色条是计算流上的 miss 加载／就绪等待区间，并非纯 H2D 时间；满足 T = M × 平均每次 miss 测量耗时。第一轮 cap 8→12，M 减少 4.48%，单位代价却增加 5.02%，加载时间最终略升。

## 2. 主要困惑

1. **workload 分配能解释多少需求增长？** 大 batch 内可合并专家访问，把同样 token 分散到更多或更均衡的 batch，可能增加专家调用。但请求组合、生成阶段与实际路由也在变化，当前曲线不是固定 workload 下的受控 batch 实验。cap 2 的 batch=19 需求甚至低于 batch=18，说明不能用单一 batch 函数解释全部现象。
2. **第二轮 cap 8 为什么少了 182 步？** batch 从 12.00 增到 14.60，专家需求从 840,186 降到 770,493，说明真实执行工作量改变了。输入重采样可能改变 KV 装入、抢占和尾部，但具体是哪几个请求、哪个容量边界触发变化尚未定位。
3. **第二轮 cap 4 为什么慢约 52 秒？** 步数相同、miss 只增加约 1.5%，但单位 miss 时间从 0.3375ms 增到 0.3673ms，miss 专家计算从 29.45s 增到 41.84s。仅靠需求数量解释不了，需要区分计算形状、主机提交、流重叠和环境波动。
4. **哪些排序可以复现？** 第一轮 cap 2 最快，第二轮 cap 8 最快，但第二轮 cap 8 仅比 cap 2 快约 0.81%。每点一次测量不足以确认稳定排序或估计置信度。

## 3. 下一步实验初步想法

### A. 先区分样本效应与运行波动

- 固定同一物理 GPU 和软件配置，旧、新两个 prompt 池分别跑 cap 2/4/8/12；每个条件先重复至少 3 次，交错／随机化顺序，记录温度、频率、功耗与其他负载。
- 同时报告总耗时与模块耗时，以及 steps、batch 分布、D/H/M；不要只比较最终时间或命中率。重复次数不足时不强行给出显著性结论。
- 优先判断 cap 4 的大幅退化是否复现，以及 cap 8 的 1,020→838 步是


## 4. 数据入口

- [第一轮报告](../experiments_docs/2026-09-24_instella_profile_comparison.md) · [第一轮 CSV](../experiments_docs/artifacts/2026-09-24_instella_profile_comparison/comparison.csv)
- [第二轮报告](../experiments_docs/2026-09-28_instella_profile_comparison_seed1.md) · [第二轮 CSV](../experiments_docs/artifacts/2026-09-28_instella_resample_seed1/comparison.csv) · [环境核对](../experiments_docs/artifacts/2026-09-28_instella_resample_seed1/environment_comparison.json)
- [Batch 与归一化专家需求图](../experiments_docs/artifacts/2026-10-13_instella_batch_expert_demand/batch_expert_demand_normalized.png) · [分组数据](../experiments_docs/artifacts/2026-10-13_instella_batch_expert_demand/batch_expert_demand_normalized.csv)

当前结论：差异包含真实的 workload／调度效应，也包含未解释的执行代价变化；不能统称为统计误差，也不能将单轮的成本分解直接视作完整因果解释。
