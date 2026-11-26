# Instella Nsight CSV / SQLite 可提取信息核验

## 数据来源与边界

2026-09-21 对已归档的 Nsight Systems 2026.5.1 结果进行本地只读 SQL / CSV 分析；没有重新运行 GPU 实验，也没有修改 serving 源码。

来源：[smoke 报告](2026-09-15_nsight_instella_serving_smoke.md)；原始数据目录 `artifacts/2026-09-15_nsight_instella_smoke_2026_5/`，包括 `instella_smoke.sqlite`、四种统计 CSV、`serving.json` 和 `validation.json`。

**以下统计默认覆盖整个 trace，包含初始化、暖机及正式请求，不是正式 serving 的阶段统计。** 不能将它们除以正式请求 makespan 4.071800 秒得到阶段占比，也不能据此解释原始 48×256 工作负载的 U 型原因。

## CSV 已有的汇总

| 类型 | 可读取字段 | 此次实例 |
|---|---|---|
| CUDA API | API 名称、调用次数、CPU 调用累计耗时、均值、中位数、最小/最大值、标准差 | cudaHostAlloc 142 次，累计 8.204366250 秒，占表内累计 API 耗时 75.9% |
| GPU kernel | 完整 kernel 名、次数、累计执行时间及分布统计 | 144,247 次；各次执行区间长度累计 1.594137896 秒 |
| GPU memcpy 时间 | 方向、次数、累计时间及分布 | H2D 20,268 次，累计 2.864163389 秒 |
| GPU memcpy 大小 | 方向、次数、总字节数及分布 | H2D 60,065,832,128 bytes；D2D 24,745,344 bytes；D2H 206,096 bytes |

CSV 的 Time (%) 分母是各自表中的累计时间，不是端到端 wall time。多流累计时间可重叠，CPU API 时间也不能直接加到 GPU 时间上。

按 kernel 名称匹配的互斥粗分类（dequant 优先，其次 flash，其次 gemm/cutlass，其余 other）：

| 名称分类 | 次数 | 累计执行时间 ms |
|---|---:|---:|
| gemm 或 cutlass | 18,653 | 760.358709 |
| flash | 675 | 187.068900 |
| dequant | 19,812 | 121.754515 |
| 其他 | 105,107 | 524.955772 |

这是名称分类，不是完整模型算子语义：gemm 不一定属于 MoE，flash 不包含 attention 的全部前后处理，other 也不代表无效工作。

## SQLite 增加的执行细节

### 操作身份、提交和执行

- 144,247 条 kernel 与 22,415 条 memcpy 全部能关联到发起它的 runtime API，匹配率 100%；当前数据的进程与 correlationId 联合键在 runtime 中无重复。
- 可获得逐次操作的 start/end、进程/线程、device/context/stream、kernel 名、grid/block、寄存器与 shared memory 配置，以及 memcpy 的方向和 bytes。
- 可以计算逐次持续时间、任意分位数、异常长操作、提交到执行的时间关系；`gpu.start - api.end` 允许为负，不能裁成零后称作精确排队时间。
- 目前无 Python 栈，runtime 的 callchainId 全 NULL，无法直接把 kernel 还原到 Python 调用点。

此库可用的关联查询（GlobalId 位编码按本次导出核验，不应无条件推广到所有导出版本）：

```sql
SELECT k.start, k.end, k.streamId,
       kn.value AS kernel, an.value AS api,
       r.start AS api_start, r.end AS api_end,
       k.start - r.end AS gpu_start_minus_api_end_ns
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
  ON k.correlationId = r.correlationId
 AND k.globalPid = (r.globalTid & -16777216)
JOIN StringIds kn ON kn.id = k.demangledName
JOIN StringIds an ON an.id = r.nameId
ORDER BY k.start;
```

### 传输形态与执行路径

- 19,812 次 H2D 的大小均为 2,883,584 bytes（2.75 MiB），这些拷贝累计耗时 2.320334 秒。
- `_dequant_lut_kernel` 同样有 19,812 次，分布在 stream 13/17/21/25 上，累计 121.754515 ms；主 kernel stream 7 的全部 kernel 累计 1,472.379889 ms。
- 结合 `expert_cache.py::_load_weights` 的 FP8 分支，可确认代码采用 FP8 传输后反量化到 BF16 槽位的路径；trace 同时存在 BF16 GEMM。不能把 FP8 配置等同于所有 GEMM 都使用 FP8 运算。
- 次数相等和大小模式本身不能给每次拷贝指定 layer/expert 身份，仍需语义标签或进一步经过验证的序列关联。
- 全体 H2D 的 `sum(bytes)/sum(duration)` 为 20.971510 GB/s（十进制）；这是事件持续时间加权的传输速率，不是整个 serving 吞吐或链路峰值。

### 多流重叠与间隙

方法：分别将 kernel、memcpy 的 `[start,end)` 区间排序、合并求并集，再求两类并集的交集；额外纳入 memset 后计算所有已记录 GPU 活动的并集。此库的这些活动在同一个 GPU 上。

| 指标 | 秒 |
|---|---:|
| kernel 各次耗时之和 | 1.594137896 |
| 至少一个 kernel 在执行的区间并集 | 1.586609291 |
| 至少一个 memcpy 在执行的区间并集 | 2.866431310 |
| kernel 与 memcpy 同时存在的时间 | 0.153406786 |
| kernel / memcpy / memset 任一种存在的区间并集 | 4.302454671 |
| 第一条至最后一条上述活动的时间跨度 | 7.767311568 |
| 该跨度内没有上述活动记录的时间 | 3.464856897 |

第一条活动在 trace 26.117103830 秒，最后一条在 33.884415398 秒；其中最大无上述活动记录的间隙为 1.126854266 秒（27.290644579–28.417498845 秒）。这些区间包含初始化/暖机，不能称为正式 serving 的 GPU 空闲率，也不能仅凭间隙认定 Python、JIT、磁盘或硬件节流。其他进程未被捕获的设备活动也不由这些表反映。

### 同步关系及其限制

- 同步表有 8,262 行；6,681 条 event sync / stream wait 记录可通过进程、context、eventId、eventSyncId 关联 event record，从而了解等待哪个 event 及其所属 stream。
- **6,733 条 CUDA_EVENT 的 timestamp 全为 0**：本次没有可用的设备端 event 完成时间，不能由此精确恢复 event 完成时刻或关键路径停顿量。
- runtime 中 cudaDeviceSynchronize 17 次，CPU API 耗时合计 0.717 ms；cudaStreamSynchronize 1,564 次，合计 12.930 ms；cudaStreamWaitEvent 6,604 次，合计 17.352 ms。它们不等于 GPU 被阻塞总时间。

## step / phase / layer 能否还原

NVTX 的 105 行仅含 1 个 CCCL domain 和 104 个 cub::DeviceRadixSort 标记，没有 serving、step、phase、layer、expert 或 request 标签；主进程还存在 NVTX 可能未完整采集的告警。

`serving.json` 单独保存了 11 步的 phase、batch、tokens、step_s、swaps、needed、hits、KV 和队列状态，可用来解释调度工作量。但没有每步绝对时间，不能仅按累计 step_s 直接切分 SQLite：步骤之间仍有 Python 循环工作。

可用其 measured_start_unix_s 与 SQLite 会话起点粗略定位正式执行；进一步结合源码中每步一次的 cudaDeviceSynchronize 与最后 12 次同步序列，推断起始边界及 11 个步骤。这必须标为“重建边界”并做持续时间核对，不能当作已经采集到的精确语义标记；各层、专家和请求身份仍不能直接还原。

## 当前仍不能回答的问题

- GPU 间隙时 Python 具体执行什么、线程是否被抢占：没有 CPU sampling、context switches 或 Python 栈。
- 每层/专家/请求的完整耗时，某次 miss 的具体原因：缺少语义身份和缓存/调度事件。
- 实际 SM/Tensor Core 利用率、DRAM/L2 吞吐、cache hit 或 warp stall：当前为活动 trace 和启动配置，没有所需硬件计数器。
- profiler 额外开销：没有无追踪的配对测量；库内 overhead 表不是整个追踪扰动的充分计量。
- U 型曲线或 cap8 慢段的原因：只有 cap20 的小规模 smoke，缺少原工作负载各 cap 的代表性窗口。

因此当前已能实现 kernel/传输热点、逐次执行时间线、API→GPU 关联和重叠分析。下一步最有价值的补充是少量 step/phase/layer 语义标记与明确的正式采集边界，再进行受控窗口比较。
