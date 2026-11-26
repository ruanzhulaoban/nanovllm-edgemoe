# Instella serving 运行流程与阶段开销

## 范围和结论

2026-09-21 对 Nsight Systems 2026.5.1 smoke 原始材料与当前源码进行本地只读分析，未重新运行 GPU 实验。数据来源见 [smoke 报告](2026-09-15_nsight_instella_serving_smoke.md) 和 [CSV/SQLite 信息核验](2026-09-21_nsight_instella_csv_sqlite_information_audit.md)。本文件新增同步边界重建，不修改既有原始数据。

用例为 cap20、540 个专家槽位、每层 quota20、175 个 KV 块、两条 8928/10081 token 输入、各生成 8 token；topk、无预取、非 unified、exclusive scheduler、batch_miss=False。以下只解释此用例，不把小规模数据视作原始 48×256 sweep 的性能分布。

主要观察：正式运行先做 4 步 prefill，再做 7 步 batch=2 的 decode。Prefill 有大量专家权重传输与计算；decode 计算规模变小，但仍有权重传输、大量 kernel 提交和显著的无已记录 GPU 活动间隙。间隙原因尚未被精确归因。

## 从启动到结束

1. **初始化。** 导入依赖、建立 CUDA 环境，读取已存在的 FP8 专家缓存到 CPU 页锁定内存，将 attention、router、共享专家等常驻权重放到 GPU，分配 BF16 专家槽位、FP8 staging buffers 与 KV 池。capture.log 确认本次加载已有缓存，没有重新构建全模型 FP8 缓存。主要成本是读取、CPU 内存分配/拷贝/页锁定、常驻权重 H2D 和设备初始化；全 trace 的 cudaHostAlloc 累计 8.204 秒，正式运行前后不能混算。
2. **暖机。** 第一条 prompt 的前 256 token，生成 4 token。执行真实模型路径，触发首次使用的库/kernel 初始化或缓存加载，并填充部分专家缓存。没有证据可以把暖机中的全部延迟都认定为 JIT。之后清除 KV 前缀缓存；该操作不清空专家权重缓存。
3. **Prefill。** 为请求分配 KV 空间，计算长输入的 hidden states，并将每层 K/V 写入 GPU KV cache。每步最多 8192 token：8928=8192+736，10081=8192+1889，所以共 4 步。完成一条请求的 prefill 才保留其首个输出 token；不完整 chunk 不产出 token。
4. **Decode。** 两条请求各以最新 token 作为新输入；attention 读取历史 KV，追加当前 token 的 KV，再生成下一 token。无需把整条 prompt 重新通过网络，但每个新 token 仍需经过全部层。两条请求都已有首 token，因此再执行 7 步，每步各产出 1 token。
5. **结束。** 更新完成状态并释放请求 KV，写出输出/日志；随后 Nsight 收集、导出报告。导出耗时不属于正式 serving makespan。

## 每一个 serving step 内部

```text
CPU 调度与 KV 块管理
  → 准备 input_ids、positions、block tables 等输入
  → embedding
  → 27 层：attention + dense/MoE 前馈
  → 最终 norm、lm_head、argmax，输出 token 回 CPU
  → 更新请求、释放完成请求的 KV、现有 step 末设备同步
```

Instella 第 0 层是 dense，第 1–26 层是 MoE。每层执行 attention 的 Q/K/V 投影、位置变换、KV 写入/读取与 FlashAttention，以及输出投影等。当前 MLA 实现把 K/V 展开存储为逐头 KV，不是压缩 latent KV；长上下文下其内存容量和读取流量都不可忽略。

MoE 中每个 token 从 64 个路由专家选择 6 个，另有共享专家计算。当前路径先统计路由并回读 CPU，排序/聚合各专家的 token；检查专家缓存，先算命中的专家，再逐个处理缺失专家。缺失路径为：

```text
CPU RAM 中的 FP8 权重
  → H2D 到对应 swap stream 的 FP8 staging buffer
  → 反量化到 GPU BF16 专家槽位
  → compute stream 等待该层传输流
  → 专家 MLP：GEMM、激活、GEMM
  → 按路由权重汇总回 token 输出
```

batch_miss=False，因此没有启用批量 miss 合并；prefetch=False，因此没有启用下一层专家预取。源码中仍有异步 stream，是否真正重叠要由 trace 判断。disk_misses=0 表示正式运行的专家读取命中 CPU RAM，不代表没有 CPU→GPU 传输。

主要成本由六部分组成：模型计算；KV 读写；专家权重 H2D；反量化；排序/gather/scatter 等路由辅助操作；CPU 缓存管理、GPU→CPU 路由计数回读、kernel/API 提交和同步。计算与拷贝可重叠，CPU API 与 GPU 也可重叠，不能简单相加。

## 正式运行的日志统计（直接测量）

| 指标 | Prefill | Decode |
|---|---:|---:|
| 步数 | 4 | 7 |
| 每步 batch | 1 | 2 |
| 处理的新 token 行数 | 19,009 | 14 |
| phase wall time | 3.232914510 s | 0.838251918 s |
| 占 makespan | 79.40% | 20.59% |
| 专家换入次数 | 4,341 | 593 |
| needed expert 总数（跨步跨层累计） | 6,345 | 1,902 |
| hit 总数 | 2,004 | 1,309 |
| hit / needed | 31.58% | 68.82% |

makespan=4.071799762 秒；phase 之外差额约 0.633334 ms。Prefill 单步通常覆盖接近全层专家集合，缺失加载很多；decode 每步每层覆盖的专家少，但单个专家接收到的 token 也少，权重加载和调用成本更难被大量计算摊薄。

## 同步边界重建的 GPU 阶段统计（推断窗口）

**方法与误差。** SQLite 没有原生 step/phase 标签。根据源码，在 17 次 cudaDeviceSynchronize 中取最后 12 次：第一条是正式 run 起始同步，后 11 条对应每步末同步。以相邻调用的 end 作为窗口边界，再用 serving.json 的 phase 和 step_s 核对。每窗口比 step_s 长约 62–852 µs；窗口总长 4.073555173 秒，比 makespan 多 1.755411 ms（约 0.043%），包含步骤间工作与边界误差。没有 kernel/memcpy 跨越两个 phase 的边界。这是经过日志核验的近似重建，不是已采集的精确语义标记。

trace 时间坐标（ns）：prefill `[29811005985,33045839569)`，decode `[33045839569,33884561158)`。

| 指标 | 推断 Prefill 窗口 | 推断 Decode 窗口 |
|---|---:|---:|
| 窗口 wall time | 3234.833584 ms | 838.721589 ms |
| kernel 次数 | 78,457 | 34,299 |
| kernel 各次持续时间之和 | 1319.140068 ms | 153.006999 ms |
| kernel 时间区间并集 | 1311.611463 ms | 153.006999 ms |
| H2D payload（约，十进制 GB） | 37.553 | 5.130 |
| H2D 累计持续时间（约） | 1525.960 ms | 208.285 ms |
| 全部 memcpy 时间区间并集 | 1526.493792 ms | 209.393923 ms |
| 反量化 kernel 累计时间（约，已包含于 kernel） | 82.774 ms | 9.212 ms |
| kernel 与 memcpy 重叠 | 153.164642 ms | 0 ms |
| kernel / memcpy / memset 区间总并集 | 2687.708959 ms | 362.400922 ms |
| 无上述 GPU 活动记录的间隙 | 547.124625 ms | 476.320667 ms |

Prefill 有 4489 次 memset（累计 3.825824 ms），已纳入总活动区间并集；decode 没有 memset。反量化已经属于 kernel，不能重复计入。

底层工作量还与上层日志交叉吻合：prefill 13,023 次反量化 = 4,341 次专家换入 × 3；decode 1,779 次反量化 = 593 次专家换入 × 3。三次对应每个专家的 gate、up、down 三份矩阵，增强了这次阶段重建的可信度。

CPU 侧也有明显提交工作：推断 decode 窗口内 cudaLaunchKernel 30,248 次，调用时间累计约 150.059 ms；其余 launch API 另有调用。CPU 调用和 GPU 执行会重叠，该值不是可直接添加的独占开销。

**解释界限：** decode 的约 56.8% 窗口时间无已记录 kernel/memcpy/memset，且观察到的计算与拷贝没有重叠。这说明需要检查 CPU 提交、路由回读和串行等待链；但缺少 CPU 栈/调度采样，无法把所有间隙定量归因为 Python 或某个同步点。这也不是整张 GPU 的硬件空闲率。

## 与 cap 扫描的关系

当前代码让专家驻留空间与 KV 空间竞争 GPU 显存。增加 cap 可以减少专家 miss、H2D 与反量化；相同显存预算下，较少 KV 又会降低同时运行请求数，增加 decode 步数，必要时抢占并重新 prefill。长上下文的 KV 占用使这一代价更明显。

U 型的待检验解释是这两类变化共同作用。当前单个 cap20 smoke 能展示执行路径和候选开销，尚不能量化原始 cap2/20/32 各项因果贡献，也不覆盖 cap8 连续慢段。
