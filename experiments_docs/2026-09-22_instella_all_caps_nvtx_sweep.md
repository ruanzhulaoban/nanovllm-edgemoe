# Instella seed-0 全 cap NVTX sweep：实验结果与本地归档

## 完成结果与本地归档（2026-09-23）

**9/9 点已完成并同步至本地。** 远端于 2026-09-23 01:17:30（北京时间）结束，整轮用时 **1 小时 49 分 56 秒**，最终退出码 0。每点运行、SQLite 导出、CSV 生成和分析均退出 0；本地复核九点 runner/collector/SQLite 检查均通过，输出均为 48×256，decode 步数均匹配参考表，未录制 CUDA 活动。

完整材料位于 [本地 artifacts 目录](artifacts/2026-09-22_instella_all_caps_nvtx/)，约 2.08 GiB，包括逐点 Markdown／CSV／JSON／JSONL、SQLite、Nsight 和运行日志。下载时排除了空的临时目录。

| cap／详细报告 | KV blocks | makespan(s) | decode steps | decode misses | hit rate |
|---|---:|---:|---:|---:|---:|
| [cap=2](artifacts/2026-09-22_instella_all_caps_nvtx/cap2/analysis/report.md) | 326 | 717.481 | 2040 | 1,172,133 | 5.5661% |
| [cap=4](artifacts/2026-09-22_instella_all_caps_nvtx/cap4/analysis/report.md) | 307 | 663.151 | 2041 | 1,120,430 | 11.1738% |
| [cap=8](artifacts/2026-09-22_instella_all_caps_nvtx/cap8/analysis/report.md) | 274 | 646.627 | 2436 | 990,746 | 24.5300% |
| [cap=12](artifacts/2026-09-22_instella_all_caps_nvtx/cap12/analysis/report.md) | 241 | 628.193 | 2805 | 833,431 | 39.8922% |
| [cap=16](artifacts/2026-09-22_instella_all_caps_nvtx/cap16/analysis/report.md) | 208 | 582.585 | 3315 | 600,365 | 59.0830% |
| [cap=20](artifacts/2026-09-22_instella_all_caps_nvtx/cap20/analysis/report.md) | 175 | 548.526 | 3825 | 414,229 | 72.5629% |
| [cap=24](artifacts/2026-09-22_instella_all_caps_nvtx/cap24/analysis/report.md) | 142 | 593.549 | 4897 | 326,435 | 80.2759% |
| [cap=28](artifacts/2026-09-22_instella_all_caps_nvtx/cap28/analysis/report.md) | 109 | 662.014 | 6549 | 231,722 | 86.5614% |
| [cap=32](artifacts/2026-09-22_instella_all_caps_nvtx/cap32/analysis/report.md) | 76 | 913.741 | 11696 | 162,199 | 91.4460% |

本轮最低 makespan 为 cap=20（548.526 秒）。各点是单次测量；前次发现的跨运行输出／专家计数波动仍然适用，完成性与内部计数核对通过不代表数值确定性或与原表严格相等。

每个 `capN/analysis/` 下均有 `report.md`、`decode_modules.csv`、`decode_misses.csv`、`analysis_validation.json`；`capN/` 下保存完整输出及聚合／逐步数据。根目录保存对应的 `capN.sqlite`、`capN_trace.nsys-rep` 和日志。

[最终状态](artifacts/2026-09-22_instella_all_caps_nvtx/status.md) · [传输 SHA256 校验](artifacts/2026-09-22_instella_all_caps_nvtx/download_verification.json)

以下为保留的历史启动和预计时间记录。

## 00:26 进度与预计完成时间更新（2026-09-23，UTC+8）

已完成 cap=2、4、8、12、16，五点的运行、导出、分析均退出 0，decode 步数均匹配参考表。cap=20 于 00:26:12 启动，之后依次为 24、28、32；驱动 PID 6675 仍在运行。

前五点总流程耗时 58 分 38 秒；makespan 分别为 717.481、663.151、646.627、628.193、582.585 秒。最近两点相对历史 serving 约为 1.04–1.06 倍；剩余四点历史 serving 合计约 39.78 分钟，外推加加载、导出和高 cap 更多步骤的采集成本，中心预计还需约 50 分钟。

**更新预计完成时间：9 月 23 日 01:15–01:20 左右；保守范围 01:10–01:30（北京时间），即从本次检查起约 45–65 分钟。** 高 cap 特别是 cap32 的 11,696 个 decode step 尚未实测，保留这部分不确定性；此估计包含报告导出，不表示所有点已完成。

## 启动状态

2026-09-22 23:27:34（UTC+8）已在远端启动，后台驱动 PID **6675**。启动检查时 cap=2 的 Python GPU 进程 PID 为 6697，已建立 CUDA 上下文。此文件是启动快照，尚未表示实验完成；后台会自行运行全部 9 点。

- 预计总用时：约 **1 小时 45 分钟至 2 小时 15 分钟**。
- 预计完成：**2026-09-23 01:15–01:45（北京时间，约）**；中心估计约 01:20。
- 依据：历史 9 点 serving 合计 5587.668 秒（93.13 分钟）；本轮 cap=2 的 725.367 秒相对历史 665.599 秒约为 1.0898 倍，外推 serving 101.49 分钟；再加模型加载、暖机、退出、SQLite 导出和分析，中心约 110 分钟。高 cap 步数更多，因此给区间而非精确承诺。这不是 profiler 开销的测量结论。

## 执行配置

同一独立 profile 源码目录 `/root/nano-vllm-profile`，每点独立进程，按下表顺序串行运行。cap=2 也重新运行，不复用上一轮结果。

| cap | KV blocks | 参考 decode steps |
|---:|---:|---:|
| 2 | 326 | 2040 |
| 4 | 307 | 2041 |
| 8 | 274 | 2436 |
| 12 | 241 | 2805 |
| 16 | 208 | 3315 |
| 20 | 175 | 3825 |
| 24 | 142 | 4897 |
| 28 | 109 | 6549 |
| 32 | 76 | 11696 |

- Instella FP8 权重／BF16 计算，seed 0，同一重建输入池前 48 条约 12k prompt，每条输出 256 token。
- 54/108/... 个槽位依照 `27*cap` 分配；实际每 MoE 层 quota 为 `floor(27*cap/26)`，cap28/32 对应 29/33，沿用原复现设置。
- `--profile nvtx-events`；Nsight `--trace=nvtx --sample=none --cpuctxsw=none`，不录制 CUDA activity trace。
- 串行 miss、关闭预取和旧 breakdown；OMP/MKL=8；4096 对 event 池。
- 每点自动生成完整输出、profile JSON／JSONL、Nsight、SQLite、CSV、Markdown；核对参考步数。
- 单点失败保留日志并继续其他独立 cap；驱动发现源码变化或其他 GPU 进程占用时停止。最终 `exit_code.txt` 非零表示有失败，不能把已退出等同于全部通过。
- 每点启动前核验运行源码 hash：`19e682d537de6bf724fcdd64611e3205a96ea68f3a0a691d1ad840c4dcaa5049`。
- 上轮发现的跨运行输出／专家计数波动仍然适用；本轮按原设置保留观测，不修改缓存同步协议或拟合历史计数。

## 文件位置与查看方式

远端结果根目录：

```text
/root/autodl-tmp/nvmm-profile-results/2026-09-22_instella_all_caps_nvtx
```

后台自动更新 `status.md` 和 `status.json`；逐点进度在 `capN_profile.log`，主日志为 `driver.log`。结束后写 `exit_code.txt`。远端运行不依赖当前 SSH 会话。

[实际驱动脚本](artifacts/2026-09-22_instella_all_caps_nvtx/run_sweep.py)。本地 artifacts 已通过 rsync 同步最终状态与完整结果；结束状态与逐点报告均可直接在本地查看。
