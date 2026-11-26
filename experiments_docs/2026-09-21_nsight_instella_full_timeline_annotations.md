# Instella Nsight smoke：全程时间区间标注

数据：2026-09-15 的 Nsight Systems 2026.5.1 smoke；2026-09-21 本地离线标注，未重新运行 GPU。所有时间从 **Nsight trace 起点 0 秒**开始，完整 trace 长 **39.480425650 秒**。

![全程与执行步骤放大图](artifacts/2026-09-21_nsight_instella_annotated_timeline/timeline.png)

## 全程分段

| 阶段 | 起止时间（秒） | 时长（秒） |
|---|---:|---:|
| 启动与初始化 | 0.000000–26.947717 | 26.947717 |
| 暖机 | 26.947717–29.810581 | 2.862864 |
| 暖机后切换 | 29.810581–29.811006 | 0.000425 |
| 正式 Prefill | 29.811006–33.045840 | 3.234834 |
| 正式 Decode | 33.045840–33.884561 | 0.838722 |
| 结果处理 / 资源清理 / 采集尾部 | 33.884561–39.480426 | 5.595864 |

以上六段连续覆盖完整 trace。初始化包括导入依赖、CUDA 初始化、专家 CPU 缓存加载/页锁定、常驻权重 H2D、GPU 专家槽位和 KV 池分配；没有 CPU 栈或阶段标记，不进一步伪造精确子阶段。

暖机后切换包括 run_batch 返回、apply_config、清除 KV 前缀缓存、准备正式 run 及其起始同步，约 0.425 ms。

正式执行完成后的区间包含源码所示结果核验、hash 检查、JSON 写出及后续运行时清理和采集尾部；缺少退出/阶段标记，不能进一步精确拆分。**Nsight 在 trace 停止后转换/导出报告的工作不应被全部归入这个尾部区间。** 外部启动脚本的总耗时也不等于这段 trace 长度。

## 暖机和正式执行的步骤

| 步骤 | 起止时间（秒） | 时长（秒） |
|---|---:|---:|
| 暖机 P1 | 26.947717–29.511198 | 2.563480 |
| 暖机 D1 | 29.511198–29.628156 | 0.116959 |
| 暖机 D2 | 29.628156–29.722435 | 0.094279 |
| 暖机 D3 | 29.722435–29.810581 | 0.088146 |
| P1 | 29.811006–30.737883 | 0.926877 |
| P2 | 30.737883–31.425065 | 0.687183 |
| P3 | 31.425065–32.324613 | 0.899548 |
| P4 | 32.324613–33.045840 | 0.721227 |
| D1 | 33.045840–33.185206 | 0.139366 |
| D2 | 33.185206–33.304580 | 0.119374 |
| D3 | 33.304580–33.428029 | 0.123450 |
| D4 | 33.428029–33.554611 | 0.126582 |
| D5 | 33.554611–33.661863 | 0.107252 |
| D6 | 33.661863–33.775588 | 0.113725 |
| D7 | 33.775588–33.884561 | 0.108973 |

暖机用 256-token 输入生成 4 token，包含 1 步 prefill 和 3 步 decode。正式 prefill 的 token 行数依次为 8192、736、8192、1889，之后 7 步 batch=2 decode。两次运行各在 prefill 完成时产出首 token。

## 边界依据与精度

- trace 起止来自 ANALYSIS_DETAILS，终点与 DIAGNOSTIC_EVENT 的 Profiling has stopped 完全一致；本次全部阶段坐标使用同一 session-relative 时间轴。
- 主进程有 17 次 cudaDeviceSynchronize：暖机起始 + 暖机 4 步结束 + 正式起始 + 正式 11 步结束。按源码控制流对应，采用 API end 作为边界。
- 这些是**重建的阶段窗口，不是原 trace 中的 NVTX 标签**；实际 Python 函数起止与所选同步边界有微小差别。原始 SQLite 和 nsys-rep 未修改。
- 正式 11 个同步间隔与 step_s 逐项核验，差额为 62.436–851.750 µs，包含步骤间工作和边界偏差。
- 重建正式窗口 4.073555173 秒；日志 makespan 4.071799762 秒，差 1.755411 ms。
- 暖机没有逐步 wall 日志，仅凭源码步骤数和同步事件对应；不声称已验证其每个 Python 步骤的精确起止。

其他可确认的事件位置（只作为时间锚点，不代表阶段切换）：

- 5.068099 秒：主进程首个 CUDA API。
- 35.080206 秒：主进程最后一个已记录 CUDA API 结束。
- 26.117104 秒：首个已记录 GPU memcpy。

## 文件

- [PNG](artifacts/2026-09-21_nsight_instella_annotated_timeline/timeline.png)、[SVG](artifacts/2026-09-21_nsight_instella_annotated_timeline/timeline.svg)、[PDF](artifacts/2026-09-21_nsight_instella_annotated_timeline/timeline.pdf)。
- [精确 ns 边界和重建说明 JSON](artifacts/2026-09-21_nsight_instella_annotated_timeline/timeline.json)。
- [可重建图表的脚本](artifacts/2026-09-21_nsight_instella_annotated_timeline/build_timeline.py)。
- [运行流程和阶段开销](2026-09-21_instella_serving_flow_and_phase_costs.md)。
