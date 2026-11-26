# Nsight 驱动的 Serving 性能研究计划

## 目标与范围

解释 Instella 长上下文 FP8 seed-0 扫描的总体 U 型趋势和 cap8 连续慢段，并能沿用到 `docs/small_model_sweeps.md` 的其他设置。优先使用现成工具获得执行证据，再按实际缺口补充语义；当前不建设完整自定义 profiler。

基础材料：[复现报告](2026-09-15_instella_longctx_fp8_seed0_repro.md)。固定输入、模型、实际 KV 容量和策略；区分正式性能测量与带追踪的诊断运行。短窗口或缩小工作负载仅验证工具，不作为原表性能复现或 U 型原因的证据。

## 1. 直接使用 Nsight Systems 采集与可视化（CLI 链路已跑通）

2026-09-15 已完成两条长上下文请求的采集验证，最终使用 Nsight Systems 2026.5.1；详见[验证结果与可打开的报告](2026-09-15_nsight_instella_serving_smoke.md)。GUI 交互和正式性能开销尚未验证。

- 在远端安装独立 CLI，先检查 GPU 空闲；不升级 CUDA、PyTorch 或驱动，不修改模型/调度源码。
- 使用 `nsys profile` 包住现有 serving 启动命令。首轮只采集 CUDA/NVTX，关闭 CPU 采样和上下文切换追踪，不启用 legacy breakdown。
- 使用 Instella FP8 的小规模 serving 完成一次 smoke run，保存完整命令、环境、标准输出、退出码和 `.nsys-rep`。
- 用官方 `nsys stats` / SQLite 导出验证报告包含实际 CUDA kernel、H2D memcpy、CUDA API 和 stream 记录；模型成功产出请求结果。
- 人类用 Nsight Systems GUI 打开报告；远端只需 CLI。当前验收不要求远端桌面，也不承诺已验证 GUI 交互。
- 如首轮采集成功，停止扩展实验。后续再对 cap2/20/32 选取代表窗口，并对 cap8 正常段/慢段做比较。
- 诊断开销需独立 A/B 测量，不预先承诺 Nsight 追踪满足 ≤3%。

## 2. 少量语义标记与日志字段（待后续实施）

- 通过 NVTX 标记 step、phase、layer，以及 schedule/prepare/attention/expert fetch/expert compute/output 区间，保持 CUDA 同步与调度行为不变。
- 复用现有 batch、KV、swaps、hit 日志，补充实际 KV 容量、专家 slots/quota 和时间关联。
- 只在分析确有缺口时增加抢占原因、需求加载/预取标识及请求生命周期记录。
- GPU 活动区间采用 Nsight 的关联结果；不将 CPU NVTX 范围直接解释为 GPU 纯计算耗时。

## 3. 小型离线分析脚本（待后续实施）

- 复用 Nsight 的 SQLite/CSV 输出和原有 step JSON，不自建采集数据库或时间线前端。
- 按 run/step/phase/layer 关联可得数据，输出适合 agent 的有界 JSON/CSV 摘要及人类可读 Markdown 对比。
- 对比步数、并发、实际传输量、kernel 时间分布和 GPU 空隙；保留重叠与未知项，不能将多流累计耗时当成独占 wall time。
- 比较 cap2/20/32 的容量—调度—工作量变化，单独检查 cap8 慢段；只有定位到具体 kernel 后，才考虑 Nsight Compute。
- Nsight Compute 的 replay、缓存控制和串行化会改变执行条件，其结果用于 kernel 诊断，不替代 serving makespan。

## 结果归档与验收

结果以单独 Markdown 状态报告写入 `experiments_docs`，原始材料写入同名 `artifacts` 子目录。首阶段通过标准：serving 正常退出、产出完整、报告可导出且 CUDA kernel/H2D 记录非空。安装/采集失败需保留原因；仅有 CPU 时间线不能算通过。

参考：[Nsight Systems 安装](https://docs.nvidia.com/nsight-systems/InstallationGuide/)、[采集与导出](https://docs.nvidia.com/nsight-systems/UserGuide/)、[Nsight Compute 测量行为](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。
