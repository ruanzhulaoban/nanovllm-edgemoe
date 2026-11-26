# Instella 约 4k context：两组全 cap profiling

## 完成状态（2026-09-23 14:00 检查）

**18/18 点全部完成**，运行、导出、统计和分析退出码均为0。实际结束时间 **13:22:22（北京时间）**，从12:01:15开始，总用时 **1小时21分7秒**。14:00检查GPU利用率0%、显存1MiB。完整正式结果已通过rsync同步本地（约959 MiB），包含18点的Markdown、CSV、JSON/JSONL、SQLite、Nsight和日志。18点的输出完整性及已保存的runner/collector/SQLite验收结果均通过本地复核。

## 本地报告入口

- [18个点的报告索引](artifacts/2026-09-23_instella_shortctx_nvtx/REPORT_INDEX.md)
- [完整材料目录](artifacts/2026-09-23_instella_shortctx_nvtx/)
- [传输SHA256校验](artifacts/2026-09-23_instella_shortctx_nvtx/download_verification.json)

## 配置与边界

参考 `docs/small_model_sweeps.md` 第 2 节 DS LongBench 设置，在 Instella 上做两组对照：

| workload | 请求数 | prompt 平均/范围 | 输出长度 | 总 KV 需求 |
|---|---:|---|---|---:|
| native | 48 | 4160.25 / 2059–5986 | 池内原长，均值37.729，范围1–379，共1811token | 812块 |
| gen256 | 48 | 同一批输入 | 每请求256，共12288token | 854块 |

文档把 DS 原长概述为 gen≈48，但当前重建池前48条实际均值37.729；保留实际长度，不强行改成48。812/854块需求与DS文档一致，不代表原始历史token身份已证明。

每组都扫描此前 Instella 的全部9个cap：2、4、8、12、16、20、24、28、32；对应 KV 326、307、274、241、208、175、142、109、76。共18点，不直接套用DS的KV容量。与此前12k profiling保持同一Instella缓存容量表，便于比较上下文变化。所有点仍过载。本轮覆盖约4k LongBench；未包含 BurstGPT 更短上下文或190请求设置。

FP8专家权重、BF16计算、seed0、burst到达；串行miss、无预取、关闭旧breakdown；NVTX + 应用CUDA event聚合，Nsight不录CUDA活动；4096 event对；OMP/MKL=8。实际quota沿用floor(27*cap/26)，cap28/32为29/33。

## 输入与源码

使用远端 `/root/data/longbench_pool.json` 原始Qwen token池，按Instella词表 `token_id % 128896` 转换，**不对已按DS词表取模的池再次取模**。仅用于负载对照，不做文本质量评估。

- 源池SHA256：`999bca627b8e23b23e0449e02fa2ea60c36b9ffdba5e66bc7435de9cce0d728c`。
- Instella池SHA256：`102e04a1c52179a7a6fd3779645d7f5c9ede1c7023867755437f65950a238f42`。
- [池统计及转换记录](artifacts/2026-09-23_instella_shortctx_nvtx/pool_manifest.json)。
- profile worktree中runner扩展 `--nreq` / `--gen`，支持逐请求原始生成长度及验证；模型和插桩算法未改。
- 运行源码hash：`f0ebd0f615cf413af45cb09a7689f8ba73a80166735d0c2fc58228edef20dccd`。
- 远端30项测试全部通过；本地30项中29通过、真实CUDA1项跳过。
- 重启后FP8内存缓存消失，先恢复symlink目标目录并重建；首次重建缺目标目录导致保存失败，已保留日志并重试，不把仅RAM构建成功等同于缓存落盘成功。

## 执行与结果位置

远端根目录：`/root/autodl-tmp/nvmm-profile-results/2026-09-23_instella_shortctx_nvtx`。

[实际驱动脚本](artifacts/2026-09-23_instella_shortctx_nvtx/run_sweep.py)。native九点后运行gen256九点，每点独立进程，结果目录 `native_capN` / `gen256_capN`。后台更新 `status.md`、`status.json`，最终写 `exit_code.txt`；单点失败保留并继续，源码变化或GPU占用则停止。

前次运行已发现off/off输出及路由计数波动；本轮内部计数检查通过不等于跨运行数值确定性。本轮不套用DS或12k的固定decode步数，逐请求完整产出、miss身份、collector质量及SQLite审计为主要验收。

## 当前状态

2026-09-23 **12:01:15（北京时间）**，18点扫描已后台启动，驱动PID **2177**，首个native/cap2 GPU进程PID **2199**。运行不依赖当前SSH会话。暂估全程1.5–2.5小时，即约 **13:30–14:30** 完成；尚无此轮完整点，需按后续实测更新。

启动前真实模型检查通过：2请求分别生成8与6token，7个decode step，12个decode产出token，1561次miss=swap-ins，质量完整；makespan2.608秒。30项远端测试全部通过。FP8缓存重试耗时61.496秒，确认成功保存14GB文件。

本地[snapshot](artifacts/2026-09-23_instella_shortctx_nvtx/source_snapshot.tar.gz)保存运行源码；[小用例结果](artifacts/2026-09-23_instella_shortctx_nvtx/smoke_native/results.json)保存异长输出验收。状态文件及正式结果现已回传，当前状态以文首完成记录为准。
