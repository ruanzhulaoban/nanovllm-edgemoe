# Nsight Systems：Instella Serving 采集链路验证

## 结论

**第一阶段跑通：不修改引擎/模型源码，可以用外部 Nsight Systems 采集真实 Instella FP8 serving，并导出 CUDA kernel、memcpy 和 API 数据。**

- 最终采用 Nsight Systems **2026.5.1.161**，2026-09-15 **21:59:21–22:00:06（UTC+8）**完成启动、采集和报告生成，退出码 0。
- 两条请求均生成 8 token；正式请求执行 11 步（4 prefill、7 decode），disk misses=0。
- 42 个相关 Python 源文件运行前后 SHA256 一致；本次只新增外部 smoke 脚本和材料，没有修改 serving 实现。
- 已用官方 CLI 成功读取 `.nsys-rep`，生成 SQLite 和四类 CSV；两份主要 trace 文件的本地 SHA256 与远端一致。
- 工作到此停止。研究计划第 2 项语义标记、第 3 项关联分析尚未实施。

研究路线见[独立研究计划](2026-09-15_nsight_serving_profiler_research_plan.md)。

## 用例与采集边界

| 项目 | 设置 |
|---|---|
| GPU / driver | RTX 4090 / 595.71.05 |
| Python 环境 | `/root/nvmm-env`，PyTorch 2.8.0+cu128 |
| 模型 | 已核验的 Instella-MoE-16B-A3B-DPO，FP8 专家缓存 |
| 输入 | 已归档重建 seed-0 池的前两条：8,928、10,081 token |
| 输入池 SHA256 | `33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c` |
| 输出 | 每条 8 token，固定 seed 0 |
| cap / slots / quota | 20 / 540 / 20 |
| KV | 显式 175 块，block_size=256 |
| 执行策略 | topk、非 unified、exclusive scheduler、batch_miss=False |
| 暖机 | 第一条前 256 token，生成 4 token |
| legacy breakdown | 关闭 |
| nsys | `--trace=cuda,nvtx --sample=none --cpuctxsw=none` |

本轮捕获整个 Python 进程，**包括初始化、暖机和正式请求**。以下 kernel/传输统计是整个 trace 的计数，不能全部归给正式请求，更不能直接作为 U 型原因的证据。

正式请求在带追踪条件下 makespan=4.071800 秒；未做无追踪 A/B，不能据此估计 profiler 开销或宣称满足 ≤3%。该小用例也不代表原表的 48×256 工作负载。

## 采集核验

| SQLite 中的实际记录 | 数量 |
|---|---:|
| CUDA kernel | 144,247 |
| CUDA runtime API | 229,633 |
| H2D memcpy | 20,268 |
| D2D memcpy | 962 |
| D2H memcpy | 1,185 |
| 存在 kernel 的 stream | 5 |

H2D 实际记录的 payload 总量为 60,065,832,128 bytes，包含整个进程中的重复加载；它不是模型文件大小，也不是显存峰值。两版采集器的上述 kernel/API/拷贝计数一致，但这不构成绝对无丢失证明。

### 兼容性与剩余限制

1. 首次使用 2025.5.1，虽成功生成 CUDA 记录，但诊断表提示驱动 CUDA 13.2 不受该版本正式支持，回退使用 13.0 采集库。因此另装 2026.5.1 重跑，最终报告已无此驱动兼容性告警。两次原始材料均保留。
2. 容器禁止 `perf_event_open`，CPU 采样检查失败；本轮显式关闭 CPU 采样与线程上下文切换，没有调整宿主机权限或内核设置。
3. 当前设备不支持新版 CUDA hardware tracing，2026.5.1 自动使用 software-instrumented CUDA trace；这属于实际采用的采集方式，不能承诺硬件追踪的低开销。
4. 辅助进程存在“无 CUDA events”告警；主 serving 进程明确记录了 CUDA injection 初始化成功与 400,896 个 CUDA events。详细诊断按 globalPid 保存在 `validation.json`。
5. NVTX 存在未完整采集告警，当前也没有添加我们自己的 step/layer 标记；本轮只验收 CUDA 采集链路，不能据此认定 NVTX 语义采集已经完成。
6. 本次通过 CLI 导入与导出验证报告可读；没有实际启动桌面 GUI，GUI 交互尚未验收。

## 安装与实际执行

独立解包安装到 `/root/tools/nsight-systems-2026.5.1/unpacked`，未修改驱动、CUDA、PyTorch 或系统 PATH。CLI 路径：

```text
/root/tools/nsight-systems-2026.5.1/unpacked/opt/nvidia/nsight-systems-cli/2026.5.1/target-linux-x64/nsys
```

安装源：[NVIDIA 官方 deb](https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64/NsightSystems-linux-cli-public-2026.5.1.161-3889610.deb)。下载 225,594,886 bytes，SHA256 与官方 Packages 索引一致：

```text
61829db6392e5c293ada1319df86a97c3356bc810335a1975cb551fcfe3eca08
```

[实际启动脚本](artifacts/2026-09-15_nsight_instella_smoke_2026_5/run_capture.sh)包含 GPU 空闲检查、防覆盖和 600 秒超时；[外部用例脚本](artifacts/2026-09-15_nsight_instella_smoke_2026_5/smoke_serving.py)调用现有 `OffloadEngine.run_batch` 并核验完整输出，不包含自定义 NVTX 或计时插桩。

复跑时必须使用新目录，并复制用例脚本：

```bash
run_dir=/root/data/exp/nsight_instella_smoke_$(date +%Y%m%d_%H%M%S)
mkdir -p "$run_dir"
cp /root/data/exp/2026-09-15_nsight_instella_smoke_2026_5/smoke_serving.py "$run_dir/"
NSYS_SMOKE_DIR="$run_dir" bash /root/data/exp/2026-09-15_nsight_instella_smoke_2026_5/run_capture.sh
```

官方统计导出命令（在结果目录运行）：

```bash
/root/tools/nsight-systems-2026.5.1/unpacked/opt/nvidia/nsight-systems-cli/2026.5.1/target-linux-x64/nsys stats \
  --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
  --format csv --output . instella_smoke.nsys-rep
```

## 可打开的结果

- 人类：[Nsight 报告，约 9.1 MiB](artifacts/2026-09-15_nsight_instella_smoke_2026_5/instella_smoke.nsys-rep)。用匹配版本 2026.5.1 的 Nsight Systems GUI 选择 **File → Open**。
- Agent：[SQLite，约 24.3 MiB](artifacts/2026-09-15_nsight_instella_smoke_2026_5/instella_smoke.sqlite)、[kernel 汇总](artifacts/2026-09-15_nsight_instella_smoke_2026_5/instella_smoke_cuda_gpu_kern_sum.csv)、[传输量汇总](artifacts/2026-09-15_nsight_instella_smoke_2026_5/instella_smoke_cuda_gpu_mem_size_sum.csv)。
- 核验：[validation.json](artifacts/2026-09-15_nsight_instella_smoke_2026_5/validation.json)、[请求结果与 step 日志](artifacts/2026-09-15_nsight_instella_smoke_2026_5/serving.json)。
- 旧版尝试：[2025.5.1 核验与告警](artifacts/2026-09-15_nsight_instella_smoke/validation.json)。

最终远端目录：`/root/data/exp/2026-09-15_nsight_instella_smoke_2026_5`。原始材料已通过 rsync 回传；运行结束后 GPU 利用率为 0%，显存 1 MiB。
