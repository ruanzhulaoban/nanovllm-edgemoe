# Instella cap8 首段延迟：编译路径只读审计

## 结论

**首段延迟原因尚未确定，现有代码和缓存观察不支持直接认定为 JIT 编译。** 主控观察到 cap8 前 256 步约 160.128 秒，随后 256 步约 71.382 秒；早期 GPU 利用率约 32–35%、主线程单核繁忙，随后 GPU 恢复约 87% 和 2760 MHz。这些是现象，不能单独确定因果。

此次没有附加 profiler、访问 GPU、修改运行配置或启动额外 GPU 实验。按主控要求停止扩大调查；保留完整 raw steps 和 GPU 采样，供后续分段分析。

## 实际计算路径

- 仓库有 `@torch.compile` 的 RMSNorm、RotaryEmbedding、SiluAndMul，但 Instella 使用 `models/qwen3_moe_causal.py` 的普通 eager RMSNorm、自定义 eager Yarn rotary 和 `nn.SiLU`，不执行这些带装饰器的对应实现。
- `Sampler.forward` 有 `@torch.compile`，但 `OffloadEngine._step` 直接 `logits.argmax`，没有调用 sampler 的 forward。
- 实际 Triton JIT 路径主要是 `layers/attention.py` 的 KV 写入 kernel 和 `kernel/dequant.py` 的逐专家 FP8 反量化 kernel；仓库没有显式 `@triton.autotune`。
- 暖机仅覆盖首 prompt 前 256 tokens 和单请求生成 4 tokens，不能声称覆盖正式运行的所有长 prefill／多请求形状。但上述实际 Triton kernels 的关键维度是固定的头维度、布局和专家张量大小；看到新 batch 长度不等同于证明发生新 kernel 编译。

## 时序与磁盘缓存快照

Runner 的 `run_start` 在模型／专家缓存装载、暖机、配置切换及环境信息采集**之后**打印。正式 makespan 从后续 `run_batch` 内部计时开始；模型加载和此次暖机不计入 makespan。

2026-09-15 **13:57:02 +08:00** 只读 `/proc` 与文件元信息：

| 项目 | 观察 |
|---|---|
| 正在执行 | cap8，PID 11046 |
| `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` / `CUDA_CACHE_PATH` | 均未设置 |
| `CUDA_CACHE_DISABLE` / `CUDA_MODULE_LOADING` / `TORCH_LOGS` | 均未设置 |
| `/root/.triton/cache` | 19 文件；最新修改时间 **12:06:09 +08:00**，早于本次 cap8 |
| `/tmp/torchinductor_root` | 目录存在，0 文件 |
| `/root/.nv/ComputeCache` | 目录存在，0 文件 |
| `/root/.cache/torch/inductor` | 不存在 |
| `/dev/shm/nvmm-instella-cache` | 约 14.4 GB 专家权重块缓存；这是量化权重缓存，不是编译缓存 |
| 子进程 | 存在 Inductor `compile_worker`；只观察到进程存在，没有编译活动或耗时证据 |

原始快照：[compilation_cache_readonly_snapshot.json](artifacts/2026-09-15_instella_seed0_repro/compilation_cache_readonly_snapshot.json)。缓存无新增产物削弱了“此时发生磁盘可见的新编译”的解释，但不能排除所有内存态初始化或其他 CPU 开销。

## 后续应如何解释

优先使用已经保存的 raw steps，将前后区间按 prefill／decode、实际 batch、needed experts、swaps 和 step 时间拆分，再与同时间 GPU 采样对齐。前 256 步包含初次长 prompt prefill，不能直接把两个 256 步窗口之差全归为冷启动成本。

必要的低干扰证据是已有日志、`/proc` 进程/子进程状态及编译缓存文件修改时间；任何更深入的编译日志或 profiler 对照都应另做独立实验，不能混入正在执行的 9 点扫描。当前结果保留该首段耗时，不作未经证实的扣除或“去 JIT”修正。
