# Instella cap=2：NVTX 与 decode 聚合 profiler 实现及验证

## 当前状态

2026-09-22：**独立 worktree 的实现、28 项远端自动化测试、完整 cap=2 单点采集及独立数据核对均已完成。** 正式运行与分析退出码均为 0，GPU 已释放。跨运行输出／专家计数等价检查未通过：关闭 profiling 的重复运行本身也不稳定，不能据此宣称数值确定性或插桩开销上限。

## 完整单点结果

配置沿用 2026-09-15 复现实验：Instella、FP8 权重／BF16 计算、seed 0、cap=2（54 个物理槽，26 层 MoE）、显式 KV=326、48 条约 12k prompt、每条生成 256 token、串行 miss、关闭预取及旧 breakdown。RTX 4090，PyTorch 2.8.0+cu128。仅运行这一个完整点，没有扩展为全 sweep。

| 项目 | 实测 |
|---|---:|
| 完成输出 | 48 × 256 = 12,288 token |
| Decode steps / 实际 decode token | 2,040 / 12,237 |
| Prefill 产出 | 51 token（含重新 prefill 的额外 3 token） |
| Makespan（旧 benchmark 口径） | 725.367 s |
| Prefill / decode wall | 94.320 / 616.236 s |
| 完整 serving 范围（应用 CPU 时钟） | 725.394 s |
| Decode needed / resident hits | 1,232,753 / 70,036 |
| **Decode demand misses = swap-ins** | **1,162,717** |
| Decode hit rate | 5.6813% |
| 有 miss 的 step / layer-step | 2,040 / 53,040 |
| Runtime disk misses | 0 |
| Event 池峰值 | 1,756 / 4,096 对 |
| 计数交叉检查 | 55,080 次，0 失败 |
| Event 读取／汇总 CPU 时间 | 14.722 s |

历史 cap=2 的 miss 为 1,178,050，本次少 15,333（−1.3016%）；decode 步数仍精确为 2,040。**此处记录差异，不把历史 miss 数作为强行拟合的目标。** 历史运行开启旧 breakdown，本次未开，且观测到跨运行不确定性，因此不能把 makespan 差值解释为 profiler 开销。14.722 秒仅为已测的汇总成本，不包含插桩全部成本，也不是开销上界。

### Decode 模块累计时间

GPU 列为 compute-stream CUDA event 区间，CPU 列为主机经过时间。下表是分层的 inclusive 数据：父子行不能相加，CPU/GPU 也不能相加。

| 模块 | CPU inclusive(s) | GPU stream(s) |
|---|---:|---:|
| 整个 model | 613.755 | 613.343 |
| ↳ Attention（全部 27 层） | 40.292 | 71.990 |
| ↳ Router | 10.638 | 2.450 |
| ↳ Routed experts | 531.939 | 522.459 |
| 　 ↳ Routing histogram／回读 | 20.449 | 5.017 |
| 　 ↳ Routing pack | 6.899 | 5.524 |
| 　 ↳ Resident classify | 0.944 | 不适用 |
| 　 ↳ Hit compute | 12.119 | 10.822 |
| 　 ↳ Miss path | 486.116 | 493.475 |
| 　　 ↳ Miss fetch/wait | 305.039 | **421.096** |
| 　　 ↳ Miss compute | 168.275 | 57.350 |
| ↳ Shared experts | 6.762 | 3.689 |
| ↳ Norm/residual | 19.364 | 7.673 |
| LM head | 0.127 | 1.269 |
| Argmax／输出回读 | 1.309 | 0.098 |

本点最显著的区间是按需加载／就绪等待。该 GPU 数字含 compute stream 等 swap stream 就绪以及主机提交间隙，**不是纯 H2D、反量化或精确 GPU stall 时间**。仅凭这个 cap=2 点尚不能解释整条 U 型曲线；现有采集接口可用于后续其他 cap 的一致口径比较。

### 时间边界与 NVTX 审计

相对第一个应用 NVTX 范围：init 为 0–23.606 s；warmup 为 23.606–26.827 s；configure 约 0.154 ms；serving 为 26.975–752.349 s；finalize 约 7.135 ms。serving 中 prefill 和 decode 交错，应在时间线上按每个 `phase/*` 范围查看，不能画成两个连续的大区间。

`decode_s` 排除全部逐步汇总；旧 makespan 排除末步汇总；完整 serving 包含它们。`phase/decode` 从 schedule 之后开始，到汇总之后结束，故不能直接替代 JSON step 时间。全局 `nvtx_sum` 有 2,043 个 decode 范围，其中暖机 3 个；只筛选 serving 内恰好 2,040 个。

- Nsight 文件 **12.212 MiB**，SQLite **43.527 MiB**；完整聚合 JSON **32.388 MiB**。
- 共 718,119 条应用 NVTX 记录，范围未闭合／交叉错误均为 0；没有 CUDA kernel/memcpy/memset 活动记录。
- 独立核对通过：逐步／逐层／全程 miss 总和、模块累计 CPU/GPU 时间、每层 NVTX 次数、完整输出及 60 个运行源文件 SHA256。
- 全程启动／结束（含导出分析）：2026-09-22 21:30:14–21:43:17（UTC+8）；21:45 检查 GPU 利用率 0%、显存 1 MiB，无实验进程。

### 直接查看结果

- [完整模块及逐层报告](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2/analysis/report.md)
- [模块 CSV](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2/analysis/decode_modules.csv) · [miss CSV](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2/analysis/decode_misses.csv)
- [聚合 JSON](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2/profile_summary.json) · [逐步 JSONL](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2/decode_steps.jsonl)
- [独立核对结果](artifacts/2026-09-22_instella_cap2_nvtx/full_independent_audit.json) · [28 项测试日志](artifacts/2026-09-22_instella_cap2_nvtx/tests_final.log)
- [Nsight 报告](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2_trace.nsys-rep) · [SQLite](artifacts/2026-09-22_instella_cap2_nvtx/full_cap2.sqlite)
- [源文件快照](artifacts/2026-09-22_instella_cap2_nvtx/source_snapshot.tar.gz) · [源文件清单](artifacts/2026-09-22_instella_cap2_nvtx/source_snapshot_manifest.json)


## 实现位置与测量边界

- 本地 worktree：`/home/zhouziheng/0915/nano-vllm-mm-profile`，分支 `profile/instella-nvtx`，基于 `26f2cfd`。
- 远端隔离源码：`/root/nano-vllm-profile`；原工作目录源码未修改。
- [使用文档](/home/zhouziheng/0915/nano-vllm-mm-profile/docs/decode_profiling.md)。默认关闭，通过 `OffloadEngine.set_profile()` 显式绑定单个 collector。
- `decode_profile.py` 集中实现 NVTX 范围、预创建及复用 CUDA event 池、CPU inclusive/self 时间、逐步/逐层专家计数、质量检查及 JSON 快照。
- NVTX 标记 init、warmup、configure、serving、finalize，以及 step、phase、真实模型 layer 和 decode 模块。每个专家的细粒度 fetch/compute 只做聚合，不逐专家生成 NVTX range。
- 仅 serving 的纯 decode 累计详细数据；暖机、prefill 和 mixed 不混入。旧 breakdown 计时与新 profiler 互斥。
- CUDA event 在引擎**原有逐步 synchronize 之后**读取，无新增同步、流依赖或计数用 GPU 回读；热路径不写文件。
- CPU 时间为主机经过时间，含等待；GPU 时间为 compute stream 上事件之间的经过时间，含等待和提交空隙，不等于 kernel busy time。父子范围、CPU/GPU 两列不可相加。
- miss 单位为“某 decode step × 某模型 layer × 某个被请求且不驻留的 expert”，不是路由 token 数。检查 `needed = hits + misses`，并逐步与原引擎累计计数交叉核验。

## 已完成的小用例

同一重建输入池前两条长 prompt，每条生成 8 token；cap=2、KV=326；每次独立进程。两次 off 和两次 NVTX+events，全部通过单次运行完整性检查。

| 运行 | makespan(s) | decode steps | needed | hits | demand misses |
|---|---:|---:|---:|---:|---:|
| off 1 | 8.282 | 7 | 1846 | 215 | 1631 |
| on 1 | 6.024 | 7 | 1851 | 207 | 1644 |
| off 2 | 8.240 | 7 | 1903 | 170 | 1733 |
| on 2 | 6.335 | 7 | 1842 | 215 | 1627 |

关闭 profiling 的两次运行也存在专家计数差异，且第一个请求有 6 个输出 token 不同（从第 3 个输出开始，30 vs 1）。四次运行调度轨迹一致；首次 off/on 输出一致、第二对不一致、on/on 输出一致。专家计数的首次跨运行差异发生在 prefill。详见 [跨运行比较](artifacts/2026-09-22_instella_cap2_nvtx/cross_run_comparisons.json)。因此不能把开关运行的耗时差解释为插桩开销，更不能解释为加速。严格开关对照的 analyzer 保留失败状态，不放宽通过标准；这不影响单次运行内部计数和 event 完整性检查各自的结论。

静态审计没有发现插桩改变计算表达式或专家计算提交顺序。原缓存代码存在一个待验证候选：pin/unpin 只修改 Python 集合，swap stream 覆写槽位前未看到等待旧 compute 的反向依赖；已有 sync 仅为 compute 等 swap。**尚未证明这是上述波动的原因**，本次不改变缓存同步协议。插桩本身也改变主机提交节奏、事件操作及临时变量寿命，不能声称完全无扰动。

## 验证与材料

- 本地 28 项：27 通过、1 因无 CUDA 跳过；远端 28/28 通过。
- 测试覆盖关闭路径、scope 嵌套与 CPU self、warmup/prefill 过滤、event 复用/溢出/失败、跨 stream residual 抑制、异常展开、FarSkip/专家计算顺序、真实输出计数、SQLite 审计和比较报告。
- 四次小用例的原始输出与 profile 均保留；两个 SQLite 已检查无 CUDA kernel/memcpy/memset 活动记录，NVTX range 正常闭合。
- [材料目录](artifacts/2026-09-22_instella_cap2_nvtx/)。已包含源文件快照、测试日志、运行 manifest、完整输出、逐步 JSONL、聚合 JSON、CSV、Markdown、`.nsys-rep` 和 SQLite。
- 模型、输入池与原复现实验相同；池 SHA256：`33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c`。
- 容器重启后 `/dev/shm` 的 FP8 cache 已丢失；运行前从原权重用原 CPU 缓存生成逻辑重建，耗时 84.424 秒。该准备时间不属于 serving。

## 复用命令

完整执行脚本保存为 [run_full.sh](artifacts/2026-09-22_instella_cap2_nvtx/run_full.sh)，复跑时必须使用新的结果目录。核心命令如下（需同样的环境变量，详见脚本）：

```bash
nsys profile --trace=nvtx --sample=none --cpuctxsw=none \
  -o /path/to/new/trace \
  /root/nvmm-env/bin/python /root/nano-vllm-profile/scripts/profile_instella.py \
  --repo /root/nano-vllm-profile \
  --model /root/models/Instella-MoE-16B-A3B-DPO \
  --pool /root/data/longctx_is_pool_reconstructed_seed0.json \
  --cap 2 --kv-blocks 326 --profile nvtx-events --out-dir /path/to/new/run
```

应用只聚合 CUDA events，Nsight 只采 NVTX。人类优先读 Markdown／CSV 与 Nsight 层级；agent 优先读 `analysis_validation.json`、`profile_summary.json` 的 totals/quality，再按需读取 steps 或 SQLite。
