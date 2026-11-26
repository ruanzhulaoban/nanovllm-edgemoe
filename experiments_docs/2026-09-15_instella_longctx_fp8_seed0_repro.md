# Instella 长上下文 FP8 seed-0 表格复现核验

## 结论

**在重建输入池、显式匹配原表KV容量的条件下，调度指标与总体先降后升趋势可复现；原表耗时和全部命中率数值未严格复现。**

- 9个cap的decode步数、prefill波数、最大decode并发共27个值，全部与原表精确相同；平均并发按原表精度显示也全部相同。KV块数是显式配置值，不能作为自动容量分配复现证据。
- 本次最低耗时仍为cap20：515.148秒，原表471秒。其余多数点比原表慢8.1%–12.9%；cap8慢23.2%，存在已保留的连续慢步骤。没有删除该点或从耗时中扣除任何延迟。
- hit按两位小数显示，6/9点相同；cap2为0.05 vs0.06、cap8为0.25 vs0.24、cap28为0.87 vs0.85。不能把全表称为数值一致。
- 独立终审再次从原始steps核对9点输出、阶段时间、调度、hit、吞吐和文件hash，均通过；正式扫描退出码0。
- 每点只有一次完整GPU测量，未估计运行间方差或置信区间；这一轮足以核验环境、调度结构及观测到的趋势，不证明统计等价。
- 原池文件/hash及完整历史命令缺失。CPU和GPU调度的逐项吻合强力支持重建池的调度一致性，但不能证明原始token字节身份；词表取模、暖机及高cap quota的历史口径仍有未知项。

## 实测总完成时间（makespan）

| cap | 原表(s) | 本次(s) | 相对差异 |
|---:|---:|---:|---:|
| 2 | 610 | 665.599 | +9.11% |
| 4 | 595 | 671.767 | +12.90% |
| 8 | 578 | 711.983 | +23.18% |
| 12 | 556 | 603.216 | +8.49% |
| 16 | 507 | 548.263 | +8.14% |
| 20 | 471 | 515.148 | +9.37% |
| 24 | 487 | 534.868 | +9.83% |
| 28 | 524 | 576.879 | +10.09% |
| 32 | 682 | 759.945 | +11.43% |

cap20较cap2缩短22.60%；cap32较cap20增加47.52%。原表对应22.79%和44.80%。本次cap2→4→8有局部上升，因此只称总体趋势与最低点一致，不称逐点单调曲线相同。

![原表与本次结果对照](artifacts/2026-09-15_instella_seed0_repro/matched_kv/instella_seed0_comparison.png)

完整9项逐点对照、token计数与原始精度见 [comparison.md](artifacts/2026-09-15_instella_seed0_repro/matched_kv/comparison.md) 和 [comparison.json](artifacts/2026-09-15_instella_seed0_repro/matched_kv/comparison.json)。

## 实测 Decode throughput

计算口径：`decode 阶段实际生成的 token 数 / decode 阶段耗时`，不包含 prefill。这是所有并发请求合计的吞吐量，不是单条请求的生成速度。抢占后的重新 prefill 也可能生成 token，因此分子使用实际 decode 计数，不固定为12240。

| cap | Decode throughput（tokens/s） |
|---:|---:|
| 2 | 21.14 |
| 4 | 20.86 |
| 8 | 19.82 |
| 12 | 23.39 |
| 16 | 25.81 |
| **20** | **27.76** |
| 24 | 26.43 |
| 28 | 24.17 |
| 32 | 17.67 |

最高为cap20，约27.76 tokens/s。数值来自各点原始JSON中的`metrics.decode_tp`，显示保留两位小数。

## Material Passport

- 状态：2026-09-15 15:04:51（UTC+8）正式9/9点完成、退出码0；每点48条请求各生成256 token，disk misses=0。GPU进程已结束，检查时显存1MiB、利用率0%。正式结果目录：`/root/data/exp/2026-09-15_instella_seed0_repro_matched_kv`。
- 请求：验证 `docs/small_model_sweeps.md` §3 第一张 fp8, seed-0 表的数据是否可复现。
- 目标配置：Instella-MoE-16B-A3B-DPO，48请求，gen256，burst，cap=2/4/8/12/16/20/24/28/32。
- 代码：`26f2cfdce9761ee57acade0ec8c2745ed9df5a03`。
- 原始数据池：仓库/所有Git历史/远端数据和shell历史中未找到 `longctx_is_pool.json` 或生成器，已向用户询问可访问路径。
- 验证边界：不能仅凭重新采样一个seed0池就声称原始输入一致；输入推断、代码版本差异、数值误差和U形趋势需分别报告。

## 原表

| cap | 2 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| KV块 | 326 | 307 | 274 | 241 | 208 | 175 | 142 | 109 | 76 |
| makespan(s) | 610 | 595 | 578 | 556 | 507 | 471 | 487 | 524 | 682 |
| prefill(s) | 80 | 79 | 74 | 73 | 68 | 67 | 64 | 62 | 59 |
| decode_tp(tok/s) | 23 | 24 | 24 | 25 | 28 | 30 | 29 | 27 | 20 |
| decode步数 | 2040 | 2041 | 2436 | 2805 | 3315 | 3825 | 4897 | 6549 | 11696 |
| prefill波数 | 12 | 15 | 12 | 21 | 13 | 15 | 23 | 27 | 47 |
| 最大decode并发 | 8 | 8 | 7 | 5 | 4 | 4 | 4 | 2 | 2 |
| 平均decode并发 | 6 | 6 | 5 | 4 | 4 | 3 | 2 | 2 | 1 |
| hit | 0.06 | 0.11 | 0.24 | 0.40 | 0.59 | 0.73 | 0.80 | 0.85 | 0.91 |

总需求2320个block（block_size=256）。

## 本次输入与执行方法

- 重建池：`/root/data/longctx_is_pool_reconstructed_seed0.json`，200条，使用前48条；SHA256 `33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c`。
- 固定LongBench与Qwen tokenizer版本，seed0打乱4750条源记录，选择8192–16384 tokens的前200条，再对Instella config词表128896取模。前48条均长11979.25，范围8502–15901。
- 测试过的另外两个候选窗口10240–14336、10000–14000分别得到2353、2301块；采用窗口得到2320块，并在gen48/512时得到2280/2368块，与文档另外两组需求均吻合。该选择依赖历史约束，不是盲测。全部候选、源记录和hash见[输入溯源](2026-09-15_instella_longctx_seed0_pool_provenance.md)。
- 上述三个需求匹配并非三个独立证据：gen512比gen256恰好多256 tokens，每条必多一个block，48条必多48块。gen48的吻合增加了长度分布约束，但仍无法确定原池。
- 完整执行9个cap，各用独立进程；首个进程生成FP8缓存。每点保存配置、完整逐步数据、48条输出、计时拆分和运行环境；进程失败即停止扫描，保留已完成结果。
- 本地运行材料：[单点脚本](artifacts/2026-09-15_instella_seed0_repro/run_instella_point.py)、[正式扫描脚本](artifacts/2026-09-15_instella_seed0_repro/run_instella_matched_kv.sh)、[代码hash清单](artifacts/2026-09-15_instella_seed0_repro/source_manifest.json)。远端执行前核验43个相关源文件hash。
- 原池与历史完整命令缺失，因此最终区分“本次重建设置实测结果”与“原表严格数值复现”。

## 代码与参数审计

- Instella总层数27、MoE层数26；现有benchmark按27*cap分配物理槽位，再按floor(slots/26)设置quota。本次cap28/32实际quota为29/33，沿用当前代码行为；历史完整命令缺失，无法证明历史运行的quota也相同。
- 当前默认开启batch_miss，而旧表先于此优化；`bench_serving.py` 不读取 `NVLM_BATCH_MISS`。主复现脚本需直接设 `engine.runtime.batch_miss=False`。
- §5 breakdown表复用了§3 makespan/steps，提示旧表很可能开启CUDA event分段计时；这一点属于推断，原命令未保存。
- 采用topk、非unified、无CPU lane、max_num_batched_tokens8192。初始试运行采用GPU memory utilization0.90下的KV auto；正式扫描改为显式KV块数，此时kv_mem_gib覆盖自动容量计算，0.90参数不决定KV容量。12k prompt由exclusive scheduler分块prefill。
- 暖机参考文档另处明确指向的bench_cap_lane_sweep：首prompt前256token，生成4token一次。旧表暖机细节不能完全确认。
- 引擎使用argmax；seed-0主要指缺失的池采样过程。不能靠运行时random.seed(0)补回同一个池。
- 单点验收：48条completion、每条256token、逐步decode产出与吞吐分母一致、disk_misses0；保存完整step和breakdown，以便核对所有表格行。不能固定要求decode产出12240，因为抢占后再次prefill也会生成新token。

## 首次试运行与协议修正

- 2026-09-15 13:16（UTC+8）开始cap2，生成13.4GiB FP8缓存，自动KV容量323块，原表326块。GPU无OOM。
- CPU直接执行同一Scheduler/Sequence/BlockManager，保留真实token前缀共享；原表9个KV容量下decode步数、prefill波数、最大并发全部精确吻合，平均并发取整也吻合。固定零与每请求不同dummy token两种模拟轨迹一致。见[CPU调度诊断](2026-09-15_instella_seed0_scheduler_cpu_diagnostic.md)。
- CPU诊断暴露初版验收的错误：323块有4次抢占，再次prefill产生额外4个token，因此decode阶段产出12236，而不是12240；最终completion仍为12288。初版脚本保留为`run_instella_point_initial.py`，试运行在完成前主动终止，保留日志，但不作为有效计时结果。
- 修正后根据实际step累计decode token，与`decode_tp*decode_s`、`e2e_tp*makespan`交叉核验；单独记录prefill生成token数量。完整输出数仍严格要求48×256。
- 为隔离自动显存分配差异，正式9点对照显式配置原表KV容量326/307/274/241/208/175/142/109/76块。这是按已公开容量进行受控复现，不能据此声称当前环境的KV auto会得到相同容量。相对本次初始auto方案，仅改变容量设置并修正验收；本次模型、量化、专家槽位、重建输入和调度保持一致。

## 环境与存储安排

- 复用前次已通过GPU验证的RTX4090环境 `/root/nvmm-env`，PyTorch2.8.0+cu128、FlashAttention2.8.3。
- 模型HF固定revision：`851def9943d321fcf659bbc737d5caca6110e94b`，仓库 `amd/Instella-MoE-16B-A3B-DPO`。
- 六个权重总计29.55GiB，ModelScope与该HF版本的SHA256和size逐一相同。
- 保留已配置的DeepSeek。Instella主目录在系统盘，第00000分片置数据盘并软链接；FP8缓存放 `/dev/shm/nvmm-instella-cache`（内存文件系统），主模型目录软链接到缓存文件。该缓存会在容器重启后消失，但原始权重保留。


## 耗时差异观察

- cap2相对原表增加55.599秒，其中prefill wall增加约6.595秒，decode CUDA event累计增加约43.830秒，剩余wall增加约5.175秒。专家加载的event时间增加约25.944秒，是其中较大部分。旧分段数字已经舍入，该分解是近似账目核对，不能据此确定底层原因。
- cap8总步骤65–256中的192个decode步骤有186步超过0.5秒，中位数0.650608秒；前1–64步中decode中位约0.252097秒，两段batch同为7且专家swaps量级相近。这是连续慢段，不是少数单步长停顿。缓存只读观察不支持直接认定为JIT。
- 上述观察与完整时间均保留在[分段审计](2026-09-15_instella_first_three_latency_breakdown_audit.md)、[首段只读审计](2026-09-15_instella_cap8_initial_latency_readonly_audit.md)和原始GPU采样中。未通过换池、换seed、删点或调整计算路径拟合耗时。
- 输入取模和暖机未知项见[只读审计](2026-09-15_instella_token_remap_readonly_audit.md)；模型六个固定SHA、下载恢复与网络诊断见[下载完整性记录](2026-09-15_instella_model_download_integrity.md)。

## 复跑与归档

远端已有模型、FP8缓存、重建池、代码与依赖。使用新结果目录复跑本次正式口径：

```bash
INSTELLA_RESULTS_DIR=/root/data/exp/instella_seed0_$(date +%Y%m%d_%H%M%S) \
  bash /root/nano-vllm/experiments_docs/artifacts/2026-09-15_instella_seed0_repro/run_instella_matched_kv.sh
```

归档中保留了[实际执行版扫描脚本](artifacts/2026-09-15_instella_seed0_repro/run_instella_matched_kv_executed.sh)。面向复跑的脚本只增加输出目录覆盖参数与防止覆盖已有结果的检查，benchmark参数不变，已通过bash语法检查。单点脚本自身启动hash被写入每个结果JSON。

- 数据池压缩快照、构建脚本、源记录manifest、模型下载/校验材料、43个代码文件hash清单均在`artifacts/2026-09-15_instella_seed0_repro/`。
- 完整9点JSON（含输出、step、breakdown和环境）、日志、GPU采样、退出码与比较图在`matched_kv/`；图另有PDF版本。
- 初次主动中止的auto容量尝试单独保存在`initial_auto_attempt/`，状态标记为无有效完整计时结果。
- FP8缓存13.4GiB放在`/dev/shm/nvmm-instella-cache/`，容器重启后需由已保留原始权重重建。缓存hash及结束后的GPU状态随结果归档。
