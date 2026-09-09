# nanovllm/cpu —— CPU KV Cache 管理 + AMX Attention(Stage A)

> 目标(见 docs/repro_4090.md §末的讨论):过载 batch 内单序列仅 ~0.77 tok/s(fetch-bound),把长 ctx
> 序列迁到 **CPU attention 慢车道**(KV 驻留 host),释放的 KV 经 unified pager 零拷贝翻成 expert slot。
> 本目录是 Stage A:**独立的 CPU KV 分页管理 + AMX attention 内核 + 旋钮 + 测试/基准**,不接调度。
> Stage B(慢车道调度集成)见文末路线图。

## 组件

| 文件 | 内容 | 对应 vLLM 概念 |
|---|---|---|
| `nanovllm/cpu/kv_pool.py` | `CPUKVPool`:pinned block-contiguous `[num_blocks, 2, L, 256, 4, 128]` bf16(每块 24MiB,与 GPU unified arena 块布局**逐字节一致**);min-heap free list(小 id 优先,与 GPU BlockManager 同 packing 理由)、`ref_count`、slot = `block_id*256+pos` 同套算术、`k_view/v_view(layer)` 分层视图、`blocks_for_gib`/`for_gib` GB 换算 | `BlockPool` / `SharedOffloadRegion`(/root/vllm `vllm/v1/kv_offload/cpu/`) |
| `nanovllm/cpu/manager.py` | `CPUKVManager`:`seq_id → cpu_block_table`;`allocate/can_append/append_token/free_seq`;engine-agnostic(只跟踪 seq_id+token 数) | `KVCacheManager` / `CPUOffloadingManager` |
| `nanovllm/cpu/attention.py` | `CPUDecodeAttention` + `ContiguousSeqKV`:分页 bf16/AMX decode attention(`forward_layer`/`forward_all_layers`,池路径)+ 连续存储快路径(`forward_contig`,零 gather) | `CPUAttentionBackendImpl`(`vllm/v1/attention/backends/cpu_attn.py`) |

**旋钮**:`OffloadEngine(..., cpu_kv_gib=GB)` 构造时建池并打印。CPU RAM 预算:ExpertStore RAM tier(27GiB fp8 全量,或 `cpu_mem_limit_gib` 有界 LRU)+ `cpu_kv_gib` ≤ 容器 120GB cgroup。

## AMX attention 内核设计(实测驱动)

初版逐头 bmm(permute 后的 strided 操作数)只有 ~7 tok/s @4k——batched GEMM 离开 oneDNN/AMX 快路径。当前内核**每个操作数都是连续 2D GEMM**:

1. **gather**:每层 `index_select` 把该序列的 K/V 块聚成连续 `[ctx, Hkv*hd]`(写入**复用工作区**——CPU 无 caching allocator,4MiB 级分配每次触发 mmap+缺页,曾占 57% 耗时);
2. **scores**:`q` 打包成**块对角矩阵** `[Hkv*hd, Hq]`(每个 q head 只乘自己 kv head 的 128 维切片)→ 单个连续 GEMM 算出全部 32 头的 GQA scores(0.05ms vs strided bmm 0.66ms);
3. **softmax**:fp32(精度与 GPU flash 对齐);
4. **输出**:`P @ V_flat` 单连续 GEMM + 对角块提取。

数值验证:与 GPU `flash_attn_with_kvcache` 对拍,ctx∈{700, 2048, 5000}(含跨块/非整块),cos > 0.999(`tests/test_cpu_attention.py`)。

## 实测速率(Xeon 6530, 2×32C, AMX bf16;`scripts/bench_cpu_attention.py`,run 间方差 ±20-30%)

| ctx | paged tok/s | **contig tok/s** | contig 有效带宽 | vs batch 内单序列(0.77) |
|---|---|---|---|---|
| 1024 | 59 | **94** | 9 GiB/s | ~120× |
| 4096 | 18 | **58** | 22 GiB/s | **~75×** |
| 8192 | 11 | **32** | 24 GiB/s | ~42× |
| 16384 | 7 | **20** | 31 GiB/s | ~26× |
| 32768 | 3 | **12** | 37 GiB/s | ~16× |

**优化扫描结论(简单杠杆,2026-08-31)**:
- ✅ **ContiguousSeqKV(免 gather)**:+3.3× @4k(paged 18 → contig 58 tok/s)——decode 每 token 只新增一行 K/V,per-seq 连续存储每步只追加 ~1KiB/层,attention 零 gather;
- ✅ **bf16 softmax**:与 fp32 精度差 2e-5(attention out cos=1.000003),长 ctx 下再 +2×(16k: 13→25);
- ✅ 线程数甜点 = 16(8→47, 16→58, 32→26, 48→15 tok/s);
- ✅ 工作区复用(CPU 无 caching allocator,4MiB 级分配的 mmap 缺页曾占 57%);
- ❌ torch.compile:反而慢 3×(inductor CPU 布局转换);
- ❌ IPEX:2.8 要 torch 2.8;2.7 能 import 但 paged kernel 在 NGC 定制 torch 上 ABI 崩溃——需要 stock-torch 环境再评;
- ≈ NUMA 绑核(numactl 单节点):无显著变化。

**结论:两条简单改动(连续存储 + bf16 softmax)把慢车道推到 58 tok/s @4k ≈ 过载 batch 内单序列的 75×。** 物理裕量仍大(有效带宽 22-37 GiB/s vs DRAM ~100+),但当前性能对慢车道定位(1-几条长 ctx 序列)已经够用,更大的优化留到 Stage B 集成后按 profile 决定。

## 优化路线(剩余,未做)

- ~~L1' IPEX~~:已试——IPEX 2.7 与本机 NGC torch 2.7.0a0 定制构建 ABI 不兼容(paged kernel 崩溃);需 stock-torch 环境再评;
- **L2 免 gather 的分页内核**:若保留池作为唯一存储(不建连续副本),online-softmax 按 superblock 流式;
- **L3 oneDNN brgemm / AMX intrinsics 或 vLLM `csrc/cpu/cpu_attn*` 式 C++ 分页 kernel**;
- 注意:慢车道与 expert-fetch 共享 DRAM(满速 DMA 风暴下 attention −45~55%),Stage B 需带宽预算。

## Stage B(慢车道调度集成)—— ✅ v1 已完成并验证(2026-08-31)

实现:`Sequence.cpu_lane` 标记;prefill 在 GPU,prefill 完成时(`num_cached == num_prompt`,恰好一次)把该序列的 KV 逐层 D2H 迁入 `ContiguousSeqKV` 连续存储、`block_manager.deallocate` 释放 GPU 块(供 unified pager grow);decode 步 `_prepare_decode` 把 batch 拆成 GPU/CPU 行(CPU 行 `slot_mapping=-1`,store kernel 原生跳过),`Attention.forward` decode 分支分流(GPU 行走 flash,CPU 行 `CPULaneManager.attend_rows`:append 新 k/v + AMX attention + H2D 写回 o);scheduler 对 CPU 序列跳过 `can_append/may_append/hash_blocks` 且永不做 preempt victim;adaptive/cyclic 的 headroom 排除 CPU 序列。旋钮:`OffloadEngine(cpu_kv_gib=..., cpu_lane_min_ctx=...)`(v1 要求 chunked_prefill=off)。

**正确性**(`scripts/validate_cpu_lane.py`,2×3072 + 4×200 token,greedy 对照):迁移恰好触发一次/序列,GPU 块释放,token match 97.2%(长序列 bf16 CPU/GPU 舍入差偶翻 argmax,预期内)。

**收益实验 H(异构混合负载 8×~4.2k + 36×~440 token,nreq=44,unified C=230)**:

| arm | makespan | TTFT | waves | hit |
|---|---|---|---|---|
| cap8(KV 546,无压力) | 499.6 | 13.60 | 1 | 0.106 |
| cap32(KV 114,KV 绑定) | 461.8 | 21.42 | 7 | 0.401 |
| **cap32 + CPU lane** | **436.8** | **14.96** | **1** | 0.404 |

迁移 8 条长序列的 KV 到 CPU 后:prefill 波 7→1,TTFT −30%(接近 cap8),makespan **−5.4% vs cap32、−12.6% vs cap8**——同一 cap 下同得大 expert cache 的 hit 与宽 KV 的并发,即设计意图。当前为同步 v1;后续可重叠(跨层流水)进一步压缩。

**叠加实验 H4-H6(同负载,lane × grow × streaming 分解)**:

| arm | makespan | TTFT | hit | waves | vs cap32 静态 |
|---|---|---|---|---|---|
| cap32 静态(H2) | 461.8 | 21.42 | 0.401 | 7 | 0% |
| +adaptive grow(H4) | 445.7 | 20.95 | 0.421 | 7 | −3.5%(TTFT 不动:KV 仍卡 prefill) |
| +lane(H3) | 436.8 | 14.96 | 0.404 | 1 | −5.4% |
| +lane+grow(H5) | **410.1** | 14.29 | 0.431 | 1 | **−11.2%**(近加性) |
| +lane+grow+streaming(H6 全栈) | 414.1 | **8.60** | 0.427 | 1 | −10.3%,**TTFT −60%** |

结论:lane(KV 解压)与 grow(freed KV→expert cache)收益**近似加性**;全栈(cap32+lane+grow+streaming)在该负载上 makespan −17% vs cap8、TTFT −37% vs cap8(且 TTFT 优于一切静态臂)。**freed KV 的二次利用(grow)正是 lane 比"单纯砍 KV"强的关键**。

**剩余**:重叠执行(侧线程+层间流水)、迁移策略接入控制器(交换率规则替代静态 min_ctx)、adaptive/cyclic 联动调优、chunked 模式支持、CPU 池 prefix 复用。

**Breakdown:CPU attention 的时间差与 stall(mixed44 负载,cap32;`scripts/bench_cpu_lane_breakdown.py`)**

decode 相位分段(689 步,GPU 时间线;cpu_attention = GPU 空等 CPU 行的时间,即 stall):

| 段 | lane OFF | lane ON |
|---|---|---|
| miss_fetch | 280.4s (63.8%) | 295.7s (63.5%) |
| expert_compute | 111.9s (25.5%) | 118.8s (25.5%) |
| attention(GPU 行) | 4.5s (1.0%) | 7.0s(含 cpu_attn) |
| **cpu_attention(stall)** | 0 | **2.4s (0.5%)** |
| other | 42.7s | 42.9s |
| **TTFT** | 22.75s | **16.63s (−27%)** |
| prefill 步数 | 12 | **8** |

要点:① **stall 存在但极小**(0.5%)——同步设计下 GPU 确实空等 CPU 行,但"平均在批 CPU 序列数"很低(8 条长序列的 decode 窗口在时间上错开);② decode 时间 64% 是 miss_fetch、25% 是专家计算,attention 本来就只占 1%——**所以"加了 CPU attention 性能几乎一样"是结构必然:它动的本来就不是瓶颈段**;③ lane 的收益兑现在 prefill 侧(波数 12→8、TTFT −27%),decode 侧释放的 KV 反而让更多请求在批 → miss_fetch 微涨(280→296s)。重叠执行(把 2.4s stall 也藏掉)是锦上添花,不是必需。

**变负载 rate 流上的全栈检验(M 实验,2026-09-01;135 burstgpt + 15 条 longbench 长尾,rate 阶梯 0.5→3.0→0.5)**:

| arm | makespan | e2e | TTFT | JCT |
|---|---|---|---|---|
| s8 | 1005 | 26.5 | 2.26 | 353 |
| s16 | 986 | 27.0 | 2.38 | 353 |
| s24(最优静态) | **974** | 27.3 | 21.9 | 356 |
| s32 | 1455 | 18.3 | 360(崩) | 639 |
| adaptive | 995 | 26.8 | 1.61 | 359 |
| adaptive+lane(全栈) | 1003 | 26.5 | **1.35(最优)** | 368 |

**否定性结果:全栈在变负载 rate 流上 makespan 未胜最优静态(1003 vs 974,−3%),只保住 TTFT 最优。** 两个诊断:(1) adaptive grow 过冲——两 adaptive 臂 cap 峰值都到 37(≈arena 上限),低载段长太满、高载段 KV 只剩 ~24 块,缺"KV 下限"保护;(2) 长尾只占 10%,lane 可腾的 KV 太少,且 cap8 下 rate 流并发(~480 blk)不超池容,lane 无压可解。修复方向:grow 加 `min_kv_blocks` 下限;负载加大长尾占比。

**cap × lane 扫描(mixed44,decode 相位 breakdown;`scripts/bench_cap_lane_sweep.py`)——"lane→grow→hit↑→miss_fetch↓"链条的定量验证**:

| cap | arm | hit | miss_fetch(s) | dec_tp | makespan | cap 峰值 |
|---|---|---|---|---|---|---|
| 8 | static | 0.107 | 374.4 | 12.4 | 577 | — |
| 8 | lane(不 grow) | 0.102 | 384.1 | 12.1 | 591 | 8 |
| 8 | **lane+grow** | **0.376** | **296.9(−21%)** | **14.6(+18%)** | **495(−14%)** | 37 |
| 16 | static | 0.209 | 341.9 | 13.7 | 525 | — |
| 16 | lane | 0.206 | 349.5 | 13.4 | 537 | 16 |
| 16 | **lane+grow** | **0.410** | **276.1(−19%)** | **15.7(+15%)** | **459(−12.6%)** | 37 |
| 24 | static | 0.312 | 319.3 | 14.2 | 505 | — |
| 24 | lane | 0.312 | 318.3 | 14.2 | 509 | 24 |
| 24 | **lane+grow** | **0.417** | **285.6(−11%)** | **15.0(+6%)** | **480(−5%)** | 37 |
| 32 | static | 0.410 | 281.0 | 15.5 | 471 | — |
| 32 | lane | 0.401 | 293.9 | 14.9 | 484 | 32 |
| 32 | lane+grow | 0.412 | 291.8 | 15.0 | 482 | 37 |

(带 breakdown 的 run 每步多一次同步,绝对值比 H 系列高 ~10%,臂间自洽。)

结论:
1. **预测证实**:lane+grow 在每个 cap 都提升 hit 并降 miss_fetch;**lane 不 grow 则 hit 纹丝不动**(0.107→0.102)——释放的 KV 必须经 grow 翻成 expert cache 才兑现,链条的每一环都被单独验证;
2. **收益随 cap 增大而收窄并饱和**:cap8 −21% miss_fetch → cap24 −11% → cap32 ≈0(静态 hit 已 0.41,没有可涨空间);
3. **甜点左移**:静态最优 cap32(471)→ lane+grow 最优 **cap16(459)**——不需要预开大 expert cache, lane 释放的 KV 在线长出来;cap16+lane+grow 是全场最优 makespan;
4. cpu_attention stall 全程 ~2s(0.5%),可忽略。

**decode 相位的 regime 分析(H/J/K 三实验,2026-08-31)**:

| 实验 | 负载 | 瓶颈 | dec_tp | makespan |
|---|---|---|---|---|
| H:混合44(8 长+36 短) | KV 卡 prefill 准入 | admission | +6~12% | **−5~11%** |
| J:混合30 | 不紧 | — | +7% | −2% |
| K:混合190(12 长+178 短)深度过载 | **prefill 速率**(fetch-bound) | prefill-rate | **−4~0%** | **+2~5%(更差)** |

结论:**CPU attention 不能直接或显著加速 decode 步**(decode 步里 GPU attention <1%;lane 对 decode 的唯一杠杆是 KV 释放→batch↑)。H 的收益来自准入/TTFT;K 里 batch 被 prefill 速率限速而非 KV,decB 不动(25→25),lane 无效且同步开销微亏。**decode 相位的大收益需要"稳态 batch 被 KV 卡死"的 regime——我们的 burstgpt 类负载在 KV 卡死前先被 prefill 速率卡死**。要在深度过载里拿到 decode 相位收益,候选设计是**全量迁出**(attention+专家都在 CPU 算,即 MoE-Lightning/DAOP 式):该序列彻底离开 GPU batch,连它的专家需求也移走 → GPU batch 收缩、swaps↓。这是与当前"attention 上 CPU、专家留 GPU batch"不同的另一种切分,值得作为下一步对照实验。

## 文件清单

```
nanovllm/cpu/{__init__,kv_pool,manager,attention,lane}.py
tests/test_cpu_kv_pool.py        (11 passed: 分配/追加/释放/ref/IO 回环/布局)
tests/test_cpu_attention.py      (4 passed: flash_attn 对拍 ×3 ctx + 速率冒烟)
scripts/bench_cpu_attention.py   (ctx 扫描 + --dma-storm 争抢模式 + JSON)
scripts/validate_cpu_lane.py     (Stage B 端到端正确性:迁移触发 + greedy 对照)
OffloadEngine(cpu_kv_gib=...)    (构造旋钮)
```
