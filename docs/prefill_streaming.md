# 支柱 1:Prefill 专家缓存策略 —— layer-wise 批量 streaming

> 本文是支柱 1 的完整记录:问题、方法、逐个实验的数据、正确性、设计取舍、以及走过的弯路。总览见 [README.md](README.md)。
> 环境:RTX 3090(24GB,PCIe 4.0),Qwen3-30B-A3B(48 层,Top-8/128),专家 fp8 传输。除非注明,负载为 batch=16 × 512 token 的单次 prefill 前向(`max_tokens=1`,不含 decode)。

---

## 1. 问题

专家 offload 下,prefill 每层都要从 CPU 取该层被路由到的专家(工作集 ~103/128)。两种缓存组织:

- **top-k**(`ALL_LAYER_TOPK`):每层只常驻少量热专家(预算 cap)+ 用历史 popularity 预测;prefill 时漏掉的 ~87/层要**当场、逐个、串行**取回(无预取重叠);
- **layer-wise streaming**(`LAYER_STREAMING`):每层把整层专家流式取进来,一层一层滚动。

问题:哪个更适合 prefill?差在哪?

---

## 2. 方法

### 2.1 三层机制
1. **相位感知 policy**:prefill 用 `LAYER_STREAMING`(`MoERuntime.phase_aware_policy`)。
2. **整层预取、无预测**(`Prefetcher.full_layer=True`):每层预取**全部** E=128 个专家(不是预测 top-k)。全层是任何工作集的超集 → **构造上零 miss**;且不依赖 routing → 可提前发起、重叠上一层计算。
3. **批量 fetch**(`ExpertCacheManager.admit_layer`):整层用 **1 次大 DMA**(CPU 侧 per-layer 连续 block,`ExpertStore.read_layer`)+ **1 次 scatter-dequant kernel**(`dequant_fp8_layer`,把 E 个专家散射到各自 slot),而不是逐专家 128×(3 memcpy + 3 dequant)。

### 2.2 诊断工具:分段 CUDA-event 计时
`ExpertCacheManager` / `MoERuntime` 里加了三个探针(默认关):
- `time_sync` → `flush_sync_time_ms`:在 `sync()` 的 `wait_stream` 两端打 event(compute stream 上),量 compute **空等 fetch** 的时间;
- `time_swaps` → `flush_swap_time_ms`:在 swap stream 上量 fetch 的 GPU 忙时 `S_fetch`;
- `time_segments` → `flush_segments`:把一次前向分成 `prefetch_sync / miss_fetch / expert_compute / other` 四段(compute stream 上直接计时,**不**用"wall = compute + fetch"这种相加假设——那个假设被证伪过,见 §5.2)。

`OffloadHarness._time_model` 给整个 `self.model` 前向打 event,得到 `T_model`;`other = T_model − 三段`。

复现:`python scripts/measure_prefill_streaming.py --model /root/models/qwen3-30b`

---

## 3. 实验与数据

### 3.1 streaming vs top-k:分段拆解(同负载,`T_model` via CUDA event)

| 配置 | T_model | miss | prefetch_sync | miss_fetch | expert_compute | other |
|---|---|---|---|---|---|---|
| **top-k**(预算,无预取) | 3544 ms | 4514 | 0 | **1453** | 1415 | 676 |
| streaming on-demand(无预取) | 3538 ms | 5381 | 0 | 1353 | 1485 | 701 |
| **streaming 批量**(整层) | **1832 ms** | 37 | 44 | 9 | 1159 | 620 |

**→ per-layer 批量 streaming vs top-k = 3544 / 1832 = 1.94×。**

读法:
- **expert_compute 三者基本一致**(1159–1485,差异是打点粒度噪声)——**计算是共享成本,不是差异来源**;
- top-k 付 **1453ms 的 on-demand miss_fetch,全在关键路径上**(只常驻少量、漏 ~87/层、逐个串行取);
- 批量 streaming 只付 ~50ms(sync 44 + miss 9)——fetch 完全被 overlap、且批量化;
- **单纯 streaming policy 不够**:on-demand streaming(3538)≈ top-k(3544)。优势来自**整层预取 + 批量 fetch**这套栈。

### 3.2 批量 fetch 消掉 CPU launch storm(为什么必须批量)

逐专家整层预取虽然零 miss,但 `other` 会暴涨——每层发起 128×(3 memcpy + 3 dequant)≈ 数百次 CPU launch,和 compute kernel 的 launch 抢 CPU,GPU 空转:

| full-layer 预取实现 | T_model | other |
|---|---|---|
| 逐专家 admit | 2971 ms | **1950 ms (66%)** ← launch storm |
| **批量 admit_layer** | **1817 ms** | **619 ms (34%)** ← storm 消失 |

批量化把 `other` 从 1950 塌回 ~619(≈ 纯 attention+router),`T_model` 降 1.63×。这坐实了"CPU memcpy 争用 vs kernel-launch 争用"是真瓶颈,批量是解药。

### 3.3 用户可感知的 TTFT(端到端,64 请求 burst)

同 harness / 同 KV 池 / 同 prompt,64 请求 burst 到达,各 512 prompt + 8 gen:

| 配置 | TTFT mean | p50 | p90 | max | queue_delay | own-prefill |
|---|---|---|---|---|---|---|
| top-k | 6826 ms | 6824 | 10914 | 10914 | 4097 | 2728 |
| **streaming 批量** | **3165 ms** | 3248 | **4811** | 4811 | 1579 | 1586 |

**→ 平均 TTFT 2.16×,p90 2.27×(6.8s→3.2s,p90 10.9s→4.8s)。**

TTFT = 排队延迟 + 自身 prefill。分解:own-prefill 2728→1586(1.72× 直接加速),queue_delay 4097→1579(2.6×)。**TTFT 降幅(2.16×)大于 prefill 计算加速(1.94×),因为更快的 prefill 还让队列排空更快 —— 队列复合效应。**

### 3.4 正确性
- `read_expert`(从 block 切片)与 `_read_disk` **字节级一致**(fp8 + int4);
- `dequant_fp8_layer`(批量 scatter)与逐专家 dequant **精确一致**;
- 端到端:批量 streaming vs 逐专家 logit **cos = 0.9987**(同权重,微小差异来自浮点求和顺序)。

---

## 4. 设计取舍:layer-major 驱动为什么不必做

FlexGen 式 layer-major(层外、子 batch 内,每专家整个 prefill 只取一次)本是自然的下一步。但批量 full-layer streaming 已经拿到它的核心收益(零 miss、fetch 藏住、无 launch storm、footprint 极小)。用批量 streaming 重跑跨-step consolidation(128 请求):

| 每 prefill step token 数 | step 数 | prefill | swaps |
|---|---|---|---|
| 8192 | 8 | 10.27 s | 36984 |
| 32768 | 2 | **8.12 s** | 12408 |
| 65536 | 1 | OOM | — |

8→2 step 仍有 1.26×,但这**就是调大 `max_num_batched_tokens`**(一个大 prefill step = 一次逐层遍历 = layer-major 的效果),是**参数**不是**驱动**。且这 1.26× 一半来自 GEMM 变大更高效、一半来自取数变少;真 layer-major 驱动只能拿"取数少"那半,而在大 batch 下 fetch 已藏住、再减半不省墙钟。**结论:不写自定义 layer-major 驱动,用「批量 streaming + 尽量大的 mnbt」即可**(仅当硬件/token-cap 逼你只能用极小 step 时才需要驱动)。

---

## 5. 走过的弯路(诚实记录)

### 5.1 int4 传输:无效(不是字节受限)
把专家传输从 fp8 降到 group-wise int4(fetch 字节再减半,CPU RAM tier 27→14.3 GiB,logit cos 0.996)。但 **prefill 墙钟和 streaming-vs-topk 比值都不变**(fp8 1.09/1.13× vs int4 1.08/1.13×)。因为 fetch 是**次数/overhead 受限**,不是字节受限——降字节不减操作数。int4 代码保留为一个干净的负结果 + 测量工具。

### 5.2 additive 拆解的错误(被直接计时推翻)
早期用 `W_compute = wall_serial − S_fetch`(假设 serial 下"wall = compute + fetch 完全不重叠")推出"prefill ~40% 暴露 fetch"。后来直接测 `sync_stall` 发现它只有 ~1–71ms(而非 S_fetch 的 ~1400ms)——说明 serial 下 fetch 也顺带重叠了大半,那个相加假设无效,40% 是伪影。**教训:用 compute-stream 上的直接分段计时(§2.2),不要用相加减法。**

### 5.3 与旧定位的勘误
`positioning_summary.md` 曾据成本模型估计"3090 prefill fetch-bound,layer-streaming 出不来"。本轮直接测量推翻:配合 fp8 + 整层预取 + 批量 fetch,fetch 被完全藏住(sync≈0),streaming 胜出 1.94× / TTFT 2.16×。原估计高估了 fetch 暴露、且未识别 launch-storm 才是真瓶颈。

---

## 6. 净资产(全部默认关,单测齐全)
- `Prefetcher.full_layer`:整层预取、无预测;
- `ExpertStore.read_layer` + per-layer 连续 block;`dequant_fp8_layer` scatter kernel;`ExpertCacheManager.admit_layer`:批量整层 fetch;
- 分段计时探针(`time_segments` / `time_sync` / `time_swaps` + `flush_*`);
- 权威复现脚本 `scripts/measure_prefill_streaming.py`。

开启方式:`runtime.prefetcher.enabled = True; runtime.prefetcher.full_layer = True`(需 fp8;int4/bf16 会回退逐专家)。
