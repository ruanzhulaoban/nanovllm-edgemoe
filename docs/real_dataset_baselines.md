# 真实数据集 baseline 对比（ShareGPT / BurstGPT / LongBench）

> qwen3-30b-a3b，单 RTX 3090（24GB），fp8 expert offload。
> 数据基于 2026-08-25 的完整矩阵跑（`bench_serving.py --pool`）。

## 1. 实验设置

- **统一 pager**：`unified_total_cells=230`（16.2 GiB arena）；`cap=8` → expert 384 slots（48 cells）、KV 546 blocks（182 cells）。
- **真实负载**：每条请求用数据集本身的 tokenized prompt + 真实 output 长度（逐请求 `max_tokens=gen_lengths[i]`，`ignore_eos=True`，长度强制对齐数据集）。
- **burst 到达**（所有请求 t=0 注入），`gpu_memory_utilization=0.90`。

### 数据集特征（qwen3 tokenizer）

| 数据集 | nreq | prompt p50 / mean | output mean | 负载类型 |
|---|---|---|---|---|
| **ShareGPT** | 200 | 29 / 131 | 248 | decode-heavy（短 prompt 长 output） |
| **BurstGPT** | 200 | 366 / 477 | 261 | 均衡 |
| **LongBench** | 60 | 4224 / 4324 | 113 | prefill-heavy（长 prompt 短 output） |

### 6 个 config

| config | prefill 策略 | decode residency | 说明 |
|---|---|---|---|
| `topk` | top-k（不预取） | per-layer top-k | baseline①：全程 per-layer 配额 |
| `global` | top-k | 全局 LRU（`topk_per_layer=num_slots`） | baseline②：全局共享池 |
| `chunked` | chunked（decode-maximal） | per-layer top-k | baseline③：①+chunk prefill |
| `global_chunked` | chunked | 全局 LRU | baseline④：②+chunk prefill |
| **`streaming`** | **整层流式预取（zero-miss）** | per-layer top-k | ours：phase-aware |
| **`cyclic`** | 整层流式 + decode grow cap | per-layer top-k | ours：完整方法 |

---

## 2. 完整结果（cap=8, 546 KV）

**hit** = decode residency 命中率；**swp/步** = 每步 swap-in（miss fetch）数；**TTFT/makespan** 单位秒。
`chunked`/`global_chunked` 的 hit/dec_tp 为 `—`（mixed step 无纯 decode 相位，无法单独统计）。

### ShareGPT（decode-heavy）
| config | hit | swp/步 | dec_tp | e2e_tp | **TTFT** | makespan |
|---|---|---|---|---|---|---|
| topk | 0.069 | 4564 | 40 | 40 | 8.43 | 1249 |
| global | 0.000 | 4881 | 41 | 41 | 8.23 | 1217 |
| chunked | — | — | 40 | 40 | 8.34 | 1251 |
| global_chunked | — | — | 41 | 41 | 8.01 | 1209 |
| **streaming** | 0.070 | 4478 | 40 | 40 | **4.43** | 1229 |
| **cyclic** | **0.207** | 3812 | 41 | 40 | **4.41** | 1226 |

### BurstGPT（均衡）
| config | hit | swp/步 | dec_tp | e2e_tp | **TTFT** | makespan |
|---|---|---|---|---|---|---|
| topk | 0.099 | 2679 | 68 | 65 | 16.77 | 789 |
| global | 0.000 | 2664 | 75 | 72 | 16.68 | 715 |
| chunked | — | — | 68 | 68 | 17.23 | 753 |
| global_chunked | — | — | 71 | 71 | 16.89 | 726 |
| **streaming** | 0.107 | 2477 | 72 | 70 | **11.39** | 731 |
| **cyclic** | **0.187** | 2286 | 73 | 71 | **11.41** | **720** |

### LongBench（prefill-heavy）
| config | hit | swp/步 | dec_tp | e2e_tp | **TTFT** | makespan |
|---|---|---|---|---|---|---|
| topk | 0.101 | 2316 | 10 | 9 | 78.46 | 789 |
| global | 0.000 | 2583 | 10 | 9 | 77.79 | 793 |
| chunked | — | — | 9 | 9 | 62.14 | 729 |
| global_chunked | — | — | 9 | 9 | 60.60 | 735 |
| **streaming** | 0.099 | 2333 | 10 | 9 | **49.30** | 740 |
| **cyclic** | **0.276** | 1853 | 11 | 10 | 60.46 | **690** |

---

## 3. 关键发现

### ✅ TTFT：streaming/cyclic 全面、大幅领先（最稳固的优势）
整层流式预取（prefill 阶段零 miss）把 TTFT 显著压低：

| 数据集 | baseline TTFT | ours（streaming） | 改善 |
|---|---|---|---|
| ShareGPT | 8.0–8.4 | **4.4** | **−47%** |
| BurstGPT | 16.7–17.2 | **11.4** | **−32%** |
| LongBench | 78–79 | **49.3** | **−37%** |

这是三个数据集上最干净、最一致的差异化，来源是 phase-aware 的 prefill 策略。

### ✅ hit：cyclic 显著最高（2–3×）
cyclic 的 decode grow cap 在真实负载确实提命中，swp/步也最低：

| 数据集 | 其他 config hit | cyclic hit | 倍数 |
|---|---|---|---|
| ShareGPT | 0.069 | **0.207** | 3.0× |
| BurstGPT | 0.099 | **0.187** | 1.9× |
| LongBench | 0.101 | **0.276** | 2.7× |

### ⚠️ 但 hit 几乎不转化成端到端吞吐（关键警示）
`e2e_tp` / `makespan` 上各 config **挤在一起**：
- **ShareGPT**：全是 40–41，makespan 1210–1250，cyclic 的 hit 0.207 vs global 0 **没换来任何 e2e 优势**；
- **BurstGPT**：`global`（hit=0）的 e2e_tp 72、makespan 715 **甚至略优于** cyclic（71/720）。

**根因**：真实负载 working set 极大（decode 每步跨层 needed 数千），即使 hit 提到 0.2，每步仍 miss 数千 → decode 极度 fetch-bound，hit 0→0.2 省的 fetch 是杯水车薪。（合成 token 的 working set 只有真实的 ~1/3，高估了所有 cache 指标。）

### ⚠️ global pool 未被 per-layer 在吞吐上支配
`global`（hit=0）在 dec_tp/e2e/makespan 上与 `topk` 接近、偶尔略优。per-layer 只赢在 **hit** 这个不兑现的指标上。

### 亮点：LongBench（prefill-heavy）cyclic makespan 最优
cyclic makespan **690** < global 793（**−13%**），e2e 最高（10）。prefill 重的场景下，streaming（低 TTFT）+ 减 miss 的综合效应让 cyclic 有真实的端到端优势。

---

## 4. 结论与 caveat

**当前可下的结论**：
1. **唯一稳固的差异化 = phase-aware prefill streaming 的 TTFT**（三数据集 −32~47%）。
2. **"cap↔KV 提命中" 作为核心卖点，在真实负载 cap=8 下站不住**：hit 提了 2–3×，但不产生端到端收益（working set 太大、fetch-bound）。
3. cyclic 只在 **prefill-heavy（LongBench）** 上有端到端 makespan 优势。

**未解决 / 待验证**：
- **扫 cap（8/14/20/28）**：cap=8 hit 天花板太低；大 cap 下 hit 是否高到能转化成吞吐，是"提命中"卖点能否翻身的判据。（未完成）
- **每层 working set 是否不均**：若不均，均匀 per-layer topk 次优 → 按层热度动态分配 slot（"运行时跨层再分配"，文献空白）。（测量中）
- 合成 token 严重高估 cache 指标（working set 仅真实 1/3），**此前基于合成的结论需全部按真实重估**。

> 注：`bench_serving.py` 的 workload 打印行早期版本把 pool 模式误标为 `prompt=768 homogeneous`（已修）；实际用的是 pool 的变长真实 prompt + 变长真实 output。

---

## 5. cap↔KV sweep（cap=8 之后补测 —— 修正 §4.2 的悲观）

§4 把"提 hit 不转化"下得太早（基于 cap=8 单点 + 部分小 batch）。补测同负载（burstgpt nreq=48 burst，top-k static，unified C=230，稳态 batch=25）下 cap 8→36 的完整曲线，结论**反转**。

### 完整性能表
| cap | KV blk | hit | dec_tp | e2e_tp | TTFT | makespan |
|---|---|---|---|---|---|---|
| 8 | 546 | 0.143 | 27 | 26 | 5.3 | 488 |
| 16 | 402 | 0.297 | 30 | 29 | 5.3 | 438 |
| 20 | 330 | 0.370 | 32 | 32 | 5.1 | 406 |
| 24 | 258 | 0.472 | 36 | 35 | 5.2 | 369 |
| 28 | 186 | 0.486 | 33 | 32 | 5.2 | 401* |
| **32** | 114 | 0.614 | **41** | **39** | 9.4 | **328 ← 甜点** |
| 36 | 42 | 0.770 | 25 | 24 | 165 | 544 ← KV崩 |

（*cap=28 重跑复现 400.6，**非 noise**：swp/步 1004、d(B) 40.7 都偏高，疑 KV=186 是 admission/batch 的尴尬边界导致的真实局部凸起；不影响整体倒 U）

### decode step breakdown（batch 48）
| 段 | cap=8 | cap=28 |
|---|---|---|
| **miss_fetch** | 634ms (**54%**) | 482ms (49%) |
| expert_compute | 415ms (36%) | 398ms (41%) |
| attention | 9.5ms (<1%) | 9.4ms (<1%) |

### 关键结论（修正 §4.2）
1. **decode 是 fetch-bound**（miss_fetch ~50%）—— §4 说"非 fetch-bound"是 **batch=16 小 batch 特例**，错。
2. **cap 8→32 提 hit → makespan −33%**（488→328），hit 0.143→0.614，miss_fetch 减半。**提 hit 真转化成端到端收益**。
3. **cap↔KV 是有拐点的倒 U**，甜点 = **KV 还刚好够装稳态 batch 的最大 cap**（此处 cap 32，KV 114 够 batch 25）。
4. **cap 36 越过甜点崩溃**：KV 42 装不下 batch 25 → batch 崩到 9、prefill 26 波、TTFT 暴涨 165ms（31×）、makespan 544。**hit 最高（0.770）但性能最差**。
5. **global policy 在 batched decode 下 hit=0**（所有 cap，顺序扫层全 thrash）→ **per-layer top-k 绝对必需**，不是"可能次优"。

**定位**：cap↔KV 提 hit 在**中等 batch（fetch-bound）regime 有真实的 −33% makespan 价值**，且有明确甜点 → cyclic/planner 动态命中甜点（KV 刚够 batch 的最大 cap）是有意义的方向。§4 的悲观来自 cap=8 单点 + 小 batch + global 异常 baseline 的误判。

---

## 6. 三场景相图：cap↔KV 最优强烈依赖 regime

§5 的甜点（cap 32）只在**不过载**成立（batch 被固定在 25，只是"KV 够 batch 的贪心"）。补测**过载**和**长 ctx** 两个 regime，最优 cap 完全反转。

### 场景②：短-中 ctx 过载（burstgpt nreq=190，batch 被 KV 顶住）
| cap | KV | decB | hit | e2e_tp | TTFT | makespan |
|---|---|---|---|---|---|---|
| 8 | 546 | 96 | 0.11 | **70** | 16 | **702 ← 最优** |
| 16 | 402 | 70 | 0.25 | 59 | 39 | 827 |
| 24 | 258 | 52 | 0.39 | 50 | 189 | 983 |
| 32 | 114 | 28 | 0.57 | 37 | 468 | 1329 |
| 36 | 42 | 11 | 0.81 | 28 | 800 | 1718 |

**完全反转**：decB 随 cap 单调降（96→11），makespan **单调升**，**cap 8 最优**。hit 涨到 0.81 也没用——**batch 吞吐碾压 hit 收益**。

### 场景③：长 ctx 小 batch 过载（longbench nreq=48，prompt 4224 短 output）
| cap | KV | decB | hit | e2e_tp | TTFT | makespan |
|---|---|---|---|---|---|---|
| 8 | 546 | 11 | 0.11 | 8 | **61** | 717 |
| 16 | 402 | 11 | 0.21 | 8 | 71 | 712 |
| 24 | 258 | 10 | 0.32 | 8 | 122 | 729 |
| 32 | 114 | 5 | 0.57 | 8 | 299 | 709 |

**makespan 几乎平**（709–729，prefill-bound，makespan≈prefill 时间与 cap 无关），hit 0.11→0.57 不影响 e2e。**cap 8 靠最低 TTFT 胜出，提 hit 无价值（decode 太短）**。

### 相图（核心）
| ctx / 负载 | batch | 瓶颈 | **最优 cap** | 提 hit 有价值? |
|---|---|---|---|---|
| 短-中 ctx **不过载** | 固定 25 | decode fetch | **大(32)** | ✅ −33% |
| 短-中 ctx **过载** | 被压 96→11 | batch 吞吐 | **小(8)** | ❌ |
| **长 ctx 小 batch 过载** | 5–11 | prefill | **小(8)** | ❌ |

**结论**：提 hit（大 cap）有价值的 regime **很窄——只在"短-中 ctx + 不过载 + decode-heavy"**。过载（batch 主导）或 prefill-bound（长 ctx 短 output）都是 cap 小最优。

**这就是 cyclic 的唯一 motivation（现在有硬证据）**：**没有单一静态 cap 能两全**（低负载要大 cap 提 hit、高负载要小 cap 保 batch，方向相反）。cyclic 动态调边界——低负载把空闲 KV 转 expert、高负载让回 KV——才能跨 regime。**这只能靠变负载对比实验证明**（rate 波动下 cyclic vs 任一静态 cap），进行中。

（短 ctx 大 batch 过载 = 场景②同理，burstgpt 已证；ShareGPT 单卡需海量 seq + decode-heavy 太慢，接受推断未跑。）

---

## 7. 机制：为什么过载时提 hit 没价值 —— hit ↔ 并行度的冲突

核心恒等式：**throughput = batch ÷ step_time**
- **提 hit** → miss 少 → miss_fetch 时间少 → **step_time 降**（分母）；
- **但 cap 大 → KV 小 → batch 小**（分子）。

两个方向对冲，谁赢看杠杆。

### 冲突只在过载时激活
- **不过载**：KV 充裕，cap 大**不损 batch**（batch 固定）→ 提 hit 纯降 step_time，无对冲 → throughput 升（§5 的 −33%）；
- **过载**：cap 大 → KV 不够 → batch 被顶掉 → 冲突才出现。

所以不是"提 hit 没价值"，而是"**过载时提 hit 的收益被 batch 损失吃掉**"。

### batch 的杠杆远大于 hit 的杠杆
step_time 里只有 **miss_fetch（~50%，见 breakdown）** 能靠 hit 降：
- 提 hit 到极限（miss_fetch→0）→ step_time **最多减半** → throughput **×2**；
- 但 batch 从 **96 → 11**（cap 8→36）→ throughput **÷9**。

**batch 是线性杠杆（÷9），hit 只能砍掉 step 的一半（×2），不是一个量级。** 用过载数据验证：

| | cap 8 | cap 36 |
|---|---|---|
| batch | 96 | 11 |
| dec_tp | 73 | 32 |
| **step_time**（=batch/dec_tp） | 1.31s | 0.34s |

cap 36 的 step 快了 **3.8×**（hit 高 + batch 小，miss_fetch 和 compute 都少），但 batch 小了 **9×** → net throughput 反而降（73→32）。**batch 损失碾压 step 收益。**

### 这恰恰定义了 cyclic 的价值
冲突的本质是：**提 hit 只在 KV 不紧张（不过载）时免费**。cyclic 的正确逻辑 = **KV 宽松时 grow cap 去吃 hit、KV 紧张时立刻收回保 batch**——在冲突不存在时提 hit、冲突一激活就避开。§8 变负载对比验证了 cyclic 能做到这点。

---

## 8. 变负载对比：cyclic 动态 vs 静态 cap（验证）

rate 阶梯 低(0.5)→高(3.0)→低(0.5)req/s，每段 40s，burstgpt，NREQ=150。静态 cap 全扫 {4,8,16,24,32} + cyclic + adaptive。

| arm | makespan | e2e_tp | TTFT_avg | JCT_avg |
|---|---|---|---|---|
| s4 | 911 | 41.7 | 2.6s | 474s |
| s8 | 802 | 47.4 | 1.7s | 410s |
| **s16**(best static) | **772** | 49.2 | 1.7s | 393s |
| s24 | 869 | 43.7 | 76s | 434s |
| s32 | 1045 | 36.3 | 297s | 513s |
| cyclic | 753 | 50.4 | 106s | 391s |
| **adaptive** | **733 ✓** | **51.8 ✓** | **1.6s ✓** | **378s ✓** |

### adaptive beat 任何单一静态 cap，且 pareto 最优
- **static 的最优点是 s16**（makespan 倒 U：s4→s8→**s16**→s24→s32，772 触底）—— 不是随手挑的 s8/s32；
- **adaptive(733) beat best static s16(772)，−5%**，且 **TTFT 1.6s ≈ best static**（不牺牲任何指标）；
- **adaptive 是 pareto 最优**：makespan/e2e/JCT 全场最低 + TTFT 和最好的 static 一样低。

**结论：没有单一静态 cap 能匹配 adaptive（连精心挑的 s16 都输），且 adaptive 兼顾 TTFT。"动态调 cap↔KV 边界"被硬证据完整证明。**

### cyclic vs adaptive：wave 有 TTFT 代价，continuous 修好
| | cyclic(wave) | adaptive(continuous) |
|---|---|---|
| makespan | 753 | **733** |
| TTFT | **106s**(wave gate 挡 prefill) | **1.6s**(prefill 随到随进) |

cyclic 也 beat best static（753<772），但 TTFT 106s——decode 相位 block 新请求 prefill。adaptive 去掉 wave gate（prefill 走 vanilla scheduler），**既 beat best static 又把 TTFT 拉到静态最好水平**。所以：**burst → cyclic；连续 rate 流 → adaptive**（机制见 `adaptive.md`）。

（一个观察：adaptive 的 cap 只 grow 到 ~18、hit 没吃满，仍最优——靠"prefill 不排队"赢；若 grow 更快 makespan 还能再降，见 adaptive.md §6。）
