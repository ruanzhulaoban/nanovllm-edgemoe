# 支柱 2 详细实验:cap↔KV 划分 + 相位化服务 + phase 切换

> 本文汇总支柱 2 的全部实验(问题、方法、数据、配置、数据集)。主总览见 [README.md](README.md)。
> 所有实验:Qwen3-30B-A3B(48 层,Top-8/128),fp8 传输量化,单张 RTX 3090 24GB,专家权重在 CPU-RAM 层,
> 按需流式送 GPU。除非注明,统一配置见文末 §6。

三个被对比的策略,贯穿全文:

| 记号 | 策略 | prefill | decode | 调度 |
|---|---|---|---|---|
| **S1** | **我们的设计** | per-layer **streaming** | top-k | exclusive + **Part 2(a) 少而大的波** |
| **S2** | topk 基线 | top-k | top-k | exclusive |
| **S3** | chunked 基线 | chunked(decode-maximal)| top-k | 混合步 |

---

## 1. cap↔KV↔TTFT 权衡面(motivation)

**问题.** `cap`(每层常驻专家数,= num_slots/L)和 KV 池共享 HBM。到底 TTFT 和吞吐各自吃哪个旋钮?

**实验(`bench_serving.py`,streaming,nreq=48,gen=96,cap×KV 网格,KV 固定 GiB 独立扫).**

| | 结论 | 数据 |
|---|---|---|
| **TTFT** | 只吃 **cap**(streaming floor),KV 无关 | streaming:cap=4→8.4s,cap≥8→**4.8s**;topk 全程平 7.5s(cap 不敏感)|
| **吞吐(e2e_tp)** | 吃 **cap 和 KV 两者** | cap=16:kv=4→77,kv=6→102;cap=4:kv=4→44,kv=6→73 |

- **streaming 有 cap floor**:窗口需 `depth×E ≈ 2×128 = 256` slot 常驻;cap=4(192 slot)装不下 → streaming 反而 **+9% 更慢**;cap≥8(384 slot)才兑现 **−35%**(prefill_s / TTFT)。
- 含义:**prefill/TTFT 想要 cap(≥floor),decode/吞吐想要 cap↔KV 平衡** → 两个相位对 HBM 的最优分配**对立** → 静态划分次优 → 需要相位化 / 动态划分。图:[figures/cap_kv_ttft.png](figures/cap_kv_ttft.png)。

**约束下的真实权衡曲线(固定总 HBM,auto-KV:cap↑→KV↓;固定过载 nreq=200 同构;`bench_serving --kv auto`).**
上面的面是 cap、KV 独立扫的偏导;真正的权衡是**固定预算沿 cap↔KV 对角切**。固定过载下:

| cap | KV blk | **dec_tp** | e2e | makespan | TTFT |
|---|---|---|---|---|---|
| 8 | 546 | 111 | 80 | 156 | 23.8 |
| 12 | 471 | 121 | 87 | 145 | 27.7 |
| **14** | 435 | **131** | **92** | **137** | 30.2 |
| 16 | 399 | 122 | 87 | 144 | 31.5 |
| 20 | 326 | 118 | 85 | 147 | 39.7 |

- **吞吐是干净的倒 U,峰值 cap=14**:cap<14 decode **miss-bound**(cap 越大越好);cap>14 **concurrency-bound**(KV 越大越好)。
- **前提是过载**:nreq=96(不过载,低 cap 端 KV 白给)时是单调升;必须**固定负载 + 全程过载**才有可比性和倒 U。
- **不同指标最优点不同**:TTFT 单调升(24→40s,要**小 cap 大 KV**,admission 快);吞吐/makespan 峰在 **cap=14**;jct/p99 在 cap=16。**这就把"prefill(要 TTFT)vs decode(要吞吐)想要不同 cap"量化了 → 动态划分的收益 = 两个最优点之间的距离。** 图:[figures/cap_kv_constrained.png](figures/cap_kv_constrained.png)。

---

## 2. 相位化执行:streaming prefill + topk decode

**设定.** prefill 步用 `LAYER_STREAMING`(整层预取,支柱 1),decode 步用 `ALL_LAYER_TOPK`(每层常驻 top-cap 热专家)。
两者在同一个 slot 池上按步交替(exclusive 调度)。相位切换由 `runtime.phase_aware_policy` 驱动。

- **正确性**:config A(streaming prefill+topk decode)vs config B(全 topk)logit cos **0.999**,相位过渡路径无误。
- **decode 存储已确认正确**(`confirm_topk`):hit ≈ min(1, cap/E),cap 够就饱和;**decode 不需要 prefetch**(命中由驻留提供)。
  - 附带发现:纯 LRU 驱逐比理论上限低 ~0.02–0.15(cap 越大越明显)→ 频率感知驱逐是个零 DMA 的优化点(未做)。

---

## 3. Phase 切换开销(我们独有的新问题)

**问题.** streaming 每层拉满专家,会把 decode 的热集**清空**;切回 decode 时头几步要**从冷 re-warm**。没有 prior art
组合过"streaming prefill + topk decode",所以这个"两种专家缓存策略在共享池上交替 → 切换 re-warm"是我们造出来的问题。

**单次切换成本(`switch_cost.py`,同构过载 cap=8/KV=170/nreq=96).**

| 距切换 | hit | swaps/步 | step_ms |
|---|---|---|---|
| d=1(切后第一步)| **0.06** | 1507 | **847** |
| steady | 0.30 | 721 | 482 |

切后第一步命中从 0.30 塌到 **0.06**,step +76%,~5 步才恢复。

**聚合成本随 gen 异构性放大(`switch_headroom.py`,过载,streaming).**

| gen 分布 | 切换数 | re-warm | % makespan |
|---|---|---|---|
| homogeneous(全 96)| 14 | 1.6s | **1.0%** |
| uni[48,144] | 51 | 30.4s | **11.9%** |
| uni[16,176] | 47 | 24.7s | **9.6%** |
| longtail | 47 | 20.6s | **7.0%** |

机制:异构输出长度 → 序列零散结束 → KV 零散释放 → prefill 零散注入 → **细波、频繁切换** → re-warm 累积到 **7–12%**。

### 两个减小开销的旋钮(可插拔)

**Part 1(`runtime.switch_p1`):prefill→decode 边界预取.** scheduler 提前知道"本 prefill 是最后一步"
(`prefill_is_last`:剩余 KV 装不下下一个 request);在最后 `depth` 层把浪费的环绕预取**改向预取+pin decode top-k**,
用最后几层的重计算盖住。**结果:撞 pool 墙,失败。** 只能预热 `(num_slots−depth·128)/cap ≈ 16/48` 层,且预热 top-8
也只到 steady(E≈27>8)→ 天花板 ~2–4%,实测 d=1 无改善。**代码留着、开关默认关。**

**Part 2(a)(`scheduler.switch_p2` + `switch_p2_low`=0.5):少而大的波.** 滞回状态机:prefill 波只在 KV 用量
**降到 ≤ low 才开**,一旦开波填满 KV 再停 → 把频繁小波合并成少数大波 → **切换次数大降**,绕开 pool 墙。**结果:大胜。**

异构(longtail)过载 nreq=96(`fastswitch_p2.py`):

| | 波数 | re-warm | ttft | ttft_p99 | jct | e2e | makespan |
|---|---|---|---|---|---|---|---|
| p2 OFF | 37 | 8.7% | 38.8 | 138 | 129.4 | 35 | 258.7 |
| **p2 ON low=0.5** | **4** | **1.7%** | **30.4** | 146 | **98.3** | **38** | **238.4** |

→ 波 37→4,re-warm 8.7%→1.7%,**JCT −24%、TTFT −22%、makespan −8%、e2e +9%**(代价:ttft_p99 138→146,批量波尾部)。

---

## 4. 三策略对比(主结果)

### 4.1 同构过载(nreq=96,gen 全=96,~2.3× 过载)— `overload3.py`

| 策略 | ttft_avg | ttft_p99 | dec_tp | e2e_tp | makespan |
|---|---|---|---|---|---|
| **S1 streaming** | **25.9** | **114** | **66** | **56** | **161** |
| S2 topk | 35.4 | 137 | 61 | 49 | 184 |
| S3 chunked | 55.0 | 149 | 47 | 47 | 198 |

同构下切换稀疏,S1 无需 p2 已全赢;**S3(chunked)最差**(decode-maximal 在紧 KV 下饿死 prefill,p99≈makespan)。

### 4.2 异构过载(nreq=96,longtail,~2.3× 过载)— `het3.py` / `het3_p2.py`

**无 p2(暴露问题):S3 反超**
| 策略 | ttft | ttft_p99 | jct | e2e | makespan |
|---|---|---|---|---|---|
| S1 streaming(无p2)| 38.9 | 138 | 129.7 | 35 | 259 |
| S3 chunked | 41.1 | **127** | **120.9** | **37** | **247** |

**加 Part 2(a)后:S1 反超回来(单 run 直接对照,同 gens)**
| 策略 | ttft | ttft_p99 | jct | e2e | makespan |
|---|---|---|---|---|---|
| **S1 streaming+p2** | **30.1** | 144 | **97.3** | **38** | **236.7** |
| S2 topk | 46.2 | 155 | 144.0 | 33 | 277.6 |
| S3 chunked | 42.5 | **129** | 125.0 | 35 | 257.2 |

→ **S1 vs S3:ttft −29%、jct −22%、e2e +9%、makespan −8%(4/5 赢)**;S3 只在 ttft_p99 扳回(重过载大波尾部)。

### 4.3 跨分布鲁棒性(nreq=64,~1.5× 过载,S1@low=0.5 vs S3)— `het_sweep.py`

| gen 分布 | jct | makespan | ttft | ttft_p99 |
|---|---|---|---|---|
| longtail | −24% | −14% | −52% | −41% |
| uni[16,176] | −27% | −12% | −52% | −46% |
| uni[40,150] | −32% | −20% | −57% | −47% |

**3/3 分布 S1 全指标赢 S3**。注:ttft_p99 的**损失只在重过载(nreq=96 大波)出现**;中过载下 S1 连 p99 都赢。

**阈值扫(longtail,streaming)**:
| switch_p2_low | ttft | p99 | jct | makespan | waves |
|---|---|---|---|---|---|
| OFF | 11.6 | 56 | 87.1 | 181 | 14 |
| 0.4 | 9.0 | 32.5 | 65.9 | 161 | 2 |
| **0.5** | **9.0** | **32.2** | 66.0 | 160 | 2 |
| 0.6 | 9.5 | 53.5 | 66.6 | 160 | 3 |

任何 low ≫ OFF;**0.4–0.5 稳健甜点**(0.6 太急、p99 回升;0.3 太延迟)。默认 **0.5**。

### 4.4 一个可解释性说明:为何 JCT 降 22% 但 makespan 只降 8%
`makespan = max(finish)`(整批墙钟,由**最后完成的长请求**决定);`mean JCT = mean(finish)`(平均用户延迟,由**多数短请求**主导)。longtail 里 70% 是短请求 → p2 把它们大幅前置 → 平均延迟(JCT)降得多;而 makespan 由 30% 长请求的生成长度卡着 → 降得少。**JCT 降幅 > makespan 降幅是好信号:平均用户体验的改善比原始批吞吐数字反映的更大。**

---

## 5. 结论

- **同构过载**:S1(streaming)直接全赢。
- **异构过载**:S1 无 p2 会输给 chunked(切换税 7–12%);**加 Part 2(a) 后 S1 全面反超 chunked 且跨分布稳健**。
- **机制**:靠"减少切换**频率**"(Part 2a,绕开 pool 墙),而非预取(Part 1 撞墙)。
- **两个可插拔开关**:`runtime.switch_p1`(Part 1,默认关、天花板低)、`scheduler.switch_p2`+`switch_p2_low`(Part 2a,赢家)。

---

## 6. 统一实验配置 + 数据集

**系统配置(除非注明)**:
- 模型 Qwen3-30B-A3B,fp8 传输量化,RTX 3090 24GB;专家在 CPU-RAM 层。
- **cap=8**(num_slots=384),**KV=170 blocks(4 GiB)**,`gpu_memory_utilization=0.92`,`max_num_seqs=1024`,`max_num_batched_tokens=8192`,block_size=256。
- prompt 长度 768,**burst 到达**(t=0 全到,一批做完再来下一批),每臂主跑前**清 prefix cache**(否则第二臂偷第一臂的 KV,结论失真)。
- 正确性用 **logit cos**(不用 token 相等 —— offload 的浮点重排会导致 argmax 级联)。

**过载程度**:并发容量 B ≈ KV/blocks_per_seq ≈ 170/4 ≈ **42**。
- **nreq=96 → ~2.3× 过载**(重,队列 ≈ 并发数);**nreq=64 → ~1.5×**(中)。

**⚠️ 数据集全为合成(synthetic),paper 前需换真实分布验证。**
- **Prompts**:`make_prompt(768, period=50000, seed=r)` = `[100+(seed+i)%50000]` —— 768-token 合成序列,seed 各异(无 prefix 共享),高多样性(prefill 覆盖 ~全部专家)。
- **输出长度分布**(异构性的关键维度):

| 名称 | 定义 | mean |
|---|---|---|
| homogeneous | 全 = 96 | 96 |
| longtail | 70% U[24,56] + 30% U[160,280] | ~95 |
| uni[16,176] | 均匀[16,176] | ~92 |
| uni[40,150] | 均匀[40,150] | ~96 |
| uni[48,144] | 均匀[48,144] | ~97 |

**实验脚本 —— 统一到 `scripts/bench_serving.py`**(cap×KV 面 + 三策略 + phase-switch 旋钮 + 异构 gen 都参数化了):
```bash
# cap↔KV↔TTFT 面(§1)
bench_serving.py --caps 4 8 12 16 --kv 4 6 8 --configs streaming topk --out surface.json
# 三臂同构过载(§4.1)
bench_serving.py --caps 8 --kv 4 --nreq 96 --gen 96 --configs streaming topk chunked
# 三臂异构 + Part 2(a)(§4.2)
bench_serving.py --caps 8 --kv 4 --nreq 96 --gen-dist longtail --configs streaming chunked topk --switch-p2
# 鲁棒性(§4.3):循环不同 --gen-dist {longtail,uni16_176,uni40_150} 与 --switch-p2-low
```
关键旋钮:`--configs {topk,streaming,chunked}`、`--switch-p1`、`--switch-p2 [--switch-p2-low L]`、
`--gen-dist {homogeneous,longtail,uni16_176,uni40_150}`(异构才能让 switch_p2 发挥)。
`--switch-p2` 全局作用于所有 exclusive 配置(topk 也吃到,即 topk+p2;要纯 topk 基线就单独跑 topk 不带此旗)。

**剩余的独立诊断脚本**(逐步/逐层 instrumentation,不参数化):`switch_cost.py`(单次切换 re-warm 曲线)、
`confirm_topk.py`(decode 存储正确性 hit≈min(1,cap/E))。
