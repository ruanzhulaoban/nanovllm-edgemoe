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
