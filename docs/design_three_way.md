# 三路 HBM 划分设计:KV | 全层 top-k | prefill 滚动缓冲

> 批量边端 MoE(Qwen3-30B-A3B,单张 24GB GPU)的动态显存划分与相位化专家缓存。
> 背景与前作差异见 [`positioning_summary.md`](positioning_summary.md);成本模型见 [`cost_model.md`](cost_model.md)。

---

## 0. 显式硬件假设(不藏)

**prefill 的 layer-streaming 重叠只在 PCIe 够快 / prefill chunk 够大时兑现。** 3090(PCIe4,默认 chunk 4096)上 per-layer fetch(13.8ms)> compute(8.6ms),重叠盖不住(见 positioning_summary §3)。本设计把 **prefill chunk 大小 `T_chunk`** 和 **PCIe 带宽**作为显式输入:交叉点 `T* ≈ swap_ms/c_cmp`;`T_chunk ≥ T*` 时 prefill 缓冲才有意义,否则退化为"最小缓冲、认 PCIe-bound"。**decode/过载那半不依赖此假设。**

---

## 1. 为什么要三路,而不是两路

单请求系统(DuoServe/WiSP)一个请求先整段 prefill 再整段 decode,**一块 expert cache 分时切换布局即可**。但我们的卖点是**连续批处理**:同一 step 里既有 prefill 中的请求、也有 decode 中的请求,而两个相位要的缓存布局不同:

| 相位 | 想要的布局 | 特征 |
|---|---|---|
| prefill | 小滚动窗,逐层覆盖全工作集(~86),层间预取重叠 | 高 churn,短驻留 |
| decode | 全 48 层各驻留 top-k 热专家 | 低 churn,长驻留 |

**两者不能同时是同一块物理缓存的组织方式 → 拆成三个共存的池,只调大小、不切布局。**

---

## 2. 三个池的定义与内存账

HBM(专家侧)切成两个专家池 + KV:

| 池 | 符号 | 大小(专家数) | 组织 |
|---|---|---|---|
| decode 全层 top-k | `cap_decode` | `cap_decode × 48`(每层 cap_decode 个,常驻) | 持久,LRU/hotness |
| prefill 滚动缓冲 | `buf_prefill` | `buf_prefill` 个总槽(跨层复用) | 环形双/多缓冲 |
| KV cache | `KV_blocks` | 见下 | paged,block=256 |

**内存账(从 `KV_BLOCKS` 表反解,全表 ±0.4% 吻合):**

```
resident_experts = cap_decode × 48 + buf_prefill
KV_blocks        = 768 − 0.374 × resident_experts        # 768 = 专家池空时的 KV 上限
max_concurrency  = KV_blocks / blocks_per_seq             # blocks_per_seq = ceil((ctx+gen)/256)
```

一个"每层 1 专家"的 decode 槽 ≈ 18 个 KV block;一个 prefill 缓冲槽 ≈ 0.374 block。**这条等式让控制器能把任意 (cap_decode, buf_prefill) 直接换算成并发上限,再喂进 decode 成本模型。**

---

## 3. 物理布局与"交织 step"如何工作

一个 step 里,设 prefilling token 集合 `P`、decoding token 集合 `D`,逐层计算时:

1. **gate 后按专家分组**(P、D 各自分组)。
2. **decoding token(D)**:命中 `cap_decode` 常驻槽的直接算;未命中的专家 → 走 **decode miss 路径**(临时 stream,算完即弃,不占 prefill 缓冲)。命中率由 `hit_decode(cap_decode, E_decode(batch))` 预测。
3. **prefilling token(P)**:该层全工作集(~86)通过 `buf_prefill` 环形缓冲**逐层流式覆盖**;算本层时预取下一层(`T_chunk ≥ T*` 才藏得住)。
4. **两个专家池槽位互不重叠** → 交织 step 无冲突;唯一共享资源是 PCIe 带宽(prefill 预取流 + decode miss 流竞争),由调度器排序(prefill 预取优先级低于 decode miss,避免 decode 卡顿)。

> 若某 step 纯 decode(无 P):`buf_prefill` 可临时借给 `cap_decode` 或 KV(见 §4 借用)。纯 prefill 同理。

---

## 4. 控制策略:谁定每个池

复用现有 `CapController` + `CostModel`,把单一 `cap` 升级为向量 `(cap_decode, buf_prefill)`:

- **`cap_decode`(主 cap↔KV 杠杆)**:由 **decode 成本模型 + measure-B** 驱动——就是现有 DEC_tp 倒 U 的最优点。观测 `(rate, batch, kv_util, decode_frac)`,用 `§2` 等式把候选 `cap_decode` 映射到 `KV_blocks → max_concurrency → DEC_tp`,取 argmax。**这是已验证的部分。**
- **`buf_prefill`(相位覆盖旋钮)**:
  - `T_chunk ≥ T*`:设为覆盖 2 层全工作集(≈ 2×86 = 172 槽 ≈ 64 block),换取层间重叠。
  - `T_chunk < T*`(如 3090):设为最小(双缓冲 = 2 槽),认 PCIe-bound,把省下的 HBM 全给 KV/decode。**这就是 3090 上的诚实退化。**
- **相位借用(动态)**:按 EWMA 的 `decode_frac`:
  - decode-heavy(`decode_frac→1`)→ `buf_prefill` 缩到最小,腾出的槽给 `cap_decode` 或 KV。
  - prefill-heavy → `buf_prefill` 涨到覆盖尺寸,`cap_decode` 可暂缩(decode 请求少,top-k 价值低)。

**目标函数按 SLO 选**:延迟敏感 → 最小化 TTFT(排队项,见 cost_model §7e);吞吐 → 最大化 DEC_tp。

---

## 5. 重配置:触发、代价、防抖

- **粒度**:每 `eval_interval_s`(默认 2s)评估一次,**绝不每 step 重配**。
- **代价**:改 `cap_decode` = evict/load 专家(≈ Δ槽 × 每专家 fetch);改 `KV_blocks` = free/alloc paged block(便宜);改 `buf_prefill` = 只改环形缓冲边界(几乎免费)。
- **防抖**:复用 `CapController` 的 `ewma_alpha=0.25`、`min_gain=0.08`、`confirm_evals=2`——收益不足阈值不动;regime 切换带 hysteresis。
- **安全**:任何候选 `(cap_decode, buf_prefill)` 必须满足 `resident_experts ≤ 2048`(768/0.374,即 KV_blocks ≥ 0)且 `KV_blocks ≥ 当前在跑序列占用`,否则拒绝(never-OOM,never-evict-live-KV)。

---

## 6. 映射到现有代码

| 模块 | 现状 | 改动 |
|---|---|---|
| `expert_offload.py` `MoERuntime`/`OffloadedExperts` | 单 `cap` 缓存,misses 串流 | 拆成 `decode_cache`(持久,cap_decode×48)+ `prefill_ring`(buf_prefill);forward 里 P/D 分流(§3) |
| `cost_model.py` | 有 decode/prefill 双 lane、hit、swaps | 加 `kv_blocks_from(cap_decode, buf_prefill)` = 768−0.374×… ;`max_concurrent_batch` 改吃它 |
| `controller.py` `CapController` | 选单 `cap` | 选 `(cap_decode, buf_prefill)`;`greedy_cap_search` 扩成 2 维(或 cap_decode 主搜 + buf_prefill 由 decode_frac 规则定) |
| `offload_harness.py` | `gpu_cache_experts=cap` | 接受 `(cap_decode, buf_prefill)`;telemetry 里加 `decode_frac`、两池占用 |

---

## 7. 待验证(设计先行,实验后补)
1. **交织 step 的 PCIe 竞争**:prefill 预取流是否真会拖慢 decode miss?→ 需优先级调度验证。
2. **相位借用的抖动**:`decode_frac` 波动会不会导致 `buf_prefill` 反复涨缩?→ hysteresis 参数需实测。
3. **`cap_decode` 二维搜索**:是否 buf_prefill 用规则定、只对 cap_decode 一维贪心就够(降复杂度)。
4. **(硬件)** prefill 交叉点 `T*` 实测(chunk×cap 扫描),决定 §4 的 `buf_prefill` 分支。

---

## 8. 一句话
**把两路 cap↔KV 升级成三路 `KV | 全层top-k | prefill缓冲`,用 §2 的内存等式统一换算、用现有控制器统一调度;交织 step 靠"两池槽位不重叠 + PCIe 优先级"收口。decode/过载半立即可建,prefill 半按硬件假设显式退化。**
