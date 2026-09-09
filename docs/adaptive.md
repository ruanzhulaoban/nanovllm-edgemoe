# Adaptive：连续双向 cap↔KV 自适应控制器

> 变负载（rate 流）serving 下动态调 expert-cache↔KV 的 HBM 边界。
> 相对 cyclic（wave-based）的核心优势：**prefill 随到随进（低 TTFT）+ 按 KV 余量提 hit**，两头都占。
> 实测（burstgpt 变负载）：makespan/e2e/JCT 全场最优，TTFT 1.6s ≈ 静态小 cap。见 `real_dataset_baselines.md §8`。

---

## 1. 定位

不像 cyclic 有 prefill/decode 相位，adaptive **无相位**——每个 decode step 后跑一次控制律，只看一个信号（`free KV`），决定这一步把 cap↔KV 边界往 expert 挪一格、往 KV 挪一格、还是不动。

## 2. 核心控制律

```python
def _adaptive_control(self) -> None:
    free = len(block_manager.free_block_ids)                      # 当前空闲 KV blocks
    headroom = sum(max(0, ceil((s.num_prompt_tokens+s.max_tokens)/bs) - len(s.block_table))
                   for s in self.scheduler.running)              # running seq 未来还要用的 KV
    low  = headroom + self.adaptive_buffer                       # 下水位
    high = low + 3 * blocks_per_cell                             # 上水位(滞后带)
    if free < low  and expert_cells > min_cells:                 # KV 紧
        self.cache.unpin_all(); self.shrink_cap(1)              #   → expert 让位给 KV
    elif free > high and not self.scheduler.waiting:            # KV 闲且无排队
        grown = self.grow_cap(1)                                #   → KV 转 expert
        if grown: self.cache.topk_per_layer = ...              #   bump 每层驻留预算
```

每步只用 `free KV` 一个信号，决定 shrink / grow / 不动三选一。

## 3. 技术点

### 3.1 双水位滞后带（hysteresis）—— 防震荡
- `low = headroom + buffer`：free 跌破它 → KV 紧 → shrink；
- `high = low + 3·blocks_per_cell`：free 超过它 → KV 闲 → grow；
- **中间带（low ≤ free ≤ high）什么都不做**。

单阈值会让 free 在阈值附近抖动时 grow/shrink 反复翻转（每次翻转有 topk 重算 + eviction 开销）。留 `3·bpc` 缓冲带，free 必须明显偏离才动。

### 3.2 headroom 保护 —— 不抢 running seq 的 KV（防抢占）
`headroom = Σ max(0, ceil((prompt+max_tokens)/bs) − 已分配block)`。每个 running seq 未来还要边生成边占 KV（max_tokens 是上界）。`low` 从 headroom 起算 → **shrink 永不抢 running seq 将要用的 KV**，否则该 seq 下一步没 block → 抢占/重算抖动。

### 3.3 buffer —— 给新到达请求留 admission 余量
`adaptive_buffer`（默认 12 blocks）是 headroom 之上的额外缓冲。free 低于 `headroom + buffer` 就 shrink 腾 KV，**提前**给可能到达的新请求留空间，而非等 KV 耗尽才反应。

### 3.4 shrink / grow 的额外闸门
- **shrink**：`expert_cells > min_cells`（不 shrink 到低于起步 min-cap，保底 expert cache）；`unpin_all()`（shrink 要 evict expert slot，不能有 pinned）；
- **grow**：`free > high AND not waiting`（保留）。曾误判此闸门掐死深过载的 grow 并移除（F3)，结果 adaptive 反而 962→1015：过载波间 free 瞬时冲高导致 grow→shrink 抖动。K 实验 hit 不动的真因是池满、无 free KV 可 grow，非闸门之过。

### 3.5 ±1 cell/步 —— 渐进，不激进
每步最多翻 1 个 super-cell（=3 blocks / 8 slots），平滑跟随。稳但**响应慢**（实测低负载段 cap 只 grow 到 ~12，40s 内一步步没到高位）——当前优化点（步长可随 free KV 富余程度自适应加大）。

### 3.6 无 wave gate —— 低 TTFT 的根源（vs cyclic）
**adaptive 完全不碰 scheduler 的 prefill gate**。prefill 走 vanilla nano-vllm 的 iteration-level admission：只要 KV 够，新请求随到随 admit。这就是 adaptive TTFT 1.6s（而 cyclic 106s）的原因——没有"decode 相位 block prefill"的 wave gate。**cyclic 把 grow 和 prefill 独占绑在一个相位；adaptive 把两者解耦**，grow/shrink 只通过 KV 余量间接协调，不停 prefill。

### 3.7 底层：零拷贝边界移动 + topk 联动
- `grow_cap/shrink_cap` 翻的是 **super-cell**（unified pager 里 cell = LCM(9MiB slot, 24MiB block)，KV 和 expert **别名同一块 arena**），翻转只改 `is_expert[c]` 标记 + 更新 free_block_ids / expert slot 列表，**metadata-only 零数据拷贝**；
- 翻完 bump `topk_per_layer = min(num_slots//L, expert_slots//L)` —— 保证新增 slot 真进每层驻留预算、能被命中（否则 grow 的 slot 闲置 = "整除脱节"）。

---

## 4. Cache 流动流程

### 4.1 三层存储

```
┌─ CPU RAM (pinned) ──────────────┐
│  全部 6144 experts (27GB)        │  ← 权威副本,永远在这
│  = 48 layers × 128 experts       │
└──────────────┬───────────────────┘
               │ miss 时 DMA (CPU→GPU, swap stream)
               ▼
┌─ GPU arena (unified pager, 16.2GB) ─────────────────┐
│  ┌── expert pool ──┐  ┌────── KV pool ──────┐        │
│  │ cap×L slots     │  │  blocks (seq KV)     │        │
│  │ (resident hot)  │  │                      │        │
│  └─────────────────┘  └──────────────────────┘        │
│         └──── 可动边界(super-cell)────┘               │
│         grow: KV block → expert slot                   │
│         shrink: expert slot → KV block                 │
└────────────────────────────────────────────────────────┘
```

expert pool 和 KV pool **共享同一块 arena**，边界能左右移动（零拷贝）。expert 权重**只从 CPU 单向流入 GPU**（miss fetch），evict 时不回写 CPU（CPU 有原本，直接丢 GPU mapping）。

### 4.2 一个 decode step 的流动

```
路由 → needed experts (top-k)
   ├─ hit  (slot 已 resident) → 直接 GEMM 计算
   └─ miss (不在 pool)        → admit:
            1. _acquire_slot: 拿空 slot,或 evict 本层 LRU expert(per-layer top-k 保护)
            2. _load_weights: CPU expert → GPU slot (DMA, swap stream)
            3. sync + GEMM 计算
```
- **residency 更新**：hit 的 expert `touch`（LRU 提最新），本层满 topk 时新 miss 挤掉本层最冷的 → hot set 滑动；
- **KV**：每生成一个 token，`may_append` 在 seq 最后一个 block 满时从 `free_block_ids` 拿新 block。

### 4.3 边界移动（grow / shrink）

**grow（free KV 闲 → 提 hit）**：
```
一个 KV super-cell (3 blocks) → expert (8 slots)
  1. allocator.to_expert(c):  is_expert[c] = True
  2. free_block_ids 移除这 3 个 block  (不再分配给 seq)
  3. cache.add_free_slots(8):  expert pool 多 8 个空 slot
  4. topk_per_layer bump
  → 新 8 slot 此刻是空的,后续 decode miss 时 admit 填充(CPU→GPU fetch)
```

**shrink（free KV 紧 → 保 batch）**：
```
一个 expert super-cell (8 slots) → KV (3 blocks)
  1. cache.remove_slots(8):  evict resident expert(丢 mapping,不回 CPU)
  2. allocator.to_kv(c):     is_expert[c] = False
  3. free_block_ids 追加 3 block  (立即可分配给 prefill/新 seq)
  4. topk_per_layer 下调
```

两者都是 metadata-only 零拷贝——KV block 和 expert slot 是**同一块物理内存的两种解读**。

### 4.4 完整 serving 周期（随负载流动）

```
低负载段:
  seq 陆续完成 → 释放 KV blocks → free KV 涨过 high 水位
  → 每步 grow 1 cell: KV block → expert slot, topk↑
  → 更多 expert 常驻 → decode hit↑ (miss fetch↓)

负载突升(新请求涌入):
  vanilla scheduler 立刻 admit prefill (无 wave gate → 低 TTFT)
  → prefill 抢 free KV → free 跌破 low (或出现 waiting)
  → 每步 shrink 1 cell: expert slot(evict) → KV block
  → KV 变多 → 容纳更大 batch → 保吞吐

回到低负载 → free 又涨 → 再 grow 提 hit
```

### 4.5 一句话总结

三个流同时跑：
1. **纵向 CPU↔GPU**：expert 权重按 miss 单向 fetch 进 GPU pool，evict 丢弃；
2. **横向 arena 内边界**：adaptive 按 free KV 水位，每步把 super-cell 在 KV↔expert 间零拷贝翻转；
3. **KV 生命周期**：seq admit 分配 block、生成 append、完成释放。

**adaptive 的本质 = 用第 2 个流（边界）平衡第 3 个流（KV 供需）**：KV 供大于求（低负载）就把富余 KV 变 expert 吃 hit，供不应求（高负载）就把 expert 变回 KV 保 batch——且不打断纵向 fetch 和 prefill admission。

---

## 5. vs cyclic

| | cyclic | adaptive |
|---|---|---|
| 结构 | wave 相位(prefill 聚→decode grow→shrink reprefill) | 无相位,每步看 free KV |
| prefill | decode 相位**独占挡住** | **随到随进**(vanilla) |
| 适配 | burst | 连续 rate 流 |
| TTFT | 高(wave gate,实测 106s) | 低(无 gate,实测 1.6s) |
| 变负载 makespan | 753 | **733(最优)** |

## 6. 局限与优化方向

1. **grow 太保守/慢**（±1 cell + `not waiting` 严），低负载没吃满 hit（cap 只到 ~12）→ 步长自适应、或放宽 grow 条件；
2. **只用 free KV 一个信号**，无负载趋势预测，靠滞后带被动跟随 → 更强版本可用 arrival rate / waiting 斜率做前瞻（更复杂；当前被动版已 beat 所有静态 cap）。
