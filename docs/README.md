# 批量边端 MoE 专家 offload:相位化专家缓存 + cap↔KV 动态划分

> 单张 24GB 级 GPU(RTX 3090)上服务 Qwen3-30B-A3B(48 层,Top-8/128)。专家权重放在 CPU,按需流式送上 GPU。目标是在**批量 / 过载**场景下把有限的 HBM 用好。本文是项目总览;具体数据在各细节文档里,这里只讲问题、方法、效果。

整个项目围绕两个旋钮 / 两个支柱:

| 支柱 | 内容 | 状态 |
|---|---|---|
| **1. Prefill 的专家缓存策略** | prefill 阶段怎么组织专家缓存 —— top-k 常驻+预测 vs **layer-wise streaming** | ✅ 已探索,streaming 胜出 |
| **2. cap↔KV 旋钮** | 把 HBM 在 expert cache(cap)与 KV cache 之间动态划分 | ⬜ 定位已清晰,实验未开始 |

---

## 支柱 1:Prefill —— layer-wise 批量 streaming 优于 top-k ✅

**问题.** 要凑成 decode 的大 batch,需要先 prefill 很多请求。prefill 每层都要从 CPU 取专家。两种组织方式:
- **top-k**:每层只常驻少量热专家 + 用历史预测;prefill 时工作集 ~103/层,漏掉的 ~87/层要**当场串行**取回;
- **layer-wise streaming**:每层把**整层专家**流式取进来,一层一层过。

**方法(三层 + 一个诊断工具).**
1. **相位感知**:prefill 用 `LAYER_STREAMING` policy;
2. **整层预取、无预测**:每层预取全部专家 → 构造上**零 miss**;
3. **批量 fetch**:整层用 **1 次 DMA + 1 次 dequant kernel**(而非逐专家 128×3 次)→ 消掉 CPU kernel-launch 风暴;
4. **诊断工具**:在 compute stream 上打 CUDA event,把一次 prefill 前向**分段**成 `prefetch_sync / miss_fetch / expert_compute / other`,直接测量而不靠推断。

**效果.** layer-wise 批量 streaming 相对 top-k:
- **prefill 计算(T_model)快 1.94×**(3544 → 1832 ms);
- **用户可感知的 TTFT 快 2.16×**(平均首 token 6.8s → 3.2s,p90 10.9s → 4.8s)——因为更快的 prefill 既降自身 prefill 时间,又让请求队列排空更快(队列复合效应);
- 数值正确(logit cos 0.9987)。

关键点:**优势不在 eviction policy 本身**(单纯 streaming policy 不比 top-k 快),而在**整层预取(零 miss)+ 批量 fetch(消 launch storm)**这套栈。

→ 完整机制、数据表、复现命令、以及走过的弯路(int4 无效 / layer-major 驱动为何不必做):[docs/prefill_streaming.md](prefill_streaming.md)

---

## 支柱 2:cap↔KV 旋钮 ⬜(未开始实验)

**目标.** `cap`(每层常驻多少专家)和 KV 池共享同一块 HBM:cap 越大 → 专家缓存命中越高但 KV 越小 → decode 并发越低。在过载 / 高并发下,最优 cap 随负载移动 —— 把 HBM 该给专家还是该给 KV,是一个**负载驱动的动态划分**问题。

**定位(相对前作).** WiSP 和 DuoServe-MoE 都锁死在**单请求 / 低并发**;cap↔KV 的**批量 / 过载 regime + 负载驱动控制**是留白处。详见:
- [docs/positioning_summary.md](positioning_summary.md) —— 与 WiSP / DuoServe 的精确差异(⚠️ 其中 prefill 部分的悲观结论已被支柱 1 的实测推翻,见下)
- [docs/cost_model.md](cost_model.md) —— cap→KV→吞吐/TTFT 的成本模型
- [docs/design_three_way.md](design_three_way.md) —— `KV | 全层 top-k 常驻 | prefill 滚动缓冲` 三路划分设计

**现状.** 成本模型 + 控制器骨架已有(见上),但 cap↔KV 的**在线负载驱动实验**尚未开始。这是项目的差异化核心,是下一阶段的主战场。

> **勘误.** `positioning_summary.md` §4/§6 曾据成本模型估计"3090 上 prefill fetch-bound,layer-streaming 出不来"。本轮**直接测量**(分段计时)推翻了它:配合 fp8 + 整层预取 + 批量 fetch,prefill 的 fetch 实际被完全藏住(sync ≈ 0),streaming 胜出 1.94×。原估计高估了 fetch 的暴露程度、且未计入 launch-storm 才是真瓶颈。详见 [prefill_streaming.md](prefill_streaming.md)。

---

## 代码地图

| 模块 | 作用 |
|---|---|
| `nanovllm/engine/expert_offload.py` | `ExpertStore`(CPU 专家存储,含 per-layer 连续 block)、`Prefetcher`(整层预取 / 预测两模式)、`OffloadedExperts`(前向)、`MoERuntime` |
| `nanovllm/engine/expert_cache.py` | `ExpertCacheManager`(统一 slot 池 + 两种 eviction policy;`admit_layer` 批量整层 fetch;分段计时探针) |
| `nanovllm/kernel/dequant.py` | fp8 / int4 dequant kernel;`dequant_fp8_layer`(批量 scatter-dequant) |
| `nanovllm/engine/offload_harness.py` | 实验 harness(复用 nano-vllm 调度 + attention,加两个研究旋钮) |
| `nanovllm/planner/` | 成本模型 + cap↔KV 控制器(支柱 2) |
| `scripts/measure_prefill_streaming.py` | 支柱 1 的权威复现脚本 |
