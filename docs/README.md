# 批量边端 MoE 专家 offload:相位化专家缓存 + cap↔KV 动态划分

> 单张 24GB 级 GPU(RTX 3090)上服务 Qwen3-30B-A3B(48 层,Top-8/128)。专家权重放在 CPU,按需流式送上 GPU。目标是在**批量 / 过载**场景下把有限的 HBM 用好。本文是项目总览;具体数据在各细节文档里,这里只讲问题、方法、效果。

整个项目围绕两个旋钮 / 两个支柱:

| 支柱 | 内容 | 状态 |
|---|---|---|
| **1. Prefill 的专家缓存策略** | prefill 阶段怎么组织专家缓存 —— top-k 常驻+预测 vs **layer-wise streaming** | ✅ 已探索,streaming 胜出 |
| **2. cap↔KV 划分 + 相位化服务** | HBM 在 expert cache(cap)与 KV 之间划分;streaming prefill + topk decode 相位化交替;解决 phase 切换开销 | ✅ 主结果已钉死:相位化 + Part 2(a) 全面胜过 chunked/topk 基线 |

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

## 支柱 2:cap↔KV 划分 + 相位化批量服务 ✅

**问题.** `cap`(每层常驻专家数)和 KV 池共享 HBM。实测的权衡面(`cap↔KV↔TTFT`)显示:**TTFT 只吃 cap
(streaming 有个 floor,cap≥8 才兑现 −35%),吞吐吃 cap 和 KV 两者** → prefill 和 decode 对 HBM 的最优分配**对立**
→ 静态划分次优。于是我们做**相位化服务**:prefill 用 streaming、decode 用 topk,按步交替。

**我们造出的新问题:phase 切换开销.** streaming 每层拉满专家会清空 decode 的热集,切回 decode 要 re-warm。
**异构输出长度下,序列零散结束 → 切换频繁 → re-warm 累积到 7–12% makespan**,导致 streaming 一度输给 chunked。

**方法:两个可插拔开关(减小切换开销).**
- **Part 1(边界预取,`switch_p1`)**:prefill 最后几层预热 decode top-k。**撞 pool 墙,天花板 ~2–4%,失败**(开关留着、默认关)。
- **Part 2(a)(少而大的波,`scheduler.switch_p2`,`low=0.5`)**:prefill 波只在 KV 降到阈值以下才开、一次填满 →
  **切换 37→2-4 波**,绕开 pool 墙。**大胜。**

**效果(异构过载,单 run 三臂直接对照).**
- **同构过载**:S1(streaming)全赢,chunked 最差(饿死 prefill)。
- **异构过载**:S1 无 p2 会输给 chunked(切换税);**加 Part 2(a) 后 S1 反超 chunked**:**ttft −29%、jct −22%、
  e2e +9%、makespan −8%**;跨 3 个 gen 分布稳健(chunked 仅在重过载的 ttft_p99 尾部占优)。

→ 完整数据表、配置、数据集、可解释性:[docs/pillar2_phase_aware.md](pillar2_phase_aware.md)

**相关设计文档.**
- [docs/positioning_summary.md](positioning_summary.md) —— 与 WiSP / DuoServe 的精确差异(⚠️ prefill 部分的悲观结论已被支柱 1 推翻)
- [docs/cost_model.md](cost_model.md) —— cap→KV→吞吐/TTFT 成本模型
- [docs/design_three_way.md](design_three_way.md) —— `KV | 全层 top-k 常驻 | prefill 滚动缓冲` 三路划分设计

**尚未做 → 状态更新(4090 时代)**:在线负载驱动 cap↔KV 控制器 **已接入**(adaptive,docs/adaptive.md;但 4090/Gen4 上"击败静态"不成立,见 repro_4090.md);真实数据集验证 **已做**(3090 + 4090);Part 2(b) 仍未做。新增:CPU lane(docs/cpu_lane.md)与跨模型 U 形扫描(docs/small_model_sweeps.md、overload_cap_matrix.md)。

> 📌 本文是 3090 时代的项目总览;4090 顶层总结在 `docs/summary_4090.md`。

> **勘误.** `positioning_summary.md` §4/§6 曾据成本模型估计"3090 上 prefill fetch-bound,layer-streaming 出不来"。本轮**直接测量**(分段计时)推翻了它:配合 fp8 + 整层预取 + 批量 fetch,prefill 的 fetch 实际被完全藏住(sync ≈ 0),streaming 胜出 1.94×。原估计高估了 fetch 的暴露程度、且未计入 launch-storm 才是真瓶颈。详见 [prefill_streaming.md](prefill_streaming.md)。

---

## 代码地图

| 模块 | 作用 |
|---|---|
| `nanovllm/engine/expert_offload.py` | `ExpertStore`(CPU 专家存储,含 per-layer 连续 block)、`Prefetcher`(整层预取 / 预测两模式)、`OffloadedExperts`(前向)、`MoERuntime` |
| `nanovllm/engine/expert_cache.py` | `ExpertCacheManager`(统一 slot 池 + 两种 eviction policy;`admit_layer` 批量整层 fetch;分段计时探针) |
| `nanovllm/kernel/dequant.py` | fp8 / int4 dequant kernel;`dequant_fp8_layer`(批量 scatter-dequant) |
| `nanovllm/engine/offload_engine.py` | 类 LLM 入口引擎(复用 nano-vllm 调度 + attention,加研究旋钮 + chunked prefill + phase-switch) |
| `nanovllm/engine/scheduler.py` | 调度器:`_schedule_exclusive`(相位互斥)+ `_schedule_chunked` + **Part 2(a) `switch_p2` 少而大的波** + `prefill_is_last` 信号 |
| `nanovllm/planner/` | 成本模型 + cap↔KV 控制器(支柱 2,在线控制未接入) |
| `scripts/measure_prefill_streaming.py` | 支柱 1 的权威复现脚本 |
| `scripts/bench_serving.py` | 通用服务 benchmark(`--configs topk\|streaming`,cap×KV 扫描)|

**支柱 2 的相位切换旋钮**:`runtime.switch_p1`(Part 1 边界预取,默认关)、`scheduler.switch_p2`+`switch_p2_low`(Part 2a 少而大的波,赢家)。
