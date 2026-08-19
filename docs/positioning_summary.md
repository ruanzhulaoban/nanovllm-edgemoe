# 定位总结:批量边端 MoE 的 cap↔KV 动态划分 + 相位化专家缓存

> 本文汇总近期与 WiSP / DuoServe-MoE 的差异分析、3090 上 prefill compute/fetch 交叉点的量化结论,以及由此收敛出的设计与新贡献点。目标硬件/模型:单张 24GB 级 GPU(RTX 3090 / A5000),Qwen3-30B-A3B(48 层,Top-8/128)。

---

## 1. 一句话定位

**在批量 / 过载的边端场景下,把 HBM 在 expert cache 与 KV cache 之间动态划分,并对 prefill / decode 两个相位采用不同的专家缓存组织。** 这个组合 WiSP 和 DuoServe-MoE 都没做——两者都锁死在单请求 / 低并发。

---

## 2. 与两篇最近前作的精确差异

### 2.1 vs WiSP(arXiv:2606.21868)
- WiSP 的 MV-WSA **确实做 cap↔KV 动态划分**(按边际价值平衡两个池,还特意留 KV 给 admission),可作离线配置器或在线控制器。
- **但 WiSP 明确限定"低并发交互式服务"(batch=1),并主动和高批量服务切割**;原文:"separates our low-concurrency setting from high-batch datacenter serving","The best strategy depends on concurrency"。
- **我们的真差异 = 过载 / 高并发 regime + 负载驱动的控制**:TTFT = 服务 + 瞬时过载排队;最优 cap 随到达率移动(DEC_tp 倒 U + 负载交叉)。WiSP 没有任何负载 / 排队 / 过载模型。
- ⚠️ 注意框法:**不能**说"WiSP 只会先放 KV"——它也动态 resize 两个池,这么说会被顶回来。差异在 **regime(过载)**,不在机制。

### 2.2 vs DuoServe-MoE(arXiv:2509.07379)
- **prefill = 逐专家串行 2 槽双缓冲**(原文逐字确认):"two experts in the GPU expert cache ... one is being used for computation and the other is being fetched","synchronization points after each expert is fetched"。
- **它自己承认 fetch > compute(PCIe-bound)**:"fetching expert weights ... is slower compared to the expert operator computation" → 双缓冲只藏得住(更小的)compute,暴露 Σ 串行 fetch。与 WiSP 的"太少计算量盖不住 PCIe"是同一个自认天花板。
- **cap 固定(=k),且根本不玩 cap↔KV**:Qwen3 峰值仅用 1.54GB / 24GB,把 ~22GB 空着,目标是最小化足迹保单请求延迟。
- **主实验全单请求**;batching 仅作 extension,且自认 batching 扩宽 union、削弱其 decode 预测。
- 我们的差异 = 批量 + cap↔KV 划分 + prefill 用 layer-streaming(全层驻留 → grouped GEMM + 层粒度预取)而非它的逐专家串行。

---

## 3. 关键量化结论:3090 上 prefill 的 compute/fetch 交叉点

用自家标定(`calib.json`:`t_swap_pf=247µs/专家`,`c_cmp=101µs/token`,W≈86,L=48)算 per prefill step:

| 场景 | fetch(swap) | compute(T=4096) | 谁大 |
|---|---|---|---|
| cap=0(hit=0) | 4128 swaps → **1022ms** | 414ms | fetch **2.5×** |
| cap=32(hit≈0.35,最好) | 2687 swaps → **665ms** | 414ms | fetch **1.6×** |
| 交叉需要 | — | — | **T\* ≈ 6580 tok/step** |

**结论:3090 上默认 chunk(4096)+ 最大 cap(32),prefill 仍 fetch-bound(swap 是 compute 的 1.6 倍),批量帮不到位。** 层粒度也一样:每层 fetch(cap=32)13.8ms > 每层 compute 8.6ms。

翻过交叉点的唯一途径:
- **把 prefill chunk 提到 ~6600+ token/step**(涨峰值激活内存 + TTFT 粒度变粗),或
- **更快的 PCIe(PCIe5)**。

**反直觉且重要:更强算力的 GPU 会让它更糟**(算力↑ → c_cmp↓ → compute 更小 → 交叉更远)。"换 5090 就好"**只在 5090 是 PCIe5(fetch↓)时成立,不是因为算力强**。

---

## 4. 机会分成两半看

| 半 | 状态 | 依据 |
|---|---|---|
| **decode / 过载 / cap↔KV 并发** | ✅ 实,机会大 | 已有 DEC_tp 倒 U + 负载交叉 + measure-B 数据;两篇都锁 batch=1,完全没碰过载 |
| **prefill compute/fetch 交叉** | ⚠️ 3090 够不着 | 自家 calib 最好差 1.6×;需 chunk~6.6k 或 PCIe5;强算力反而更糟 |

主战场是 **decode / 过载那半**。prefill 那半在 3090 上撑不起,除非重定位成"**给定 PCIe 预算下 chunk×cap 的 prefill overlap 可行域**"(6580 这个交叉点本身可画成相图,是个贡献)或换 PCIe5 硬件。

---

## 5. 设计自洽性 + 唯一欠定义处

设计三件套:**(a) cap↔KV 动态划分;(b) prefill = layer streaming;(c) decode = all-layer top-k cache**。各自都成立,组合是真并集(§2)。

**唯一真问题:连续批处理把两个相位交织在同一 step。** 单请求系统(DuoServe/WiSP)一个请求先整段 prefill 再整段 decode,缓存布局能干净切换;但批量下同一步既有 prefill 又有 decode 的请求,而:
- prefill 想要 **layer-streaming 小滚动窗**(2 层 × 全工作集);
- decode 想要 **all-layer top-k 常驻**(cap × 48 层);
- **两者是不同物理布局,不能同时是同一块 expert cache 的组织方式。**

必须给出共存 / 分时机制,三个选项:
1. **相位分步调度**:每 step 要么全 prefill 要么全 decode → 按类型重配缓存(每步重配贵)。
2. **三路划分共存(推荐)**:HBM 同时切成 `KV | 全层 top-k 常驻 | prefill 滚动缓冲`,不切布局,只调三者大小;直接套现有 cost model。
3. **粗粒度分时**:prefill-heavy / decode-heavy 窗口交替,窗口边界重配。

**这个"批量下两种相位缓存布局如何共存"的问题,单请求系统从不遇到 —— 不是 bug,而是我们最该占的新贡献点。**

---

## 6. 次要但要诚实记住的点
- 3090 prefill 慢 **正是** layer-streaming 出不来的同一根因(层粒度重叠也盖不住);layer-streaming 是对的结构,只在 PCIe 够快 / chunk 够大的硬件上兑现。
- decode top-k 的价值随 batch 变宽而下降(union → 128,hit 掉)——**不是缺陷,恰是 cap↔KV 权衡存在的原因**:高并发下专家 thrash,不如把 HBM 让给 KV 换并发。DEC_tp 倒 U 已证。
- grouped GEMM 本身成熟;新颖性在**组合 + regime**,不在 kernel。

---

## 7. 下一步候选
1. **(验 prefill 那半)** harness 扫 chunk∈{4096,6144,8192} × cap∈{16,32},实测 prefill wall,确认交叉点是否真在 ~6.6k → 把 prefill 半从 ⚠️ 变 ✅ 或明确砍掉。
2. **(收口设计)** 写 `docs/design_three_way.md`:三路划分各路大小如何由 cost model + 控制器决定、相位交织时如何调。
3. **(坐实主线)** 把 decode/过载那半的 cap↔KV 负载驱动控制器 + cost model 作为主贡献成文。
