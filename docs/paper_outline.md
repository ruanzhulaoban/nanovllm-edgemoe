**Status note (4090, 2026-09)**: unified pager 已建成(super_cell.py,架构自适应);adaptive 控制器已建成。本文 C3 的 'beat all static' 主张在 4090/Gen4 上不成立(带宽减函数),叙事需改为 max-regret + 过载最优。详见 docs/summary_4090.md、repro_4090.md。

---

# Paper Outline — Phase-Aware Dynamic HBM Partitioning for Batched MoE Offload Serving

Working title: **"Splitting HBM Between Experts and KV: Phase-Aware Dynamic Partitioning for
Batched Single-GPU MoE Serving"**

Target: single consumer GPU (RTX 3090, 24 GB) serving an offloaded MoE (Qwen3-30B-A3B), where HBM
must be split between the GPU expert cache and the KV pool.

Legend for evidence status: **[DONE]** measured this project · **[TODO]** needs running/building ·
**[LIT]** from related work.

---

## Thesis (one sentence)
In *batched* single-GPU MoE offload, prefill and decode have **opposite** optima for the
expert-cache↔KV-pool HBM split — prefill (with per-layer streaming) needs a **cap floor** for low
TTFT, decode wants the cap↔KV balance for throughput — so any *static* split is Pareto-suboptimal;
we **dynamically re-partition HBM across the phase boundary** and get both.

## Contributions
- **C1 (characterization).** The prefill/decode HBM-split optima are opposite, and this opposition is
  *only visible in the batched/high-concurrency regime* that DuoServe (single-request) and WiSP
  (batch=1) explicitly avoid. [DONE — cap↔KV surface]
- **C2 (streaming cap-floor).** Per-layer streaming prefill is TTFT-optimal but only above a
  hardware-set cap floor (depth·E resident slots); below it it *thrashes and loses to top-k*. We
  quantify −35% TTFT above vs +9% below. [DONE]
- **C3 (mechanism).** Phase-aware dynamic HBM repartitioning (expert-cache↔KV-pool), driven by the
  prefill→decode transition and by context growth, enabled by a unified pager + a cost-model
  controller. [unified pager DONE; cost model DONE(3090); controller = adaptive 已建,但 Gen4 上 beat-all-static 不成立,故事改 max-regret — 见 docs/summary_4090.md]
- **C4 (evaluation).** End-to-end TTFT/throughput gains over static partitioning + prior offload
  serving on Qwen3-30B/3090. [TODO]

---

## 1. Introduction
- MoE models exceed single consumer-GPU HBM → offload experts to CPU/RAM, cache hot experts in HBM.
- The under-examined knob: **HBM is shared between the expert cache and the KV pool.** Every GB given
  to experts is a GB not serving concurrency.
- Prior offload serving is single-request / batch=1 (DuoServe, WiSP), where KV is tiny and this split
  barely matters. Real serving is **batched** → KV becomes a first-class HBM consumer → the split
  becomes the dominant knob.
- Our finding: the split's optimum is **phase-dependent and opposite** across prefill/decode, and a
  new constraint — the streaming cap-floor — makes a static split unavoidably lossy.
- Contributions C1–C4.

## 2. Background & Motivation
- **2.1 MoE offload serving basics.** Expert offload, GPU expert cache w/ eviction (ALL_LAYER_TOPK),
  paged KV, per-step routing. Weight-transfer quant (fp8). [DONE: system built on nano-vllm]
- **2.2 The two HBM consumers.** expert cache size → hit rate → per-token latency; KV pool size →
  concurrency B → throughput; and KV grows with context. cap + KV = budget.
- **2.3 Motivating measurement (the money figure).** cap↔KV↔TTFT surface: **TTFT is gated by cap
  (streaming floor), KV-independent; throughput rises with both cap and KV** → under the shared-HBM
  constraint the prefill and decode optima differ. [DONE — docs/figures/cap_kv_ttft.png; still TODO:
  the iso-HBM diagonal cut showing throughput inverted-U + TTFT step on one axis]
- **2.4 Why single-request work misses this.** batch=1 → KV negligible → no cap↔KV tension; the whole
  contribution needs concurrency. [LIT: DuoServe, WiSP]

## 3. Characterizing the Phase Optima
- **3.1 Prefill: per-layer streaming and its cap floor.**
  - Streaming (whole-layer batched fetch, zero-miss) beats top-k prefill because prefill has ~full
    expert coverage and the cost is *launch/overhead-bound*, not bandwidth-bound (int4 refuted
    bandwidth hypothesis). [DONE]
  - **Cap floor:** streaming needs its rolling window (depth·E ≈ 256 slots) resident; below it it
    thrashes. Measured: cap≥8 → prefill_s −35%, TTFT −36%; cap=4 → +9% (worse than top-k). [DONE]
  - Streaming also costs HBM twice: window residency + a whole-layer staging buffer (~2–3 GiB), both
    vs KV. [DONE — observed via OOM]
- **3.2 Decode: cap↔KV is an inverted-U under the budget.**
  - Decode working set E(B) grows sublinearly with batch; hit(cap,E); throughput = B/step_latency.
  - Under cap+KV=budget: raising cap → higher hit but fewer KV blocks → smaller B → inverted-U with
    an interior optimum. [DONE — earlier decode sweeps; TODO: clean iso-HBM cut in this regime]
- **3.3 Why chunked prefill is NOT the answer here.**
  - In the batch-by-batch regime (one batch drains before the next; no online rate) chunked prefill
    gives no TTFT benefit — both schedulers drain the same prefill-compute queue; chunked is ~equal
    on TTFT and slightly worse on throughput. Its real benefit needs online arrivals. [DONE — after
    correcting a prefix-cache measurement bug; see §6 methodology]
  - ⇒ the TTFT lever is the prefill *fetch policy* (streaming), not the *scheduler* (chunked).

## 4. Design: Phase-Aware Dynamic Partitioning
- **4.1 Overview.** Per batch: prefill phase config → phase boundary repartition → decode phase config,
  with online corrections during decode.
- **4.2 Prefill config.** cap = streaming window floor (enable streaming → low TTFT); KV = prompt-hold.
- **4.3 Phase-boundary repartition (the main dynamic move).** At prefill→decode, reclaim the
  streaming cap into KV; set decode to its throughput-optimal cap↔KV split.
- **4.4 Within-decode dynamism.** The optimum drifts because (a) **context growth**: each KV page buys
  fewer concurrent seqs as ctx↑ (dB/dKV ∝ 1/ctx) while expert value is ctx-independent; (b) **length
  heterogeneity**: early finishers free KV. Controller tracks the drift. [physics DONE via cost model;
  controller TODO]
- **4.5 The unified pager (enabling mechanism).** One HBM page pool; expert slots and KV blocks both
  allocated from it, so moving the boundary = evict + reassign (cheap), not realloc. Handles the
  expert(≈4.7 MB)/KV-block granularity mismatch with a common page size. [TODO — build]
- **4.6 The controller.** Inputs per step: E(B) (routing histogram), hit rate, swap-ins (PCIe stalls),
  KV used, preemptions. Uses the calibrated cost model to price candidate splits; hill-climbs; big
  move at the phase boundary, small corrections during decode. [cost model DONE; wiring TODO]

## 5. Implementation
- Built on vanilla nano-vllm: expert_offload.py (store/prefetcher/runtime), phase-aware eviction
  (LAYER_STREAMING↔ALL_LAYER_TOPK), batched whole-layer fetch, paged attention, fp8 transfer quant.
  [DONE]
- `bench_serving.py` config-driven harness (topk / streaming). [DONE]
- Unified pager + online controller. [TODO]

## 6. Evaluation
- **6.1 Setup.** RTX 3090 24 GB, Qwen3-30B-A3B, RAM-tier expert store, batch-by-batch bursts.
- **6.2 Methodology (correctness + fairness — a contribution in itself).**
  - Offload float-reorder makes token-equality invalid → **verify with logit cosine** (config A vs B
    cos 0.999). [DONE]
  - **Prefix-cache contamination**: A/B in one process lets the 2nd arm inherit the 1st's KV/prefix
    cache → must clear block hashes between arms; we do. [DONE — found & fixed]
- **6.3 Prefill: streaming vs top-k + the cap floor.** [DONE]
- **6.4 Decode: cap↔KV inverted-U.** [partial DONE; iso-HBM cut TODO]
- **6.5 End-to-end: dynamic vs best static split.** headline TTFT + throughput. [TODO — the main result]
- **6.6 vs prior offload serving** (WiSP/DuoServe-style static/single-request baselines in our
  batched regime). [TODO]
- **6.7 Ablations.** streaming depth, floor sensitivity, controller cadence, pager overhead. [TODO]

## 7. Related Work
- **DuoServe-MoE** [LIT]: prefill/decode phase-aware, but **single-request** (no cap↔KV concurrency
  tension) and prefill is double-buffered, **not per-layer streaming**. We add batching + streaming +
  the concurrency-driven split.
- **WiSP** [LIT]: does the pure-GPU cap↔KV split, but **batch=1 / low-concurrency**, explicitly
  separating itself from batched serving. We take exactly that open regime and make the split
  phase-aware and dynamic.
- **FluxMoE / Oneiros** [LIT]: expert↔KV HBM partition, but static/offline, not phase-driven and not
  coupled to a streaming-prefill floor.
- Chunked prefill (Sarathi et al.) [LIT]: orthogonal — a scheduler for online P/D mixing; we show it
  is not the TTFT lever in the batch-by-batch regime.

## 8. Conclusion
- The expert↔KV HBM split is *the* knob for batched single-GPU MoE offload; its optimum is phase-
  opposite and floor-constrained; dynamic phase-aware repartitioning captures both TTFT and throughput.

---

## Claims → evidence status (honest tracker)
| Claim | Status | Backing |
|---|---|---|
| streaming prefill −35% TTFT above cap floor | DONE | phaseaware.py |
| streaming +9% (worse) below floor; floor ≈ depth·E | DONE | phaseaware.py cap=4 |
| TTFT gated by cap, KV-independent | DONE | cap_kv_ttft surface |
| throughput rises with both cap & KV | DONE | cap_kv_ttft surface |
| decode cap↔KV inverted-U under budget | PARTIAL | earlier sweeps; iso-HBM cut TODO |
| chunked prefill no TTFT benefit in batch regime | DONE | diag_fair.py |
| phase-aware path correct (streaming↔topk) | DONE | logit cos 0.999 |
| dynamic repartition beats best static (E2E) | TODO | the main result to run |
| unified pager cheap enough for per-step moves | TODO | build + microbench |
| vs WiSP/DuoServe baselines in batched regime | TODO | port baselines |

## Biggest open risks / gaps
1. **E2E win unproven.** We've shown the *ingredients* (streaming floor, cap↔KV tension) but not that
   a dynamic controller beats the best static split end-to-end. This is the make-or-break result.
2. **Within-decode dynamism may be marginal** in strict homogeneous batch-by-batch; its value leans on
   context growth (§4.4a) and length heterogeneity (§4.4b). Regime framing must be explicit.
3. **Unified pager** is the systems risk (granularity mismatch, eviction cost).
4. **Baselines**: need faithful WiSP/DuoServe-style static/single-request comparators in our regime.
