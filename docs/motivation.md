# Motivation: the optimal expert-cache size shifts with load

## Setting

We serve **Qwen3-30B-A3B** (48 layers, 128 experts, top-8, `moe_intermediate 768`) on a single
**RTX 3090 (24 GB)** with **expert offloading**: expert weights live in host RAM (54 GB, all
resident) and are streamed to a fixed-size GPU expert cache on demand. The system is built on
**vanilla nano-vllm** — its own iteration-level scheduler, paged flash attention, and paged KV
cache are used unchanged; we only add the expert-streaming layer and the two research knobs.

The GPU HBM budget (`gpu_memory_utilization = 0.9`) is shared by three things: base weights, the
**expert cache** (`cap` experts/layer), and the **KV cache**. Because the expert cache occupies
real HBM, a larger `cap` automatically leaves fewer KV blocks — nano-vllm's own live memory
accounting sizes the KV pool from whatever is left. So sweeping `cap` at a fixed budget IS an
iso-HBM trade-off between expert cache and KV pool:

| cap | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|
| KV blocks | 696 | 624 | 553 | 480 | 409 | 336 | 264 | 193 |

(block size 256 tokens; a request needs `ceil((prompt+gen)/256)` blocks.)

## The question

In real serving the load fluctuates. Is there a single `cap` that is always best? Or does the
optimal `cap` move with the load — and if so, how? We drive the engine with **Poisson arrivals**
at rate `λ` (req/s) so requests enter over time like an online stream, and sweep `cap` for two
workload types at several arrival rates.

### Load types

| type | ctx (prompt) | gen | N (requests) | blocks/request | why |
|---|---|---|---|---|---|
| **prefill_heavy** | 4096 | 64 | 64 | 17 | long prompt, short generation |
| **decode_heavy** | 1024 | 256 | 128 | 5 | short prompt, long generation |

The two types stress KV very differently. Peak KV demand (all N requests resident, full budget) vs
the *smallest* KV pool (cap=32, 193 blocks) and the *largest* (cap=4, 696 blocks):

| type | peak demand | vs cap=32 pool | vs cap=4 pool |
|---|---|---|---|
| prefill_heavy N=64 | 64×17 = 1088 blk | **5.6× (overloaded)** | 1.6× (overloaded) |
| decode_heavy N=128 | 128×5 = 640 blk | **3.3× (overloaded)** | 0.9× (borderline) |

Both are chosen so the batch cannot fit HBM even if all HBM were KV — the regime where `cap` vs KV
is a real trade-off. (At the earlier N=32, decode_heavy's peak demand was only 160 blk < 193, i.e.
it never overloaded KV, and there large `cap` was trivially best — see [Appendix](#appendix).)

### Metrics (per run)

- **TTFT** — time-to-first-token, averaged over requests, measured from each request's own arrival.
- **DEC_tp** — decode-phase throughput = total decoded tokens / total decode-step wall time
  (isolates the decode phase; not contaminated by prefill speed).
- **E2E_tp** — end-to-end throughput = total generated tokens / makespan (the system-level number
  the optimal-cap choice is based on).
- **swaps** — expert loads from host RAM to GPU (PCIe traffic; the cost `cap` reduces).

Each run also emits a load figure (KV utilization vs demand utilization over time) under
`experiments/<time>_loadsweep/<type>_rate<λ>_cap<cap>/load.png`.

---

## Phase isolation: prefill and decode want different caps

Before looking at mixed loads, we establish the core claim with **no cross-phase coupling**: run
each phase *in isolation* and find its own best `cap`. This removes the two confounds present in a
mixed run — the two phases interleaving in time, and queueing (a decode request holding KV delays a
prefill request). Both phases are overloaded (peak KV demand > the smallest pool).

- **prefill-only** — N=64 requests, ctx=4096, **`max_tokens=1`** so each request finishes right
  after its prefill and *never enters decode* (measured `decode_s = 0` at every cap). Metric =
  **prefill throughput** = total prompt tokens / total prefill-step wall time. `cap` here only
  affects expert swapping; KV is never a bottleneck (no decode).
- **decode-only** — N=128 requests, ctx=1024, **gen=512** so the decode phase dominates. Metric =
  **DEC_tp** = decode tokens / decode-step wall time, which isolates decode-step time and reflects
  the concurrency the KV pool allows. Overload is fine: DEC_tp is the steady-state decode throughput
  under the KV constraint — it does not require all requests to be resident at once.

**prefill-only** (metric: prefill_tp; higher is better)

| cap | KV blk | swaps | prefill_s | decode_s | prefill_tp |
|---|---|---|---|---|---|
| 4 | 696 | 288119 | 138.2 | 0.0 | 1896.8 |
| 8 | 624 | 276414 | 136.8 | 0.0 | 1916.3 |
| 12 | 553 | 264677 | 138.5 | 0.0 | 1893.3 |
| 16 | 480 | 252732 | 135.8 | 0.0 | 1930.4 |
| 20 | 409 | 240901 | 133.4 | 0.0 | 1964.8 |
| 24 | 336 | 229112 | 129.8 | 0.0 | 2020.0 |
| 28 | 264 | 217136 | 127.6 | 0.0 | 2054.2 |
| **32** | 193 | 205386 | 124.7 | 0.0 | **2102.1** |

`prefill_tp` rises monotonically with cap (1897 → 2102), because prefill is expert-streaming-bound:
a bigger cache means fewer swaps (288k → 205k) and less prefill time. With no decode, the shrinking
KV pool costs nothing. **prefill-optimal cap = 32 (the largest).**

**decode-only** (metric: DEC_tp; higher is better)

| cap | KV blk | swaps | prefill_s | decode_s | DEC_tp |
|---|---|---|---|---|---|
| 4 | 696 | 1780886 | 248.8 | 528.1 | 123.8 |
| 8 | 624 | 1614843 | 267.2 | 517.2 | 126.4 |
| **12** | 553 | 1506838 | 279.1 | 470.5 | **139.0** |
| 16 | 480 | 1792282 | 280.8 | 592.4 | 110.3 |
| 20 | 409 | 1586626 | 265.2 | 572.6 | 114.2 |
| 24 | 336 | 1540796 | 266.9 | 645.8 | 101.2 |
| 28 | 264 | 1372618 | 256.5 | 661.8 | 98.8 |
| 32 | 193 | 1194766 | 247.3 | 761.3 | 85.9 |

`DEC_tp` is an inverted-U in cap, peaking at cap≈12 and then collapsing (139 → 86 at cap=32): a big
cache shrinks the KV pool (193 blk) until decode concurrency starves. **decode-optimal cap = 12.**

### The result

| phase (isolated) | optimal cap | why |
|---|---|---|
| **prefill** | **32** (largest) | swap-bound; bigger cache → fewer swaps → faster prefill; KV never a bottleneck |
| **decode** | **12** (mid-small) | concurrency-bound; bigger cache → smaller KV pool → less decode parallelism |

Measured with zero cross-phase interference (prefill-only has `decode_s = 0`; decode-only counts
only decode-step time), **the two phases' optimal caps differ (32 vs 12)** — decode at the
prefill-optimal cap=32 achieves only 86 tok/s, 62% of its own optimum. This is the clean basis for
everything below: since a batch runs both phases, no single static cap is optimal for both.
`scripts/bench_phase_iso.py` reproduces it.

### How each phase's optimum moves with load

We repeated the isolation across request counts N (underloaded → overloaded). This exposes a
second, sharper contrast: **the prefill optimum barely moves, but the decode optimum slides toward
small cap as load rises.**

prefill-only — `prefill_tp` (tok/s); best cap per N:

| N | c4 | c8 | c12 | c16 | c20 | c24 | c28 | c32 | best |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 1859 | 1875 | 1925 | 1956 | 1940 | 2024 | 2071 | 2096 | **32** |
| 32 | 1871 | 1906 | 1882 | 1999 | 1963 | 2070 | 2090 | 2144 | **32** |
| 48 | 1883 | 1867 | 1960 | 1997 | 2021 | 2102 | 2118 | 2179 | **32** |
| 64 | 1822 | 1922 | 1964 | 1941 | 2025 | 2073 | 2129 | 2088 | **28** |

decode-only — `DEC_tp` (tok/s); best cap per N:

| N | c4 | c8 | c12 | c16 | c20 | c24 | c28 | c32 | best |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 57 | 59 | 68 | 65 | 68 | 76 | 66 | 79 | **32** |
| 64 | 86 | 86 | 84 | 93 | 104 | 98 | 92 | 85 | **20** |
| 96 | 112 | 119 | 119 | 127 | 105 | 107 | 94 | 84 | **16** |
| 128 | 127 | 131 | 143 | 115 | 119 | 102 | 102 | 84 | **12** |

- **prefill optimum ≈ 32 regardless of N** (best cap: 32, 32, 32, 28). With no decode, KV is never
  the bottleneck, so more expert cache is always a small net win — the preference is load-independent.
  The gap it opens is modest: best-vs-worst is only **1.13–1.17×**.
- **decode optimum slides 32 → 20 → 16 → 12 as N grows.** Decode throughput is set by KV-driven
  concurrency, so a heavier load needs a bigger KV pool (smaller cap). The gap is large and grows
  with load: best-vs-worst is **1.37× at N=32 up to 1.69× at N=128.**

**Cost of using the wrong phase's cap.** Because prefill wants ~32 and overloaded decode wants ~12:

| forced cap | prefill loss (N=16–64) | decode loss (N=32 → 128) |
|---|---|---|
| cap = 32 (prefill's pick) | 0% | 0% → 19% → 34% → **41%** |
| cap = 12 (decode's pick) | 8–12% | 0% |

The penalty is **asymmetric**: pinning cap large costs decode up to **41%** under load (and it keeps
growing with N), while pinning cap small costs prefill only 8–12% and does not worsen with load. A
static cap therefore cannot avoid a large, load-dependent loss on the decode side — which is exactly
what a load-aware controller should target.

---

# In a real mixed workload

The isolation above establishes the *cause* — prefill and decode want different caps, and the decode
optimum moves with load. The next sweeps ask what this does to a **realistic mixed run**, where each
request does both phases and requests arrive over time (Poisson, rate λ). Here we can no longer read
off "the prefill trend" and "the decode trend" separately — every run has both phases interleaved,
and DEC_tp/TTFT reflect the whole batch. What we *can* read cleanly is the **end-to-end optimum**
(`E2E_tp = total generated tokens / makespan`), the number a scheduler would actually optimize, and
how it moves as the arrival rate rises.

Two workload shapes, so KV pressure differs (prefill_heavy has a large per-request KV footprint,
decode_heavy a small one but a long decode phase):

## Results — prefill_heavy (ctx=4096, gen=64, N=64)

Per-rate grids. TTFT in s, DEC_tp / E2E_tp in tok/s, makespan in s. **Bold** = E2E-best cap.

**rate = 0.30** (underloaded — system keeps up)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 591399 | 5.1 | 30.3 | 14.9 | 271.1 |
| 8 | 624 | 521975 | 5.0 | 31.4 | 15.2 | 265.8 |
| 12 | 553 | 470819 | 4.8 | 30.9 | 15.2 | 265.1 |
| 16 | 480 | 433763 | 4.5 | 30.3 | 15.2 | 265.4 |
| 20 | 409 | 342521 | 4.3 | 31.4 | 15.5 | 259.9 |
| 24 | 336 | 318070 | 4.0 | 30.6 | 15.5 | 259.9 |
| 28 | 264 | 297443 | 3.9 | 30.3 | 15.5 | 259.6 |
| **32** | 193 | 271191 | 4.0 | 29.6 | **15.6** | 258.9 |

**rate = 0.60** (saturated)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 453584 | 57.3 | 60.0 | 19.1 | 210.5 |
| 8 | 624 | 419387 | 53.6 | 63.2 | 19.7 | 204.3 |
| **12** | 553 | 361948 | 45.0 | 81.6 | **21.7** | 185.9 |
| 16 | 480 | 374782 | 36.2 | 57.1 | 19.9 | 202.9 |
| 20 | 409 | 348147 | 37.4 | 57.7 | 20.1 | 200.4 |
| 24 | 336 | 308603 | 39.0 | 53.9 | 20.0 | 201.7 |
| 28 | 264 | 272346 | 40.5 | 47.8 | 19.1 | 211.3 |
| 32 | 193 | 249267 | 40.2 | 46.8 | 19.5 | 207.2 |

**rate = 0.90** (overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 436474 | 84.5 | 64.0 | 19.0 | 212.2 |
| 8 | 624 | 418296 | 78.3 | 65.4 | 19.8 | 203.4 |
| **12** | 553 | 381552 | 71.7 | 72.7 | **21.1** | 190.8 |
| 16 | 480 | 369864 | 67.3 | 59.1 | 19.8 | 203.1 |
| 20 | 409 | 324643 | 61.7 | 66.2 | 20.9 | 192.6 |
| 24 | 336 | 318153 | 62.4 | 52.2 | 19.5 | 206.5 |
| 28 | 264 | 262957 | 61.3 | 50.4 | 19.5 | 206.9 |
| 32 | 193 | 237704 | 65.6 | 45.1 | 18.8 | 214.1 |

**rate = 1.50** (heavily overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 446910 | 97.6 | 62.7 | 19.4 | 207.4 |
| 8 | 624 | 418274 | 93.7 | 66.4 | 20.0 | 201.5 |
| 12 | 553 | 381551 | 88.7 | 72.4 | 21.0 | 192.1 |
| 16 | 480 | 369864 | 83.0 | 59.9 | 20.0 | 201.7 |
| **20** | 409 | 324643 | 77.5 | 67.5 | **21.1** | 191.3 |
| 24 | 336 | 318153 | 78.5 | 52.7 | 19.5 | 206.1 |
| 28 | 264 | 262957 | 76.5 | 51.3 | 19.8 | 203.7 |
| 32 | 193 | 237704 | 81.8 | 45.3 | 18.8 | 214.2 |

**rate = 2.50** (heavily overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 444769 | 107.9 | 62.5 | 19.2 | 209.3 |
| 8 | 624 | 418275 | 104.1 | 66.1 | 19.9 | 202.4 |
| **12** | 553 | 381551 | 96.9 | 73.6 | **21.3** | 189.1 |
| 16 | 480 | 369864 | 93.6 | 60.1 | 19.9 | 202.6 |
| 20 | 409 | 324643 | 86.7 | 68.0 | 21.2 | 189.8 |
| 24 | 336 | 318153 | 87.5 | 52.8 | 19.7 | 204.5 |
| 28 | 264 | 267232 | 86.0 | 50.8 | 19.7 | 204.3 |
| 32 | 193 | 237704 | 91.7 | 45.2 | 18.8 | 214.4 |

**Reading it:**
- **Underloaded (rate=0.30):** the system keeps up (TTFT 4-5 s, no backlog). E2E is flat across cap
  (15.2–15.6) — cap barely matters, but the biggest cap is marginally best (fewest swaps: 271k vs
  591k), i.e. spare HBM is best spent on the expert cache. **E2E-best cap = 32.**
- **Saturated / overloaded (rate ≥ 0.60):** a **phase conflict** appears.
  - *swaps / TTFT want a big cap:* swaps fall monotonically with cap (591k→237k), and the raw
    expert-streaming cost drops.
  - *DEC_tp wants a small cap:* decode throughput peaks at cap≈12 (81.6 at rate 0.60) and collapses
    at cap=32 (46.8) — the small KV pool (193 blk) starves decode concurrency.
  - *E2E lands in between,* peaking around **cap = 12–20**. **E2E-best cap = 12** at every
    overloaded rate (with a noisy 20 at rate 1.50; the E2E curve is flat at 19–21 over cap 8–24).

**E2E-optimal cap vs rate:** 32 → 12 → 12 → 20 → 12. The optimum drops from the largest cap when
underloaded to a small cap once the arrival rate saturates the system (crossover at rate ≈ 0.3→0.6).

---

## Results — decode_heavy (ctx=1024, gen=256, N=128)

Per-rate grids. **Bold** = E2E-best cap.

**rate = 0.30** (underloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 1626305 | 4.0 | 72.3 | 48.7 | 669.8 |
| 8 | 624 | 1494308 | 3.8 | 75.1 | 50.3 | 649.3 |
| 12 | 553 | 1386800 | 3.7 | 78.4 | 52.4 | 623.2 |
| 16 | 480 | 1318473 | 3.5 | 78.4 | 52.8 | 618.6 |
| 20 | 409 | 1229424 | 3.3 | 78.4 | 53.2 | 613.5 |
| 24 | 336 | 1148153 | 4.0 | 78.3 | 53.6 | 608.9 |
| **28** | 264 | 953789 | 15.0 | 81.4 | **54.8** | 595.0 |
| 32 | 193 | 871619 | 30.3 | 73.1 | 51.7 | 630.9 |

**rate = 0.60** (overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| **4** | 696 | 1142544 | 21.3 | 128.9 | **69.5** | 469.3 |
| 8 | 624 | 1067838 | 22.3 | 124.1 | 68.0 | 480.0 |
| 12 | 553 | 1195772 | 34.2 | 101.8 | 61.1 | 533.9 |
| 16 | 480 | 1143870 | 47.0 | 99.7 | 60.5 | 539.2 |
| 20 | 409 | 1076888 | 60.0 | 100.9 | 61.8 | 527.9 |
| 24 | 336 | 1000042 | 71.7 | 103.7 | 63.4 | 514.8 |
| 28 | 264 | 957786 | 102.4 | 89.1 | 56.9 | 573.2 |
| 32 | 193 | 841735 | 121.8 | 79.6 | 54.1 | 602.9 |

**rate = 0.90** (overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| **4** | 696 | 1086913 | 132.4 | 144.1 | **74.0** | 440.8 |
| 8 | 624 | 966854 | 135.6 | 143.3 | 73.4 | 444.6 |
| 12 | 553 | 945281 | 154.9 | 152.6 | 72.2 | 452.0 |
| 16 | 480 | 1056778 | 163.6 | 125.0 | 64.4 | 506.3 |
| 20 | 409 | 987214 | 160.8 | 123.3 | 65.6 | 497.1 |
| 24 | 336 | 898855 | 157.2 | 124.1 | 67.5 | 483.1 |
| 28 | 264 | 939658 | 168.6 | 97.5 | 58.6 | 557.0 |
| 32 | 193 | 767033 | 170.8 | 89.1 | 56.2 | 580.5 |

**rate = 1.50** (heavily overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 1086913 | 169.3 | 140.6 | 72.4 | 450.6 |
| **8** | 624 | 966854 | 168.6 | 141.9 | **73.0** | 447.1 |
| 12 | 553 | 945281 | 185.7 | 153.7 | 72.7 | 448.6 |
| 16 | 480 | 1056778 | 196.2 | 125.0 | 64.4 | 506.2 |
| 20 | 409 | 987214 | 190.6 | 124.9 | 66.4 | 491.0 |
| 24 | 336 | 898855 | 186.5 | 125.8 | 68.4 | 476.6 |
| 28 | 264 | 939658 | 200.4 | 97.9 | 58.8 | 554.7 |
| 32 | 193 | 767033 | 205.3 | 88.2 | 55.7 | 585.2 |

**rate = 2.50** (heavily overloaded)

| cap | KV blk | swaps | TTFT | DEC_tp | E2E_tp | makespan |
|---|---|---|---|---|---|---|
| 4 | 696 | 1086913 | 186.0 | 143.4 | 73.7 | 443.1 |
| **8** | 624 | 966854 | 186.6 | 144.4 | **73.9** | 441.8 |
| 12 | 553 | 945281 | 208.6 | 151.8 | 71.8 | 454.5 |
| 16 | 480 | 1056778 | 216.6 | 124.8 | 64.3 | 507.3 |
| 20 | 409 | 987214 | 211.4 | 124.4 | 66.2 | 493.0 |
| 24 | 336 | 898855 | 204.4 | 126.9 | 69.0 | 472.7 |
| 28 | 264 | 939658 | 222.5 | 96.8 | 58.2 | 560.5 |
| 32 | 193 | 767033 | 225.9 | 88.1 | 55.5 | 587.6 |

**Reading it:**
- **Underloaded (rate=0.30):** E2E rises gently with cap (48.7→54.8), best at **cap=28** — like
  prefill_heavy underloaded, spare HBM is best spent on experts. (Note cap=32's TTFT jumps to 30 s:
  its tiny KV pool already causes queuing even at this rate.)
- **Overloaded (rate ≥ 0.60):** a **strong** phase conflict, more extreme than prefill_heavy.
  - E2E is highest at the **smallest** cap: cap=4 gives E2E 69.5 (rate 0.60) / 74.0 (rate 0.90),
    while cap=32 gives only 54.1 / 56.2 — a **1.3× gap**.
  - DEC_tp shows the same: 128.9 (cap=4) vs 79.6 (cap=32) at rate 0.60.
  - The decode phase is what dominates this workload (gen=256), and decode throughput is set by how
    many sequences run concurrently, which is set by KV-pool size — so the biggest KV pool (smallest
    cap) wins decisively once the batch overloads KV.

**E2E-optimal cap vs rate:** 28 → 4 → 4 → 8 → 8. The optimum crashes from a large cap when
underloaded to the *smallest* cap once overloaded.

---

## Cross-type comparison

E2E-optimal `cap` as arrival rate rises:

| rate | 0.30 | 0.60 | 0.90 | 1.50 | 2.50 |
|---|---|---|---|---|---|
| **prefill_heavy** (N=64) | 32 | 12 | 12 | 20 | 12 |
| **decode_heavy** (N=128) | 28 | 4 | 4 | 8 | 8 |

Both types show the same qualitative motion — **the optimal cap starts large (spare HBM → expert
cache) and drops once the load overloads KV (big KV pool → concurrency)** — with the crossover at
the saturation point (rate ≈ 0.3→0.6). The two differ in how far it drops:

- **prefill_heavy** settles at a *moderate* cap (~12–20). Its prefill phase benefits a lot from a
  big cache (fewer swaps → lower TTFT), so the E2E optimum is a compromise.
- **decode_heavy** settles at the *smallest* cap (4–8). Its long decode phase is dominated by KV
  concurrency, so once overloaded, the biggest possible KV pool wins outright.

## Mechanism: KV pressure is the trigger, not the workload label

The crossover is governed by whether **KV becomes the bottleneck**, i.e. by *KV pressure* =
(blocks/request) × (concurrent requests), not by the prefill/decode label per se. Evidence: at the
earlier **N=32**, decode_heavy's peak demand (160 blk) never exceeded even the smallest KV pool
(193 blk); it never overloaded, and the large cap was best at *every* rate (best cap ≡ 32, no
crossover — see Appendix). Only when we raised it to **N=128** (peak demand 640 blk > pool) did the
crossover appear. So:

> A large expert cache is best while KV is not the bottleneck (underloaded, or short KV footprint);
> a large KV pool (small cap) is best once the batch overloads KV. The switch happens at the load
> where demand utilization crosses ~1.

## Takeaway — why a static cap is not enough

- No single `cap` is best across loads. prefill_heavy wants 32 when idle but ~12 when busy;
  decode_heavy wants ~28 when idle but 4 when busy.
- The optimum moves along **two axes**: arrival rate (load level) and KV footprint per request
  (workload shape) — jointly, KV pressure.
- Real serving fluctuates across this space, so a fixed cap spends much of its time off-optimum
  (e.g. a cap tuned for idle decode_heavy loses ~1.3× E2E once that same workload gets busy).

**This motivates a load-/phase-aware controller that adjusts the expert-cache↔KV split online** as
the observed KV pressure (demand utilization) moves — spending HBM on the expert cache when KV is
slack and on the KV pool when it is under pressure.

---

## Appendix — the N=32 control (why the sweep uses larger N)

An earlier sweep at N=32 for both types isolated the mechanism. There, prefill_heavy (17 blk/req →
544 blk peak) still overloaded the smaller KV pools and showed the crossover, but decode_heavy
(5 blk/req → 160 blk peak < 193 blk smallest pool) **never overloaded KV**, and its E2E-optimal cap
was the largest at every rate:

| rate | 0.15 | 0.30 | 0.45 | 0.60 | 0.90 | 1.50 |
|---|---|---|---|---|---|---|
| prefill_heavy N=32 best cap | 20 | 28 | 24 | 8 | 8 | 8 |
| decode_heavy N=32 best cap | 28 | 32 | 32 | 32 | 32 | 32 |

decode_heavy's flat "always 32" is exactly the no-overload case: with KV never the bottleneck, more
expert cache is free win. Raising N to 128 puts it into the overloaded regime, restoring the
crossover — confirming that KV pressure, not the workload label, is what makes the optimal cap move.

## Reproduce

```
python scripts/bench_loadsweep.py            # 2 types x 5 rates x 8 caps, Poisson arrivals
```

Per-run config, metrics, and load figure land in
`experiments/<YYMMDD_HHMM>_loadsweep/<type>_rate<λ>_cap<cap>/`. The harness
(`nanovllm/engine/offload_harness.py`) reuses vanilla nano-vllm scheduling/attention and only adds
the expert-cache knob, the arrival-rate driver, and the load sampler.
