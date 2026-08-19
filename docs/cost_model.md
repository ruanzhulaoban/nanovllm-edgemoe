# Cost model: predicting prefill & decode performance under the expert-cache↔KV split

This is the single source of truth for the cost model. Everything about it — structure, the
`hit(cap,W)` sub-model, calibration, fitting, validation, and the running status log — lives here.

## 1. Purpose & scope

`docs/motivation.md` established *empirically* that on our single-GPU expert-offload setup the
optimal expert-cache size `cap` moves with load, because `cap` and the KV pool share one fixed HBM
budget (bigger `cap` → fewer KV blocks → less decode concurrency). The controller we want must
**decide the split online**, which means it needs to *predict* the consequence of a `cap` before
paying for it.

**Goal:** an analytic cost model that, given `(cap, workload, load)`, predicts

- **prefill**: prefill-step time / prefill throughput,
- **decode**: decode-step time and the achievable concurrency `B`, hence `DEC_tp`,
- and, composed through a queueing layer, the **end-to-end** numbers a scheduler optimizes:
  `E2E_tp`, `makespan`, `TTFT`.

**Success = reproduce the motivation.md tables a-priori** (predict `prefill_tp(cap)`, `DEC_tp(cap)`,
and the E2E-optimal cap per rate) and score it like the old MLLM_MoE planner: top-k winner accuracy
+ regret vs the measured best.

**Non-goals:** kernel-level modeling. Lanes are calibrated physical constants + a few fitted
framework-overhead terms (the approach that worked for the MLLM_MoE planner), not first-principles
FLOP counts.

## 2. What the model must reproduce (targets from motivation.md)

| phenomenon | shape | mechanism the model must contain |
|---|---|---|
| `prefill_tp(cap)` | monotone ↑ (1897→2102 as cap 4→32) | prefill is swap-bound; bigger cache → fewer swaps |
| `DEC_tp(cap)` | inverted-U, peak ~cap 12 (139→86 at cap 32) | KV pool sets concurrency `B(cap)`; swap cost rises with `W=B` |
| E2E-optimal cap vs rate | large when idle → small when overloaded | crossover when KV demand-util crosses ~1 |
| swaps(cap) | monotone ↓ | `hit(cap,W)` rises with cap |

## 3. Notation & the two knobs

- `cap` — GPU-resident experts per layer. Sizes the expert cache; via the iso-HBM relation it also
  fixes the KV pool. Measured table (block=256 tok, `gpu_memory_utilization=0.9`):

  | cap | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
  |---|---|---|---|---|---|---|---|---|
  | KV blocks | 696 | 624 | 553 | 480 | 409 | 336 | 264 | 193 |

- `gpu_memory_utilization` — total HBM budget shared by weights + expert cache + KV.
- `W` — **tokens routed through the MoE per step** (= `tokens` in the step trace). Decode: `W=B`
  (batch). Prefill: `W≈max_num_batched_tokens`.
- `B` — concurrent sequences (decode batch). Bounded by the KV pool: `B ≤ KV_blocks / blocks_per_seq`.
- `E(W)` — expected **unique** experts a layer routes to in one step (the working set). Measured
  directly as `needed / num_layers` per step.
- `hit(cap,W)` — fraction of needed experts already resident; `swaps = needed·(1−hit)`.

Model geometry: 48 layers, 128 experts/layer, top-8, `moe_intermediate=768`, `hidden` per config.

## 4. Model structure

### 4.1 hit(cap, E(W)) — the shared core

The right modeling variable is the **measured working-set size `E(W) = needed / L`**, not the raw
token count `W`. The calibration sweep (cap=12) showed `hit` is *not* a clean function of `W`:

- Token **diversity** drives `E(W)`, not just token count. `make_prompt` emits an arithmetic **ramp**
  (`100+((seed+i)%period)`), so a single prompt's consecutive tokens route very similarly → low
  `E(W)` (prefill W=512 → only ~10 experts/L), whereas decode's `W` tokens come from `W` *distinct*
  sequences → high `E(W)` (decode W=128 → ~59/L). Same `W`, very different `E(W)`.
- `E(W)` is **measured directly** per step (`needed/L`) — and the online controller can measure it
  live too — so keying the model on `E(W)` sidesteps prompt-shape entirely.

Even at matched `E(W)`, `hit` differs by **phase** (prefill `E≈42`→hit 0.10 vs decode `E≈40`→hit
0.23 at cap=12): decode's working set is **stable across steps** (same sequences keep routing to the
same hot experts → LRU stays warm), while prefill **shifts prompts step-to-step** → less reuse →
lower hit. So `hit` carries a temporal-reuse dimension beyond `(cap, E(W))`.

**Modeling decision:** fit **two separate surfaces**, `hit_prefill(cap, E)` and `hit_decode(cap, E)`,
from the measured data (we already collect the two phases separately). Closed-form reference for
interpolation/extrapolation, re-fit here:

```
E(W)  = 128 · (1 − (1 − 1/128)^(8·W))            # unbiased upper bound; real E is lower (skew)
hit   ≈ 1 − exp(−a · cap / E^g)                  # a, g fitted PER PHASE; keyed on MEASURED E
```

Caveat: calibrating on `make_prompt` ramps matches motivation.md's own prompts (the validation
target) but under-represents real-prompt diversity; generalization to realistic prompts is future
work — noted, not yet addressed.

### 4.2 Prefill sub-model (swap-bound, monotone ↑ in cap)

Per prefill step processes `W_pf ≈ mnbt` tokens; large `W_pf` → `E(W_pf)` → nearly all experts.

```
prefill_step_s = c_cmp · W_pf  +  t_swap · L · E(W_pf) · (1 − hit(cap, W_pf))
prefill_tp     = total_prompt_tokens / Σ prefill_step_s
```

Reproduces the monotone rise: `swaps ∝ (1−hit)` falls as cap grows → less prefill time.

### 4.3 Decode sub-model (concurrency-bound, inverted-U in cap) — the key piece

```
B(cap)             = min(N_active, KV_blocks(cap) / blocks_per_seq)      # concurrency the pool allows
decode_step_s(B,cap) = c0 + c_attn · B · ctx̄  +  t_swap · L · E(B) · (1 − hit(cap, B))
DEC_tp(cap)        = B(cap) / decode_step_s(B(cap), cap)
```

The inverted-U falls out: as `cap` grows, `B(cap)` shrinks (numerator ↓) while the swap term shrinks
(denominator ↓). The peak is where the marginal concurrency loss equals the marginal swap saving.

### 4.4 Composition → E2E / makespan / TTFT

Given the two phase models + the Poisson arrival process (rate λ), a lightweight queueing layer
predicts the system metrics:

- service: each request = one prefill pass (`ceil(ctx/mnbt)` steps) + `gen` decode steps sharing the
  decode batch;
- `makespan` / `E2E_tp` from the total decode-step count at the sustained `B`, plus prefill time;
- `TTFT` = queueing delay (arrival→admission, gated by KV availability) + its prefill time.

This layer is the last to be built (see status); the phase sub-models come first.

## 5. Instrumentation (shipped)

`OffloadHarness.run_batch(..., step_log=True)` returns `res["steps"]`, one row per engine step:

```
{phase, batch, tokens(=W), step_s, swaps, needed, kv_used, running, waiting}
```

- `needed` = Σ over layers of the per-layer working-set size → `E(W) = needed / L`.
- `hit_step = 1 − swaps / needed`, measured per step at that step's `W`.
- `batch` on decode steps is the empirical `B(cap)`.

Backed by `MoERuntime.needed_total` (cumulative, cheap) + a per-step swap-counter delta.
`_step` returns `num_tokens` captured **before** `postprocess` zeroes `num_scheduled_tokens`.

Smoke (cap=12, N=8, ctx=512, gen=16): prefill step W=4096 hit=0.000 (cold), decode steps W=8
hit 0.12→0.61 as the LRU warms; `Σ swaps == cache.swap_ins` exactly. Two lessons baked into the
calibration design: **(1)** real routing is strongly skewed; **(2)** cold-start is a real transient —
fit steady-state `hit` on warm steps, model cold-start separately.

## 6. Calibration data collection

`scripts/bench_costmodel.py` — collector only (dumb): runs the grid, dumps raw per-step traces; all
fitting/averaging happens offline so the collector never bakes in a modeling choice.

- **cap fixed at load, W swept in-process:** one warm process per cap sweeps every W point (batch for
  decode, `mnbt` for prefill), so it is **8 model loads, not ~96 runs**.
- **DECODE points** (small→mid `W` via batch): `W ∈ {4,8,16,32,64,96,128}`, ctx=128, gen=64 (≤1 KV
  block/seq so W=128 fits even the 193-block pool; W is measured, not assumed). Yields `hit(cap,W)` at
  small W + the decode lane timings, plus the empirical `B(cap)` ceiling.
- **PREFILL points** (large `W` via `mnbt`): `W ∈ {256,512,1024,2048,4096}`, ctx=512,
  `max_tokens=1` (pure prefill, no decode). Yields `hit(cap,W)` at large W + the prefill lane timing.
- Together the two modes span `W` from 4 to 4096 on one unified `hit(cap,W)` surface.
- Output: `experiments/<time>_costmodel/manifest.json` + `cap<cap>/{decode,prefill}_W<W>.json`, each
  holding the full `steps` list. The offline fitter discards the warmup head per point.

## 7. Fitting plan (offline, next)

From the dumped traces (steady-state steps only):

1. **`E(W)`**: `needed/L` vs `W` → confirm/fit the skewed collector.
2. **`hit(cap,W)`**: `1 − swaps/needed` vs `(cap, W)` → fit `a, g`; keep the measured surface as ground truth.
3. **`t_swap`**: regress `step_s` on `swaps` at matched `(batch, ctx)` → PCIe per-swap cost.
4. **decode lanes** `c0, c_attn`: regress residual `step_s − t_swap·swaps` on `(B, ctx)`.
5. **prefill lane** `c_cmp`: regress prefill `step_s − swap term` on `W_pf`.
6. **cold-start**: characterize the warmup-head swaps as a separate additive transient.

Constants land in a `calib.json` beside a `cost_model.py` (structure mirrors the MLLM_MoE planner:
measured lanes + ≤3 fitted framework terms).

## 7b. Fitted constants (calib.json, 2026-08-10)

Fit on the full 8-cap sweep (`experiments/260810_2150_costmodel/`, 3232 steady steps). Fitter
`scripts/fit_costmodel.py` (numpy-only, log-linearized hit + per-phase linear lanes).

| component | form | fit | R² |
|---|---|---|---|
| `hit_decode(cap,E)` | `1−exp(−a·capᶜ/Eᵍ)` | a=0.223, c=1.25, g=0.79 | 0.956 |
| `hit_prefill(cap,E)` | same | a≈1e-3, c=1.21, g≈−0.39* | 0.985 |
| decode `step_s` | `c0 + c_attn·B·ctx + t_swap·swaps` | t_swap=261µs, c0=180ms, c_attn≈5.3µs | 0.973 |
| prefill `step_s` | `c0p + c_cmp·tokens + t_swap·swaps` | t_swap=237µs, c0p=554ms, c_cmp=102µs/tok | 0.979 |

The two independently-fit `t_swap` agree (261 vs 237 µs ≈ 9.4 MB expert / 250µs ≈ 37 GB/s PCIe) —
the swap lane is a real physical constant. *`hit_prefill` g is negative because prefill `E` barely
varies (ramp routing touches ~42–79 experts/L regardless of W) so `hit≈k·cap` (linear); g is a weak,
poorly-identified trend, harmless given prefill's modest E2E weight.

Degenerate-point filter: prefill points with `E/L<20` are dropped (the `mnbt==ctx=512` ramp overlap
collapses the working set to `E/L≈10`, a leverage outlier). Fix the grid later to avoid that boundary.

## 7c. Accuracy summary (2026-08-12)

Layered accuracy of the current model (ctx-aware calib `260811_0032_costmodel/`):

| layer | metric | result |
|---|---|---|
| component fit (in-sample R²) | hit_prefill / hit_decode / step_s dec / step_s pf | 0.986 / 0.964 / 0.961 / 0.978 |
| held-out cap CV (MAPE) | hit_pf / hit_dec / step_s dec / step_s pf | 8.1% / 8.8% / 12.3% / 1.8% |
| **dynamic matrix (5 load×rate cells × 8 caps), regret** | **controller-style (measured B)** | **mean 3.3%, max 11.1%, 4/5 cells ≤5%** |
| same | a-priori (predict B) | mean 17.5%, max 67% (cliff) |

**Dynamic-runtime matrix** (`scripts/validate_matrix.py`, `experiments/matrix_val/`): workload shape
(ctx,gen,N) × arrival rate × cap. Full 8-cap sweep per cell → true optimal → cost-model pick:

| workload | rate | measured E2E-best cap | controller pick (regret) | a-priori (regret) |
|---|---|---|---|---|
| balanced (2048,96,64) | 0.9 | 4 | 24 (11.1%) | 28 (16.6%) |
| decode_heavy (1024,192,64) | 0.4 | 24 | 24 (0%) | 32 (0.4%) |
| decode_heavy | 2.0 | 20 | 24 (2.0%) | 32 (**67%** cliff) |
| prefill_heavy (4096,48,48) | 0.4 | 24 | 32 (3.2%) | 32 (3.2%) |
| prefill_heavy | 2.0 | 20 | 20 (0%) | 20 (0%) |

Reading: the controller-style model (measured B + validated lanes/hit) lands near-optimal (mean 3.3%
regret) across diverse loads and **avoids the throughput cliffs** (a-priori walks into cap28/32
collapse at decode_heavy 2.0, 67% regret). top-1 (2/5) understates it — many caps are plateau/noise-
tied (decode_heavy 2.0 c8–c24 all 195–199), so regret is the honest metric. Optimal cap moves with
load (decode_heavy: 24 idle → 20 saturated) and the model tracks it. Two gaps: (1) **balanced 0.9**
(best cap4 monotone, model picks 24 — over-credits big-cap swap savings vs small-cap concurrency);
(2) **prefill_heavy E2E is flat** in cap (14–18) — throughput can't distinguish; needs TTFT / the
prefill+queueing composition.

## 7d. Online controller — monitor + decide (2026-08-12)

The controller half that turns the validated model into runtime decisions. **Built: monitoring +
trigger detection + recommendation. Deferred: actuation** (reload-free cap/KV resize).

**Built into the harness** (not a standalone script). The cost model + controller live in the package
`nanovllm/planner/` (`CostModel`, `KV_BLOCKS`, `CapController`). The harness exposes them so ANY
experiment opts in with two lines:
```python
ctrl = h.make_controller(ctx, gen, calib)               # uses the harness's live cap + KV pool size
res  = h.run_batch(prompts, ..., controller=ctrl)       # feeds telemetry each step
res["triggers"]                                         # the cap-change 契机 points
```
`run_batch` telemetry plumbing: `rate_schedule` = piecewise-rate non-homogeneous Poisson (load
fluctuates within one run); `controller=` feeds each step's telemetry to the controller and returns
`res["triggers"]`; `on_step(row, t)` is the raw callback (controller uses it under the hood).

**`CapController`** (`nanovllm/planner/controller.py`): EWMA-smooths the operating point
(`B, E, step_s, kv_util, demand=running+waiting`); every eval interval classifies the load regime
(hysteretic band on `kv_util`/backlog); **a trigger fires on a confirmed REGIME TRANSITION** (the
契機) — the robust, measurement-driven signal, NOT an a-priori-B prediction. Each trigger carries the
cost-model one-step recommendation: overloaded → smaller cap (KV-bound, B scales up with the pool);
underloaded → larger cap (arrival-bound, B unchanged, fewer swaps). It does NOT actuate — `self.cap`
stays fixed; it only exposes when/where a change is warranted.

**Design lesson (found via synthetic test):** triggering on the a-priori global-argmax
(`best_cap_from_anchor`) recommends the WRONG direction under overload (picks large cap — the known
a-priori failure). Fixed by making the trigger a **regime transition** + a **regime-aware one-step**
move anchored on the measured point.

**Shadow demo** — folded into the main experiment as `scripts/validate_matrix.py --dynamic`
(fluctuating load light→heavy→light at a fixed cap; the cap-sweep cells also attach the controller and
dump `triggers`). Earlier standalone results (real load 0.5→4.0→0.5 req/s, fixed cap=16):

| t | regime shift | recommendation | note |
|---|---|---|---|
| 93.1s | → overloaded | cap 16 → 12 (est −3.5%) | correct dir; 16 already on the overload plateau → ~flat |
| 658.9s | → underloaded | cap 16 → 20 (est **+10.8%**) | correct dir; light load → bigger cache worth +10.8% |

Both directions correct, triggered from real measured telemetry. Note a **detection lag** (rate spiked
at t=35 but overload confirmed at t≈90) — inherent to hysteretic regime detection. Actuation, when
built, closes the loop: after moving cap, re-measure B (no more extrapolation).

## 7e. TTFT model — prefill + queueing (2026-08-12)

The second objective (alongside DEC_tp). `CostModel.ttft(cap, ctx, gen, N, lam, mu=None)`:

```
TTFT(cap) = T_prefill(cap) + T_queue(cap)
T_prefill = prefill_step_s(cap, min(mnbt,ctx))                 # one dense prefill pass; ↓ with cap (fewer swaps)
T_queue   = 0  if N ≤ C(cap)          (KV admits everyone at once)
          = 0  if μ(cap) ≥ λ          (pipeline keeps up, no sustained backlog)
          = ½·N·(1/μ − 1/λ)           otherwise (transient-overload average wait)
C(cap)    = KV_BLOCKS(cap) / blocks_per_seq                    # resident request capacity
μ(cap)    = min(μ_prefill, μ_decode)  (request_rate)           # pipeline bottleneck rate
```

`cap` enters **oppositely**: bigger cap speeds prefill (`T_prefill↓`, and `μ↑` when prefill-bound) but
shrinks KV (`C↓` → admission blocks sooner). So **prefill-heavy loads minimize TTFT at a LARGE cap
(prefill-bound μ), decode/KV-heavy loads at a SMALL cap (big KV admits)** — the TTFT optimum is
distinct from the DEC_tp optimum (confirmed: on the matrix, TTFT-best ≠ E2E-best in several cells,
e.g. prefill_heavy@2.0 TTFT-best cap28 vs E2E-best cap20).

**Validation** (against measured `ttft_avg` on the matrix cells, argmin cap by regret in seconds):

| μ source | TTFT-best mean regret | max | note |
|---|---|---|---|
| **measured** (μ = N/makespan) | **1.8 s** | 4.7 s | structure validated; captures both regimes + the KV-admission threshold (decode_heavy@2.0 jumps at cap28) |
| a-priori (predicted μ) | 7.5 s | 28 s | fails — predicted μ too optimistic on balanced |

**Same lesson as DEC_tp/B:** the completion rate μ (like concurrency B) can't be predicted a-priori;
the **controller must measure it** (throughput → μ), then the TTFT structure ranks caps well. top-1 is
0/5 only because argmin is off-by-one-grid in flat regions — regret is the honest metric.

*Open:* the `N`/transient form fits finite batches; the streaming controller uses measured
`waiting`/μ instead. This unblocks the phase-switch trigger + TTFT-vs-DEC_tp joint objective (§7d).

### 7e.1 Structure-aware TTFT direction (2026-08-13)

Blind greedy on TTFT gets trapped (multimodal landscape) and can't tell WHICH way to move when TTFT is
queue-dominated — because two opposite cases both look "queue-dominated": a **KV-admission queue**
(requests wait for KV that decoders hold → SMALLER cap helps) vs a **prefill-rate queue** (requests
wait because prefill is slow → BIGGER cap helps). Instrumented the harness (`run_batch` returns per-
request `queue_delay` = arrival→prefill-start and `prefill_time` = prefill-start→first-token) and
measured both cases. Finding: the queue/prefill split does NOT distinguish them (both queue-dominated),
but the **`decode_s / prefill_s` GPU-time ratio does**:

| cell | decode_s/prefill_s (cap 4/16/28) | true best-cap direction |
|---|---|---|
| cfg2 (N128, ctx2048, KV-bound) | 0.47 / 0.57 / 0.68 | smaller cap (more KV) |
| prefill_heavy (ctx4096, prefill-bound) | 0.32 / 0.29 / 0.45 | bigger cap (faster prefill) |

`CapController.decompose_ttft()` (objective="ttft") uses this: `decode_s/prefill_s > 0.4` → the queue
drains by decode churn → KV-admission-bound → **smaller cap**; else prefill-bound → if swap-heavy →
**bigger cap** (fewer swaps), else compute-bound → **hold** (cap can't help). Direction correct 5/6 on
the measured cells (the miss is prefill_heavy@cap28, already near-optimal, dec/pf=0.45 just over the
threshold). This replaces blind greedy with a bottleneck-reading direction — the controller now knows
*why* to move and *which way*.

**Broad validation (2026-08-13, 6 random configs, `experiments/random_val2/`) — the bare 0.4 threshold
OVER-FIT the 2 cells: only 62% (26/42) direction-correct.** Root cause: `decode_s/prefill_s > 0.4 →
cap↓` fires even when KV is NOT full (underloaded cells: cfg0@r0.4, cfg5 have a high decode ratio but
the true TTFT-best is a LARGE cap — no KV pressure, so more KV can't help; the lever is faster prefill).
**Fix: gate the cap↓ rule on `kv_util > 0.85` (KV actually the constraint).** The failing cells are
exactly the KV-slack ones (TTFT-best at large cap); the passing cells (cfg1/2/3, 6–7/7) are the
overloaded ones. **VERDICT (2026-08-13, `random_val3`): the single-point structural TTFT direction does NOT generalize —
drop it as a standalone decision; use MEASURED greedy for TTFT.** The kv_util gate made it WORSE (36%),
because measured `kv_util` never exceeds ~0.84 (the pool is sized to what's left, and fragmentation +
ramp/drain lower the mean), so the gate never fired. Deeper look at the TTFT spreads settled it:
- 3/6 random cells have **flat / near-flat TTFT** (cfg0 spread 1.6s, cfg5 0.0s — every cap 0.3s), so
  their "TTFT-best cap" and the "direction toward it" are **meaningless noise** — inflating/deflating
  the accuracy metric.
- The cells where TTFT actually MATTERS (cfg2 24s, cfg3 21s spread) are **KV-admission cliffs — TTFT
  rises monotonically with cap → smaller cap**, which **greedy finds reliably**. The prefill-rate-bound
  (bigger-cap) case is real but rarer (needed the hand-picked prefill_heavy@2.0).
- The `decode_s/prefill_s` signal is **not even monotonic** across the random cells (cfg2 wants cap↓ at
  ratio 0.7–0.9; cfg0/cfg5 want cap↑ at ratio 1.2–17 — opposite of the 2-cell fit).

**Conclusion:** the structural decomposition is valuable as an **explanation** (why a cap is bad:
KV-cliff vs prefill-slow) and a probe-order **hint**, but the reliable TTFT decision is **measured
greedy**. `decompose_ttft` is documented as a hint, not a standalone direction. Broad E2E accuracy held
up well: one-shot 2.6%, greedy 0.5%.

### 7e.2 The TTFT "wiggle"/local-optima is MOSTLY MEASUREMENT NOISE (2026-08-13)

Analyzed cfg2 (the wiggliest cell) at all 8 caps × 3 Poisson seeds:

| cap | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|
| TTFT mean | 55.9 | 33.8 | 35.0 | **27.5** | 28.9 | 30.6 | 33.0 | 40.8 |
| noise (std/mean) | 49% | 50% | 41% | 19% | 8% | 27% | 11% | 7% |

- **Single-run TTFT is ~50% noise at small caps** — the earlier "cfg2 best = c4 = 10.2s" was a lucky
  low draw; the **3-seed mean at c4 is 55.9s** (near-worst). So the "best cap" labels used in the
  direction validation were themselves noisy → the 62% was scoring against noise.
- **The AVERAGED curve is smooth and roughly UNIMODAL** (min at c16); the c8/c12 bumps sit inside the
  ±14–17s noise band. So the "local optima / wiggle" that trapped single-start greedy were **mostly
  spurious noise valleys, not real structure.**
- Noise **decreases with cap** (49%→7%): small cap = big KV pool = high concurrency = queue is very
  sensitive to arrival timing → high variance; big cap = tight KV = low variance.

**Implications:** (1) TTFT must be **averaged / smoothed** (multi-seed or a long EWMA window) to be a
usable signal — the controller's EWMA is the right mechanism but needs enough samples. (2) On the
smoothed (near-unimodal) curve, **cheap single-start greedy suffices** — multi-start greedy was paying
a full-sweep cost to defeat NOISE valleys that averaging removes. (3) The cost model's role for TTFT is
to predict the smooth curve's shape + KV-threshold locations to seed the greedy well.

## 7f. Phase-aware: validate PER-PHASE, not E2E (2026-08-14)

Key insight (confirmed on `motivation_val`): **E2E masks the phase conflict.** Measured best cap by
metric:

| type | rate | TTFT-best | DEC_tp-best | E2E spread |
|---|---|---|---|---|
| prefill_heavy | 0.9 | c24 (large) | c12 (small) | 14% (flat) |
| prefill_heavy | 2.5 | c28 (large) | c12 (small) | 10% (flat) |
| decode_heavy | 0.9 | c4 (small) | c4 (small) | 63% (steep) |
| decode_heavy | 2.5 | c4 (small) | c4 (small) | 82% (steep) |

- **prefill_heavy: TTFT wants LARGE cap, DEC_tp wants SMALL cap — opposite → they CANCEL in E2E**
  (spread only 10–14%). A static cap leaves both phases suboptimal; the win is hidden by E2E.
- **decode_heavy: both metrics want SMALL cap — reinforce → E2E clearly favors small cap** (63–82%).

This is the original motivation.md phase-conflict (prefill swap-bound → big cap; decode
concurrency-bound → small cap), now visible via TTFT vs DEC_tp on the mixed workload. **Implication:
for phase-aware optimization the objective must be the per-phase metrics (prefill→TTFT/prefill_tp,
decode→DEC_tp), NOT E2E** — E2E is the right target only for decode_heavy (no conflict). Phase-aware cap
switching (big cap during prefill, small during decode) recovers the win E2E hides; its cost is the
prefill↔decode cap-resize cold-start.

**Phase-isolated validation DONE** (`scripts/validate_phase_iso.py`, `experiments/phase_iso_val/`):

| phase | metric | measured curve | measured-best | model-best | verdict |
|---|---|---|---|---|---|
| prefill | prefill_tp | 1829→2185 monotone ↑ | c32 | c32 | **MATCH** |
| decode | DEC_tp | 124,115,106,113,121,119,100,89 (flat+noisy) | c4 | c24 | regret 4.3% |

- **Prefill: cost model predicts the optimum EXACTLY (c32)** — prefill_tp is cleanly monotone in cap
  (swap-bound). Strong validation.
- **Decode: model picks c24 vs measured c4, but only 4.3% regret** — the DEC_tp curve is flat/noisy in
  c4–c24 (no clean inverted-U here; 1-seed burst noise, cf. motivation's cap12 peak). Right ballpark.
- **PHASE CONFLICT confirmed and extreme: prefill-best c32 vs decode-best c4 — a 28-cap gap** (the full
  ladder). This is the quantitative basis for phase-aware cap switching: a static cap makes one phase
  severely suboptimal, and this is exactly what E2E hides in prefill_heavy (§7f).

Instrumentation note: prefill-only TTFT initially read 0 (max_tokens=1 requests finish at prefill and
never hit a decode step, so `first_tok` was only recorded on decode steps) — **FIXED**: `first_tok` is
now recorded when a request produces its first completion token (at prefill completion), which also
corrects a +1-token TTFT bias in normal runs.

**Multi-seed re-run (2026-08-14, `experiments/phase_iso_val2/`, decode 3-seed avg + prefill-TTFT fix):**

| phase | measured curve | best | model | verdict |
|---|---|---|---|---|
| prefill (prefill_tp) | 1886→2150 (only **1.14×** across caps) | c32 | c32 | MATCH |
| prefill (TTFT) | 71.0→62.3 s (1.14× better at big cap) | c32 | — | — |
| decode (DEC_tp, 3-seed) | 171±36 … 72±6 (**2.4×** c4-vs-c32) | c4 | c4 | **0%** (de-noising fixed the earlier 4.3% miss) |

Two results that matter for phase-aware design: **(1) prefill is only ~14% cap-sensitive** (prefill_tp
and TTFT both 1.14×) — so switching to a big cap for prefill buys only ~14% TTFT; **(2) decode is 2.4×
cap-sensitive** (small cap wins big via concurrency), but that win is captured by simply running the
small cap throughout (its big KV holds the whole batch → full concurrency) at only the ~14% prefill
cost — no phase-switch or KV-staging needed.  Residual DEC_tp noise is still ±15–20% even at 3 seeds
(burst decode is inherently noisy), so the decode "optimal cap" boundary is fuzzy anyway.

## 8. Validation plan

- **Per-phase a-priori**: predict `prefill_tp(cap)` and `DEC_tp(cap)` and compare to motivation.md's
  isolation tables (§Phase isolation). Report per-cap MAPE + argmax-cap accuracy.
- **E2E**: predict E2E-optimal cap per (type, rate) vs the mixed-load tables. Score top-1/top-3 +
  regret, exactly like the MLLM_MoE planner's held-out validation.
- **Held-out**: leave out some rates/W and check generalization (no overfitting).

**Random-config validation + one-shot vs greedy (2026-08-13, `scripts/validate_random.py`).** 3 random
`(ctx,gen,N,rate)` configs, full 8-cap sweep, two ways to pick the best cap:

| objective | one-shot (cost model, measured op-point) | greedy (measured hill-climb) |
|---|---|---|
| **E2E_tp** | **0.3% regret** ✅ | **1.6%**, probes ~3.3/8 caps ✅ |
| **TTFT** | **851% (unreliable)** ❌ | single-start 2.0s abs (traps in local min); **multi-start 0.0s / 1%**, probes ~7/8 |

Key takeaways: **(1) throughput (E2E/DEC_tp) is unimodal in cap → the one-shot cost model is accurate
(0.3%) and greedy is a cheap alternative. (2) TTFT is MULTIMODAL + threshold-jumpy → the one-shot model
is unreliable and single-start greedy gets trapped; MULTI-START greedy (`greedy_cap_search`, starts
{4,16,28}) reaches the optimum (0.0s) but must probe ~7/8 caps.** So: throughput → predict; TTFT →
measure/greedy. `nanovllm.planner.greedy_cap_search(probe, maximize, starts)` is the reusable searcher.

**Broad motivation-config validation (2026-08-14, `scripts/validate_motivation.py`,
`experiments/motivation_val/`) — reproduces the motivation.md tables.** Both motivation workloads
(prefill_heavy 4096/64/64, decode_heavy 1024/256/128) × rates {0.3, 0.9, 2.5} × all 8 caps:

| method | E2E-best-cap regret (6 cells) |
|---|---|
| **one-shot (cost model + measured B)** | **mean 1.9%, max 7%** |
| single-start greedy | mean 9.2%, max 51% |

**Crossover reproduced** (E2E-best cap vs rate) — matches motivation.md (adjacent-grid differences):

| type | measured (0.3/0.9/2.5) | motivation.md |
|---|---|---|
| decode_heavy | 28 → 4 → 4 | 28 → 4 → 8 |
| prefill_heavy | 28 → 12 → 12 | 32 → 12 → 12 |

Both go large-cap (idle) → small-cap (overloaded), the core motivation thesis. **Verdict: the cost
model's one-shot E2E cap pick is accurate (1.9%) across both workloads and the full load range, and
reproduces the crossover.** Notable flip from the random-config run: here **one-shot BEATS single-start
greedy** — greedy trapped at decode_heavy@0.9 (51%: climbed from c16 to a local max at c20, missing the
global at c4), while one-shot nailed it (0%). Neither is universally best (one-shot over-picks cap on
flat prefill_heavy; greedy traps on decode_heavy@0.9) → best = one-shot seed + greedy confirm. TTFT
greedy 1.9% (1 seed, noisy per §7e.2).

**Held-out cap cross-validation DONE (2026-08-10, `scripts/validate_costmodel.py`).** Fit on caps
{4,12,20,28}, predict {8,16,24,32}: `hit_decode` MAPE 9.0% (MAE 0.037), `hit_prefill` 8.1%
(MAE 0.013), decode `step_s` 5.3%, prefill `step_s` 1.7%. DEC_tp(cap) at fixed batch matches within a
few % (cap8/B128 meas 142.5 vs pred 141.0; cap32/B64 meas 138 vs pred 141). Generalizes cleanly along
cap — better than the MLLM_MoE planner's ~10–15% held-out. **Mechanism check:** at FIXED batch, bigger
cap gives HIGHER DEC_tp (hit↑→swaps↓→faster step) — the OPPOSITE of motivation's inverted-U, which
therefore comes ENTIRELY from `B(cap)` (bigger cap → smaller KV → smaller batch). The model correctly
separates the per-step effect (favors big cap) from the concurrency effect (favors small cap);
composing them via `B(cap)` (§4.4) reproduces the inverted-U.

## 9. Status log

- **2026-08-10 — instrumentation shipped + verified.** Added per-step tracing (`step_log`) to the
  harness (`needed_total` in `MoERuntime`/`OffloadedExperts`, `num_tokens` out of `_step`,
  per-step rows out of `run_batch`). Smoke passed (numbers physical, swap accounting exact).
  Findings that shaped the calibration design: strong routing skew + real cold-start transient.
- **2026-08-10 — collector written** (`scripts/bench_costmodel.py`, grid in §6).
- **2026-08-10 — collector validated on cap=12** (`experiments/260810_2135_costmodel/`). Ran
  end-to-end: 7 decode points (63 steps each at the target batch) + 5 prefill points. Data is clean
  and self-consistent (per-step `tokens/needed/swaps`), warmup converges by ~step 12 (decode).
  **Key finding → §4.1:** `hit` keys on measured `E(W)=needed/L`, not `W` (prompt diversity drives
  `E`), and differs by phase at matched `E` (temporal reuse) → fit two surfaces. Decode surface is
  clean & monotone (hit 0.33→0.16 as `E/L` 17→59 at cap=12).
- **2026-08-10 — full 8-cap sweep + fit + held-out validation DONE.** Sweep in
  `experiments/260810_2150_costmodel/`. All four components fit with R² 0.956–0.985 (constants in
  §7b); held-out cap cross-validation MAPE 1.7–9.0% (§8). Mechanism decomposition confirmed: inverted-U
  is entirely `B(cap)`.
- **2026-08-11 — composition layer built (`scripts/cost_model.py`) + first end-to-end test.** Composes
  the sub-models through `B(cap)=min(N, KV_blocks/blocks_per_seq)`. A-priori predictions vs motivation:
  - **prefill_tp(cap): PASS.** Predicted monotone ↑ 2140→2549, argmax cap=32 — matches motivation
    (1897→2102, argmax 32). Magnitude ~20% high but the decision is correct (prefill has no ctx-attn
    term, so it extrapolates cleanly).
  - **DEC_tp(cap): shape right, magnitude ~1.8× low.** Predicted inverted-U peak cap=16 (vs motivation
    cap=12, one grid step) — but ~66–82 vs measured 86–143. **Root cause (confirmed): the decode
    calibration fixed ctx≈256, so `c_attn` (the `B·ctx` attention lane) was unidentified — it absorbed
    a per-row constant and extrapolates ~11× at ctx=1280 (743ms vs ~66ms).** Fix: re-collect decode
    across a **(ctx, batch) grid** (`DECODE_POINTS`, ctx 128–2048) so `c_attn` is identified — running.
- **2026-08-11 — ctx-aware decode re-calibration + GPU e2e probe.** Re-collected decode across a
  `(ctx,batch)` grid (`experiments/260811_0032_costmodel/`); **`c_attn` now identified: 546 ns
  (was 5280)**, decode step_s R² 0.961. This fixed the DEC_tp magnitude but flipped the shape to
  monotone-↑. GPU e2e probe (`scripts/validate_e2e.py`, cap 12 & 32, overloaded burst N=128 ctx=1024
  gen=256) localized the error precisely:
  - **`DEC_tp = B/step_s`, and step_s (lanes) is ACCURATE** given measured B/E: pred 658 vs meas 629ms
    (cap12), 331 vs 396ms (cap32). The lanes are right.
  - **The entire error is `B(cap)`.** Analytic `B=KV_blocks/blocks_per_seq` (the pool *capacity*)
    over-predicts the throughput-effective mean batch, worst at small cap: meas B cap12=62 vs pred 110
    (KV only half-full at 62 → NOT KV-capacity-limited), cap32=32 vs 38. Efficiency η=meas/cap
    =0.56 (cap12) / 0.84 (cap32).
  - **Cause:** under burst overload, throughput-effective B < pool capacity — sequences finish prefill
    staggered, ramp into/out of decode, and KV overflow triggers preemption→re-prefill thrash. The
    capacity model ignores this, and the waste is larger at big KV (small cap) → it inverts the curve.
- **2026-08-11 — DESIGN PIVOT + steady-state validation (decisive).** Per decision: (1) B(cap) →
  **controller-style incremental** model (don't predict absolute B; the controller measures current
  (B,E) online, the model supplies the validated step_s/hit); (2) validate on **steady-state E2E**
  (`scripts/validate_ss.py`, saturating Poisson), the controller's real regime. Ran decode_heavy
  (ctx=1024, gen=256, N=128) at rate 0.9, all 8 caps. **Result (regret vs measured E2E-best cap=4):**
  - **controller-style (feed MEASURED B/E → model step_s → tp): pick cap4, regret 0.0%; top-3
    {4,8,20} = the three actually-best caps, regret 0.0%.** Validated.
  - **pure a-priori (predict B from KV capacity): pick cap32, regret 22.8%; top-3 = the three WORST
    caps.** The failure is entirely a-priori B(cap): measured steady B [128,123,75,70,65,63,50,38] sits
    BELOW capacity for mid caps (scheduler dynamics / partial saturation), and the capacity model
    over-credits high cap.
  - **Takeaway matching the design choice:** the lanes/hit are accurate; the controller must MEASURE B
    (not predict it) and the model then ranks caps correctly. Absolute a-priori B is the hard, unneeded
    part. Note: single-run E2E is noisy (cap12/cap20 wobble) — top-3/regret is the right metric, not
    exact argmax.
- **2026-08-11 — CROSSOVER CONFIRMED (the motivation thesis, reproduced by the controller model).**
  Ran the same steady-state validation at rate 0.3 (underloaded, `experiments/ss_val_r03/`, caps
  {4,16,28}). Controller-style model (measured B/E → step_s → tp) vs measured E2E-best:

  | load | measured E2E-best | model pick | regret |
  |---|---|---|---|
  | rate 0.3 (underloaded) | **cap28** | **cap28** | 0.0% |
  | rate 0.9 (overloaded)  | **cap4**  | **cap4**  | 0.0% |

  The E2E-optimal cap moves **large (28, idle) → small (4, saturated)** — matching motivation.md's
  decode_heavy — and the controller model tracks it at both ends with 0% regret. **Why measuring B (not
  predicting it) tracks the crossover:** measured B encodes the load regime. Overloaded → B is high and
  strongly KV-bound (128→38 as cap grows) so small-cap's concurrency wins; underloaded → B is low and
  KV-insensitive (78→48) so big-cache's fewer swaps win. The step_s/hit lanes then rank caps correctly
  in both regimes. This is the core validation: **the cost model + online-measured B reproduces the
  load-dependent optimal cap.**
  *Next: design the online feedback controller (kv_util decides KV-bound vs arrival-bound; move cap
  along the measured tradeoff), and extend validation to prefill_heavy + mid rates / TTFT constraints.*

## 10. Reproduce

```
# collect calibration traces (≈8 model loads; subset caps to go faster, e.g. --caps 4 12 20 28)
python scripts/bench_costmodel.py
# -> experiments/<YYMMDD_HHMM>_costmodel/{manifest.json, cap<c>/{decode,prefill}_W<W>.json}
```

The motivation tables to validate against are reproduced by `scripts/bench_phase_iso.py` (per-phase)
and `scripts/bench_loadsweep.py` (mixed E2E).

---

## Appendix A — Related work & theoretical grounding

Each of our modeling choices is empirical/fitted, but the *form* borrows reasoning from established
prior work.  This maps our choices to their theoretical or systems antecedents (verified 2026-08).

### A.1 hit_rate `1 − exp(−a·capᶜ / Eᵍ)` — LRU cache analysis (Che approximation)

The exponential-saturation hit form is the classic analytical LRU result, not an ad-hoc fit.
- **Che approximation** (Che, Tung, Wang, 2002; refined by Fricker, Robert, Roberts, *"A versatile and
  accurate approximation for LRU cache performance"*, arXiv:1202.3974): an object with request rate `q`
  has LRU hit ≈ **`1 − exp(−q·T_C)`**, where `T_C` (the "characteristic time") solves
  `C = Σᵢ (1 − exp(−qᵢ·T_C))` for cache size `C`.  Overview: arXiv:2308.02875.
- **Our mapping:** cache size `cap` and working set `E` set the effective coverage `q·T_C ≈ a·cap/E`;
  the fitted exponents `cap_exp`, `g` are corrections — `g` plays the role of Che's non-uniform request
  distribution (Zipf/popularity skew).  So `1−exp(−cap/E)` has a principled occupancy-probability
  derivation; we only parametrize + fit it.
- **Nuance / honesty:** Che assumes Poisson-independent references; our fit absorbs LRU + routing
  correlations empirically.  Qwen3-MoE uses a **load-balancing loss → fairly balanced routing** (less
  popularity skew than Che's Zipf regime) — so decode's `g` reflects working-set sensitivity more than
  hot-expert skew, and prefill's `g<0` is a fitting artifact of near-constant `E` (§4.1).

### A.2 additive lanes + measured constants — Roofline & Vidur

- **Roofline** (Williams, Waterman, Patterson, 2009): decompose runtime into compute vs bandwidth lanes
  with measured peaks.  Our `step_s = compute + attention + swap` is a roofline-style split.
- **Vidur** (Agrawal et al., *"A Large-Scale Simulation Framework for LLM Inference"*, MLSys 2024,
  arXiv:2405.05465): profiles per-operator + a predictive model → latency/throughput at **<9% error**.
  Same "profile → fit → compose" methodology as ours, validated at scale — the closest methodological twin.

### A.3 phase conflict / per-phase optimization — DistServe, Splitwise, Sarathi-Serve

Strong systems backing for §7f (E2E masks the prefill↔decode conflict → optimize per-phase):
- **DistServe** (Zhong et al., OSDI 2024, arXiv:2401.09670): **disaggregates prefill and decode**, and
  **optimizes TTFT (prefill) and TPOT (decode) separately** for goodput — prefill and decode have
  opposite resource profiles.  This is the systems analogue of our "validate per-phase, not E2E".
- **Splitwise** (Patel et al., ISCA 2024): phase splitting onto **heterogeneous GPUs** — the two phases
  have different hardware sweet spots.
- **Sarathi-Serve** (Agrawal et al., OSDI 2024, arXiv:2403.02310): chunked prefill + stall-free
  scheduling to tame prefill-decode interference when co-located.
- **Our angle vs theirs:** they disaggregate onto *separate GPUs*; we do the phase-aware split on a
  *single GPU* via the expert-cache↔KV knob (big cap for prefill/TTFT, small cap for decode/DEC_tp) —
  a finer-grained, single-device version of the same phase-conflict insight.

### A.4 expert popularity skew → hot-expert caching (the `g` term + `GpuExpertCache`) — Lina, MoE-Infinity

- **Lina** (arXiv:2210.17223) exploits **skewed expert popularity** (more room the more experts/layer);
  **MoE-Infinity / Mixtral-Offloading / AdapMoE** hold hot experts in a small GPU cache and evict
  LFU/LRU — exactly our `GpuExpertCache` (LRU) + the skew term.
- **Nuance:** decoder-MoE with load-balancing loss routes fairly uniformly → modest skew, consistent
  with our near-coupon-collector hit regime (small caps give only modest hit).

### A.5 TTFT queue `½·N·(1/μ − 1/λ)` — queueing theory

- **Little's law** + **transient-overload (fluid / M/D/1) average wait**.  `μ = min(μ_prefill, μ_decode)`
  is a standard **pipeline-bottleneck** rate.  Our TTFT = service + this queue term is textbook queueing.

### Summary map

| our design | borrowed reasoning | key result |
|---|---|---|
| `1−exp(−capᶜ/Eᵍ)` hit | Che approximation (LRU) | `hit ≈ 1−exp(−q·T_C)` |
| additive lanes + fit | Roofline; Vidur (MLSys'24) | profile→fit→compose, <9% err |
| per-phase, not E2E | DistServe (OSDI'24), Splitwise, Sarathi-Serve | prefill↔decode conflict; opt TTFT/TPOT separately |
| `g` skew + LRU cache | Lina, MoE-Infinity | cache hot experts |
| TTFT service+queue | queueing (Little, transient) | `½N(1/μ−1/λ)` |

*(Citations verified via web search 2026-08; confirm exact author lists / page numbers before formal use.)*
