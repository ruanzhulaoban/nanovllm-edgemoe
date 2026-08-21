# nano-vllm chunked-prefill 改动规划(可开关旋钮)

> 目标:让**一个 step 能混排 decode(各 1 token)+ prefill chunk**,一次 forward 算完(像 vLLM v1),
> 从而 (a) decode 不再被 prefill 饿死,(b) 为 offload 语境下 prefill↔decode 专家缓存共存(三路划分,Pillar 2 核心)铺路。
> **旋钮 `chunked_prefill: bool = False`**:关闭时走**现有代码路径,逐字节等价**;开启时走统一混合路径。
> 参照实现见 vLLM v1(`docs/README.md` 里那次调研):scheduler `v1/core/sched/scheduler.py`、runner `v1/worker/gpu_model_runner.py`、attn 后端 `v1/attention/backends/flash_attn.py`。

---

## 0. 设计原则(照搬 vLLM 那句话)

vLLM scheduler L478-487:**"调度器不分 prefill/decode 相位;每个请求只有 `num_computed_tokens`,每步尽量让它追平 `num_tokens`。"** 我们开启旋钮时也采用这个统一视角:每个 seq 本步分到 `num_scheduled_tokens`(prefill=chunk,decode=1),拍平成一个 batch,一次 varlen attention 算完。

**关闭旋钮时不变**:仍是"有 waiting 就整步 prefill,否则 decode"的互斥调度 + attention 二选一 kernel。

---

## 1. 改动文件总览 + 对应 vLLM 的哪段

| 文件 | 改动 | 对应 vLLM |
|---|---|---|
| `nanovllm/config` / `OffloadHarness.__init__` | 加 `chunked_prefill`(+`long_prefill_token_threshold`)旋钮 | `config/scheduler.py` L70/L74 |
| `nanovllm/engine/scheduler.py` | ON 时统一预算分配(decode-maximal:先 decode 各 1,再填 prefill chunk) | `v1/core/sched/scheduler.py` L496-567 |
| `nanovllm/engine/offload_harness.py` | 加 `_prepare_mixed`;`_step` ON 时走它 | `gpu_model_runner._prepare_inputs` L2019-2139 |
| `nanovllm/utils/context.py` | context 加统一字段(cu_seqlens_q + cache_seqlens + block_tables 同时带) | forward_context.attn_metadata |
| `nanovllm/layers/attention.py` | ON 时一条统一 `flash_attn_varlen_func(..., block_table=...)` | `v1/attention/backends/flash_attn.py` 统一 varlen 调用 |
| `nanovllm/engine/expert_offload.py` | 混合步的 phase-aware/预取策略(见 §6,初版从简) | — |

---

## 2. Scheduler(`engine/scheduler.py`)

现状:`schedule()` 里 prefill 循环后 `if scheduled_seqs: return scheduled_seqs, True`(**互斥**);且已支持**单个长 prompt 分块**(L42 "only allow chunked prefill for the first seq"),但**不掺 decode**。

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    if not self.chunked_prefill:
        return self._schedule_exclusive()      # ← 原样搬现有 schedule() 全部逻辑,行为不变

    # ---- chunked_prefill=True: decode-maximal 统一预算 ----
    scheduled, num_batched = [], 0
    budget = self.max_num_batched_tokens
    # (a) 先排 running(decode 各 1 token;正在 prefill 的续块也在 running)
    for seq in list(self.running):
        if num_batched >= budget or len(scheduled) >= self.max_num_seqs: break
        need = seq.num_tokens - seq.num_cached_tokens        # decode 已追平 prompt -> 1;续块 prefill -> 剩余
        n = min(need or 1, budget - num_batched)
        if self.long_prefill_token_threshold:
            n = min(n, self.long_prefill_token_threshold)
        if not self.block_manager.can_append(seq): <preempt 逻辑同现有>
        seq.num_scheduled_tokens = n; num_batched += n; scheduled.append(seq)
    # (b) 再用剩余预算排 waiting(新 prefill 的首块,可被 budget 切块)
    while self.waiting and num_batched < budget and len(scheduled) < self.max_num_seqs:
        seq = self.waiting[0]
        n = min(seq.num_tokens - seq.num_cached_tokens, budget - num_batched)
        if self.long_prefill_token_threshold: n = min(n, self.long_prefill_token_threshold)
        <allocate blocks>; seq.num_scheduled_tokens = n; num_batched += n
        if seq.num_cached_tokens + n == seq.num_tokens: <waiting->running>
        scheduled.append(seq)
    return scheduled, False   # is_prefill 语义在 ON 下作废,统一走 _prepare_mixed
```

要点:
- **关闭时**:`_schedule_exclusive()` = 把现有 `schedule()` 原封不动挪进去,返回 `(seqs, is_prefill)`,**完全不变**。
- **开启时**:decode-maximal(对应 vLLM 先排 running L524、`num_new_tokens=min(...,budget)` L565)。
- `Sequence` 已有 `num_scheduled_tokens` / `num_cached_tokens`,复用。
- `postprocess`(L81-93)需支持混合:每 seq 按 `num_scheduled_tokens` 累加 `num_cached_tokens`;prefill 未完成的**不 append token、继续 running**;prefill 刚完成的 append 首 token;decode 的 append 下一 token。加一个 `is_prefill_done(seq)` 判据即可,不改 OFF 路径。

---

## 3. Input prep(`offload_harness.py`)

新增 `_prepare_mixed(seqs)`(ON 时 `_step` 调它;OFF 时仍走 `_prepare_prefill`/`_prepare_decode` 不变):

```python
def _prepare_mixed(self, seqs):
    input_ids, positions, slot_mapping = [], [], []
    cu_q, cu_k = [0], [0]; max_q = max_k = 0
    for seq in seqs:
        n = seq.num_scheduled_tokens                 # chunk(prefill) 或 1(decode)
        c = seq.num_cached_tokens                     # 已算 token 数
        input_ids.extend(seq[c:c+n]); positions.extend(range(c, c+n))
        cu_q.append(cu_q[-1] + n)                      # query 段(prefill=chunk, decode=1)
        cu_k.append(cu_k[-1] + c + n)                  # 该 seq 的总 KV 长(cached+new)
        max_q = max(max_q, n); max_k = max(max_k, c + n)
        for i in range(c, c+n):                        # 新 token 写入的 KV slot
            slot_mapping.append(seq.block_table[i // bs] * bs + i % bs)
    block_tables = self._block_tables(seqs)            # 所有 seq 的 paged KV
    set_context(mixed=True, cu_seqlens_q=..., cu_seqlens_k=..., max_q, max_k,
                slot_mapping=..., block_tables=block_tables)
    return cuda(input_ids), cuda(positions)
```

对应 vLLM `_prepare_inputs`:`req_indices=np.repeat(...,num_scheduled_tokens)`(拍平)、`cu_num_tokens=cumsum`(=`cu_seqlens_q`)。**这套统一表示同时覆盖 pure-decode(全 n=1)、pure-prefill(全 chunk)、mixed** → ON 时一律走 `_prepare_mixed`。

---

## 4. Context(`utils/context.py`)

`set_context` 加一个 `mixed: bool = False` 标志 + 保证 `cu_seqlens_q/k`、`block_tables`、`slot_mapping` 能**同时**携带(现在 prefill 分支带 cu_seqlens,decode 分支带 block_tables/context_lens,是分开的)。OFF 时 `is_prefill` 语义与字段完全不变。

---

## 5. Attention(`layers/attention.py`)—— 关键且最小

```python
def forward(self, q, k, v):
    ctx = get_context()
    if self.k_cache.numel(): store_kvcache(k, v, self.k_cache, self.v_cache, ctx.slot_mapping)
    if getattr(ctx, "mixed", False):
        # 统一 varlen + paged:decode seq 就是 cu_seqlens_q 里长度=1 的段
        o = flash_attn_varlen_func(q, self.k_cache, self.v_cache,
                max_seqlen_q=ctx.max_seqlen_q, cu_seqlens_q=ctx.cu_seqlens_q,
                max_seqlen_k=ctx.max_seqlen_k, cu_seqlens_k=ctx.cu_seqlens_k,
                softmax_scale=self.scale, causal=True, block_table=ctx.block_tables)
    elif ctx.is_prefill:
        o = flash_attn_varlen_func(...)      # ← 原样,不变
    else:
        o = flash_attn_with_kvcache(...)     # ← 原样,不变
    return o
```

- 混合分支和现有 prefill 的 prefix-cache 分支(L68-71)**用的是同一个原语** `flash_attn_varlen_func(..., block_table=...)`,只是 `cu_seqlens_q` 里混了长度=1 的 decode 段。
- **`causal=True` 天然正确**:flash-attn 的 causal mask 是 bottom-right 对齐(query i 看到 KV 到 `seqlen_k - seqlen_q + i`),所以 prefill chunk(query 段对齐到 KV 末尾、看到所有 cached+causal)和 decode(1 query 看全 KV)都对。这正是 vLLM chunked prefill 的做法。
- **OFF 两条分支一字不改** → 关闭时逐字节等价。

---

## 6. OffloadedExperts / phase-aware(`expert_offload.py`)—— 初版从简,难点标注为后续

- **计算正确性无需改**:MoE 对所有 token 统一路由取数(`forward` 不关心 token 是 prefill 还是 decode)。混合 batch 直接能算对。
- **phase-aware policy / full_layer 预取**在混合步的处理(**本规划只做到"能跑对",不做优化**):
  - 初版:混合步用**单一 policy**(建议 `ALL_LAYER_TOPK`),**关闭 full_layer 预取**(预取整层会冲掉 decode 常驻专家);
  - `is_prefill` 现在被 `OffloadedExperts.forward` 用来选 policy/预取(L551-555)——ON 时改成读 `ctx.mixed`,mixed 步走上面的初版策略。
- **⚠️ 真正的研究点(不在本规划内,= Pillar 2 核心)**:混合步里 **prefill token 要 LAYER_STREAMING 全层、decode token 要 ALL_LAYER_TOPK 常驻,共用一个 expert 池** → 这就是 `design_three_way.md` 的三路划分要解的"共存"问题。**chunked prefill 是它的前置条件,本规划先把前置条件建好。**

---

## 7. `_step` / logits(`offload_harness.py`)

```python
def _step(self):
    seqs, is_prefill = self.scheduler.schedule()
    if self.chunked_prefill:
        input_ids, positions = self._prepare_mixed(seqs)
    else:
        input_ids, positions = self._prepare_prefill(seqs) if is_prefill else self._prepare_decode(seqs)
    hidden = self.model(input_ids, positions)
    if self.chunked_prefill:
        hidden = hidden[self._logits_rows(seqs)]   # 只取"本步要出 token"的位置:
        #   prefill 未完成的 seq -> 不取;prefill 完成的 -> 其 chunk 末位;decode -> 其单 token 位
    elif is_prefill:
        hidden = hidden[ctx.cu_seqlens_q[1:] - 1]   # ← 原样
    logits = self.model.compute_logits(hidden)
    ...
```

对应 vLLM 的 `logits_indices`(runner 里挑出该步产 token 的行)。

---

## 8. 旋钮落地 + 验证

- **旋钮**:`OffloadHarness(..., chunked_prefill=False, long_prefill_token_threshold=0)`;传给 `_Cfg`/`Scheduler`。默认 False。
- **OFF 回归**:开关关闭时,固定负载下 logits 与改动前**逐位一致**(所有 ON 逻辑都在 `if chunked_prefill/mixed` 后面,OFF 路径未触碰)。
- **ON 正确性**:混合负载下,ON 的每 seq 输出 token 序列与 OFF(串行等价)对齐(用 logits cos,token 级会有浮点重排,见 `prefill_streaming.md` §5.2 的方法)。
- **ON 收益**:构造 prefill+decode 并发负载,量 decode 的 ITL / TTFT——验证 decode 不再被 prefill 整步饿死。

---

## 9. 工作量与顺序

1. scheduler 加旋钮 + `_schedule_exclusive`(挪现有) + decode-maximal 分支(**中**);
2. context 统一字段 + `_prepare_mixed`(**中**);
3. attention 加 mixed 分支(**小**,原语已有);
4. `_step`/logits/postprocess 混合处理(**中**);
5. OFF 回归 + ON 正确性验证(**小**);
6. (后续,Pillar 2)混合步的 P/D 专家缓存共存 = 三路划分(**大,研究**)。

**§1-5 是把"chunked prefill 能力"建起来(可开关、OFF 等价);§6 是 offload 语境下的真正贡献,建立在 §1-5 之上。**
