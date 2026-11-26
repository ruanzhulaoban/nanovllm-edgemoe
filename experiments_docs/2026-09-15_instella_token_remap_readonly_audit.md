# Instella seed-0：token 取模与暖机口径只读审计

## 已核实的取模差异

本审计依据当前 pool manifest 保存的文件名和行号，重新编码**既定前 48 条记录**，没有重新采样、改变顺序或修改池。全部原始 Qwen token 对 128896 取模后，与当前池逐 token 一致。此次仅运行 CPU tokenizer，没有访问 GPU 或改变正在执行的扫描。

| 项目 | 数量 |
|---|---:|
| 前 48 条原始 Qwen tokens | 575004 |
| 原 token ID ≥ 128000 | 307 |
| 原 token ID ≥ 128896 | 302 |
| 原 token ID 位于 [128000, 128896) | 5 |
| `% 128000` 与 `% 128896` 的不同 token 数 | 307 |
| 两种取模的差异比例 | 0.05339093293264046% |
| 包含差异的请求数 | 23 / 48 |

实读 Instella `tokenizer.json`：不包含 added tokens 的大小为 **128000**，包含 added tokens 的大小为 **128815**；模型配置及 embedding/lm_head 大小为 **128896**。因此“tokenizer 词表大小”也需说明是否包含 added tokens。

原始逐请求计数见 [token_remap_readonly_audit.json](artifacts/2026-09-15_instella_seed0_repro/token_remap_readonly_audit.json)。核验的池 SHA256 为 `33ff806ee1fffd188b74244fe419f7bd9e4633fcbc55db73296eaed582873a8c`。

## 历史证据与边界

- 对全部可见 git revision 搜索 `128000|128896|取模|longctx_is_pool`，相关证据只存在于 `26f2cfd`。
- `docs/small_model_sweeps.md` §7 仅记载“deepseek/instella 池 token id 取模各自词表”，没有精确除数。
- 同提交 `nanovllm/models/instella_moe.py` 文件说明明确写 `vocab 128896`，实现直接读取模型 config 的 `vocab_size` 建立 embedding 和 lm_head。这支持当前模型配置口径，但**不证明历史池生成器采用 128896**。
- 未找到历史池生成器、原池 hash 或使用 128000 的已提交构建代码。不能判定旧表实际使用 128000、128815 还是 128896。

307 处输入差异可能改变上下文表示与后续 argmax 输出；不能从 0.0534% 的输入差异比例推导整段路由/hit 的变化大小，也不能据此把 cap2 的 hit 或耗时偏差归因于取模。

## 暖机与 cache 操作

代码证据：

- 当前 runner 与 `bench_cap_lane_sweep.py` 的暖机请求形状相同：首 prompt 的前 256 tokens，生成 4 tokens。
- `bench_serving.py` 则使用 4 个完整 prompt，生成 6 tokens，而且初始暖机与 `run_one` 中各暖一次；历史旧表没有保留原始命令，无法确认来自哪一方案。
- `apply_config(topk)` 设置 policy 相关开关和 quota，**不清空 expert cache**。cap2 的 quota 在暖机前后均为 2，不存在这一 cap 的 quota 变化。
- `clear_prefix_cache` 仅清除 KV prefix hash，不清除专家驻留。
- `ExpertCacheManager.reset_stats()` 只重置统计，保留专家驻留；真正清空驻留的方法是 `flush()`。这些基准路径没有调用 `flush()`。
- `run_batch` 每次重置 `runtime.needed_total`、`runtime.hit_total` 及 swap/store 统计；decode hit 由正式运行的 raw step 差分重新核算。因此**暖机命中计数没有被直接算进整段 decode hit**。

暖机可能改变正式运行开始时的专家驻留与 LRU 顺序。不能只凭代码排除其间接影响：`OffloadedExperts.forward` 先计算 hits 再计算 misses，并逐专家向 BF16 输出执行 `index_add_`，初始驻留变化可能改变加法顺序，进而产生数值差异；是否实际改变 argmax、后续路由，以及对整段 hit 的影响幅度，需要专门对照才能确认。

结论：已排除“暖机命中统计直接泄漏进正式 hit”这一解释；取模和暖机初始状态仍是未确认的内容/执行口径因素，现有证据不足以解释或修正整段 hit 偏差。本审计未改变正在执行的 9 个点。
