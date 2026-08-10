"""Experiment harness for pure-GPU MoE offload serving on nano-vllm.

Reuses nano-vllm's OWN scheduling and attention verbatim -- vanilla `Scheduler` (iteration-level
admission + preemption), `BlockManager` (paged KV blocks), and `Attention` (flash paged KV) -- and
only adds the two research knobs plus expert streaming on top:

  * cap  (gpu_cache_experts)   -- how many experts stay resident on the GPU per layer.  A larger
                                  cap uses more HBM for the expert cache, leaving less for KV.
  * gpu_memory_utilization     -- total HBM budget shared by weights + expert cache + KV.  Fixing
                                  this and sweeping cap gives the iso-HBM expert-cache<->KV trade-off
                                  for free: bigger cap -> less KV -> fewer concurrent seqs.
  * kv_mem_gib (optional)      -- pin the KV pool to an exact GiB instead of "whatever is left",
                                  for controlled experiments.

The KV cache tensor + slot_mapping/context wiring live here (nano-vllm keeps them in ModelRunner,
which is hardcoded to the dense model); the scheduling and attention code paths are unchanged.
"""
import time

import torch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.qwen3_moe_loader import load_qwen3_moe
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, reset_context


class _Cfg:
    """Minimal config for vanilla Scheduler (mirrors the fields it reads on nanovllm.config.Config)."""

    def __init__(self, max_num_seqs, max_num_batched_tokens, block_size, num_kvcache_blocks, eos):
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.kvcache_block_size = block_size
        self.num_kvcache_blocks = num_kvcache_blocks
        self.eos = eos


class OffloadHarness:
    """Loads Qwen3-MoE with expert offload and drives batches through vanilla scheduling."""

    def __init__(self, model_path, *, gpu_cache_experts=32, gpu_memory_utilization=0.9,
                 kv_mem_gib=None, block_size=256, max_num_seqs=512, max_num_batched_tokens=32768,
                 cpu_mem_limit_gib=None, disk_latency_ms=0.0, device="cuda", dtype=torch.bfloat16):
        self.device = device
        self.block_size = block_size
        self.model, self.runtime, self.store, self.cache = load_qwen3_moe(
            model_path, device=device, dtype=dtype, gpu_cache_experts=gpu_cache_experts,
            cpu_mem_limit_gib=cpu_mem_limit_gib, disk_latency_ms=disk_latency_ms)
        self.model.eval()
        self.cfg = self.model.cfg
        self.dtype = dtype
        self.sampler = Sampler()

        num_blocks = self._num_kv_blocks(gpu_memory_utilization, kv_mem_gib)
        self._alloc_kv_cache(num_blocks)
        self.num_kvcache_blocks = num_blocks
        Sequence.block_size = block_size
        # vanilla Scheduler builds its own BlockManager from config.num_kvcache_blocks
        self.scheduler = Scheduler(
            _Cfg(max_num_seqs, max_num_batched_tokens, block_size, num_blocks, eos=-1))
        print(f"[harness] cap={gpu_cache_experts} experts/layer, KV pool={num_blocks} blocks "
              f"({num_blocks * self._kv_block_bytes() / (1 << 30):.1f} GiB)", flush=True)

    # -- KV cache sizing + allocation --------------------------------------
    def _kv_block_bytes(self):
        c = self.cfg
        return (2 * c["num_hidden_layers"] * self.block_size
                * c["num_key_value_heads"] * c["head_dim"] * self.dtype.itemsize)

    def _num_kv_blocks(self, gpu_mem_util, kv_mem_gib):
        """KV block count: from an explicit kv_mem_gib, else from whatever HBM is left after weights
        and the expert cache (measured live, exactly like nano-vllm's ModelRunner)."""
        block_bytes = self._kv_block_bytes()
        if kv_mem_gib is not None:
            return max(1, int(kv_mem_gib * (1 << 30)) // block_bytes)
        free, total = torch.cuda.mem_get_info()
        used = total - free                       # weights + expert cache already resident
        budget = int(total * gpu_mem_util) - used
        assert budget > 0, "no HBM left for KV; lower gpu_cache_experts or gpu_memory_utilization"
        return budget // block_bytes

    def _alloc_kv_cache(self, num_blocks):
        c = self.cfg
        self.kv_cache = torch.empty(2, c["num_hidden_layers"], num_blocks, self.block_size,
                                    c["num_key_value_heads"], c["head_dim"],
                                    dtype=self.dtype, device=self.device)
        layer_id = 0
        for m in self.model.modules():
            if hasattr(m, "k_cache") and hasattr(m, "v_cache"):
                m.k_cache = self.kv_cache[0, layer_id]
                m.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        assert layer_id == c["num_hidden_layers"], f"wired {layer_id} kv layers, expected {c['num_hidden_layers']}"

    # -- per-step tensor prep (mirrors ModelRunner.prepare_{prefill,decode}) ---
    def _prepare_prefill(self, seqs):
        input_ids, positions = [], []
        cu_q, cu_k = [0], [0]
        max_q = max_k = 0
        slot_mapping = []
        for seq in seqs:
            n = seq.num_scheduled_tokens
            input_ids.extend(seq[seq.num_cached_tokens:seq.num_cached_tokens + n])
            positions.extend(range(seq.num_cached_tokens, seq.num_cached_tokens + n))
            cu_q.append(cu_q[-1] + n)
            cu_k.append(cu_k[-1] + seq.num_cached_tokens + n)
            max_q, max_k = max(max_q, n), max(max_k, seq.num_cached_tokens + n)
            for i in range(seq.num_cached_tokens, seq.num_cached_tokens + n):
                slot_mapping.append(seq.block_table[i // self.block_size] * self.block_size
                                    + i % self.block_size)
        set_context(True,
                    self._cuda(cu_q, torch.int32), self._cuda(cu_k, torch.int32), max_q, max_k,
                    self._cuda(slot_mapping, torch.int32), None, None)
        return self._cuda(input_ids, torch.int64), self._cuda(positions, torch.int64)

    def _prepare_decode(self, seqs):
        input_ids, positions, slot_mapping, context_lens = [], [], [], []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        block_tables = self._block_tables(seqs)
        set_context(False, slot_mapping=self._cuda(slot_mapping, torch.int32),
                    context_lens=self._cuda(context_lens, torch.int32), block_tables=block_tables)
        return self._cuda(input_ids, torch.int64), self._cuda(positions, torch.int64)

    def _block_tables(self, seqs):
        max_len = max(len(seq.block_table) for seq in seqs)
        rows = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        return self._cuda(rows, torch.int32)

    def _cuda(self, data, dtype):
        return torch.tensor(data, dtype=dtype, pin_memory=True).to(self.device, non_blocking=True)

    # -- one engine step ---------------------------------------------------
    @torch.inference_mode()
    def _step(self):
        seqs, is_prefill = self.scheduler.schedule()
        input_ids, positions = (self._prepare_prefill(seqs) if is_prefill
                                else self._prepare_decode(seqs))
        logits = self.model.compute_logits(self.model(input_ids, positions))
        token_ids = logits.argmax(dim=-1).tolist()
        reset_context()
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        return seqs, is_prefill

    # -- load sampling ------------------------------------------------------
    def _sample_load(self, max_tokens):
        """Snapshot of KV-cache pressure right now:
          kv_util     = blocks currently in use / total blocks   (always <= 1)
          demand_util = blocks ALL live requests (running + waiting) would need if batched together
                        / total blocks, using each request's FULL prompt+gen budget (can exceed 1).
        The gap between the two is the backlog the scheduler is waving/queuing."""
        bm = self.scheduler.block_manager
        total = len(bm.blocks)
        kv_util = len(bm.used_block_ids) / total
        need = 0
        for seq in list(self.scheduler.running) + list(self.scheduler.waiting):
            need += -(-(seq.num_prompt_tokens + max_tokens) // self.block_size)  # ceil(full budget)
        return kv_util, need / total

    # -- run a batch, return per-request timings + system throughput -------
    def run_batch(self, prompts, max_tokens, measure_coverage=False, sample_interval=1.0,
                  rate=None, seed=0):
        """Submit prompts and drive to completion, returning timings + a load timeseries.

        `rate` (requests/s) makes arrivals a Poisson process (exponential inter-arrival times); a
        request is admitted to the scheduler only once its arrival time is reached, so the load
        (demand vs KV utilization) rises and falls like a real online serving stream.  rate=None
        keeps the offline burst mode (all requests at t=0).  TTFT is measured from each request's
        OWN arrival time.  Phase throughput is system-level (decode tokens / decode-step wall time).
        """
        import random
        from nanovllm.sampling_params import SamplingParams
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        first_tok, finish, submit, completions = {}, {}, {}, {}
        self.cache.swap_ins = 0
        self.store.reset_stats()
        cov = self.runtime.coverage = [] if measure_coverage else None
        prefill_s = decode_s = 0.0
        decode_tokens = 0
        load = {"t": [], "kv_util": [], "demand_util": []}   # load timeseries (sampled by wall time)

        # arrival schedule (relative to t0): 0 for every request in burst mode, else Poisson.
        rng = random.Random(seed)
        arrivals, clock = [], 0.0
        for _ in prompts:
            arrivals.append(clock)
            if rate:
                clock += rng.expovariate(rate)          # exponential inter-arrival (Poisson process)
        pending = list(zip(arrivals, prompts))          # (arrival_time, prompt) queue, in order

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        def admit_due(now):                             # add every request whose arrival has passed
            while pending and pending[0][0] <= now - t0:
                _, ids = pending.pop(0)
                seq = Sequence(list(ids), params)
                submit[seq.seq_id] = now
                self.scheduler.add(seq)

        admit_due(t0)                                   # t=0 arrivals (all of them in burst mode)
        next_sample = t0
        while pending or not self.scheduler.is_finished():
            if pending and self.scheduler.is_finished():
                time.sleep(max(0.0, pending[0][0] - (time.perf_counter() - t0)))  # idle until next arrival
                admit_due(time.perf_counter())
                continue
            t_step = time.perf_counter()
            seqs, is_prefill = self._step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            if is_prefill:
                prefill_s += now - t_step
            else:
                decode_s += now - t_step
                decode_tokens += len(seqs)             # one token per seq per decode step
            for seq in seqs:
                if not is_prefill and seq.seq_id not in first_tok:
                    first_tok[seq.seq_id] = now
                if seq.is_finished:
                    finish[seq.seq_id] = now
                    completions[seq.seq_id] = list(seq.completion_token_ids)
            admit_due(now)                             # bring in any newly-arrived requests
            if now >= next_sample:                     # sample load ~every sample_interval seconds
                kv_util, demand_util = self._sample_load(max_tokens)
                load["t"].append(now - t0)
                load["kv_util"].append(kv_util)
                load["demand_util"].append(demand_util)
                next_sample = now + sample_interval

        self.runtime.coverage = None
        ttft = {s: first_tok[s] - submit[s] for s in first_tok}
        makespan = max(finish.values()) - t0 if finish else 0.0
        return {
            "ttft": ttft, "completions": completions,
            "prefill_s": prefill_s, "decode_s": decode_s,
            "decode_tp": decode_tokens / decode_s if decode_s > 0 else 0.0,   # decode-phase tokens/s
            "e2e_tp": decode_tokens / makespan if makespan > 0 else 0.0,      # end-to-end tokens/s
            "swaps": self.cache.swap_ins, "disk_misses": self.store.disk_misses,
            "makespan": makespan,
            "num_blocks": self.num_kvcache_blocks,
            "coverage": (sum(cov) / len(cov)) if cov else None,
            "load": load,
        }
