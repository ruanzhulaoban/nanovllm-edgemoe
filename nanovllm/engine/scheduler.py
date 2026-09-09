from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # chunked prefill toggle (default OFF -> exclusive prefill/decode steps, byte-equivalent to
        # the original scheduler).  ON -> decode-maximal: one step mixes decode (1 tok each) + a
        # prefill chunk, bounded by max_num_batched_tokens (and optional long_prefill_token_threshold).
        self.chunked_prefill = getattr(config, "chunked_prefill", False)
        self.long_prefill_token_threshold = getattr(config, "long_prefill_token_threshold", 0)
        # PHASE-SWITCH Part 2(a): fewer/larger prefill waves. When switch_p2 is on, a prefill wave only
        # STARTS once KV drains to <= switch_p2_low, then (p2_prefilling) fills until KV is full -> far
        # fewer decode<->prefill switches (each pays a streaming<->topk re-warm). Default OFF = unchanged.
        self.switch_p2 = False
        self.switch_p2_low = 0.5
        self.p2_prefilling = False
        # cyclic 流水线: engine 的相位控制器直接拥有 prefill<->decode 门。cyclic_on 时,
        # cyclic_prefill_allowed 完全决定本步能否 prefill(prefill 打满 KV 聚一个 wave -> decode)。
        self.cyclic_on = False
        self.cyclic_prefill_allowed = True

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool | None]:
        # OFF: exclusive prefill/decode steps (unchanged).  ON: one mixed step (is_prefill=None).
        if self.chunked_prefill:
            return self._schedule_chunked()
        return self._schedule_exclusive()

    def _schedule_chunked(self) -> tuple[list[Sequence], None]:
        """Decode-maximal chunked prefill: schedule every running (decoding) seq 1 token first, then
        fill the remaining token budget with a prefill chunk from the waiting queue.  Returns
        (mixed_seqs, None) -- is_prefill=None signals the runner to use the unified mixed path.

        Each seq's num_scheduled_tokens is set the same way as prefill (chunk) / decode (1); the mixed
        input prep + varlen attention then handle both uniformly (see docs/chunked_prefill_plan.md)."""
        scheduled: list[Sequence] = []
        num_batched = 0
        budget = self.max_num_batched_tokens
        threshold = self.long_prefill_token_threshold

        # (a) decode: every running seq gets 1 token (protect ITL), with preemption if KV is full.
        # Mirror the exclusive decode loop: pop-from-left, preempt-from-right, re-add via extendleft --
        # so preemption only ever evicts an UNPROCESSED seq, never one already scheduled this step.
        decode_scheduled: list[Sequence] = []
        while self.running and num_batched < budget and \
                len(decode_scheduled) < self.max_num_seqs:
            seq = self.running.popleft()
            while not seq.cpu_lane and not self.block_manager.can_append(seq):
                victim = self._pop_preemptible()
                if victim is not None:
                    self.preempt(victim)
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                if not seq.cpu_lane:
                    self.block_manager.may_append(seq)
                decode_scheduled.append(seq)
                num_batched += 1
        self.running.extendleft(reversed(decode_scheduled))
        scheduled.extend(decode_scheduled)

        # (b) prefill: fill the leftover budget with waiting seqs (first one may be chunked).
        while self.waiting and num_batched < budget and len(scheduled) < self.max_num_seqs:
            seq = self.waiting[0]
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            n = min(num_tokens, budget - num_batched)
            if threshold:
                n = min(n, threshold)
            if n <= 0:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = n
            num_batched += n
            if seq.num_cached_tokens + n == seq.num_tokens:      # prefill complete -> becomes a decoder
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                scheduled.append(seq)
            else:                                                # partial chunk: stays waiting[0], and we
                scheduled.append(seq)                            # stop (only one seq is chunked per step)
                break
        assert scheduled
        return scheduled, None

    def _schedule_exclusive(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # Part 2(a): gate the START of a prefill wave on KV having drained below switch_p2_low; once a
        # wave has begun keep filling (p2_prefilling) until KV is full.  This batches the frequent small
        # prefill injections (one per freed KV block) into a few large waves -> far fewer phase switches.
        allow_prefill = True
        if self.cyclic_on:
            allow_prefill = self.cyclic_prefill_allowed      # engine 相位控制器拥有此门(prefill 打满 KV)
        elif self.switch_p2 and self.waiting:
            used_frac = len(self.block_manager.used_block_ids) / max(1, len(self.block_manager.blocks))
            if not self.p2_prefilling and used_frac <= self.switch_p2_low:
                self.p2_prefilling = True                    # KV drained enough -> open a new wave
            allow_prefill = self.p2_prefilling

        # prefill
        while allow_prefill and self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True
        self.p2_prefilling = False       # nothing prefilled this step -> the wave (if any) is over

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # CPU-lane seqs hold no GPU KV: they never need can_append/may_append, and they are
            # never preemption victims (preempting them would free nothing).
            while not seq.cpu_lane and not self.block_manager.can_append(seq):
                victim = self._pop_preemptible()
                if victim is not None:
                    self.preempt(victim)
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                if not seq.cpu_lane:
                    self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _pop_preemptible(self) -> "Sequence | None":
        """Rightmost RUNNING seq that holds GPU KV (cpu_lane seqs are not preemptible)."""
        for cand in reversed(self.running):
            if not cand.cpu_lane:
                self.running.remove(cand)
                return cand
        return None

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool = None):
        for seq, token_id in zip(seqs, token_ids):
            if not seq.cpu_lane:                     # cpu-lane seqs have no GPU blocks to hash
                self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # Per-seq (works for exclusive AND mixed steps): a seq that has NOT finished prefill
            # (cached < total prompt) produces no token this step; equivalent to the old
            # `is_prefill and cached < total` because a decoding seq always has cached == total.
            if seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
