from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # chunked prefill: one step mixes prefill chunks (query span > 1) and decode tokens (span == 1).
    # When True, attention uses a single varlen+paged call driven by cu_seqlens_q/k + block_tables.
    mixed: bool = False
    # CPU lane (decode steps only): batch-row indices whose KV lives on CPU.  When non-empty,
    # block_tables/context_lens cover ONLY the GPU rows, and each CPU row's attention is computed
    # by the CPULaneManager (see nanovllm/cpu/lane.py) with its new k/v appended host-side.
    cpu_rows: list | None = None
    cpu_seq_ids: list | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None, mixed=False, cpu_rows=None, cpu_seq_ids=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables, mixed, cpu_rows, cpu_seq_ids)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
