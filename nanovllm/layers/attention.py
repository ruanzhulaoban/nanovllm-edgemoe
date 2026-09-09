import torch
from torch import nn
import triton
import triton.language as tl

from nanovllm.utils.context import get_context

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    block_stride,      # element stride of the num_blocks dim = k_cache.stride(0) (LAYOUT-AGNOSTIC)
    block_size,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    # slot = block_id*block_size + pos; the block's start is block_id*block_stride (NOT block_id*block_size*D)
    # so this works for BOTH the contiguous ([nb,bs,H,hd], stride0=bs*D) and the block-contiguous
    # ([nb,2,L,bs,H,hd] view, stride0=2*L*bs*D) layouts. int64 avoids overflow at large block_stride.
    block_id = (slot // block_size).to(tl.int64)
    pos = slot % block_size
    cache_offsets = block_id * block_stride + pos * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    block_size = k_cache.shape[1]
    block_stride = k_cache.stride(0)            # num_blocks-dim element stride (contig: bs*D; block-contig: 2*L*bs*D)
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D      # per-(block,pos) [H,hd] contiguous
    assert v_cache.stride(0) == block_stride and slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache,
                               slot_mapping, block_stride, block_size, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        from nanovllm.engine.expert_offload import get_active_runtime   # lazy: avoid import cycle
        _rt = get_active_runtime()
        _seg = _rt.seg_start() if _rt is not None else None             # time the whole Attention (store+flash)
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.mixed:
            # chunked prefill: ONE varlen+paged call for the whole mixed batch.  Prefill chunks are
            # long cu_seqlens_q spans, decode tokens are length-1 spans; both read all their KV from
            # the paged cache (cu_seqlens_k spans cached+new).  causal=True is bottom-right aligned, so
            # a chunk's queries see all prior cached KV + causal within the chunk, and a decode's 1
            # query sees its whole KV -- exactly the exclusive prefill/decode semantics, unified.
            o = flash_attn_varlen_func(q, k_cache, v_cache,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        elif context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            cpu_rows = context.cpu_rows
            if cpu_rows:
                o = self._forward_decode_split(q, k, v, k_cache, v_cache, context, _rt)
            else:
                o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens, block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
        if _rt is not None:
            _rt.seg_end("attention", _seg)
        return o

    def _forward_decode_split(self, q, k, v, k_cache, v_cache, context, runtime):
        """Decode with a CPU lane: GPU rows via flash_attn on the paged cache; CPU rows (their
        KV lives in host stores) via CPULaneManager (append new k/v, AMX attention, H2D back).
        context.block_tables/context_lens cover ONLY the GPU rows in this mode."""
        cpu_rows = context.cpu_rows
        lane = getattr(runtime, "cpu_lane", None)
        assert lane is not None, "cpu_rows set but runtime has no cpu_lane manager"
        B = q.shape[0]
        cpu_set = set(cpu_rows)
        gpu_rows = [i for i in range(B) if i not in cpu_set]
        o = torch.empty(B, 1, self.num_heads, self.head_dim, dtype=q.dtype, device=q.device)
        if gpu_rows:
            gi = torch.tensor(gpu_rows, dtype=torch.long, device=q.device)
            o[gi] = flash_attn_with_kvcache(q[gi].unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens,
                                            block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
        ci = torch.tensor(cpu_rows, dtype=torch.long, device=q.device)
        _seg_cpu = runtime.seg_start() if runtime is not None else None  # CPU 行 attention(GPU 空等)
        o[ci] = lane.attend_rows(q[ci], k[ci], v[ci], context.cpu_seq_ids,
                                 getattr(self, "layer_id", -1)).unsqueeze(1)
        if runtime is not None:
            runtime.seg_end("cpu_attention", _seg_cpu)
        return o
