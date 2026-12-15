"""Synthetic Qwen3-30B-A3B layout, no model checkpoint required."""
from types import SimpleNamespace
import torch
from nanovllm.engine.offload_engine import OffloadEngine
from nanovllm.engine.expert_cache import ExpertCacheManager

for mode, slots in [('dense',8),('compact',16),('incremental',32),('whole',32)]:
    e=OffloadEngine.__new__(OffloadEngine)
    e.device='cuda'
    e.dtype=torch.bfloat16
    e.cfg=dict(num_hidden_layers=48,num_key_value_heads=4,head_dim=128,hidden_size=2048,moe_intermediate_size=768)
    e.model=SimpleNamespace(modules=lambda:[SimpleNamespace(k_cache=None,v_cache=None) for _ in range(48)])
    e.block_size=256
    e.unified_total_cells=4
    e.num_slots=slots
    c=e.cache=ExpertCacheManager(slots,48,128,hidden=2048,moe_inter=768,dtype=e.dtype,device=e.device,store=object(),defer_pool=mode!='dense')
    assert c.backed == (mode=='dense')
    if mode!='dense':
        c.expert_payloads=SimpleNamespace(configure_compact=lambda:2356992,configure_rank_blocks=lambda:1178496)
        c.configure_compact(None if mode=='compact' else mode)
    assert e._alloc_shared_arena(0)==9
    a=e.allocator
    assert a.total_bytes==288*1024**2 and c.num_slots==slots and c.backed
    assert c._gate_up.untyped_storage().data_ptr()==e.kv_cache.untyped_storage().data_ptr()
    cell=a.kv_cell_list()[0]
    a.to_expert(cell)
    a.check_invariants()
    assert a.kv_blocks==6 and a.expert_slots==slots*2
    a.to_kv(cell)
    a.check_invariants()
    assert a.kv_blocks==9 and a.expert_slots==slots
    print(mode,'passed',flush=True)
