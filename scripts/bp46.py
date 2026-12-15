import time, json, hashlib, os, sys
from pathlib import Path
import torch as t
import numpy as np
import triton
import triton.language as tl
from ex0_tree_codebook import decode_tree

@triton.jit
def unpack(src, lut, dst, N:tl.constexpr, B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    ids=tl.full((B,),0,tl.int32)
    for p in tl.static_range(6):
        byte=tl.load(src+p*(N//8)+j//8).to(tl.int32)
        ids=ids*2+((byte>>(7-j%8))&1)
    tl.store(dst+j,tl.load(lut+(j//131072)*64+ids))

def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x))
    tmp.replace(f)

def bench(layer,e):
    files=[Path('../ex0.2-2/tree_cache_density')/f'{layer}_{e}_{i}.npz' for i in range(3)]
    h=hashlib.sha256(Path(__file__).read_bytes()+Path(decode_tree.__code__.co_filename).read_bytes())
    for f in files:h.update(f.read_bytes())
    key=h.hexdigest()
    withs=[np.load(f) for f in files]
    planes=np.stack([[z[f'arr_{i}'] for z in withs] for i in range(6)])
    tables=np.stack([z['arr_13'] for z in withs])
    # ex0 holds every depth's BF16 table alongside the initial prefix.
    host=t.from_numpy(planes).pin_memory()
    lookups=[t.from_numpy(np.stack([z[f'arr_{i}'] for z in withs])).view(t.bfloat16).cuda() for i in range(8,16)]
    lut=lookups[5]
    gpu=t.empty_like(host,device='cuda')
    gpu[:4].copy_(host[:4])
    N=planes.size*8//6
    assert N==3*2048*768
    out=t.empty(N,device='cuda',dtype=t.bfloat16)
    def decode():unpack[(N//1024,)](gpu,lut,out,N,1024)
    ref=np.concatenate([decode_tree(planes[:,i],[None]*5+[lut[i].float().cpu().numpy()],N//3,131072,6) for i in range(3)])
    for a in [4,0]:
        gpu[a:].zero_()
        gpu[a:].copy_(host[a:])
        decode()
        assert np.array_equal(out.float().cpu().numpy(),ref)
    g,u,d=out.chunk(3)
    g,u,d=g.view(768,2048),u.view(768,2048),d.view(2048,768)
    for n in [1,10,50,128]:
        path=Path(f'l{layer}_e{e}_n{n}.json')
        if path.exists() and json.loads(path.read_text())['key']==key:continue
        t.manual_seed(42+n)
        x=t.randn((n,2048),device='cuda',dtype=t.bfloat16)
        def run(a):
            events[0].record()
            dst[a].copy_(sources[a],non_blocking=True)
            events[1].record()
            decode()
            events[2].record()
            y=(t.nn.functional.silu(x@g.T)*(x@u.T))@d.T
            events[3].record()
            events[3].synchronize()
            return [events[i].elapsed_time(events[j]) for i,j in [(0,1),(1,2),(2,3),(0,3)]]
        sources={a:host[a:] for a in [0,4]}
        dst={a:gpu[a:] for a in [0,4]}
        events=[t.cuda.Event(enable_timing=True) for _ in range(4)]
        times={0:[],4:[]}
        for i in range(120):
            for a in ([0,4] if i%2 else [4,0]):
                values=run(a)
                if i>=20:times[a].append(values)
        save(path,dict(key=key,n=n,layer=layer,expert=e,bytes=[host.numel(),host[4:].numel()],verified=True,ms=times))
        print(path,flush=True)
for layer in [0,24,47]:
    for e in [0,1,2]:bench(layer,e)
for n in [1,10,50,128]:
    data=[json.loads(p.read_text()) for p in Path('.').glob(f'l*_e*_n{n}.json')]
    assert len(data)==9
    for a in ['0','4']:
        print(n,a,np.percentile(np.concatenate([r['ms'][a] for r in data]),[50,95],axis=0))

