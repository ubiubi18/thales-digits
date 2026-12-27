"""Training-only order ablation. The number of layers and weights is fixed."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from targets import data,binary,SEEDS,SETS,WIDTH
from fit import codebook,table,regroup,features,regression,readout,POWERS,D4

VARIANTS={'Ordered':'Thales','OrderedMix':'ThalesMix','OrderedD4Mix':'D4Mix',
          'OrderedPair':'Pair','OrderedBits':'Binary','Cross':'Thales','CrossPair':'Pair'}
SPLIT={'Split':'Thales','SplitPair':'Pair','SplitBits':'Binary'}
VARIANTS.update(SPLIT)
LOCAL={'Local':'Thales','LocalPair':'Pair','LocalBits':'Binary'}
VARIANTS.update(LOCAL)

def split_table(old,bins):
    # Sort symbols into two balanced groups by foreground count. The top
    # output bit preserves coarse brightness. The remaining three bits carry
    # a conditional ranking of the eight members, with no original-bit bypass.
    symbols=np.arange(16)
    groups=np.argsort(np.bitwise_count(symbols),kind='stable').reshape(2,8)
    q=np.arange(16)//2
    near=np.argsort(abs(np.arange(8)[None,:]-q[:,None]),axis=1,kind='stable')
    counts=np.bincount(16*bins.astype('i4')+old,minlength=256).reshape(16,16)
    counts=counts+0.001*(counts.sum(0)+1)
    result=np.empty((16,16),'u1')
    for group,values in enumerate(groups):
        order=values[np.argsort(-counts[:,values],axis=1,kind='stable')]
        np.put_along_axis(result,order,near+8*group,axis=1)
    return result

def fit(job,name,seed,method,states,targets,labels,soft,device):
    kind=VARIANTS[method]
    book=codebook(kind,seed)
    x=torch.from_numpy(book[states].reshape(len(states),-1)).float()
    arrays={'book':book}
    pos=0
    freq=np.stack([np.bincount(col,minlength=16) for col in states[:55000].T])/55000
    entropy=-(freq*np.log2(freq.clip(min=1e-10))).sum(1)
    order=np.argsort(entropy+np.random.default_rng(seed).random(196)*1e-6)
    for layer,group in enumerate(np.array_split(order,32),1):
        ids=group.astype('u1')
        m=len(ids)
        if method.startswith('Cross') and layer>1:
            # One high-bit pair crosses the layer boundary before computing gates.
            a,b=int(last[-1]),int(ids[0])
            mask=(states[:,a]^states[:,b])&12
            states[:,a]^=mask
            states[:,b]^=mask
            x.view(len(x),196,-1)[:,[a,b]]=torch.from_numpy(book[states[:,[a,b]]]).float()
        bins,w,g,b=regression(x,targets[:,np.arange(pos,pos+m)%WIDTH],book.shape[1],ids)
        old=states[:,ids]
        if kind.endswith('Mix'):old=regroup(old)
        if method in LOCAL and layer>12:
            # Keep each remaining tile's foreground count. The learned score
            # chooses whether to reflect both rows about the vertical axis.
            reflection=D4[(np.arange(16)>=3).astype(int)]
            tables=np.repeat(reflection[None],m,axis=0)
        elif method in SPLIT:
            tables=np.stack([split_table(old[:55000,j],bins[:55000,j]) for j in range(m)])
        else:
            tables=np.stack([table(kind,old[:55000,j],bins[:55000,j]) for j in range(m)])
        new=tables[np.arange(m),bins,old]
        states[:,ids]=new
        x.view(len(x),196,-1)[:,ids.astype('i4')]=torch.from_numpy(book[new]).float()
        for k,a in [('ids',ids),('w',w),('g',g),('b',b),('map',tables)]:
            arrays[f'{k}{layer}']=a
        pos+=m
        last=ids
    (hw,hg,hb),metric=readout(states,labels,soft,seed,device)
    np.savez(job/f'{name}-{seed}-{method}.npz',**arrays,hw32=hw,hg32=hg,hb32=hb,
             val=[metric],probe32=states[55000:55128].copy())
    return metric

def main(work,device):
    torch.set_num_threads(3)
    job=work/'v2'/'fits'
    t0=time.perf_counter()
    for seed in SEEDS:
        for name in SETS:
            raw,lab=data(work/'data',name)
            bits=binary(raw,28)
            states=bits.byte().numpy().reshape(len(bits),196,4)@POWERS
            with np.load(work/'v2'/'targets'/f'{name}-{seed}.npz') as teacher:
                targets,logits=features(bits,teacher)
            labels=lab.to(device)
            soft=F.softmax(logits/2,1).to(device)
            for method in VARIANTS:
                if (job/f'{name}-{seed}-{method}.npz').exists():continue
                score=fit(job,name,seed,method,states.copy(),targets,labels,soft,device)
                print(f'{time.perf_counter()-t0:.1f}s {name} {seed} {method} {score:.5f}',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'mps')
