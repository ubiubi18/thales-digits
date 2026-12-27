"""Nonlinear readout controls trained on frozen 98-byte states."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from targets import data,binary,SEEDS,SETS
from fit import features,POWERS,BITS,regroup,quant_head
from ordered import LOCAL

HIDDEN=192
NONLINEAR=('Zero','Ordered','OrderedPair','OrderedBits','OrderedD4Mix','Cross','Split','SplitPair','SplitBits',*LOCAL)

def forward(raw,params,kind):
    states=raw.copy()
    book=params['book']
    x=torch.from_numpy(book[states].reshape(len(states),-1)).float()
    for layer in range(1,33):
        ids,w,g,b,t=[params[f'{k}{layer}'] for k in ('ids','w','g','b','map')]
        if kind.startswith('Cross') and layer>1:
            a,r=int(prev[-1]),int(ids[0])
            mask=(states[:,a]^states[:,r])&12
            states[:,a]^=mask
            states[:,r]^=mask
            x.view(len(x),196,-1)[:,[a,r]]=torch.from_numpy(book[states[:,[a,r]]]).float()
        score=(x@torch.from_numpy(w).float().T).long()*torch.from_numpy(g)+torch.from_numpy(b)
        bins=((score+524288)>>20).clamp(0,15).byte().numpy()
        old=states[:,ids]
        if kind.endswith('Mix'):old=regroup(old)
        new=t[np.arange(len(ids)),bins,old]
        states[:,ids]=new
        x.view(len(states),196,-1)[:,ids.astype('i4')]=torch.from_numpy(book[new]).float()
        prev=ids
    assert np.array_equal(states[55000:55128],params['probe32'])
    return states

def fit(x,y,soft,seed,device):
    torch.manual_seed(seed)
    head=torch.nn.Sequential(torch.nn.Linear(784,HIDDEN),torch.nn.ReLU(),torch.nn.Linear(HIDDEN,10)).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15,eta_min=.0003)
    gen=torch.Generator().manual_seed(seed)
    best=float('inf')
    for ep in range(15):
        order=torch.randperm(55000,generator=gen).to(device)
        for ii in order.split(1024):
            pred=head(x.index_select(0,ii))
            loss=F.cross_entropy(pred,y.index_select(0,ii))
            kl=-(soft.index_select(0,ii)*F.log_softmax(pred/2,1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            (loss+kl).backward()
            opt.step()
        sch.step()
        with torch.no_grad():
            metric=F.cross_entropy(head(x[55000:]),y[55000:]).item()
            if metric<best:
                best=metric
                save=[p.detach().cpu().clone() for p in head.parameters()]
    w,b,v,c=save
    sh=torch.quantile(F.linear(x[:4096].cpu(),w,b).relu(),.9999)/255
    s=w.abs().amax(1).clamp_min(1.e-7)/127
    q=(w/s[:,None]).round().clamp(-127,127).to(torch.int8)
    gain=(s.double()/sh*(1<<20)).round()
    bias=(b.double()/sh*(1<<20)).round()
    assert max(gain.abs().max(),bias.abs().max())<2**31
    # Center unsigned activation codes for the signed dot product.
    hw,hg,hb=quant_head(v*sh,c)
    hb=hb.astype('i8')+128*hg.astype('i8')*hw.sum(1)
    assert np.max(abs(hb))<2**31
    return dict(vw=q.numpy(),vg=gain.int().numpy(),vb=bias.int().numpy(),ow=hw,og=hg,
                ob=hb.astype('i4'),validation=best)

def main(work,device):
    torch.set_num_threads(3)
    job=work/'v2'
    t0=time.perf_counter()
    for seed in SEEDS:
        for name in SETS:
            raw,lab=data(work/'data',name)
            bits=binary(raw,28)
            states=bits.byte().numpy().reshape(len(bits),196,4)@POWERS
            with np.load(job/'targets'/f'{name}-{seed}.npz') as teacher:
                _,logits=features(bits,teacher)
            labels=lab.to(device)
            soft=F.softmax(logits/2,1).to(device)
            for k in NONLINEAR:
                ident=f'{name}-{seed}-{k}'
                if (job/'fits'/(ident+'MLP.npz')).exists():continue
                with np.load(job/'fits'/(ident+'.npz')) as file:
                    current=states if k=='Zero' else forward(states,file,k)
                x=torch.from_numpy(BITS[current].reshape(len(bits),-1)).float().to(device)
                save=fit(x,labels,soft,seed,device)
                np.savez(job/'fits'/(ident+'MLP.npz'),**save)
                print(f'{time.perf_counter()-t0:.1f}s {ident} {save["validation"]:.5f}',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'mps')
