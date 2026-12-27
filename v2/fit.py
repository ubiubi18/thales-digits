"""Fit sequential, discrete, conditional tile permutations by feature distillation."""
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from targets import SETS, SEEDS, WIDTH, GROUP, DEPTHS, data, binary

METHODS=('Thales','Pair','Binary','Random','Reflect','D4','D4Mix','Cycle','ThalesMix')
MASKS=np.arange(16)
BITS=((MASKS[:,None]>>np.arange(4))&1).astype('i1')
A,B,C,D=BITS.T
THALES=np.stack([2*A+2*B+C+D-3,A-B+2*C-2*D],1)
PAIR=np.stack([2*(A+2*B)-3,2*(C+2*D)-3],1)
POWERS=np.array([1,2,4,8],dtype='i1')

def codebook(kind,seed):
    if kind=='Binary':
        return (2*BITS-1).copy()
    if kind=='Pair':
        return PAIR.copy()
    if kind=='Random':
        return THALES[np.random.default_rng(seed+4242).permutation(16)].copy()
    return THALES.copy()

def symmetries():
    point={tuple(x):i for i,x in enumerate(THALES)}
    maps=[]
    for swap in [False,True]:
        for sx,sy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
            p=THALES[:,::-1] if swap else THALES
            maps.append([point[tuple(z)] for z in p*np.array([sx,sy])])
    maps=np.array(maps,'u1')
    assert len(np.unique(maps,axis=0))==8
    return maps

D4=symmetries()
CYCLE=(MASKS[:,None]+MASKS[None,:])%16

def table(kind,old,bins):
    # For each output bin, place the most likely old symbols at the nearest
    # free codes. This minimizes frequency-weighted squared displacement
    # from that bin. For a restricted group, enumerate its admissible actions.
    counts=np.bincount(16*bins.astype('i4')+old,minlength=256).reshape(16,16)
    counts=counts+0.001*(counts.sum(0)+1)
    if kind in ('D4','D4Mix','Reflect','Cycle'):
        choices=CYCLE if kind=='Cycle' else D4[:4] if kind=='Reflect' else D4
        err=((choices[None,:,:].astype(float)-MASKS[:,None,None])**2*counts[:,None,:]).sum(2)
        return choices[err.argmin(1)].astype('u1')
    order=np.argsort(-counts,axis=1,kind='stable')
    nearest=np.argsort(abs(MASKS[None,:]-MASKS[:,None]),axis=1,kind='stable')
    answer=np.empty((16,16),'u1')
    np.put_along_axis(answer,order,nearest,axis=1)
    return answer

def schedule(seed):
    # Include all 196 positions, four additional gates reuse different teacher units.
    order=np.random.default_rng(seed+686).permutation(196)
    return [a.astype('u1') for a in np.array_split(order,max(DEPTHS))]

def regroup(x):
    # Adjacent targets exchange their two high bits. A second application undoes it.
    out=x.copy()
    n=2*(x.shape[1]//2)
    out[:,:n]=(x[:,:n]&3)|(x[:,:n].reshape(len(x),-1,2)[:,:,::-1].reshape(len(x),-1)&12)
    return out

def features(bits,teacher):
    def get(k):
        return torch.from_numpy(teacher[k])
    z=F.linear(bits,get('0.weight'))
    z=(z-get('1.running_mean'))*(get('1.weight')/torch.sqrt(get('1.running_var')+1e-5))+get('1.bias')
    return z,z.relu()@get('3.weight').T+get('3.bias')

def regression(x,t,channels,ids):
    # Fit on the current state. Mask exactly the coordinates of the targets.
    cols=(ids.astype('i4')[:,None]*channels+np.arange(channels)).flatten()
    sample=x[:4096].clone()
    sample[:,cols]=0
    mean=sample.mean(0)
    sample-=mean
    y=t[:4096]
    b=y.mean(0)
    gram=sample.T@sample
    gram.diagonal().add_(12.)
    weights=torch.cholesky_solve(sample.T@(y-b),torch.linalg.cholesky(gram))
    weights[cols]=0
    b=b-mean@weights
    scale=weights.abs().amax(0).clamp_min(1.e-7)/127
    q=(weights/scale).round().clamp(-127,127).to(torch.int8)
    # A ReLU score of 3 maps to 15. Use fully specified fixed-point arithmetic.
    gain=(scale.double()*5*(1<<20)).round().long()
    bias=(b.double()*5*(1<<20)).round().long()
    assert max(gain.abs().max(),bias.abs().max()) < 2**31
    scores=(x@q.float()).long()*gain+bias
    bins=((scores+(1<<19))>>20).clamp(0,15).byte()
    return bins.numpy(),q.T.contiguous().numpy(),gain.int().numpy(),bias.int().numpy()

def quant_head(w,b):
    scale=w.abs().amax(1).clamp_min(1e-7)/127.
    q=(w/scale[:,None]).round().clamp(-127,127)
    g=(scale.double()*(1<<20)).round().int()
    c=(b.double()*(1<<20)).round().int()
    return q.to(torch.int8).numpy(),g.numpy(),c.numpy()

def readout(state,y,teacher,seed,device):
    # One affine map of the 784 FINAL bits. Loss combines labels and soft targets.
    x=torch.from_numpy(BITS[state].reshape(len(state),-1)).float().to(device)
    torch.manual_seed(seed)
    head=torch.nn.Linear(784,10).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=.009,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15,eta_min=.0008)
    gen=torch.Generator().manual_seed(seed)
    best=float('inf')
    for ep in range(15):
        order=torch.randperm(55000,generator=gen).to(device)
        for ii in order.split(2048):
            z=head(x.index_select(0,ii))
            loss=F.cross_entropy(z,y.index_select(0,ii))
            soft=-(teacher.index_select(0,ii)*F.log_softmax(z/2,1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            (loss+2*soft).backward()
            opt.step()
        sch.step()
        with torch.no_grad():
            metric=F.cross_entropy(head(x[55000:]),y[55000:]).item()
            if metric<best:
                best=metric
                result=quant_head(head.weight.detach().cpu(),head.bias.detach().cpu())
    return result,best

def fit(job,name,seed,kind,states,targets,labels,soft,device):
    ident=f'{name}-{seed}-{kind}'
    book=codebook(kind,seed)
    x=torch.from_numpy(book[states].reshape(len(states),-1)).float()
    arrays={'book':book}
    pos=0
    val=[]
    for layer,ids in enumerate(schedule(seed),1):
        m=len(ids)
        units=np.arange(pos,pos+m)%WIDTH
        bins,w,g,b=regression(x,targets[:,units],book.shape[1],ids)
        old=states[:,ids]
        if kind.endswith('Mix'):
            old=regroup(old)
        tables=np.stack([table(kind,old[:55000,j],bins[:55000,j]) for j in range(m)])
        assert np.all(np.sort(tables,axis=2)==MASKS)
        new=tables[np.arange(m),bins,old]
        states[:,ids]=new
        x.view(len(x),196,-1)[:,ids.astype('i4')]=torch.from_numpy(book[new]).float()
        for k,a in [('ids',ids),('w',w),('g',g),('b',b),('map',tables)]:
            arrays[f'{k}{layer}']=a
        pos+=m
        if layer in DEPTHS:
            head,metric=readout(states,labels,soft,seed,device)
            for k,a in zip(['hw','hg','hb'],head):
                arrays[k+str(layer)]=a
            val.append(metric)
            arrays['probe'+str(layer)]=states[55000:55128].copy()
    np.savez(job/(ident+'.npz'),**arrays,val=np.array(val))
    return val

def main(work,device):
    torch.set_num_threads(3)
    job=work/'v2'/'fits'
    job.mkdir(parents=True,exist_ok=True)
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
            headpath=job/f'{name}-{seed}-Zero.npz'
            if not headpath.exists():
                (w,g,b),metric=readout(states,labels,soft,seed,device)
                np.savez(headpath,hw0=w,hg0=g,hb0=b,val=[metric],book=THALES)
            for kind in METHODS:
                if (job/f'{name}-{seed}-{kind}.npz').exists():continue
                val=fit(job,name,seed,kind,states.copy(),targets,labels,soft,device)
                print(f'{time.perf_counter()-t0:.1f}s {name} {seed} {kind}',[round(x,4) for x in val],flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'mps')
