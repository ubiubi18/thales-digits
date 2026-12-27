"""Export, score and time the frozen INT8 V2 networks on Apple Silicon."""
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import random
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch

from targets import data,binary,DEPTHS,SEEDS,SETS
from fit import METHODS,BITS,D4,CYCLE
from ordered import VARIANTS,LOCAL
from head import NONLINEAR

def write(file,rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def build(job):
    lib=job/'v2.dylib'
    exe=job/'read-state'
    cmd=['clang++','-O3','-mcpu=apple-m1','-std=c++17',str(Path(__file__).with_name('state.cpp'))]
    subprocess.run(cmd+['-dynamiclib','-o',str(lib)],check=True)
    subprocess.run(cmd+['-DSTANDALONE','-o',str(exe)],check=True)
    obj=ctypes.CDLL(str(lib.resolve()))
    obj.check.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    obj.apply_v2.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5
    obj.apply_v2.restype=None
    return obj,exe.resolve()

def pack(tiles):
    return tiles[:,::2]|(tiles[:,1::2]<<4)

def unpack(b):
    return np.stack((b&15,b>>4),axis=2).reshape(len(b),196)

def export(params,kind,depth,mlp):
    book=params['book']
    c=book.shape[1]
    chunks=[struct.pack('<4s4BHHB19x',b'TV02',c,depth,
                        2 if kind.startswith('Cross') else kind.endswith('Mix'),128,196,10,mlp),
            book.tobytes(),BITS.tobytes()]
    allids=[]
    for layer in range(1,depth+1):
        ids,w,g,b,tables=[params[f'{k}{layer}'] for k in ('ids','w','g','b','map')]
        allids.extend(ids.tolist())
        assert len(ids)==(7 if layer<=4 else 6)
        assert not np.any(w.reshape(len(ids),196,-1)[:,ids])
        assert np.all(np.sort(tables,axis=2)==np.arange(16))
        chunks.append(ids.tobytes().ljust(8,b'\0'))
        for ww,gg,bb,t in zip(w,g,b,tables,strict=True):
            rev=np.argsort(t,axis=1).astype('u1')
            packed=t|(rev<<4)
            assert np.all(np.take_along_axis(packed>>4,t,axis=1)==np.arange(16))
            chunks.extend([ww.tobytes(),struct.pack('<ii',gg,bb),packed.tobytes()])
    assert len(set(allids))==len(allids) and (depth!=32 or len(allids)==196)
    matrices=[('vw','vg','vb'),('ow','og','ob')] if mlp else [(f'hw{depth}',f'hg{depth}',f'hb{depth}')]
    for matrix in matrices:
        for w,g,b in zip(*[params[k] for k in matrix],strict=True):
            chunks.extend([w.tobytes(),struct.pack('<ii',g,b)])
    raw=b''.join(chunks)
    assert len(raw)==32+c*16+64+depth*8+len(allids)*(196*c+8+256)+(192*792+2000 if mlp else 7920)
    return raw

def reference(params,kind,packed,mlp):
    # Recompute the stages with array algebra. Probe whether reverting just
    # the previous write changes any actual next output symbol.
    def choose(x,w,g,b):
        score=(x@w.T).astype('i8')*g+b
        return np.clip(np.floor_divide(score+524288,1048576),0,15)
    state=unpack(packed)
    book=params['book']
    x=book[state].astype('f4')
    dep=active=0
    used=set()
    levels=(0,) if kind=='Zero' else (32,) if kind in VARIANTS else DEPTHS
    ref={}
    for layer in range(max(levels)+1):
        if layer:
            ids,w,g,b,p=[params[f'{k}{layer}'] for k in ('ids','w','g','b','map')]
            w=w.astype('f4')
            if kind.startswith('Cross') and layer>1:
                a,r=int(last[-1]),int(ids[0])
                mask=(state[:,a]^state[:,r])&12
                state[:,a]^=mask
                state[:,r]^=mask
                x[:,[a,r]]=book[state[:,[a,r]]]
            flat=x.reshape(len(state),-1)
            gates=choose(flat,w,g,b)
            old=state[:,ids].copy()
            inp=old.copy()
            if kind.endswith('Mix'):
                for j in range(0,len(ids)-1,2):
                    inp[:,j]=(old[:,j]&3)+(old[:,j+1]&12)
                    inp[:,j+1]=(old[:,j+1]&3)+(old[:,j]&12)
            new=p[np.arange(len(ids)),gates,inp]
            if layer>1:
                back=x.copy()
                back[:,last]=book[previous]
                alt_inp=inp
                if kind.startswith('Cross'):
                    alt_inp=inp.copy()
                    alt_inp[:,0]=(inp[:,0]&3)|(previous[:,-1]&12)
                    back[:,a]=book[(previous[:,-1]&3)|(state[:,a]&12)]
                alt=choose(back.reshape(len(state),-1),w,g,b)
                dep+=int(np.any(new!=p[np.arange(len(ids)),alt,alt_inp]))
            active+=int(np.any(new!=old))
            for j in range(len(ids)):
                used.update(t.tobytes() for t in p[j,np.unique(gates[:,j])])
            state[:,ids]=new
            x[:,ids]=book[new]
            last,previous=ids,old
        if layer in levels:
            def affine(v,keys):
                w,g,b=[params[k] for k in keys]
                return (v.astype('f4')@w.astype('f4').T).astype('i8')*g+b
            xbits=BITS[state].reshape(len(state),784)
            if mlp:
                h=affine(xbits,['vw','vg','vb'])
                z=np.clip((h+524288)//1048576,0,255)-128
                value=affine(z,['ow','og','ob'])
            else:
                value=affine(xbits,[f'hw{layer}',f'hg{layer}',f'hb{layer}'])
            ref[layer]=(pack(state),value.argmax(1),active,dep,len(used))
    if kind in ('D4','D4Mix','OrderedD4Mix','Cycle','Reflect'):
        possible=CYCLE if kind=='Cycle' else D4[:4] if kind=='Reflect' else D4
        assert used<=set(t.astype('u1').tobytes() for t in possible)
    return ref

class Native:
    def __init__(self,lib,file,packed):
        assert packed.dtype==np.uint8 and packed.flags.c_contiguous and packed.shape[1]==98
        blob=np.fromfile(file,dtype='u1')
        assert lib.check(blob.ctypes.data,len(blob))==1
        self.state=np.empty_like(packed)
        self.cls=np.empty(len(packed),dtype='u1')
        self.recovered=np.empty_like(packed)
        self.work=np.empty(980,dtype='u1')
        self.arrays=[blob,packed,self.state,self.cls,self.recovered,self.work]
        self.ptrs=[a.ctypes.data for a in self.arrays]
        self.fn=lib.apply_v2

    def execute(self,op,count):
        assert 0<=op<=4 and 0<count<=len(self.cls)
        file,src,*args=self.ptrs
        self.fn(file,op,count,src if op in (0,4) else None,*args)

    def time(self,op,count):
        start=perf_counter_ns()
        self.execute(op,count)
        return (perf_counter_ns()-start)/1000/count

def time_group(group,seed):
    jobs=[(k,op) for k in group for op in (0,1,2,4)]
    rng=random.Random(seed)
    reps,results={},{}
    for k,op in jobs:
        n=group[k]
        n.execute(op,128)
        est=n.time(op,128)
        reps[k,op]=max(32,min(4096,round(1500/est)))
        results[k,op]=[]
    for _ in range(9):
        rng.shuffle(jobs)
        for k,op in jobs:
            results[k,op].append(group[k].time(op,reps[k,op]))
    return [(k,{0:'forward',1:'class',2:'reverse',4:'total'}[op],reps[k,op],times)
            for (k,op),times in results.items()]

def run(work,out,local=False):
    torch.set_num_threads(1)
    job=work/'v2'
    lib,exe=build(job)
    models=out/'models'
    models.mkdir(exist_ok=True,parents=True)
    samples=out/'examples'
    samples.mkdir(exist_ok=True)
    env=dict(os=platform.platform(),cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
             compiler=subprocess.check_output(['clang++','--version'],text=True).splitlines()[0],
             python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,rounds=9)
    (out/'machine.json').write_text(json.dumps(env,indent=2))
    t0=perf_counter_ns()
    rows,raw,preds=[],[],{}
    rng=np.random.default_rng(42)
    for name in SETS:
        test,y=data(work/'data',name,test=True)
        y=y.numpy().astype('u1')
        preds[name]=y
        inputs=np.packbits(binary(test,28).byte().numpy(),axis=1,bitorder='little')
        train,_=data(work/'data',name)
        val=np.packbits(binary(train[55000:55128],28).byte().numpy(),axis=1,bitorder='little')
        stress=np.vstack([np.repeat(np.arange(256,dtype='u1')[:,None],98,axis=1),
                          rng.integers(0,256,(256,98),dtype='u1')])
        packed=np.vstack([inputs,stress])
        for seed in SEEDS:
            group,stats={},{}
            cases=[(k,False) for k in ('Zero',*METHODS,*VARIANTS)]+[(k,True) for k in NONLINEAR]
            for kind,mlp in cases:
                if (kind in LOCAL)!=local:continue
                ident=f'{name}-{seed}-{kind}'
                with np.load(job/'fits'/(ident+'.npz')) as file:
                    params={k:file[k] for k in file.files}
                if mlp:
                    ident+='MLP'
                    with np.load(job/'fits'/(ident+'.npz')) as file:
                        params.update({k:file[k] for k in file.files})
                    params['val']=[params['validation']]
                ref=reference(params,kind,np.vstack([inputs[:128],stress,val]),mlp)
                for di,(depth,(check,labels,active,deps,perms)) in enumerate(ref.items()):
                    if depth:
                        assert np.array_equal(check[-128:],pack(params['probe'+str(depth)]))
                    key=ident+f'-L{depth}'
                    file=models/(key+'.bin')
                    blob=export(params,kind,depth,mlp)
                    file.write_bytes(blob)
                    n=group[key]=Native(lib,file,packed)
                    n.execute(0,len(packed))
                    stream=n.state.tobytes()
                    result=subprocess.run([str(exe),str(file.resolve())],input=stream,
                                          stdout=subprocess.PIPE,check=True)
                    decoded=np.frombuffer(result.stdout,dtype='u1').reshape(len(packed),99)
                    pred,rec=decoded[:,0],decoded[:,1:]
                    errors=np.bitwise_count(rec^packed).sum(1)
                    assert errors.sum()==0,key
                    assert np.array_equal(np.vstack([n.state[:128],n.state[len(y):]]),check[:-128]),key
                    assert np.array_equal(np.concatenate([pred[:128],pred[len(y):]]),labels[:-128]),key
                    n.work.fill(91)
                    n.execute(4,len(packed))
                    assert np.array_equal(n.cls,pred) and np.array_equal(n.recovered,rec),key
                    if depth==32 and seed==17 and kind in ('Thales','ThalesMix','D4Mix','Ordered','OrderedMix','Cross','Split','Local'):
                        (samples/(key+'.state')).write_bytes(n.state[:16].tobytes())
                        (samples/(key+'.answer')).write_bytes(decoded[:16].tobytes())
                    preds[key]=pred[:len(y)].copy()
                    match=pred[:len(y)]==y
                    bits=file.stat().st_size*8
                    row=dict(dataset=name,depth=depth,method=kind,readout="mlp" if mlp else "linear",seed=seed,
                             n=len(y),correct=int(match.sum()),bit_errors=int(errors[:len(y)].sum()),
                             exact=int((errors[:len(y)]==0).sum()),joint=int((match&(errors[:len(y)]==0)).sum()),
                             stress_n=len(stress),stress_bit_errors=int(errors[len(y):].sum()),
                             changed_bits=int(np.bitwise_count(inputs^n.state[:len(y)]).sum()),
                             unchanged_images=int(np.all(n.state[:len(y)]==inputs,1).sum()),
                             active_layers=active,adjacent_effects=deps,observed_permutations=perms,
                             model_bits=bits,final_bits=784,scratch_bits=n.work.nbytes*8,
                             active_bits=bits+n.work.nbytes*8+3*784+8,validation_ce=float(params['val'][di]),
                             file=file.name,sha256=hashlib.sha256(blob).hexdigest(),
                             state_sha256=hashlib.sha256(stream).hexdigest())
                    rows.append(row)
                    stats[key]=row
            for key,mode,reps,times in time_group(group,seed):
                stats[key][mode+'_us']=median(times)
                raw.append(dict(model=key,mode=mode,count=reps,**{f'us{i}':t for i,t in enumerate(times)}))
            write(out/'scores.csv',rows)
            write(out/'rounds.csv',raw)
            print(f'{(perf_counter_ns()-t0)/1e9:.1f}s {name} {seed} files={len(rows)}',flush=True)
    np.savez_compressed(out/'predictions.npz',**preds)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]==['local'])
