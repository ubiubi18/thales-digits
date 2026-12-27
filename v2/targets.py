"""Fit the shared training-only feature targets for layerwise distillation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FILES = {
    'mnist.npz': '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1',
    'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84',
    'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845',
    't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073',
    't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5',
}
SETS = ('MNIST', 'Fashion')
SEEDS = (17,43,79)
DEPTHS = (4,8,16,32)
EPOCHS, BATCH = 15,1024
THRESHOLD = 128
SIDE=28
TILES=196
GROUP=6
WIDTH=GROUP*max(DEPTHS)

def data(root, name, test=False):
    """Fetch public Keras data files only when missing, and check bytes before loading."""
    root.mkdir(exist_ok=True, parents=True)
    def get(file):
        dest = root / file
        if not dest.exists():
            urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/' + file, dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != FILES[file]:
            raise ValueError(f'Unexpected file digest for {dest}')
        return dest
    if name == 'MNIST':
        with np.load(get('mnist.npz'), allow_pickle=False) as f:
            part = 'test' if test else 'train'
            x, y = f['x_'+part], f['y_'+part]
    else:
        prefix = 't10k' if test else 'train'
        def read(suffix, header):
            with gzip.open(get(prefix + suffix), 'rb') as f:
                return np.frombuffer(f.read(), np.uint8, offset=header).copy()
        x = read('-images-idx3-ubyte.gz', 16).reshape(-1, 28, 28)
        y = read('-labels-idx1-ubyte.gz', 8)
    assert x.shape == (len(y), 28, 28) and len(y) == (10000 if test else 60000)
    return torch.from_numpy(x), torch.from_numpy(y).long()

def binary(x, side):
    # Adjacent A,B on the first row and C,D on the second row of every tile.
    if side != 28:
        x = F.interpolate(x[:, None].float(), size=(side, side), mode='area')[:, 0]
    return (x >= THRESHOLD).reshape(-1, side//2, 2, side//2, 2).transpose(2, 3).reshape(len(x), -1).float()

def fit(x,y,seed,device):
    torch.manual_seed(seed)
    teacher=nn.Sequential(nn.Linear(784,WIDTH,bias=False),nn.BatchNorm1d(WIDTH),
                          nn.ReLU(),nn.Linear(WIDTH,10)).to(device)
    opt=torch.optim.AdamW(teacher.parameters(),lr=0.003,weight_decay=.01)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=0.0003)
    gen=torch.Generator().manual_seed(seed)
    best=float('inf')
    hist=[]
    for epoch in range(EPOCHS):
        teacher.train()
        order=torch.randperm(55000,generator=gen).to(device)
        for indices in order.split(BATCH):
            inp=x.index_select(0,indices)
            target=y.index_select(0,indices)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(teacher(inp),target)
            loss.backward()
            opt.step()
        lr.step()
        teacher.eval()
        with torch.no_grad():
            logits=teacher(x[55000:])
            metric=F.cross_entropy(logits,y[55000:]).item()
            hist.append(metric)
            if metric < best:
                best=metric
                save={key:t.detach().cpu().clone().numpy() for key,t in teacher.state_dict().items()}
    assert np.isfinite(hist).all()
    return save,hist

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work',type=Path)
    parser.add_argument('--device',default='mps')
    opt=parser.parse_args()
    torch.set_num_threads(3)
    dest=opt.work/'v2'/'targets'
    dest.mkdir(exist_ok=True,parents=True)
    for name in SETS:
        raw,y=data(opt.work/'data',name)
        x=binary(raw,28).to(opt.device)
        for seed in SEEDS:
            t=perf_counter()
            save,hist=fit(x,y.to(opt.device),seed,opt.device)
            np.savez(dest/f'{name}-{seed}.npz',**save,loss=hist)
            print(name,seed,min(hist),perf_counter()-t,flush=True)
if __name__=='__main__':
    main()
