#!/usr/bin/env python3
"""Train 500A.  usage: train.py traindir out.pt [--sec S] [--H 192] [...]"""
import argparse, sys, time
import numpy as np
import torch
from model import *

p = argparse.ArgumentParser()
p.add_argument('data'); p.add_argument('out')
p.add_argument('--sec', type=float, default=60)
p.add_argument('--H', type=int, default=192)
p.add_argument('--threads', type=int, default=1)
p.add_argument('--batch', type=int, default=24)
p.add_argument('--T', type=int, default=16)
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--w_pitch', type=float, default=2.0)
p.add_argument('--layout', default='l2')
p.add_argument('--peak', type=float, default=0.5)
p.add_argument('--p_clean', type=float, default=0.6)
p.add_argument('--max_ber', type=float, default=0.06)
p.add_argument('--p_loss', type=float, default=0.25)
p.add_argument('--init')
p.add_argument('--freeze_enc', action='store_true')
p.add_argument('--seed', type=int, default=1)
a = p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)

X = np.load(a.data + '/feat.npy', mmap_mode='r')
U = np.load(a.data + '/utt.npy')
n = a.T * NF
U = U[U[:, 1] >= n + 1]
prob = U[:, 1] / U[:, 1].sum()
m = Net(a.H, a.layout)
if a.init: m.load_state_dict(torch.load(a.init)['sd'])
if a.freeze_enc:
    for n_, q in m.named_parameters(): q.requires_grad = not n_.startswith('enc')
opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], a.lr, weight_decay=1e-3, betas=(0.9, 0.98))
t0 = time.time(); it = 0; run = None; last = t0
while (el := time.time() - t0) < a.sec:
    fr = el / a.sec
    for g in opt.param_groups:
        g['lr'] = a.lr * min(1, (it + 1) / 200) * (0.5 * (1 + np.cos(np.pi * fr)) + 0.005)
    u = U[rng.choice(len(U), a.batch, p=prob)]
    st = u[:, 0] + (rng.random(a.batch) * (u[:, 1] - n + 1)).astype(int)
    x = torch.from_numpy(np.stack([X[s:s + n] for s in st]).astype('f4'))
    x[..., :K] += 6 * (torch.rand(a.batch, 1, 1) - 0.5)  # small level changes
    x = normalise(x).reshape(a.batch, a.T, -1)
    p_, z = m.encode(x)
    y = m.decode(channel(m.bits(p_, z), a.p_clean, a.max_ber, a.p_loss), z)
    # the last block has no lookahead
    L = loss_fn(y[:, :-1], x[:, :-1], a.w_pitch, peak=a.peak)
    opt.zero_grad(); L[0].backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step(); it += 1
    q = np.array([float(l.detach()) for l in L])
    run = q if run is None else 0.99 * run + 0.01 * q
    if time.time() - last > max(a.sec / 12, 15):
        last = time.time()
        torch.save({'H': a.H, 'layout': a.layout, 'sd': m.state_dict(), 'args': vars(a)}, a.out)
        print(f'{a.out} {el:.0f}s it {it} loss {run[0]:.4f} amp {run[1]:.4f} ({15*run[1]**.5:.2f} dB) pitch {run[2]*1.5:.4f} oct v {run[3]:.4f}', flush=True)
torch.save({'H': a.H, 'layout': a.layout, 'sd': m.state_dict(), 'args': vars(a)}, a.out)
print(f'{a.out} done it {it} params {sum(q.numel() for q in m.parameters())} loss {run}', flush=True)
