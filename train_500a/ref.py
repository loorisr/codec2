#!/usr/bin/env python3
"""Reference vectors for unittest/t500a.c.  usage: ref.py model.pt c2feat speech.raw ref.txt"""
import subprocess, sys, tempfile
import numpy as np, torch
from model import *

mod, exe, raw, out = sys.argv[1:]
c = torch.load(mod); m = Net(c['H'], c['layout']); m.load_state_dict(c['sd'])
with tempfile.NamedTemporaryFile('w', suffix='.txt') as l, tempfile.NamedTemporaryFile() as f:
    l.write(raw + '\n'); l.flush()
    subprocess.run([exe, l.name, f.name], check=True)
    x = torch.from_numpy(np.fromfile(f.name, '<f4').reshape(-1, NFEAT).copy())
with torch.no_grad():
    b = m.bits(*m.encode(normalise(x).reshape(1, -1, NF * NFEAT)))
    y = m.decode(b)[0].reshape(-1, NF, NFEAT)
n = min(b.shape[1], 40)  # enough to test the port
with open(out, 'w') as f:
    f.write(f'{n}\n')
    for t in range(n):
        f.write(''.join('1' if v > 0 else '0' for v in b[0, t]) + '\n')
        for r in (y[t - 1] if t else []):
            v = r[K + 1] > 0
            Wo = WO_MIN * 2 ** (float((r[K] + 1) * 1.5)) if v else 2 * np.pi / 100
            Wo = min(max(Wo, WO_MIN), WO_MIN * 8)
            f.write(' '.join('%.2f' % (a * AMP_STD + AMP_MEAN) for a in r[:K].tolist()) + ' %.6f %d\n' % (Wo, v))
