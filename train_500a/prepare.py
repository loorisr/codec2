#!/usr/bin/env python3
"""Speech corpora -> 500A training features.
usage: prepare.py c2feat outdir npass seed augment(0/1) dir_or_list [...]
Each input is a directory searched for .wav/.flac or a text file of paths.
Writes outdir/feat.npy (frames x 22, float16) and outdir/utt.npy (start, length)."""
import glob, os, subprocess, sys, tempfile
from multiprocessing import Pool
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

def augment(x, r, noise_src):
    """random microphone response, band limits, noise; radio audio is rarely clean"""
    n = len(x); f = np.fft.rfftfreq(n, 1 / 8000.)
    g = np.zeros(len(f))
    if r.random() < 0.7:
        pts = np.geomspace(80, 4000, 7)
        g += np.interp(np.log(f + 1), np.log(pts), r.normal(0, 5, 7)) + r.normal(0, 3) * np.log2((f + 100) / 1000)
    if r.random() < 0.6: fc = r.uniform(80, 350);   g += -10 * np.log10(1 + (fc / (f + 1)) ** 4)
    if r.random() < 0.6: fc = r.uniform(2600, 3900); g += -10 * np.log10(1 + (f / fc) ** r.choice([8, 16, 24]))
    sp = lambda z: np.sqrt(np.mean(z ** 2)) + 1e-9
    y = np.fft.irfft(np.fft.rfft(x) * 10 ** (np.maximum(g, -80) / 20), n)
    u = r.random()
    if u < 0.45:
        if u < 0.33:
            w = np.fft.irfft(np.fft.rfft(r.normal(size=n)) * (f + 50) ** (-r.uniform(0, 1.2)), n)
        else:
            w = np.zeros(n)
            for _ in range(6):
                z = np.resize(noise_src[r.integers(len(noise_src))], n); w += np.roll(z, r.integers(n))
        y = y + w * sp(y) / sp(w) * 10 ** (-r.uniform(5, 35) / 20)
    return y

def load(p):
    x, fs = sf.read(p, dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    if fs != 8000: x = resample_poly(x, 1, fs // 8000)
    return x

def work(a):
    exe, files, seed, aug, npass, out = a
    r = np.random.default_rng(seed); lens = []
    with tempfile.TemporaryDirectory() as d:
        lst = open(d + '/l', 'w'); src = [load(files[i]) for i in r.integers(len(files), size=20)]; k = 0
        for p in files:
            x = load(p)
            if len(x) < 8000 or np.abs(x).max() < 1e-4: continue
            for _ in range(npass):
                y = augment(x, r, src) if aug else x
                a_ = np.abs(y); act = y[a_ > 0.02 * a_.max()]
                y = y / np.sqrt(np.mean(act ** 2)) * (np.exp(r.uniform(np.log(400), np.log(5000))) if aug else 2500)
                fn = f'{d}/{k}.raw'; k += 1
                np.clip(np.round(y), -32767, 32767).astype('<i2').tofile(fn); lst.write(fn + '\n'); lens.append(len(y) // 640 * 8)
        lst.close(); subprocess.run([exe, d + '/l', d + '/o'], check=True)
        F = np.fromfile(d + '/o', '<f4').reshape(-1, 22)
    assert len(F) == sum(lens)
    np.save(out, F.astype('f2')); return out, lens

if __name__ == '__main__':
    exe, od, npass, seed, aug = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    files = []
    for d in sys.argv[6:]:
        files += open(d).read().split() if os.path.isfile(d) else sorted(glob.glob(d + '/**/*.wav', recursive=True) + glob.glob(d + '/**/*.flac', recursive=True))
    np.random.default_rng(seed).shuffle(files); os.makedirs(od, exist_ok=True)
    n = 100; jobs = [(os.path.abspath(exe), files[i:i + n], seed * 1000 + i, aug, npass, f'{od}/part{i}.npy') for i in range(0, len(files), n)]
    with Pool() as p: R = p.map(work, jobs, chunksize=1)
    L = np.array([l for _, ls in R for l in ls]); np.save(od + '/utt.npy', np.stack([np.cumsum(L) - L, L], 1))
    np.save(od + '/feat.npy', np.concatenate([np.load(o) for o, _ in R]))
    for o, _ in R: os.remove(o)
    print(od, len(files), 'files', L.sum() / 100 / 3600, 'h')
