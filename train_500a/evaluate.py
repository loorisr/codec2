#!/usr/bin/env python3
"""Compare Codec 2 modes on held out speech, with and without channel errors.
usage: evaluate.py bindir mode[,mode...] n_per_set name=dir_or_list [...]

bindir has c2enc and c2dec.  Each mode is run end to end with these tools.
Prints narrow band PESQ and ESTOI (higher is better).  Neither is a listening
test: use them to compare similar codecs, and then listen."""
import glob, os, subprocess, sys, tempfile, warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')  # one process per core is faster
from multiprocessing import Pool
import numpy as np
from pesq import pesq
from pystoi import stoi
from prepare import load
warnings.filterwarnings('ignore')

CHANNELS = [('no errors', 0, 0), ('BER 1%', 0.01, 0), ('BER 2%', 0.02, 0), ('BER 5%', 0.05, 0), ('BER 10%', 0.1, 0), ('10% lost', 0, 0.1), ('20% lost', 0, 0.2)]


def score(ref, y):
    n = min(len(ref), len(y)); a, b = ref[:n].astype(float), y[:n].astype(float)
    # line up the envelopes, the modes have different delays
    ea, eb = [np.convolve(np.abs(z), np.ones(80) / 80, 'same') for z in (a, b)]
    ea -= ea.mean(); eb -= eb.mean(); m = 1300
    lag = max(range(-1200, 1201, 8), key=lambda g: np.dot(ea[m:-m], np.roll(eb, -g)[m:-m]))
    b = np.roll(b, -lag)
    try: q = pesq(8000, a.astype('i2'), b.astype('i2'), 'nb')
    except Exception: q = np.nan
    return q, stoi(a, b, 8000, extended=True)


def work(a):
    bindir, modes, path, seed = a
    x = load(path); s = np.abs(x)
    x = x / np.sqrt(np.mean(x[s > 0.02 * s.max()] ** 2)) * 2500
    x = np.clip(x[:len(x) // 640 * 640], -32767, 32767).astype('<i2'); res = []
    with tempfile.TemporaryDirectory() as d:
        x.tofile(d + '/in')
        for mode in modes:
            subprocess.run([bindir + '/c2enc', mode, d + '/in', d + '/bits'], check=True, stderr=subprocess.DEVNULL)
            for _, ber, loss in CHANNELS:
                opt = ['--ber', str(ber)] if ber else []
                if loss:
                    if mode != '500A': res.append((np.nan, np.nan)); continue  # no way to flag a lost frame
                    r = np.random.default_rng(seed)
                    (0.5 * (r.random(len(x) // 640) < loss)).astype('<f4').tofile(d + '/ber'); opt = ['--berfile', d + '/ber']
                subprocess.run([bindir + '/c2dec', mode, d + '/bits', d + '/out'] + opt, check=True, stderr=subprocess.DEVNULL)
                res.append(score(x, np.fromfile(d + '/out', '<i2')))
    return np.array(res).reshape(len(modes), len(CHANNELS), 2)


if __name__ == '__main__':
    bindir, modes, n = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]); jobs, names = [], []
    for a in sys.argv[4:]:
        name, d = a.split('=')
        f = open(d).read().split() if os.path.isfile(d) else sorted(glob.glob(d + '/**/*.wav', recursive=True) + glob.glob(d + '/**/*.flac', recursive=True))
        f = [f[i] for i in np.random.default_rng(5).permutation(len(f))]
        f = [p for p in f if 4 * 8000 < len(load(p)) < 13 * 8000][:n] if len(f) > n else f
        jobs += [(bindir, modes, p, i) for i, p in enumerate(f)]; names += [name] * len(f)
    with Pool() as p: R = np.array(p.map(work, jobs, chunksize=2))
    names = np.array(names)
    for name in ['all'] + list(dict.fromkeys(names)):
        r = R if name == 'all' else R[names == name]
        print(f'\n{name}: {len(r)} files      ' + ''.join(f'{c[0]:>14s}' for c in CHANNELS))
        for k, mode in enumerate(modes):
            v = np.nanmean(r[:, k], 0)
            print(f'  {mode:5s} PESQ / ESTOI  ' + ''.join('%14s' % ('-' if np.isnan(q[0]) else '%.2f / %.3f' % tuple(q)) for q in v))
    if len(modes) == 2:
        d = R[:, 1, 0] - R[:, 0, 0]; ci = 1.96 * np.nanstd(d, 0) / np.sqrt(len(d))
        print(f'\n{modes[1]} - {modes[0]}, no errors: PESQ %+.3f +/- %.3f, ESTOI %+.3f +/- %.3f' % (np.nanmean(d[:, 0]), ci[0], np.nanmean(d[:, 1]), ci[1]))
