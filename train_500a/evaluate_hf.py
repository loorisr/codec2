#!/usr/bin/env python3
"""Compare 700C and 500A over simulated HF channels, for the table in the README.
usage: evaluate_hf.py build_dir test_files.txt corpus_dir[,corpus_dir...] [channel:SNR ...]

build_dir is a build with -DUNITTEST=1 -DHF_DATA=ON (ch, hf500a).  The files in
the list are searched for in the corpus directories.  The channels are awgn, mpg,
mpp and mpd, the default is every line of the table.

The files are joined, and sent as one transmission.  Needs 200 Mbytes of temporary
space for each fading channel."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')  # one process per core is faster
import subprocess, sys, tempfile
from fractions import Fraction
from multiprocessing import Pool
import numpy as np
from scipy.signal import firwin2, lfilter, resample_poly
from evaluate import score
from prepare import load

MODES = ['700C', '500A']
CHANNELS = 'awgn:-4 awgn:-2 awgn:0 mpg:2 mpg:6 mpp:0 mpp:2 mpp:4 mpp:8 mpp:12 mpd:4 mpd:8'
# name of the file read by ch, Doppler spread in Hz, seed
FADING = {'mpg': ('slow', 0.1 / 2 ** 0.5, 11), 'mpp': ('fast', 1 / 2 ** 0.5, 12), 'mpd': ('faster', 2 / 2 ** 0.5, 13)}
PACKET, LEAD, DELAY = 1280, 51200, 2  # samples, samples, delay of hf500a rx in packets


def doppler_spread(d, n, r):
    """as octave/doppler_spread.m: noise with a Gaussian power spectrum, at 8 kHz"""
    sigma, low, taps = d / 2, int(np.ceil(10 * d)), 100
    f = np.linspace(0, low / 2, 51)
    h = np.exp(-f ** 2 / (4 * sigma ** 2)); h[-1] = 0
    m = int(np.ceil(n * low / 8000 + taps)) + 20
    x = lfilter(firwin2(taps, f / (low / 2), h), 1, r.standard_normal(m) + 1j * r.standard_normal(m))[taps:]
    x = resample_poly(x, 100, 1); t = np.arange(n) * (low * 100 / 8000)
    i = t.astype(int); w = t - i
    return (x[i] * (1 - w) + x[i + 1] * w).astype('c8')


def write_fading(a):
    """as octave/ch_fading.m"""
    d, ch, n = a; name, spread, seed = FADING[ch]; r = np.random.default_rng(seed)
    p = [doppler_spread(spread, n, r) for _ in range(2)]
    with open(f'{d}/{name}_fading_samples.float', 'wb') as f:
        np.full(4, 1 / np.sqrt(p[0].var() + p[1].var()), 'f4').tofile(f)
        np.stack([p[0].real, p[0].imag, p[1].real, p[1].imag], 1).astype('f4').tofile(f)


def transmit(a):
    build, d, mode, ch, snr, n = a; t = f'{d}/{mode}_{ch}_{snr}'; nbits = {'700C': 112, '500A': 80}[mode]
    def run(cmd, stdin=None, stdout=None):
        i, o = [open(x, m) if x else None for x, m in ((stdin, 'rb'), (stdout, 'wb'))]
        return subprocess.run(cmd, check=True, stdin=i, stdout=o, stderr=subprocess.PIPE).stderr.decode()
    run([build + '/src/c2enc', mode, d + '/in', t + '.tx', '--bitperchar'])
    run([build + '/unittest/hf500a', 'tx', mode], t + '.tx', t + '.mod')
    # -14.2: level of the 700D waveform
    log = run([build + '/src/ch', t + '.mod', t + '.ch', '--No', str(-14.2 - float(snr)), '-f', '10', '--fading_dir', d] + (['--' + ch] if ch != 'awgn' else []))
    real = float(log.split('SNR3k(dB):')[1].split()[0]); assert abs(real - float(snr)) < 0.3, real
    run([build + '/unittest/hf500a', 'rx', mode], t + '.ch', t + '.rx')
    tx = np.fromfile(t + '.tx', 'u1').reshape(-1, nbits)[:n]
    rx = np.fromfile(t + '.rx', '<f4').reshape(-1, nbits)[DELAY:][:n]
    rx = np.vstack([rx, np.zeros((n - len(rx), nbits), 'f4')]); rx.tofile(t + '.rx')
    run([build + '/src/c2dec', mode, t + '.rx', t + '.raw', '--softdec'])
    y = np.fromfile(t + '.raw', '<i2'); y = np.pad(y, (0, max(0, n * PACKET - len(y))))[:n * PACKET].reshape(-1, PACKET)
    sync = (rx != 0).any(1)
    if mode == '700C': y[~sync] = 0  # no way to signal a lost frame, so mute it
    np.save(t, y.ravel())
    for x in ('.tx', '.mod', '.ch', '.rx', '.raw'): os.remove(t + x)
    return (((rx < 0) != tx) | ~sync[:, None]).any(1)[LEAD // PACKET:-10].mean()


def score_file(a):
    name, x, start = a
    y = np.load(name + '.npy', mmap_mode='r')
    return score(x, np.array(y[start:start + len(x) + 960]))  # 960: delay of the codecs


def main():
    build, names, corpora = sys.argv[1], [l.split() for l in open(sys.argv[2]) if l[0] != '#'], sys.argv[3].split(',')
    channels = [c.split(':') for c in sys.argv[4:] or CHANNELS.split()]
    path = {f: os.path.join(r, f) for c in corpora for r, _, fs in os.walk(c) for f in fs}
    missing = [f for _, f in names if f not in path]
    if missing: sys.exit(f'{len(missing)} files not found, e.g. {missing[0]}')
    speech = []
    for _, f in names:
        x = load(path[f]); s = np.abs(x); x = x / np.sqrt(np.mean(x[s > 0.02 * s.max()] ** 2)) * 2500
        speech.append(np.clip(x[:len(x) // PACKET * PACKET], -32767, 32767).astype('<i2'))
    speech = [speech[i] for i in np.random.default_rng(3).permutation(len(speech))]  # mix the sets
    start = np.cumsum([LEAD] + [len(x) for x in speech])
    x = np.concatenate([np.resize(speech[0], LEAD)] + speech + [np.zeros(12800, '<i2')])  # lead in: modem sync
    print(f'{len(speech)} files, {len(x) / 8000:.0f} seconds')
    with tempfile.TemporaryDirectory() as d, Pool() as p:
        x.tofile(d + '/in')
        p.map(write_fading, [(d, c, 8000 * max(1500, len(x) // 8000 + 10)) for c in dict.fromkeys(c for c, _ in channels) if c in FADING])
        jobs = [(m, c, s) for c, s in channels for m in MODES]
        per = p.map(transmit, [(build, d, *j, len(x) // PACKET) for j in jobs], chunksize=1)
        r = p.map(score_file, [(f'{d}/{m}_{c}_{s}', y, t) for m, c, s in jobs for y, t in zip(speech, start)], chunksize=20)
        r = np.nanmean(np.array(r).reshape(len(jobs), len(speech), 2), 1)
    for (m, c, s), e, (q, i) in zip(jobs, per, r):
        print(f'{c:4s} {s:>3s} dB  {m}  packets with errors {100 * e:3.0f}%  PESQ {q:.2f}  ESTOI {i:.2f}')


if __name__ == '__main__':
    main()
