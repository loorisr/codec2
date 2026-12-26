"""Codec 2 500A: 80ms of rate K amplitudes, pitch and voicing in 40 bits.

The payload is a 7 bit pitch and a set of learned scalars in -1..1, each
uniformly quantised to 1..4 bits and Gray coded.  The decoder takes real bits
in -1..1: a hard decision is +/-1, a soft decision is tanh(LLR/2), an erased
bit is 0.  The binary bits of a Gray code are the running products of the Gray
bits, so the dequantiser output is the expected value of the scalar given the
soft decisions.  Training runs the bits through simulated channels."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K, NF = 20, 8  # rate K dim, 10ms frames/block
NFEAT = K + 2
WO_MIN = 2 * np.pi / 160  # 50 Hz
AMP_MEAN, AMP_STD = 30.0, 15.0
PITCH_BITS = 7
# bits for each learned scalar.  l2 was the best of these
LAYOUTS = {'mix': [4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1], 'l2': [2] * 16 + [1], 'l3': [3] * 11, 'l4': [4] * 8 + [1]}


def normalise(x):
    """(..., 22) raw features -> network features: amps, pitch, voicing"""
    v = x[..., K + 1:]
    p = torch.log2(x[..., K:K + 1].clamp(min=WO_MIN) / WO_MIN) / 1.5 - 1  # 3 octaves -> -1..1
    return torch.cat([(x[..., :K] - AMP_MEAN) / AMP_STD, p * v, v - 0.5], -1)


def block_pitch(x):
    """median pitch of the louder voiced frames of each block, held over unvoiced blocks. x: (B, T, 176)"""
    B, T, _ = x.shape
    f = x.reshape(B, T, NF, NFEAT)
    v, p = f[..., K + 1] > 0, f[..., K]
    lev = torch.where(v, f[..., :K].max(-1)[0], torch.tensor(-99.0))
    v = v & (lev > lev.max(-1, keepdim=True)[0] - 12 / AMP_STD)
    n = v.sum(-1)
    s = torch.where(v, p, torch.tensor(9.0)).sort(-1)[0]
    med = s.gather(-1, ((n - 1).clamp(min=0) // 2)[..., None])[..., 0]
    out, hold = [], torch.zeros(B)
    for t in range(T):
        hold = torch.where(n[:, t] > 0, med[:, t], hold)
        out.append(hold)
    return torch.stack(out, 1)[..., None]


def to_bits(v, nb):
    """v (..., len(nb)) in -1..1 -> Gray coded bits, +1 / -1, msb first"""
    out = []
    for i, b in enumerate(nb):
        q = torch.clamp(((v[..., i] + 1) / 2 * 2 ** b).floor(), 0, 2 ** b - 1).long()
        g = q ^ (q >> 1)
        out += [((g >> (b - 1 - k)) & 1) * 2.0 - 1 for k in range(b)]
    return torch.stack(out, -1)


def from_bits(y, nb):
    out, j = [], 0
    for b in nb:
        s, a = 0, None
        for k in range(b):
            # binary bit k is the XOR of Gray bits 0..k
            a = y[..., j + k] if a is None else -a * y[..., j + k]
            s = s + a * 2.0 ** -(k + 1)
        out.append(s); j += b
    return torch.stack(out, -1)


class Net(nn.Module):
    def __init__(s, H=192, layout='l2'):
        super().__init__()
        s.nb = LAYOUTS[layout]; D = len(s.nb); ni = NF * NFEAT; nd = 2 * D + 2 * PITCH_BITS + 2
        s.enc_in = nn.Linear(ni + 1, H)
        s.enc_gru = nn.GRU(H, H, batch_first=True)
        s.enc_out = nn.Linear(2 * H + ni + 1, D)
        s.dec_in = nn.Linear(nd, H)
        s.dec_gru = nn.GRU(H, H, batch_first=True)
        s.dec_hid = nn.Linear(2 * H, H)
        s.dec_out = nn.Linear(H + nd, ni)

    def encode(s, x):
        """(B, T, 176) -> pitch (B, T, 1), latents (B, T, D), both -1..1"""
        p = block_pitch(x)
        x = torch.cat([x, p], -1)
        u = torch.relu(s.enc_in(x))
        g, _ = s.enc_gru(u)
        return p, torch.tanh(s.enc_out(torch.cat([g, u, x], -1)))

    def bits(s, p, z):
        return torch.cat([to_bits(p, [PITCH_BITS]), to_bits(z, s.nb)], -1)

    def decode(s, y, z=None):
        """y: (B, T, 40) received bits.  Block t is decoded from the bits of
        blocks t and t+1.  z: encoder latents, for straight through gradients"""
        q = from_bits(y[..., PITCH_BITS:], s.nb)
        if z is not None: q = z + (q - z).detach()
        p = from_bits(y[..., :PITCH_BITS], [PITCH_BITS])
        a = torch.cat([q, y[..., :PITCH_BITS]], -1)
        nx = lambda c: torch.cat([c[:, 1:], torch.zeros_like(c[:, :1])], 1)
        pr = torch.cat([torch.zeros_like(p[:, :1]), p[:, :-1]], 1)
        d = torch.cat([a, nx(a), pr - p, nx(p) - p], -1)
        u = torch.relu(s.dec_in(d))
        g, _ = s.dec_gru(u)
        h = torch.relu(s.dec_hid(torch.cat([g, u], -1)))
        o = s.dec_out(torch.cat([h, d], -1))
        o = o.reshape(*o.shape[:2], NF, NFEAT)
        o = torch.cat([o[..., :K], o[..., K:K + 1] + p[..., None], o[..., K + 1:]], -1)
        return o.flatten(2)


def channel(b, p_clean=0.6, max_ber=0.06, p_loss=0.25):
    """b: +1/-1 bits.  For each sequence one of: no errors, hard decisions with
    bit errors (the error rate may be known, see codec2_decode_ber()), or soft
    decisions from an AWGN channel.  Some sequences also have lost blocks"""
    B, T, N = b.shape
    u = torch.rand(B, 1, 1)
    ber = max_ber * torch.rand(B, 1, 1)
    hard = b * torch.where(torch.rand(B, T, N) < ber, -1.0, 1.0)
    hard = torch.where(torch.rand(B, 1, 1) < 0.3, hard * (1 - 2 * ber), hard)
    sigma = 0.4 + 0.4 * torch.rand(B, 1, 1)
    soft = torch.tanh((b + sigma * torch.randn(B, T, N)) / sigma ** 2)
    y = torch.where(u < p_clean, b, torch.where(u < p_clean + (1 - p_clean) * 0.6, hard, soft))
    loss = torch.where(torch.rand(B, 1, 1) < p_loss, 0.2 * torch.rand(B, 1, 1), torch.zeros(1))
    return y * (torch.rand(B, T, 1) >= loss)


def loss_fn(y, x, w_pitch=2.0, w_v=0.15, peak=0.5):
    """x, y: (B, T, 176)"""
    # louder frames and spectral peaks matter more, background noise less.  Pitch
    # and voicing estimates mean little in frames 25dB below the speech level
    x = x.reshape(x.shape[0], -1, NFEAT)
    y = y.reshape(y.shape[0], -1, NFEAT)
    a = x[..., :K]
    lev = a.max(-1, keepdim=True)[0]
    rel = (lev - lev.max(1, keepdim=True)[0]) * AMP_STD
    w = 0.1 + 0.9 * torch.sigmoid((rel + 25) / 4)
    wp = 0.01 + torch.sigmoid((rel + 22) / 3)
    wk = w * torch.exp(peak * (a - lev))
    l_a = (wk * (y[..., :K] - a) ** 2).sum() / wk.sum()
    v = x[..., K + 1:] + 0.5
    # abs error with a cap: pitch estimator octave errors must not dominate
    d = (y[..., K:K + 1] - x[..., K:K + 1]).abs().clamp(max=0.2)
    l_p = (v * wp * d).sum() / (v * wp).sum()
    l_v = (wp * F.binary_cross_entropy_with_logits(y[..., K + 1:], v, reduction='none')).sum() / wp.sum()
    return l_a + w_pitch * l_p + w_v * l_v, l_a, l_p, l_v
