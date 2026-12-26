#!/usr/bin/env python3
"""Write a trained 500A network as C.  usage: export.py model.pt codec500a_data.c

Weights are quantised to 8 bits (16 bits for the output layers), with a scale
for each output of each layer."""
import sys
import numpy as np
import torch
from model import LAYOUTS

HEADER = """/* THIS IS A GENERATED FILE, written by train_500a/export.py.

   Neural network weights for the Codec 2 500A mode, see codec500a.c.

   This file is under the LGPL. See the file COPYING. */

#include <stddef.h>

#include "codec2.h"
#include "codec500a.h"

#if CODEC2_MODE_500A_EN

/* clang-format off */

"""


def quantise(w, bits=8):
    peak = 2 ** (bits - 1) - 1
    scale = np.maximum(np.abs(w).max(1), 1e-9) / peak
    return np.clip(np.round(w / scale[:, None]), -peak, peak).astype(int), scale


def wrap(vals, width=78):
    lines, cur = [], ''
    for v in vals:
        if len(cur) + len(v) + 1 > width:
            lines.append(cur); cur = ''
        cur += v + ','
    return '\n'.join(lines + [cur])


def layers(sd):
    n = lambda k: sd[k].numpy()
    for name in ('enc_in', 'enc_gru_x', 'enc_gru_h', 'enc_out', 'dec_in', 'dec_gru_x', 'dec_gru_h', 'dec_hid', 'dec_out'):
        if '_gru_' in name:
            g, t = name[:-2], {'x': 'ih', 'h': 'hh'}[name[-1]]
            yield name, n(f'{g}.weight_{t}_l0'), n(f'{g}.bias_{t}_l0')
        else:
            yield name, n(f'{name}.weight'), n(f'{name}.bias')


if __name__ == '__main__':
    c = torch.load(sys.argv[1]); nb = LAYOUTS[c['layout']]
    with open(sys.argv[2], 'w') as f:
        f.write(HEADER); init = []
        for name, w, b in layers(c['sd']):
            wide = name in ('enc_out', 'dec_out')
            q, s = quantise(w, 16 if wide else 8)
            f.write(f'static const {"short" if wide else "signed char"} {name}_w[] = {{\n' + wrap(str(v) for v in q.flat) + '\n};\n')
            f.write(f'static const float {name}_s[] = {{\n' + wrap('%.6g' % v if '.' in '%.6g' % v or 'e' in '%.6g' % v else '%.6g.0' % v for v in s) + '\n};\n')
            f.write(f'static const float {name}_b[] = {{\n' + wrap('%.6g' % v if '.' in '%.6g' % v or 'e' in '%.6g' % v else '%.6g.0' % v for v in b) + '\n};\n')
            init.append(f'    {{{w.shape[1]}, {w.shape[0]}, {"NULL, " + name + "_w" if wide else name + "_w, NULL"}, {name}_s, {name}_b}}')
        f.write('static const int z_bits[] = {' + ', '.join(map(str, nb)) + '};\n\n')
        f.write(f'const C500A_NET c500a_net = {{\n    {c["H"]}, {len(nb)}, z_bits,\n' + ',\n'.join(init) + '};\n\n#else\n\nconst C500A_NET c500a_net = {0};\n\n#endif\n')
