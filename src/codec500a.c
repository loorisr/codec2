/*---------------------------------------------------------------------------*\

  FILE........: codec500a.c
  DATE CREATED: December 2026

  Neural network quantiser for the Codec 2 500A mode.

  The speech model is the one used by 700C: rate K amplitudes, pitch and
  voicing, analysed every 10ms.  700C sends one 10ms frame in four, and
  interpolates.  500A codes all of the 10ms frames in an 80ms block jointly in
  40 bits: a 7 bit pitch, and learned scalars that carry everything else
  (amplitudes, energy, voicing, and the movement of the pitch).

  500A is designed for radio channels:

  + The bit rate is fixed, and the scalars are Gray coded.
  + The decoder works on real valued bits in the range -1..1: the expected
    value of the bit given what the demodulator knows.  A hard decision is
    +/-1, a soft decision is tanh(LLR/2), and a bit that wasn't received is 0.
  + Each block is decoded using the bits of the next block as well, so a lost
    block is interpolated from both sides.  This adds 80ms of delay.
  + The decoder memory fades, so it recovers from errors.

  The network is two small Gated Recurrent Units (GRUs), one each for the
  encoder and decoder, with a few dense layers.  It runs 12.5 times a second,
  so the CPU load is small compared to the rest of Codec 2.

\*---------------------------------------------------------------------------*/

/*
  All rights reserved.

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU Lesser General Public License version 2.1, as
  published by the Free Software Foundation.  This program is
  distributed in the hope that it will be useful, but WITHOUT ANY
  WARRANTY; without even the implied warranty of MERCHANTABILITY or
  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
  License for more details.

  You should have received a copy of the GNU Lesser General Public License
  along with this program; if not, see <http://www.gnu.org/licenses/>.
*/

#include "codec500a.h"

#include <assert.h>
#include <math.h>
#include <string.h>

#include "defines.h"

/* These scale the features to about -1..1, and must match
   train_500a/model.py */

#define AMP_MEAN 30.0f
#define AMP_STD 15.0f
#define PITCH_OCTAVES 3.0f   /* 50 to 400 Hz */
#define PITCH_LEVEL_DB 12.0f /* ignore pitch of frames this far below peak */

/* Largest input to any layer: enc_out, two hidden vectors and the features */

#define MAX_IN (2 * C500A_MAX_NH + C500A_NIN + 1)

void c500a_init(C500A_STATE *st) { memset(st, 0, sizeof(C500A_STATE)); }

/*---------------------------------------------------------------------------*\

                                 NETWORK

\*---------------------------------------------------------------------------*/

static void dense(const C500A_LAYER *l, float y[], const float x[]) {
  for (int i = 0; i < l->nout; i++) {
    float sum = 0.0;
    if (l->w16 != NULL) {
      const short *w = &l->w16[i * l->nin];
      for (int j = 0; j < l->nin; j++) sum += w[j] * x[j];
    } else {
      const signed char *w = &l->w8[i * l->nin];
      for (int j = 0; j < l->nin; j++) sum += w[j] * x[j];
    }
    y[i] = sum * l->scale[i] + l->bias[i];
  }
}

static void relu(float x[], int n) {
  for (int i = 0; i < n; i++)
    if (x[i] < 0.0) x[i] = 0.0;
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* The layers have the outputs for the reset gate, update gate and new state
   one after the other, as in PyTorch */

static void gru(const C500A_LAYER *lx, const C500A_LAYER *lh, float h[],
                const float x[]) {
  int nh = lh->nin;
  float gx[3 * C500A_MAX_NH], gh[3 * C500A_MAX_NH];

  dense(lx, gx, x);
  dense(lh, gh, h);
  for (int i = 0; i < nh; i++) {
    float reset = sigmoid(gx[i] + gh[i]);
    float update = sigmoid(gx[nh + i] + gh[nh + i]);
    float new_h = tanhf(gx[2 * nh + i] + reset * gh[2 * nh + i]);
    h[i] = (1.0f - update) * new_h + update * h[i];
  }
}

/*---------------------------------------------------------------------------*\

                             SCALAR QUANTISER

\*---------------------------------------------------------------------------*/

/* Uniform quantiser for v in the range -1..1 */

int c500a_quantise(float v, int bits) {
  int levels = 1 << bits;
  int index = floorf((v + 1.0f) * 0.5f * levels);
  if (index < 0) index = 0;
  if (index > levels - 1) index = levels - 1;
  return index;
}

/* Dequantiser for real valued Gray coded bits, MSB first, each in the range
   -1..1.  Bit k of the binary index is the XOR of Gray bits 0 to k, which is a
   product for bits that are +/-1.  If the bits are the expected values of
   independent bits, then the output is the expected value of the scalar. */

float c500a_dequantise(const float rx[], int bits) {
  float b = rx[0], step = 0.5, v = b * step;
  for (int k = 1; k < bits; k++) {
    b *= -rx[k];
    step *= 0.5f;
    v += b * step;
  }
  return v;
}

/* Gray code the index of a scalar, MSB first */

static int put_bits(int tx_bits[], float v, int bits) {
  int index = c500a_quantise(v, bits);
  int gray = index ^ (index >> 1);
  for (int k = 0; k < bits; k++) tx_bits[k] = (gray >> (bits - 1 - k)) & 1;
  return bits;
}

/*---------------------------------------------------------------------------*\

                                 ENCODER

\*---------------------------------------------------------------------------*/

static float max_amp_dB(const C500A_FRAME *f) {
  float peak = f->rate_K_vec[0];
  for (int k = 1; k < NEWAMP1_K; k++)
    if (f->rate_K_vec[k] > peak) peak = f->rate_K_vec[k];
  return peak;
}

/* Map 50..400 Hz to -1..1 on a log scale */

static float normalise_Wo(C2CONST *c2const, float Wo) {
  if (Wo < c2const->Wo_min) Wo = c2const->Wo_min;
  return log2f(Wo / c2const->Wo_min) * 2.0f / PITCH_OCTAVES - 1.0f;
}

/* One pitch for the block: the median (the lower one of the middle two) over
   the louder voiced frames, which ignores the odd octave error.  If there are
   no voiced frames we hold the last pitch. */

static float block_pitch(const C500A_FRAME frames[], const float pitch[],
                         float prev) {
  float peak = -1E32, sorted[C500A_NF];
  int i, j, n = 0;

  for (i = 0; i < C500A_NF; i++)
    if (frames[i].voiced) peak = fmaxf(peak, max_amp_dB(&frames[i]));

  for (i = 0; i < C500A_NF; i++) {
    if (!frames[i].voiced || max_amp_dB(&frames[i]) <= peak - PITCH_LEVEL_DB)
      continue;
    for (j = n++; j > 0 && sorted[j - 1] > pitch[i]; j--)
      sorted[j] = sorted[j - 1];
    sorted[j] = pitch[i];
  }

  return n ? sorted[(n - 1) / 2] : prev;
}

/* Encodes C500A_NF frames into C500A_BITS bits */

void c500a_encode(C2CONST *c2const, C500A_STATE *st, int tx_bits[],
                  const C500A_FRAME frames[]) {
  const C500A_NET *net = &c500a_net;
  int nh = net->nh, n = 0;
  float in[MAX_IN], z[C500A_BITS], pitch[C500A_NF];

  assert(nh <= C500A_MAX_NH);

  /* enc_out needs the GRU state, the first layer, and the features */

  float *u = &in[nh], *x = &in[2 * nh];

  for (int i = 0; i < C500A_NF; i++) {
    float *f = &x[i * C500A_NFEAT];
    pitch[i] = normalise_Wo(c2const, frames[i].Wo);
    for (int k = 0; k < NEWAMP1_K; k++)
      f[k] = (frames[i].rate_K_vec[k] - AMP_MEAN) / AMP_STD;
    f[NEWAMP1_K] = frames[i].voiced ? pitch[i] : 0.0;
    f[NEWAMP1_K + 1] = frames[i].voiced ? 0.5 : -0.5;
  }
  st->enc_pitch = block_pitch(frames, pitch, st->enc_pitch);
  x[C500A_NIN] = st->enc_pitch;

  dense(&net->enc_in, u, x);
  relu(u, nh);
  gru(&net->enc_gru_x, &net->enc_gru_h, st->enc_h, u);
  memcpy(in, st->enc_h, sizeof(float) * nh);
  dense(&net->enc_out, z, in);

  n += put_bits(&tx_bits[n], st->enc_pitch, C500A_PITCH_BITS);
  for (int i = 0; i < net->nz; i++)
    n += put_bits(&tx_bits[n], tanhf(z[i]), net->z_bits[i]);
  assert(n == C500A_BITS);
}

/*---------------------------------------------------------------------------*\

                                 DECODER

\*---------------------------------------------------------------------------*/

/* Dequantise the learned scalars, followed by the bits of the pitch, which
   tell the network how far the pitch can be trusted */

static int unpack_block(const C500A_NET *net, float out[], const float rx[]) {
  int n = C500A_PITCH_BITS, i;
  for (i = 0; i < net->nz; i++) {
    out[i] = c500a_dequantise(&rx[n], net->z_bits[i]);
    n += net->z_bits[i];
  }
  for (int k = 0; k < C500A_PITCH_BITS; k++) out[i++] = rx[k];
  return i;
}

/*
  Decodes the C500A_BITS real valued bits of a block into C500A_NF frames.  As
  each block is decoded using the bits of the one after, the frames are those
  of the previous block.  Returns 0 on the first call, as there is no previous
  block.
*/

int c500a_decode(C2CONST *c2const, C500A_STATE *st, C500A_FRAME frames[],
                 const float rx[]) {
  const C500A_NET *net = &c500a_net;
  int nh = net->nh, n = 0, ready = st->nrx;
  float in[MAX_IN], hid[C500A_MAX_NH], out[C500A_NIN];

  assert(nh <= C500A_MAX_NH);

  if (ready) {
    float pitch = c500a_dequantise(st->rx, C500A_PITCH_BITS);
    float next_pitch = c500a_dequantise(rx, C500A_PITCH_BITS);
    float *d = &in[nh];

    n = unpack_block(net, d, st->rx);
    n += unpack_block(net, &d[n], rx);
    d[n++] = st->rx_pitch - pitch;
    d[n++] = next_pitch - pitch;
    assert(n == net->dec_in.nin);

    dense(&net->dec_in, hid, d);
    relu(hid, nh);
    gru(&net->dec_gru_x, &net->dec_gru_h, st->dec_h, hid);

    float gu[2 * C500A_MAX_NH];
    memcpy(gu, st->dec_h, sizeof(float) * nh);
    memcpy(&gu[nh], hid, sizeof(float) * nh);
    dense(&net->dec_hid, in, gu);
    relu(in, nh);
    dense(&net->dec_out, out, in);

    for (int i = 0; i < C500A_NF; i++) {
      float *f = &out[i * C500A_NFEAT];
      for (int k = 0; k < NEWAMP1_K; k++)
        frames[i].rate_K_vec[k] = f[k] * AMP_STD + AMP_MEAN;
      frames[i].voiced = f[NEWAMP1_K + 1] > 0.0;
      if (frames[i].voiced) {
        float p = f[NEWAMP1_K] + pitch;
        if (p < -1.0) p = -1.0;
        if (p > 1.0) p = 1.0;
        frames[i].Wo =
            c2const->Wo_min * powf(2.0f, (p + 1.0f) * PITCH_OCTAVES / 2.0f);
      } else
        frames[i].Wo = TWO_PI / 100.0; /* as per 700C */
    }

    st->rx_pitch = pitch;
  }

  memcpy(st->rx, rx, sizeof(float) * C500A_BITS);
  st->nrx = 1;

  return ready;
}
