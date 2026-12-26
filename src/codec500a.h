/*---------------------------------------------------------------------------*\

  FILE........: codec500a.h
  DATE CREATED: December 2026

  Neural network quantiser for the Codec 2 500A mode.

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

#ifndef __CODEC500A__
#define __CODEC500A__

#include "newamp1.h"

#define C500A_NF 8                  /* 10ms frames in each 80ms block     */
#define C500A_NFEAT (NEWAMP1_K + 2) /* rate K amplitudes, pitch, voicing  */
#define C500A_NIN (C500A_NF * C500A_NFEAT)
#define C500A_PITCH_BITS 7 /* pitch, in the first bits of a block */
#define C500A_BITS 40      /* bits in each block                  */

/* A dense layer.  Weights are integers with a scale for each output: 8 bits,
   or 16 bits for the output layers, where rounding errors matter more.  One of
   w8 and w16 is NULL. */

typedef struct {
  int nin, nout;
  const signed char *w8; /* [nout][nin] */
  const short *w16;      /* [nout][nin] */
  const float *scale;    /* [nout]      */
  const float *bias;     /* [nout]      */
} C500A_LAYER;

/* Network, in codec500a_data.c which is written by train_500a/export.py */

typedef struct {
  int nh;            /* hidden layer size                          */
  int nz;            /* number of learned scalars                  */
  const int *z_bits; /* bits used to quantise each learned scalar  */
  C500A_LAYER enc_in, enc_gru_x, enc_gru_h, enc_out;
  C500A_LAYER dec_in, dec_gru_x, dec_gru_h, dec_hid, dec_out;
} C500A_NET;

extern const C500A_NET c500a_net;

/* Parameters of one 10ms frame */

typedef struct {
  float rate_K_vec[NEWAMP1_K]; /* spectral amplitudes in dB */
  float Wo;
  int voiced;
} C500A_FRAME;

#define C500A_MAX_NH 256

typedef struct {
  float enc_h[C500A_MAX_NH]; /* encoder GRU state                          */
  float enc_pitch;           /* last voiced pitch                          */
  float dec_h[C500A_MAX_NH]; /* decoder GRU state                          */
  float rx[C500A_BITS];      /* received bits of the previous block        */
  float rx_pitch;            /* pitch of the block before that             */
  int nrx;                   /* number of blocks received, stops at 1      */
} C500A_STATE;

void c500a_init(C500A_STATE *st);
int c500a_quantise(float v, int bits);
float c500a_dequantise(const float rx[], int bits);
void c500a_encode(C2CONST *c2const, C500A_STATE *st, int tx_bits[],
                  const C500A_FRAME frames[]);
int c500a_decode(C2CONST *c2const, C500A_STATE *st, C500A_FRAME frames[],
                 const float rx[]);

#endif
