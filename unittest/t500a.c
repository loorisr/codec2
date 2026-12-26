/*---------------------------------------------------------------------------*\

  FILE........: t500a.c
  DATE CREATED: December 2026

  Tests for the Codec 2 500A mode:

    1. scalar quantiser: every index round trips through Gray code and the
       dequantiser, neighbouring indexes differ by one bit, and an erased
       scalar decodes to 0
    2. the C port of the network against reference vectors saved by the
       PyTorch model (train_500a/ref.py): the encoder's bits, and the frames
       decoded from the reference bits
    3. channel interface: the output for soft decisions that are certain is
       the same as for hard decisions, a frame with ber_est = 0.5 is decoded
       without looking at its bits, and codec2_get_energy() doesn't disturb
       the decoder
    4. bit errors and lost frames: the output level stays sensible, and the
       decoder recovers when they stop

  Usage: t500a speechFile refFile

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

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "codec2.h"
#include "codec2_internal.h"

#define NSAM 640
#define NBYTES 5
#define MAX_BLOCKS 500

static int fails = 0;

static void check(const char *name, float value, float min, float max) {
  int ok = (value >= min) && (value <= max); /* false for NaN */
  printf("%-44s %8.4f (%g to %g) %s\n", name, value, min, max,
         ok ? "PASS" : "FAIL");
  if (!ok) fails++;
}

static void test_scalar(void) {
  int errors = 0, neighbours = 0;
  float erased[C500A_PITCH_BITS] = {0};
  for (int bits = 1; bits <= C500A_PITCH_BITS; bits++) {
    int prev = 0;
    for (int i = 0; i < (1 << bits); i++) {
      int gray = i ^ (i >> 1), diff = gray ^ prev;
      float rx[C500A_PITCH_BITS], v;
      for (int k = 0; k < bits; k++)
        rx[k] = ((gray >> (bits - 1 - k)) & 1) ? 1.0 : -1.0;
      v = c500a_dequantise(rx, bits);
      if (fabsf(v - ((2 * i + 1) / (float)(1 << bits) - 1)) > 1E-6) errors++;
      if (c500a_quantise(v, bits) != i) errors++;
      if (i && (diff & (diff - 1))) neighbours++;
      prev = gray;
    }
    if (c500a_dequantise(erased, bits) != 0.0) errors++;
  }
  if (c500a_quantise(-1.5, 3) != 0 || c500a_quantise(1.5, 3) != 7) errors++;
  check("scalar quantiser errors", errors, 0, 0);
  check("Gray code neighbours > 1 bit apart", neighbours, 0, 0);
}

/* reference file: number of blocks, then for each block the 40 bits and the
   frames decoded in the call for that block (none for the first) */

static void test_reference(const unsigned char bits[][NBYTES], int nblocks,
                           const char *fn) {
  FILE *f = fopen(fn, "rt");
  int nref = 0, bit_diffs = 0, nbits = 0, v_diffs = 0, nframes = 0, npitch = 0;
  float se = 0.0, pitch = 0.0;
  C500A_STATE st;
  struct CODEC2 *c2 = codec2_create(CODEC2_MODE_500A);

  if (f == NULL || fscanf(f, "%d", &nref) != 1 || nref > nblocks) {
    fprintf(stderr, "Error reading %s\n", fn);
    exit(1);
  }
  c500a_init(&st);
  for (int b = 0; b < nref; b++) {
    float rx[C500A_BITS];
    C500A_FRAME frames[C500A_NF];
    for (int i = 0; i < C500A_BITS; i++) {
      int bit;
      if (fscanf(f, "%1d", &bit) != 1) exit(1);
      rx[i] = bit ? 1.0 : -1.0;
      bit_diffs += bit != ((bits[b][i / 8] >> (7 - i % 8)) & 1);
      nbits++;
    }
    if (!c500a_decode(&c2->c2const, &st, frames, rx)) continue;
    for (int i = 0; i < C500A_NF; i++, nframes++) {
      float x, Wo;
      int voiced;
      for (int k = 0; k < NEWAMP1_K; k++) {
        if (fscanf(f, "%f", &x) != 1) exit(1);
        se += (x - frames[i].rate_K_vec[k]) * (x - frames[i].rate_K_vec[k]);
      }
      if (fscanf(f, "%f %d", &Wo, &voiced) != 2) exit(1);
      v_diffs += voiced != frames[i].voiced;
      if (voiced && frames[i].voiced) {
        pitch += fabsf(frames[i].Wo / Wo - 1.0);
        npitch++;
      }
    }
  }
  fclose(f);
  codec2_destroy(c2);

  check("encoder bits, fraction not as reference", (float)bit_diffs / nbits, 0,
        0.02);
  check("decoder amplitudes, rms error (dB)", sqrtf(se / (nframes * NEWAMP1_K)),
        0, 0.25);
  check("decoder pitch, mean relative error", pitch / npitch, 0, 0.003);
  check("decoder voicing, fraction not as reference", (float)v_diffs / nframes,
        0, 0.02);
}

/* level of blocks a to b-1 in dB */

static float level(const short x[], int a, int b) {
  double e = 1.0;
  for (int i = a * NSAM; i < b * NSAM; i++) e += (double)x[i] * x[i];
  return 10.0 * log10(e / ((b - a) * NSAM));
}

static void test_channel(const unsigned char bits[][NBYTES], int nblocks) {
  struct CODEC2 *hard = codec2_create(CODEC2_MODE_500A);
  struct CODEC2 *soft = codec2_create(CODEC2_MODE_500A);
  struct CODEC2 *lost[2] = {codec2_create(CODEC2_MODE_500A),
                            codec2_create(CODEC2_MODE_500A)};
  short out[4][NSAM];
  float softdec[C500A_BITS];
  int soft_diffs = 0, lost_diffs = 0;

  codec2_set_softdec(soft, softdec);
  for (int b = 0; b < nblocks; b++) {
    /* the phases of unvoiced speech use a shared random number generator, so
       just compare the parameters, which the decoder has in its state */
    unsigned char garbage[NBYTES];
    float ber_est = (b % 5) == 3 ? 0.5 : 0.0;
    for (int i = 0; i < C500A_BITS; i++)
      softdec[i] = 1.0 - 2.0 * ((bits[b][i / 8] >> (7 - i % 8)) & 1);
    for (int i = 0; i < NBYTES; i++)
      garbage[i] = ber_est > 0.0 ? rand() & 0xff : bits[b][i];
    codec2_decode(hard, out[0], bits[b]);
    codec2_get_energy(hard, bits[b]);
    codec2_decode(soft, out[1], bits[b]);
    codec2_decode_ber(lost[0], out[2], bits[b], ber_est);
    codec2_decode_ber(lost[1], out[3], garbage, ber_est);
    soft_diffs += memcmp(&hard->c500a, &soft->c500a, sizeof(C500A_STATE)) != 0;
    for (int i = 0; i < c500a_net.nh; i++)
      lost_diffs += lost[0]->c500a.dec_h[i] != lost[1]->c500a.dec_h[i];
  }
  check("soft and hard decisions differ", soft_diffs, 0, 0);
  check("bits of a lost frame used", lost_diffs, 0, 0);

  codec2_destroy(hard);
  codec2_destroy(soft);
  codec2_destroy(lost[0]);
  codec2_destroy(lost[1]);
}

/* errors in the first half of the file only */

static void test_errors(const unsigned char bits[][NBYTES], int nblocks,
                        const short clean[], float ber, int lose_every) {
  struct CODEC2 *c2 = codec2_create(CODEC2_MODE_500A);
  short *out = malloc(sizeof(short) * NSAM * nblocks);
  char s[80];

  for (int b = 0; b < nblocks; b++) {
    unsigned char rx[NBYTES];
    int errors = b < nblocks / 2;
    memcpy(rx, bits[b], NBYTES);
    for (int i = 0; i < C500A_BITS && errors; i++)
      if (rand() < ber * RAND_MAX) rx[i / 8] ^= 1 << (7 - i % 8);
    codec2_decode_ber(c2, &out[b * NSAM], rx,
                      errors && lose_every && (b % lose_every) == 0 ? 0.5 : 0);
  }

  int h = nblocks / 2, r = h + 6; /* time to recover: 0.5 seconds */
  sprintf(s, "%3.0f%% BER, 1 in %d lost: level change (dB)", ber * 100,
          lose_every);
  check(s, level(out, 1, h) - level(clean, 1, h), -6, 4);
  check("    0.5s after the errors stop (dB)",
        level(out, r, nblocks) - level(clean, r, nblocks), -0.5, 0.5);
  free(out);
  codec2_destroy(c2);
}

int main(int argc, char *argv[]) {
  static short in[MAX_BLOCKS][NSAM], out[MAX_BLOCKS][NSAM];
  static unsigned char bits[MAX_BLOCKS][NBYTES];
  int nblocks = 0;
  FILE *f;

  if (argc != 3 || (f = fopen(argv[1], "rb")) == NULL) {
    fprintf(stderr, "usage: %s speechFile refFile\n", argv[0]);
    exit(1);
  }

  struct CODEC2 *c2 = codec2_create(CODEC2_MODE_500A);
  check("bits per frame", codec2_bits_per_frame(c2), 40, 40);
  check("samples per frame", codec2_samples_per_frame(c2), NSAM, NSAM);
  while (nblocks < MAX_BLOCKS && fread(in[nblocks], 2, NSAM, f) == NSAM) {
    codec2_encode(c2, bits[nblocks], in[nblocks]);
    codec2_decode(c2, out[nblocks], bits[nblocks]);
    nblocks++;
  }
  fclose(f);
  codec2_destroy(c2);

  check("first frame is silent (dB)", level(out[0], 0, 1), -99, 0);
  check("output level - input level (dB)",
        level(out[0], 1, nblocks) - level(in[0], 0, nblocks - 1), -4, 4);

  test_scalar();
  test_reference(bits, nblocks, argv[2]);
  test_channel(bits, nblocks);
  srand(1);
  test_errors(bits, nblocks, out[0], 0.05, 0);
  test_errors(bits, nblocks, out[0], 0.0, 5);

  printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
