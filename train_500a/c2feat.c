/* c2feat: speech (16 bit, 8 kHz) to 500A training features.
   usage: c2feat list.txt out.f32
   For each file in the list writes 22 floats per 10ms frame: 20 rate K
   amplitudes (dB), Wo, voicing.  Only whole 80ms blocks are used. */
#include <stdio.h>
#include <stdlib.h>

#include "codec2.h"
#include "codec2_internal.h"
#include "defines.h"
#include "newamp1.h"

int main(int argc, char *argv[]) {
  char fn[1024];
  short s[640];
  float f[22];
  if (argc != 3) return 1;
  FILE *l = fopen(argv[1], "r"), *o = fopen(argv[2], "wb");
  if (!l || !o) return 1;
  while (fscanf(l, "%1023s", fn) == 1) {
    FILE *fs = fopen(fn, "rb");
    if (!fs) return 1;
    struct CODEC2 *c2 = codec2_create(CODEC2_MODE_700C);
    while (fread(s, 2, 640, fs) == 640)
      for (int i = 0; i < 8; i++) {
        MODEL m;
        analyse_one_frame(c2, &m, s + 80 * i);
        resample_const_rate_f(&c2->c2const, &m, f, c2->rate_K_sample_freqs_kHz,
                              20);
        f[20] = m.Wo;
        f[21] = m.voiced;
        fwrite(f, 4, 22, o);
      }
    codec2_destroy(c2);
    fclose(fs);
  }
  fclose(o);
  return 0;
}
