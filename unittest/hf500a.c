/*---------------------------------------------------------------------------*\

  FILE........: hf500a.c

  Sends Codec 2 500A or 700C over a simulated HF channel, to test 500A as it
  would be used on air, and to compare it with 700C at the same transmit power
  and bandwidth.  Both use the FreeDV 700D OFDM waveform and its (224,112) LDPC
  code, in packets of 160ms:

    700C: 4 frames of 28 bits, as FreeDV 700D.
    500A: 2 frames of 40 bits.  The 32 unused data bits of the LDPC code are
          known to the receiver so aren't sent, that leaves room to send the
          first 16 bits (the pitch, and 9 more) of each frame twice.

  This is a test program, not the definition of an on air mode.

  tx reads bits from c2enc --bitperchar, and writes modem samples.  rx reads
  modem samples, and writes soft decisions for c2dec --softdec.  A lost packet
  is a packet of 0s.

    c2enc 500A in.raw - --bitperchar | hf500a tx 500A | ch - - --No -18 |
    hf500a rx 500A | c2dec 500A - out.raw --softdec

\*---------------------------------------------------------------------------*/

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "codec2_ofdm.h"
#include "gp_interleaver.h"
#include "interldpc.h"
#include "ldpc_codes.h"
#include "ofdm_internal.h"

#define NCODED 224        /* coded bits in a packet */
#define NSYM (NCODED / 2) /* QPSK symbols in a packet */
#define NDATA_500A 80     /* codec bits in a packet */
#define NDATA_700C 112
#define NREPEAT 32           /* 500A bits that are sent twice */
#define MAX_FAILED_CHECKS 14 /* more than this: LDPC output not reliable */

/* index of the 500A codec bit that is sent again as repeat bit i */
static int repeat_index(int i) { return i < 16 ? i : 40 + (i - 16); }

static void tx(struct OFDM *ofdm, struct LDPC *ldpc, int ndata) {
  int nsam = ofdm_get_samples_per_packet(ofdm);
  unsigned char bits[NDATA_700C];
  uint8_t txt_bits[ofdm->ntxtbits];
  memset(txt_bits, 0, sizeof(txt_bits));

  while (fread(bits, 1, ndata, stdin) == (size_t)ndata) {
    int codeword[NCODED];
    ldpc_encode_frame(ldpc, codeword, bits);
    for (int i = ldpc->coded_bits_per_frame; i < NCODED; i++)
      codeword[i] = bits[repeat_index(i - ldpc->coded_bits_per_frame)];

    COMP syms[NSYM], syms_inter[NSYM];
    complex float packet[ofdm_get_bits_per_packet(ofdm) / 2], sams[nsam];
    qpsk_modulate_frame(syms, codeword, NSYM);
    gp_interleave_comp(syms_inter, syms, NSYM);
    ofdm_assemble_qpsk_modem_packet_symbols(ofdm, packet, syms_inter, txt_bits);
    ofdm_txframe(ofdm, sams, packet);

    short out[nsam];
    for (int i = 0; i < nsam; i++) out[i] = crealf(sams[i]);
    fwrite(out, sizeof(short), nsam, stdout);
  }
}

/* demodulated symbols of one packet to soft decisions, -1..1, -1 is a 1 bit */
static void decode_packet(struct OFDM *ofdm, struct LDPC *ldpc, int ndata,
                          float soft[]) {
  COMP syms[NSYM], syms_inter[NSYM];
  float amps[NSYM], amps_inter[NSYM], llr[NCODED];
  short txt_bits[ofdm->ntxtbits];
  ofdm_disassemble_qpsk_modem_packet(ofdm, ofdm->rx_np, ofdm->rx_amp,
                                     syms_inter, amps_inter, txt_bits);
  gp_deinterleave_comp(syms, syms_inter, NSYM);
  gp_deinterleave_float(amps, amps_inter, NSYM);

  /* FreeDV 700D uses a fixed Es/No, that also works best for 700C here.  500A
     uses the LLRs as soft decisions, so needs a measured one. */
  float EsNo = 3.0;
  if (ndata == NDATA_500A) {
    EsNo = powf(10.0, ofdm_esno_est_calc(ofdm->rx_np, NSYM) / 10.0);
    EsNo = fmaxf(0.3, fminf(30.0, EsNo));
  }
  symbols_to_llrs(llr, syms, amps, EsNo, ofdm->mean_amp, NSYM);
  for (int i = ldpc->coded_bits_per_frame; i < NCODED; i++)
    llr[repeat_index(i - ldpc->coded_bits_per_frame)] += llr[i];

  uint8_t bits[NCODED];
  int checks = 0, iter;
  ldpc_decode_frame(ldpc, &checks, &iter, bits, llr);

  /* If LDPC decoding fails, about 13% of its bits are wrong.  Mix in the
     channel LLRs so 500A knows which bits to trust.  The weights were fitted to
     measured bit errors.  700C only uses the sign. */
  int failed = ldpc->NumberParityBits - checks > MAX_FAILED_CHECKS;
  for (int i = 0; i < ndata; i++) {
    soft[i] = 1.0 - 2.0 * bits[i];
    if (failed && ndata == NDATA_500A)
      soft[i] = 0.4 * soft[i] + 0.5 * tanhf(llr[i] / 2.0);
  }
}

static void rx(struct OFDM *ofdm, struct LDPC *ldpc, int ndata) {
  short in[ofdm_get_max_samples_per_frame(ofdm)];
  uint8_t rx_uw[ofdm->nuwbits];
  memset(rx_uw, 0, sizeof(rx_uw));
  int rx_bits[ofdm_get_bits_per_packet(ofdm)];
  float soft[NDATA_700C], lost[NDATA_700C] = {0};
  int nsam = ofdm_get_samples_per_packet(ofdm);
  int nin = ofdm_get_nin(ofdm), npackets = 0, nlost = 0;
  long t = 0, t_first = -1;

  while (fread(in, sizeof(short), nin, stdin) == (size_t)nin) {
    t += nin;
    if (ofdm->sync_state == search)
      ofdm_sync_search_shorts(ofdm, in, ofdm->amp_scale / 2.0f);
    if (ofdm->sync_state != search) {
      int synced_before = ofdm->sync_state == synced;
      ofdm_demod_shorts(ofdm, rx_bits, in, ofdm->amp_scale / 2.0f);
      ofdm_extract_uw(ofdm, ofdm->rx_np, ofdm->rx_amp, rx_uw);
      if (synced_before) {
        /* keep time with the transmitter: fill in packets without sync */
        if (t_first < 0) t_first = t - (t / nsam) * nsam;
        int n = lroundf((float)(t - t_first) / nsam);
        for (; npackets < n; npackets++, nlost++)
          fwrite(lost, sizeof(float), ndata, stdout);
        if (npackets == n) {
          decode_packet(ofdm, ldpc, ndata, soft);
          fwrite(soft, sizeof(float), ndata, stdout);
          npackets++;
        }
      }
    }
    nin = ofdm_get_nin(ofdm);
    ofdm_sync_state_machine(ofdm, rx_uw);
  }
  fprintf(stderr, "hf500a: packets: %d without sync: %d\n", npackets, nlost);
}

int main(int argc, char *argv[]) {
  if (argc != 3 || (strcmp(argv[1], "tx") && strcmp(argv[1], "rx")) ||
      (strcmp(argv[2], "500A") && strcmp(argv[2], "700C"))) {
    fprintf(stderr, "usage: %s tx|rx 500A|700C < in > out\n", argv[0]);
    return 1;
  }
  int ndata = strcmp(argv[2], "500A") ? NDATA_700C : NDATA_500A;

  struct OFDM_CONFIG config;
  ofdm_init_mode("700D", &config);
  struct OFDM *ofdm = ofdm_create(&config);
  struct LDPC ldpc;
  ldpc_codes_setup(&ldpc, "HRA_112_112");
  if (ndata == NDATA_500A) {
    ldpc.protection_mode = LDPC_PROT_2020; /* unused data bits aren't sent */
    set_data_bits_per_frame(&ldpc, ndata);
  }

  if (!strcmp(argv[1], "tx"))
    tx(ofdm, &ldpc, ndata);
  else
    rx(ofdm, &ldpc, ndata);

  ofdm_destroy(ofdm);
  return 0;
}
