#!/usr/bin/env bash
#
# Send 500A over simulated HF channels with an OFDM modem and LDPC FEC (see
# hf500a.c), and check the bit error rate at the input of the 500A decoder.
#
# For manual run outside of ctest:
#   cd codec2/unittest
#   PATH=$PATH:../build_linux/src:../build_linux/unittest ./test_500a_hf.sh ../build_linux/unittest

set -e
fading_dir=$1
tmp=$(mktemp -d)
trap 'rm -rf $tmp' EXIT

# 50 seconds, the fading files are 60 seconds
head -c 800000 ../raw/ve9qrp.raw > $tmp/in.raw
c2enc 500A $tmp/in.raw $tmp/tx_bits --bitperchar
hf500a tx 500A < $tmp/tx_bits > $tmp/tx.raw

# max_ber "ch options"
run() {
  ch $tmp/tx.raw $tmp/rx.raw $2 -f 10 --fading_dir $fading_dir
  hf500a rx 500A < $tmp/rx.raw > $tmp/soft_bits
  c2dec 500A $tmp/soft_bits $tmp/out.raw --softdec
  python3 -c "
import sys, array
tx = open('$tmp/tx_bits', 'rb').read()
rx = array.array('f')
with open('$tmp/soft_bits', 'rb') as f: rx.frombytes(f.read())
n = 80  # bits in a packet
tx = [tx[i:i+n] for i in range(0, len(tx), n)]
rx = [rx[i:i+n] for i in range(0, len(rx), n)]
def ber(delay):  # lost packets count as 50% bit errors
    e = [0.5*n if not any(r) else sum((r[k] < 0) != t[k] for k in range(n)) for t, r in zip(tx[5:], rx[5+delay:])]
    return sum(e)/(n*len(e))
b = min(ber(d) for d in range(4))
ok = b <= $1 and len(rx) >= len(tx) - 1
print('ch $2: %d packets, BER %.4f %s' % (len(rx), b, 'PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)"
}

run 0.002 "--No -14"
run 0.05 "--No -18 --mpp"
