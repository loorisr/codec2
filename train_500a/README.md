# Training the Codec 2 500A network

These scripts wrote `src/codec500a_data.c`. They aren't needed to build or use Codec 2.

**Retraining changes the meaning of the bits.** An encoder and decoder must use the same `codec500a_data.c`, so a retrained network is a new, incompatible mode.

| File | Description |
| --- | --- |
| `c2feat.c` | Runs the Codec 2 analysis on speech files, and writes the parameters of each 10ms frame |
| `prepare.py` | Speech corpora to training features. Simulates microphones, band limits and noise |
| `model.py` | The network, quantiser, simulated channels and loss function |
| `train.py` | Training |
| `export.py` | Writes a trained network as `codec500a_data.c`, with 8 bit weights |
| `ref.py` | Writes `unittest/t500a_ref.txt`, used to test the C port |
| `evaluate.py` | PESQ and ESTOI of Codec 2 modes on speech files, with and without channel errors |

## Method

The features are those of 700C: 20 amplitudes in dB on a mel scale, pitch and voicing, every 10ms. The encoder network maps 8 frames to a set of numbers in -1..1, which are uniformly quantised and Gray coded. The pitch is quantised separately, as small errors are easy to hear. The decoder network maps the bits of two blocks to the 8 frames of the first one. Both have a recurrent layer (GRU), so make use of earlier blocks.

Training minimises the error in the features, with more weight on loud frames and spectral peaks. Gradients pass straight through the quantiser. It has two steps:

1. No channel errors.
2. Fine tuning, with a mix of no errors, hard decisions with bit errors, soft decisions, and lost blocks. Training with errors from the start gave a worse codec at every error rate.

## Usage

Needs Python with `numpy scipy soundfile torch` (and `pesq pystoi` to evaluate). From this directory, with Codec 2 built in `../build_linux`:

```
gcc -O2 -I../src -I../build_linux c2feat.c -o c2feat -L../build_linux/src -lcodec2 -lm -Wl,-rpath,$PWD/../build_linux/src
python3 prepare.py ./c2feat train 2 7 1 /path/to/corpus1 /path/to/corpus2
python3 train.py train 500a.pt --p_clean 1 --p_loss 0 --sec 1500 --threads 4
python3 export.py 500a.pt ../src/codec500a_data.c
python3 ref.py 500a.pt ./c2feat ../raw/ve9qrp_10s.raw ../unittest/t500a_ref.txt
python3 evaluate.py ../build_linux/src 700C,500A 100 test=/path/to/test_corpus
```

## Training data

56 hours of features, from about 28 hours of speech, each file used twice with different simulated microphones and noise:

+ [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), `test` split of 11 languages: Arabic, English, French, German, Hindi, Italian, Mandarin, Polish, Portuguese, Russian, Spanish
+ [Mini LibriSpeech](https://www.openslr.org/31/) (CC BY 4.0), `dev-clean-2`, 19 of the 26 speakers

The results in the main README are for speech that wasn't used in training: FLEURS `dev` split for French and Japanese (a language not used in training), and the other 7 LibriSpeech speakers.
