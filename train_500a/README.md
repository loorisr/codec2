# Training the Codec 2 500A network

These scripts wrote `src/codec500a_data.c`. They aren't needed to build or use Codec 2.

**Retraining the encoder changes the meaning of the bits**, so the result is a new, incompatible mode.

| File | Description |
| --- | --- |
| `c2feat.c` | Runs the Codec 2 analysis on speech files, and writes the parameters of each 10ms frame |
| `prepare.py` | Speech corpora to training features. Simulates microphones, band limits and noise |
| `model.py` | The network, quantiser, simulated channels and loss function |
| `train.py` | Training |
| `export.py` | Writes a trained network as `codec500a_data.c`, with 8 bit weights (16 bit for the output layers) |
| `ref.py` | Writes `unittest/t500a_ref.txt`, used to test the C port |
| `evaluate.py` | PESQ and ESTOI of Codec 2 modes on speech files, with and without channel errors |
| `evaluate_hf.py` | The same for 700C and 500A over simulated HF channels, using `unittest/hf500a.c` |
| `test_files.txt` | The 150 speech files used for the results in the main README |
| `500a.pt` | The trained network, as a PyTorch file. `export.py` writes `src/codec500a_data.c` from it |

## Method

The features are those of 700C: 20 amplitudes in dB on a mel scale, pitch and voicing, every 10ms. The encoder network maps 8 frames to a set of numbers in -1..1, which are uniformly quantised and Gray coded. The pitch is quantised separately, as small errors are easy to hear. The decoder network maps the bits of two blocks to the 8 frames of the first one. Both have a recurrent layer (GRU), so make use of earlier blocks.

Training minimises the error in the features, with more weight on loud frames and spectral peaks. Gradients pass straight through the quantiser. It has two steps:

1. No channel errors.
2. Fine tuning of the decoder only, with a mix of no errors, hard decisions with bit errors, soft decisions, and lost blocks. Training the encoder with errors as well gave worse speech, with and without errors.

Step 2 can be repeated without changing the meaning of the bits, as the encoder is fixed. So the decoder can be improved and remain compatible, by starting from `500a.pt`.

## Usage

Needs Python with `numpy scipy soundfile torch` (and `pesq pystoi` to evaluate). From this directory, with Codec 2 built in `../build_linux`:

```
gcc -O2 -I../src -I../build_linux c2feat.c -o c2feat -L../build_linux/src -lcodec2 -lm -Wl,-rpath,$PWD/../build_linux/src
python3 prepare.py ./c2feat train 2 7 1 /path/to/corpus1 /path/to/corpus2
python3 train.py train step1.pt --batch 48 --T 20 --threads 2 --sec 1500 --p_clean 1 --p_loss 0
python3 train.py train new.pt --batch 48 --T 20 --threads 2 --sec 420 --init step1.pt --freeze_enc --p_clean 0.8 --lr 1e-3
python3 export.py new.pt ../src/codec500a_data.c
python3 ref.py new.pt ./c2feat ../raw/ve9qrp_10s.raw ../unittest/t500a_ref.txt
python3 evaluate.py ../build_linux/src 700C,500A 100 test=/path/to/test_corpus
```

To repeat the results over HF channels, build with `-DUNITTEST=1 -DHF_DATA=ON`, then:
```
python3 evaluate_hf.py ../build_linux test_files.txt /path/to/LibriSpeech,/path/to/fleurs
```

## Training data

56 hours of features, from about 28 hours of speech, each file used twice with different simulated microphones and noise:

+ [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), `test` split of 11 languages: Arabic, English, French, German, Hindi, Italian, Mandarin, Polish, Portuguese, Russian, Spanish
+ [Mini LibriSpeech](https://www.openslr.org/31/) (CC BY 4.0), `dev-clean-2`, 19 of the 26 speakers

The results in the main README are for speech that wasn't used in training: FLEURS `dev` split for French and Japanese (a language not used in training), and the other 7 LibriSpeech speakers.
