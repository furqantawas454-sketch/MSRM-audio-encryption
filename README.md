# MSRM-LB: a memristive sine ring map and lifting-butterfly cipher for multichannel audio

Code, test audio and results for the paper
*"MSRM-LB: Real-Time Stereo Audio Encryption Using a Discrete Memristive Hyperchaotic Map and Chaotic Lifting Butterflies"* (Furqan Ahmad et al.),
which introduces the **4D discrete memristive sine ring map (4D-MSRM)** and the **MSRM-LB** audio cipher.

The map is

```
x' = sin(a y + k cos(w) x)
y' = sin(b z + k cos(w) y)
z' = sin(c x + k cos(w) z)
w' = (w + x) mod 2*pi
```

three sine neurons in a ring, coupled through a discrete memristor with memductance cos(w). For
a, b, c in [10, 100] and k in [0.5, 10] (the key domain) it has three positive Lyapunov exponents.

The cipher works on windows of 4,096 values (left and right samples interleaved, so the channels are mixed):

1. a 256-bit key and a public 128-bit nonce give, through SHA-256, the map parameters and a fresh start state for every window;
2. a keyed permutation (sorting chaotic keys) moves samples inside the window and between channels;
3. a **keyed chaotic lifting butterfly** (12 FFT-like stages of invertible lifting steps with a bijective keyed function) spreads every value over the whole window;
4. the window is masked with 16-bit chaotic keystream words (addition mod 2^16).

Streaming mode encrypts windows independently (and in parallel); file mode adds a forward and a backward chained pass so one changed sample changes the whole file.

## Quick start

```bash
pip install -r requirements.txt
python 00_quick_check.py      # round trip in both modes, avalanche, error spread, timing
./run_all.sh                  # every figure and table of the paper
```

```python
from cipher import MSRMCipher
from common import KEY, NONCE          # example key (16 x 16-bit words) and nonce (8 x 16-bit words)
import soundfile as sf
x, sr = sf.read("audio/MU1.wav", dtype="int16", always_2d=True)
c = MSRMCipher(KEY, NONCE, mode="stream")   # or mode="file"
ct = c.encrypt(x)                           # dict: cipher values, padding, shape
y = c.decrypt(ct)                           # bit-exact copy of x
```

Never reuse a nonce with the same key.

## Scripts (run in this order)

| Script | What it does | Paper output |
|---|---|---|
| `msrm.py` | the map, its Jacobian, Lyapunov exponents (QR method), parallel sweeps | Section 4 |
| `cipher.py` | the cipher: key schedule, keystream, permutation, lifting butterfly, both modes | Section 5, Algorithms 1-3 |
| `common.py` | plot style, test-set list, audio measures, table writer | - |
| `00_quick_check.py` | lossless round trip, avalanche, error spread, timing | - |
| `01_prepare_audio.py` | builds `audio/` from the raw downloads, generates SG1-SG6 | Table 5 |
| `02_dynamics.py` | memristor loop, equilibria, phase portraits, time series, memristor ablation | Figs. 1, 3, 4, 5, 11 |
| `02a_illustrations.py` | lifting step and butterfly network | Fig. 2 |
| `03_bifurcation.py` | bifurcation diagrams of x, y, z, w against a, b, c, k, and the low-gain zoom | Figs. 6, 7 |
| `04_lyapunov.py` | Lyapunov spectra, six parameter planes, gain bands, key domain, initial states, k ablation | Figs. 8, 9, 10, Tables 1, 2, 3 |
| `05_complexity.py` | PE, SE, C0, SampEn, 0-1 test against classic maps | Fig. 12, Table 4 |
| `06_butterfly.py` | butterfly diffusion, ablation, comparison with chained diffusion | Fig. 14, Tables 6, 7 |
| `07_encrypt_and_plots.py` | encrypts every clip, checks exact decryption, waveforms, spectrograms, histograms | Figs. 15, 16, 18 |
| `08_statistics.py` | correlation, entropy, SNR, segmental SNR, PSNR, STOI | Fig. 19, Tables 11, 13, 15 |
| `09_differential_key.py` | NSCR/UACI in both modes, key sensitivity (all 256 key bits) | Fig. 17, Tables 9, 17 |
| `10_attacks_robustness.py` | special signals, nonce change, chi-square over 600 runs, noise, errors, cropping, packet loss | Fig. 20, Tables 19, 20 |
| `11_speed.py` | encryption/decryption time and real-time factor | Fig. 21, Table 22 |
| `12_testset_table.py` | test-set table | Table 5 |
| `13_numbers.py` | writes `numbers.tex` (all numbers quoted in the text) | - |

Comparison tables (8, 10, 12, 14, 16, 18, 21, 23) use values printed in the cited papers.
Outputs go to `figs/` (vector PDF + 600 dpi PNG), `tables/` (LaTeX) and `out/` (encrypted and decrypted WAV files).

## Test audio (`audio/`)

| ID | Content | Source and licence |
|---|---|---|
| SP1, SP1s, SP2 | read speech, 16 kHz | LibriSpeech (via librosa example data), CC BY 4.0 |
| SP3 | spoken digit string, 8 kHz | Free Spoken Digit Dataset, CC BY-SA 4.0 |
| MU1 | Brahms, Hungarian Dance No. 5 | Musopen, public domain |
| MU2, LONG | K. MacLeod, *Sugar Plum Fairy*, *Vibe Ace* | CC BY 3.0 |
| MU3 | Admiral Bob, *Choice* (drum and bass) | CC BY-NC |
| EN1-EN3 | dog, rain, siren | ESC-50, CC BY-NC |
| EN4, EN5 | robin song; humpback whale | InspectorJ CC BY; US NPS public domain |
| SG1-SG6 | silence, sine, chirp, square, impulse, white noise | generated |

Raw files for `01_prepare_audio.py` (put them in `../audio_raw`): librosa example data
(`https://github.com/librosa/data`, `*.hq.ogg`), FSDD recordings `k_jackson_1.wav`
(`https://github.com/Jakobovski/free-spoken-digit-dataset`), ESC-50 clips `1-100032-A-0.wav`, `1-17367-A-10.wav`,
`1-31482-A-42.wav` (`https://github.com/karolpiczak/ESC-50`), renamed with the prefixes used in the script.

## Licence

Code: MIT. Audio: see the licences above.
