# EEG Representation Learning for Brain Signal Decoding (ZuCo 1.0 + 2.0)

Pipeline, experiments and an honest report. **Headline result: with these encoders and this data,
EEG-to-sentence retrieval is at chance under every protocol, and the only decodable signal is a coarse
reading-task label that is partly explained by non-neural properties of the input.**

Full documentation (problem, method, results, limitations, reproduction): [DOCUMENTATION.md](DOCUMENTATION.md).

Everything below is reproducible from `eeg-decoding/` (code), `eeg-decoding/notebooks/` (Colab runs),
and `eeg-decoding/results/analysis.json` (all numbers; figures in `results/figs/`).

## 1. Data and preprocessing
* ZuCo 1.0 and 2.0 preprocessed `.mat` files (36 subject-task files each, 105 channels, 500 Hz). ZuCo1 is
  MATLAB v5, ZuCo2 is v7.3/HDF5; both are parsed by `src/data/zuco_io.py`.
* Per sentence: 0.5-70 Hz Butterworth band-pass, 50 Hz notch, resample to 200 Hz, average reference, crop to
  10 s, per-channel z-score, fp16 cache with validity mask. Quality features (log-variance and an SNR proxy
  P(1-30 Hz)/P(30-70 Hz)) are computed **before** normalisation.
* 24,660 trials from 30 subjects (ZuCo1 12, ZuCo2 18). **Splits are subject-independent**: 20 train / 5 val /
  5 test subjects (fixed seed, pooled over both datasets). A global sentence-id split additionally makes **Protocol A = subject AND sentence disjoint**
  (the strict, main result); **Protocol B = subject-disjoint only** (secondary).

## 2. Models compared (all evaluated frozen, linear heads only)
| name | what it is |
|---|---|
| `bandpower` | handcrafted log band-power, 5 bands x 105 ch = 525-d (baseline) |
| `ssl` | our SSL transformer (2.2 M params) trained on ZuCo train subjects: block-masked prediction of band-power targets + temporal-window contrastive loss |
| `ssl_random` | same architecture, random init (control) |
| `cbramod` | pretrained CBraMod (4.9 M, public weights), frozen, all 105 channels, mean+std pooling = 400-d |
| `cbramod_qw` | CBraMod with quality-weighted channel pooling |
| `cbramod_random` | CBraMod architecture, random init (control) |

LaBraM was dropped: the ZuCo files contain no channel locations, which it needs.

## 3. Results (test = unseen subjects; see `results/figs/`)

### 3.1 EEG -> sentence retrieval (MiniLM sentence embeddings, ridge and contrastive aligners)
* **Top-1 / MRR are at chance** for every encoder under A and B (e.g. Protocol A top-1 0.003-0.010 vs chance
  0.0043; MRR ~0.03, which is what random ranking of a 232-sentence gallery gives).
* The **controls are at chance too** (ridge with shuffled labels, ridge with pure-noise input), and the
  trained encoders are indistinguishable from random-init ones. Subject-averaged queries and the ridge
  decoder do not change this.
* One weak exception, **not confirmed**: contrastive aligner, candidate-pool-of-10 top-1 is 0.12-0.22 vs 0.10
  chance (best: `cbramod`, B, 0.216; subject-averaged 0.265), and the random/band-power encoders are lower.
  Contrastive-specific shuffled/noise controls were not repeated in the final run, and the earlier run had
  top-1 at chance with controls at chance. Treat as a hint, not a finding.

### 3.2 Linear probes (Protocol A test; balanced accuracy; pure-noise input in brackets)
| encoder | task NR vs TSR (chance .50) | length bucket (.33) | sentiment (.33, n=103) | relation (.14, n=104) |
|---|---|---|---|---|
| bandpower | 0.475 (0.49) | 0.372 (0.33) | 0.272 | 0.109 |
| ssl_random | 0.617 (0.60) | 0.454 (0.44) | 0.355 | 0.069 |
| **ssl** | **0.668 (0.53)** | 0.517 (0.39) | 0.305 | 0.032 |
| cbramod_random | 0.654 (0.68) | 0.546 (0.57) | 0.290 | 0.199 |
| cbramod | 0.595 (0.54) | 0.516 (0.27) | 0.248 | 0.070 |

* **Task probe** is the only above-chance probe. For `ssl` and `cbramod` the real-vs-noise gap (0.13, 0.05) is
  the only evidence of EEG content, but random-init encoders score as high with real EEG **and** with pure
  noise, so a large part is a statistic of the preprocessing/feature scale, not neural information.
  Reading tasks also differ in duration and text, so this is not a clean cognitive-state result. With
  n=483 the standard error is ~0.02, so gaps of 0.05 are marginal; no confidence intervals or multiple seeds.
* **Length** is confounded with recording duration (the mask/valid-length), so it is not evidence of language
  decoding.
* **Sentiment and relation** (ZuCo1 labels, only 348 / 221 of the labelled sentences occur in the EEG) are
  **at or below chance** for every encoder.

### 3.3 Generalisation
* **Unseen subjects**: all numbers above are on held-out subjects.
* **Cross-dataset** (train one dataset, test all subjects of the other; task probe balanced acc.):
  `cbramod` 0.58 (ZuCo1->2), 0.61 (2->1); `ssl` 0.59, 0.66; `bandpower` 0.50, 0.53 (chance).
  In-domain references are 0.68/0.59 (`cbramod`) and 0.73/0.63 (`ssl`), so the learned encoders lose a few
  points across datasets but keep their signal; band-power has none to lose. Cross-dataset retrieval is at
  chance (MRR ~0.01), like in-domain.

### 3.4 Signal quality and robustness (task probe, balanced accuracy)
Degradations: Gaussian noise (sigma=1), 30% channel dropout, 30% burst artefacts.
* Feature stability (cosine to clean features): `cbramod` 0.18 / 0.50 / 0.47, `cbramod_qw` 0.24 / 0.67 / 0.64,
  `bandpower` 0.55 / **0.02** / 0.57 (noise / dropout / burst). Quality-weighted pooling is the most stable
  to channel dropout; band-power features collapse under it.
* Standard probe on `cbramod`: clean 0.595 -> channel-dropout 0.499 (chance). Probes **trained with augmented
  data** recover to 0.63; `cbramod_qw` holds 0.575 even with a standard probe; adding a per-trial quality
  summary vector brings no further gain (0.64).
* Caveat: augmentation-trained probes saw the same degradation types they are tested on, so this shows
  robustness to *known* artefacts, not to unseen ones. Under pure noise, the length-probe noise control for
  `cbramod` falls below chance, i.e. the probe collapses to a single class.

## 4. Discussion and limitations
* The negative retrieval result is robust to the controls we ran, but it is **not proof that ZuCo EEG carries no
  sentence information**: sentence-level EEG in natural reading is very noisy, only 20 training subjects
  read overlapping text, and a 232-sentence gallery with ~600 test trials gives little statistical power.
  Published EEG-to-text work often uses teacher forcing and leaky splits; under strict splits and noise
  controls we do not reproduce those gains.
* Pretraining helped mostly for robustness/cross-dataset stability (the trained encoders beat band-power), not
  for language content. Random-init encoders matching pretrained ones on several probes means most probe
  signal is input statistics, not learned neural structure.
* Single seed, single split of subjects, no confidence intervals; small test sets for sentiment/relation
  (n~100). SSL encoder is small (2.2 M) and trained on ~20k trials with a free Colab T4; CBraMod was used
  without channel-position adaptation (105 ZuCo channels vs its 10-20 layout assumptions).
* Not done: fine-tuning CBraMod end to end, generative EEG-to-text decoding, repeating contrastive controls
  with several seeds.

## 5. Reproduce
```bash
pip install -r eeg-decoding/requirements.txt
cd eeg-decoding
python -m src.data.data_loader --datasets zuco1 zuco2 --stage_local      # Phase 1-2 cache
python -m src.experiments.train_ssl --epochs 30                           # SSL encoder
python -m src.experiments.extract_all --encoder cbramod --degrade clean   # features (repeat per encoder/degradation)
python -m src.analysis.build_labels --zuco1_root <ZuCo1> --feat_dir <feats> --out labels.json
python -m src.analysis.run_analysis --feat_dir <feats> --out results/analysis.json --labels_json labels.json
python src/analysis/make_figures.py results
```
The Colab notebooks in `eeg-decoding/notebooks/` (00-06) run this end to end with data on Google Drive.
CBraMod code is vendored from https://github.com/wjq-learning/CBraMod (MIT; see `src/models/cbramod/LICENSE`).
