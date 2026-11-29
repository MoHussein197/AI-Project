# Project Documentation

**EEG Representation Learning for Brain Signal Decoding (ZuCo 1.0 + 2.0)**

This document explains what the project is, why it exists, what was built, how to run it, what was found,
and what is still open. The short version of the findings is in [README.md](README.md).

## Contents
1. [Purpose, goal and problem](#1-purpose-goal-and-problem)
2. [Approach in one page](#2-approach-in-one-page)
3. [Data](#3-data)
4. [Preprocessing](#4-preprocessing)
5. [Splits and evaluation protocols](#5-splits-and-evaluation-protocols)
6. [Models](#6-models)
7. [Experiments](#7-experiments)
8. [Results](#8-results)
9. [Interpretation](#9-interpretation)
10. [Limitations and threats to validity](#10-limitations-and-threats-to-validity)
11. [Repository layout](#11-repository-layout)
12. [Technologies](#12-technologies)
13. [How to reproduce](#13-how-to-reproduce)
14. [Decisions and challenges during the project](#14-decisions-and-challenges-during-the-project)
15. [Future work](#15-future-work)
16. [Credits, licences, ethics](#16-credits-licences-ethics)
17. [Glossary](#17-glossary)

---

## 1. Purpose, goal and problem

### The problem
Brain-computer-interface (BCI) research increasingly claims that language can be decoded from non-invasive
EEG recorded while people read. Reported results are often hard to interpret for three reasons:

* **Leaky evaluation.** The same sentences, or the same subjects, appear in training and test data, so a
  model can succeed by memorising sentences or subject-specific signal rather than decoding anything.
* **No controls.** Many papers do not show what the same pipeline scores when the EEG is replaced by noise or
  the labels are shuffled. Strong decoders can still "work" on noise when the decoder itself carries
  language-model priors.
* **Weak baselines.** Pretrained EEG foundation models are rarely compared against simple handcrafted
  features or against the same network with random weights.

EEG is also noisy, differs strongly between people, and differs between recording sessions and datasets, so
representations must be judged on **unseen subjects**, **across datasets**, and **under signal degradation**.

### The goal
Learn and evaluate **EEG representations** and test how much **language-related information** they carry,
with an evaluation strict enough to be believed:

1. Prepare ZuCo 1.0 and 2.0 with subject-independent splits.
2. Preprocess EEG with a documented pipeline.
3. Compare at least two representation approaches (a pretrained EEG model, and a self-supervised model
   trained on ZuCo) against baselines.
4. Align EEG representations with sentence representations (EEG-to-language retrieval) with a noise-input
   control.
5. Analyse EEG signal quality and robustness to degradation.
6. Test generalisation to unseen subjects and across datasets.
7. Report results, analysis and limitations honestly.

### What counts as success
The project is judged on **sound methodology and honest reporting**, not on getting a high number. A
carefully controlled negative result is an acceptable and useful outcome. That is what this project found.

---

## 2. Approach in one page

```
ZuCo .mat files (Google Drive)
   -> parse (v5 + v7.3/HDF5) -> preprocess (filter, resample, re-reference, z-score, quality features)
   -> fp16 cache on Drive (24,660 trials)
   -> frozen feature extraction with 5 encoders (+ random-init controls) under 5 input conditions
   -> analyses on cached features:
        probes (task / length / sentiment / relation)   retrieval (ridge + contrastive vs MiniLM)
        cross-dataset transfer                           robustness (noise / channel dropout / bursts)
   -> figures + report
```

Design choices that shape everything else:

* **Frozen encoders + linear heads.** This isolates what the representation contains from what a big decoder
  could learn on top of it.
* **Every claim has a control**: random-init encoders, shuffled labels, pure-noise inputs.
* **Strict split first**: the main result is subject-disjoint **and** sentence-disjoint.
* **Cache once, analyse many times**: features are extracted once per (encoder, condition) and stored on
  Drive, so analyses are fast and reproducible.

---

## 3. Data

### ZuCo (Zurich Cognitive Language Processing Corpus)
Simultaneous EEG and eye-tracking recorded while participants read English sentences naturally.

| | ZuCo 1.0 | ZuCo 2.0 |
|---|---|---|
| Subjects used | 12 | 18 |
| Reading tasks | SR (sentiment reading), NR (normal reading), TSR (task-specific reading) | NR, TSR |
| Files used | 36 (`results<SUBJ>_<TASK>.mat`) | 36 |
| EEG | 105 channels, 500 Hz | 105 channels, 500 Hz |
| MAT format | legacy MATLAB v5 (read with SciPy) | MATLAB v7.3 / HDF5 (read with h5py) |

* Used files: the **preprocessed** `.mat` files containing a `sentenceData` struct per recording, with the
  sentence text (`content`) and the EEG for that sentence (`rawData`, channels x time at 500 Hz).
* The data is large and lives in the user's Google Drive (shortcuts `ZuCo1`, `ZuCo2`); all heavy processing
  runs on Google Colab, with the Drive mounted.
* The files contain **no channel positions**. This ruled out LaBraM (needs electrode locations) and means
  CBraMod is applied to the 105 channels without a montage mapping (see Limitations).
* ZuCo1 provides extra annotations in `task_materials/*.csv`: sentiment labels (task1, 3 classes) and relation
  labels (task2/3, e.g. AWARD, EMPLOYER, ...). Only 348 (sentiment) and 221 (relation) of those labelled sentences
  occur in the cached EEG.

### Dataset after preprocessing
24,660 usable trials (sentence x subject x task) over 30 subjects. Sentences shorter than 1 s are dropped,
longer ones truncated to 10 s.

---

## 4. Preprocessing

Implemented in [`eeg-decoding/src/data/preprocessing.py`](eeg-decoding/src/data/preprocessing.py).
Per sentence, channels x time:

1. NaN to 0; crop to max length (+1 s margin for filter edges).
2. **Band-pass 0.5-70 Hz**, zero-phase 4th-order Butterworth (MNE IIR).
3. **50 Hz notch** (Zurich mains frequency).
4. **Resample to 200 Hz** (the rate expected by CBraMod).
5. **Average reference.**
6. Crop to 10 s; compute **quality features** (before normalisation, because z-scoring removes amplitude):
   per-channel log10 variance and an SNR proxy `10*log10(P(1-30 Hz) / P(30-70 Hz))`.
7. **Per-channel z-score**, clip at 10 SD; flat channels become zeros.
8. Zero-pad to 10 s with a **validity mask**; store as float16.

Caching: [`data_loader.py`](eeg-decoding/src/data/data_loader.py) writes a memory-mapped cache (EEG, masks,
quality, metadata) keyed by a config hash. `--stage_local` copies each `.mat` from Drive to local disk before
parsing, which avoids slow, flaky Drive reads.

---

## 5. Splits and evaluation protocols

* **Subject-independent split:** 30 subjects -> 20 train / 5 val / 5 test, fixed seed, pooled across both
  datasets; no subject appears in two splits.
* **Sentence-disjoint split:** sentences get a stable id (`crc32` of the lower-cased text); identical
  sentences read by different subjects share the id, so the sentence set can be split too.
* **Protocol A (main, strict):** test subjects **and** test sentences are never seen in training.
  Test: 600 trials / 232 distinct sentences.
* **Protocol B (secondary):** test subjects are unseen, but sentences may be shared with training.
* **Cross-dataset transfer:** train on the training subjects of one dataset, test on all subjects of the
  other (ZuCo1 -> ZuCo2 and ZuCo2 -> ZuCo1), with an in-domain unseen-subject reference.

All three results are reported, including the ones at chance.

---

## 6. Models

All encoders are evaluated **frozen**; only linear/small heads are trained.

| name | description | dimension |
|---|---|---|
| `bandpower` | Handcrafted baseline: log10 band power in delta, theta, alpha, beta, gamma (1-4, 4-8, 8-13, 13-30, 30-70 Hz) for each of 105 channels | 525 |
| `ssl` | Our **self-supervised transformer** ([`ssl_encoder.py`](eeg-decoding/src/models/ssl_encoder.py)), 2.2 M parameters, trained on ZuCo training subjects | 128 |
| `ssl_random` | Same architecture, random weights (control) | 128 |
| `cbramod` | **Pretrained CBraMod** (criss-cross transformer, 4.9 M parameters, public weights, [Wang et al., ICLR 2025]); 200 Hz, 1 s patches; mean and std over channels and valid patches | 400 |
| `cbramod_qw` | CBraMod with **quality-weighted** pooling: channels with poor quality get lower weight | 400 |
| `cbramod_random` | CBraMod architecture, random weights (control) | 400 |

### The SSL encoder
Version 3, after two versions failed to learn (their reconstruction loss stayed near 0.98-0.99, i.e. no
better than predicting the mean).

* Patches of 100 samples (0.5 s) across all 105 channels, transformer depth 4, width 128, 4 heads.
* Objective 1, **block-masked prediction** of standardised band-power targets: masks contiguous blocks
  (60% mask ratio), so the task cannot be solved by interpolating neighbours.
* Objective 2, **temporal-window contrastive** loss: two windows (first and last half) of the same trial are
  positives, plus augmentation; this encourages subject/trial structure.
* AMP, resumable checkpoints; trained on a T4.

### Retrieval aligners
* Text: frozen `all-MiniLM-L6-v2` sentence embeddings (L2-normalised).
* **Ridge decoder:** linear map EEG -> text embedding, ridge strength chosen on validation subjects.
* **Contrastive aligner:** small MLP (EEG side) and linear (text side) trained with CLIP/InfoNCE, masking
  same-sentence false negatives; AdamW, early stopping on validation.

---

## 7. Experiments

### 7.1 Retrieval (EEG -> sentence)
For each test trial, rank all test sentences by cosine similarity to the EEG embedding.
Metrics: top-1/5/10, MRR, median rank, and **candidate-pool top-1** (true sentence among 10/50/100 random
candidates, easier and more informative at this scale). Also **subject-averaged queries** (average the EEG of
all subjects who read a sentence).

Controls: (1) **shuffled labels** (train with permuted sentence assignment), (2) **pure-noise input**
(Gaussian noise through the same pipeline), (3) **random-init encoders**.

### 7.2 Linear probes
Logistic regression on standardised frozen features (balanced class weights), balanced accuracy on Protocol A
test:
* **task:** NR vs TSR (a coarse cognitive-state label)
* **length:** sentence-length tercile (edges from training data)
* **sentiment:** negative / neutral / positive (ZuCo1 SR only)
* **relation:** 10 relation classes (ZuCo1)
Each probe also runs on pure-noise input as a control.

### 7.3 Cross-dataset transfer
Probes and ridge retrieval trained on one dataset and tested on the other; in-domain results alongside.

### 7.4 Signal quality and robustness
Degradations applied to the preprocessed EEG before the encoder ([`degrade.py`](eeg-decoding/src/degrade.py)):
Gaussian **noise** (sigma = 1), **channel dropout** (30%), **burst artefacts** (30%), and **pure noise**
(control). Measures: probe accuracy under each, **feature cosine similarity to clean features**, and three
mitigation variants: quality-weighted pooling (`cbramod_qw`), **augmentation-trained probes**, and
augmentation-trained probes with a **quality summary vector** (mean and std over channels of log-variance and SNR).

---

## 8. Results

All numbers come from [`eeg-decoding/results/analysis.json`](eeg-decoding/results/analysis.json); figures in
[`eeg-decoding/results/figs/`](eeg-decoding/results/figs). Test = unseen subjects; Protocol A unless noted.

### 8.1 Retrieval
| setting | top-1 | MRR | pool-10 top-1 |
|---|---|---|---|
| chance, Protocol A (232 sentences) | 0.0043 | ~0.026 | 0.10 |
| ridge, all encoders (A) | 0.003-0.008 | 0.030-0.032 | 0.10-0.125 |
| ridge, shuffled labels (A) | 0.002-0.005 | 0.028-0.031 | 0.10-0.12 |
| ridge, noise input (A) | 0.002-0.007 | 0.027-0.032 | 0.11-0.12 |
| contrastive, all encoders (A) | 0.003-0.010 | 0.030-0.041 | 0.12-0.16 |
| chance, Protocol B (1,545 sentences) | 0.0006 | ~0.005 | 0.10 |
| ridge, all encoders (B) | 0.0007 | 0.006-0.007 | 0.105-0.131 |
| ridge, shuffled labels / noise input (B) | 0.0007-0.0014 | 0.006 | 0.106-0.112 |
| contrastive, all encoders (B) | 0.0005-0.003 | 0.007-0.013 | 0.135-0.217 |

* Top-1 and MRR are **at chance** for every encoder, protocol and aligner. Controls match the real results.
* Trained encoders are **indistinguishable from random-init** ones.
* The only deviation is **contrastive pool-10 accuracy (0.16-0.22 vs 0.10 chance)**, largest for `cbramod`
  under Protocol B (0.216; 0.265 with subject-averaged queries). Contrastive-specific shuffled/noise controls
  were not repeated in the final run, so this is a hint, not a finding. See Limitations.

### 8.2 Probes (balanced accuracy; pure-noise input in brackets)
| encoder | task (.50) | length (.33) | sentiment (.33) | relation (.14) |
|---|---|---|---|---|
| bandpower | 0.475 (0.49) | 0.372 (0.33) | 0.272 | 0.109 |
| ssl_random | 0.617 (0.60) | 0.454 (0.44) | 0.355 | 0.069 |
| **ssl** | **0.668 (0.53)** | 0.517 (0.39) | 0.305 | 0.032 |
| cbramod_random | 0.654 (0.68) | 0.546 (0.57) | 0.290 | 0.199 |
| cbramod | 0.595 (0.54) | 0.516 (0.27) | 0.248 | 0.070 |

(n_test: task 483, length 600, sentiment 103, relation 104.)

### 8.3 Cross-dataset transfer (task probe, balanced accuracy)
| encoder | ZuCo1 -> ZuCo2 | in-domain (ZuCo1) | ZuCo2 -> ZuCo1 | in-domain (ZuCo2) |
|---|---|---|---|---|
| bandpower | 0.50 | 0.46 | 0.53 | 0.53 |
| ssl | 0.59 | 0.73 | 0.66 | 0.63 |
| cbramod | 0.58 | 0.68 | 0.61 | 0.59 |
| ssl_random | 0.55 | 0.69 | 0.59 | 0.59 |
| cbramod_random | 0.59 | 0.71 | 0.63 | 0.60 |

Cross-dataset ridge retrieval: MRR ~0.01 in both directions, like in-domain (chance).

### 8.4 Robustness (task probe, balanced accuracy: standard / augmentation-trained / aug + quality vector)
| encoder | clean | noise 1.0 | channel dropout 0.3 | burst 0.3 |
|---|---|---|---|---|
| cbramod | .595 / .611 / .611 | .661 / .650 / .637 | **.499** / .632 / .641 | .627 / .630 / .618 |
| cbramod_qw | .629 / .614 / .623 | .623 / .630 / .634 | .575 / .638 / .626 | .621 / .624 / .623 |
| bandpower | .475 / .524 / .527 | .478 / .532 / .515 | .453 / .541 / .534 | .494 / .510 / .526 |

Feature cosine similarity to clean features (noise / dropout / burst): `cbramod` 0.18 / 0.50 / 0.47;
`cbramod_qw` 0.24 / 0.67 / 0.64; `bandpower` 0.55 / **0.02** / 0.57.

### 8.5 Figures
`probes.png` (probe accuracy with noise controls), `retrieval.png` (MRR vs controls, both protocols),
`robustness.png` (task probe under degradation), `transfer.png` (cross-dataset vs in-domain). Regenerate with
`python src/analysis/make_figures.py results`.

---

## 9. Interpretation

1. **EEG-to-sentence retrieval did not work** with frozen representations on strict splits. Because shuffled
   labels, noise input and random encoders score the same, the result is trustworthy as a negative result
   (the pipeline does not leak), not an artefact.
2. **The task probe shows some real signal for learned encoders, but it is fragile.** `ssl` has a 0.13 gap
   between real and noise input; random-init encoders score as high even on noise, so input scale/length
   statistics alone give about 0.6. NR and TSR also differ in duration and text, so the probe is not a clean
   cognitive-state measure.
3. **Sentence length and the length probe do not measure language decoding**; recording duration is in the
   signal (mask/valid length).
4. **No semantic information (sentiment, relation)** was recoverable.
5. **Pretraining mainly buys stability, not meaning.** Learned encoders transfer between datasets and tolerate
   noise better than band-power, but this does not translate to language content.
6. **Quality-aware methods help.** Weighting channels by estimated quality (`cbramod_qw`) is the most robust
   to channel dropout, and an augmentation-trained probe recovers most lost accuracy. The added quality vector
   gave no further gain.
7. **Handcrafted band power is fragile**: its feature vector is destroyed by channel dropout (cosine 0.02).

---

## 10. Limitations and threats to validity

* **Single seed and a single subject split**; no confidence intervals. The test set for the task probe
  (483 trials) has a standard error of about 0.02, so differences of ~0.05 are marginal. Sentiment and relation
  tests have ~100 trials.
* **Small SSL model and data.** 2.2 M parameters on ~20k trials with a free Colab T4. A stronger SSL setup might
  do better.
* **CBraMod channel mismatch.** CBraMod was pretrained on standard 10-20 style layouts; ZuCo's 105 channels
  were fed without a montage mapping (the files have no positions).
* **Frozen encoders only.** End-to-end fine-tuning was not tested and could change the conclusion.
* **Augmentation robustness is optimistic**: augmentation-trained probes saw the same degradation types they
  were tested on.
* **Contrastive pool-10 hint** not verified with matched contrastive controls over multiple seeds.
* **Label coverage**: only ~350 / ~220 labelled sentences are in the EEG for sentiment / relation.
* **Task confound**: the NR vs TSR label is correlated with duration and text, not only cognitive state.
* **Gallery size**: with a 232-sentence gallery and 600 queries, power to detect small effects is low.
* **Dataset scope**: only ZuCo, one language (English), one site.
* Retrieval is judged against a sentence-embedding space (MiniLM); a different text encoder may behave differently.

---

## 11. Repository layout

```
README.md                    short report and headline findings
DOCUMENTATION.md             this document
EEG project description.pdf  original task specification
eeg-decoding/
  requirements.txt
  notebooks/                 Colab notebooks 00-06 (see section 13)
  results/
    analysis.json            all final numbers
    figs/*.png               figures
  src/
    data/
      zuco_io.py             .mat / .fif readers (v5, v7.3/HDF5)
      preprocessing.py       filtering, resampling, quality metrics
      data_loader.py         cache, splits, DataLoaders, CLI
      mock_data.py           synthetic data for tests
    models/
      baseline.py            band-power features
      ssl_encoder.py         SSL transformer (v3)
      cbramod_encoder.py     frozen CBraMod wrapper
      cbramod/               vendored CBraMod code (MIT, with LICENSE)
    retrieval/
      text.py                MiniLM sentence embeddings
      align.py               aligners, metrics, training
    analysis/
      common.py  probes.py   shared helpers, logistic-regression probes
      run_analysis.py        probes, retrieval, transfer, robustness
      build_labels.py        sentiment/relation labels from ZuCo1 CSVs
      make_figures.py        figures from analysis.json
    experiments/
      train_ssl.py           SSL training
      extract_all.py         cached feature extraction
      run_retrieval.py       earlier end-to-end retrieval runs
    quality.py  degrade.py  features.py  utils/seed.py
```

---

## 12. Technologies

| area | tools |
|---|---|
| Language | Python 3.13 (Colab), 3.x locally |
| Deep learning | PyTorch (AMP), `einops`, `timm` |
| Pretrained EEG model | CBraMod (Hugging Face `weighting666/CBraMod`, MIT licence) |
| Text encoder | `sentence-transformers` (`all-MiniLM-L6-v2`), `transformers` |
| EEG signal processing | MNE (filtering, resampling), SciPy (Butterworth, notch, Welch) |
| Data formats | `h5py` (MATLAB v7.3), SciPy `loadmat` (v5), NumPy memmap, pandas |
| Classical ML | scikit-learn (logistic regression, ridge, metrics) |
| Plots | matplotlib |
| Compute | Google Colab (T4 GPU; CPU for analysis), run through the Colab extension for VS Code |
| Storage | Google Drive (raw data, cache, features, checkpoints, results) |
| Versioning | Git / GitHub (`dev` branch for work in progress, `main` for the final state) |

---

## 13. How to reproduce

### Environment
```bash
pip install -r eeg-decoding/requirements.txt
```
On Colab, mount Drive (`drive.mount`) and clone the repository; data stays on Drive.

### Pipeline (from `eeg-decoding/`)
```bash
# 1-2. parse + preprocess + cache  (Drive -> local staging -> cache)
python -m src.data.data_loader --datasets zuco1 zuco2 --stage_local

# 3. SSL encoder
python -m src.experiments.train_ssl --epochs 30

# 4. features: one call per encoder x condition (skips files that exist)
python -m src.experiments.extract_all --encoder cbramod --degrade clean
#    encoders: bandpower ssl ssl_random cbramod cbramod_qw cbramod_random
#    degradations: clean purenoise:1 noise:1.0 chdrop:0.3 burst:0.3

# 5. labels, analysis, figures
python -m src.analysis.build_labels --zuco1_root <ZuCo1> --feat_dir <feats> --out labels.json
python -m src.analysis.run_analysis --feat_dir <feats> --out results/analysis.json --labels_json labels.json
python src/analysis/make_figures.py results
```

### Notebooks (Colab)
| notebook | purpose |
|---|---|
| `00_inspect_zuco_colab` | find the data on Drive, inspect file structure |
| `01_preprocess_colab` | preprocess and cache both datasets |
| `02_find_channels_colab` | look for channel locations (none found) |
| `03_baseline_ssl_retrieval_colab` | band-power baseline, first SSL, first retrieval |
| `04_cbramod_ssl_protocols_colab` | CBraMod features, contrastive SSL, retrieval protocols |
| `05_inspect_labels_colab` | inspect the ZuCo1 label CSVs |
| `06_features_analysis_colab` | SSL v3, all feature extraction, full analysis |

### Testing without data
`python -m src.data.data_loader --mock_data` builds synthetic subjects and tests the loader, splits and cache.

### Practical notes
* A free Colab session can be reset; Drive keeps all caches, so re-running skips finished work.
* Free GPU quota can run out; the label-building and analysis steps run fine on CPU (about 20-40 min).
* The CSVs use `;` as separator and contain a BOM; `build_labels.py` handles both.

---

## 14. Decisions and challenges during the project

| topic | decision / what happened |
|---|---|
| Compute | All heavy work on Colab because the data is too large to download; user runs cells and pastes results |
| Data | Preprocessed `.mat` files, two MATLAB formats handled |
| Foundation model | LaBraM abandoned (no channel locations) -> frozen CBraMod on all 105 channels |
| SSL | v1 and v2 did not learn (loss ~0.98), so v3 added block masking, band-power targets and a temporal contrastive objective |
| Chance-level retrieval | First suspected a bug; shuffled-label and noise controls showed identical chance results, confirming no leakage, so the result was kept and reported |
| Evaluation | Main result on the sentence-disjoint split (A); subject-only split (B) secondary |
| Probes | Added decodable probe tasks (task, length, sentiment, relation) so the representations are also tested where retrieval has little signal |
| Drive paths | Shortcuts are `ZuCo1` / `ZuCo2`; discovery matches names case-insensitively and follows links |
| CSV parsing | semicolon separator, BOM and unquoted commas: handled in `build_labels.py` |
| Git | WIP on `dev`, Colab clones it; the final state pushed to `main` without force-push |

---

## 15. Future work

* **Multiple seeds and confidence intervals** (bootstrap over subjects) for every number.
* **Verify the contrastive pool-10 hint** with contrastive-specific controls and more seeds.
* **Fine-tune CBraMod** (or a larger SSL model) end to end, with a proper channel/montage mapping.
* **Better targets**: word-level EEG aligned to fixations (eye-tracking), instead of whole-sentence EEG.
* **Generative decoding** (EEG-to-text) evaluated with the same strict splits and noise controls.
* **Additional sentence encoders** and a larger gallery for retrieval.
* **Remove the task confound** by matching duration/text between NR and TSR before probing.
* **More datasets** beyond ZuCo to test cross-site generalisation.

---

## 16. Credits, licences, ethics

* **ZuCo 1.0 / 2.0**: Hollenstein et al. (2018, 2020). Use under the dataset's terms; data is not redistributed in
  this repository.
* **CBraMod**: Wang et al., ICLR 2025; code vendored from https://github.com/wjq-learning/CBraMod under the MIT licence
  (copy in `eeg-decoding/src/models/cbramod/LICENSE`).
* **MiniLM**: `sentence-transformers/all-MiniLM-L6-v2`.
* Human EEG data: the recordings are from consenting participants in the ZuCo studies and are anonymised
  (3-letter subject codes). This project does not attempt to identify people or decode private thoughts;
  the results show that sentence decoding from this data is **not** possible with these methods, which is
  relevant to claims about "mind reading".

---

## 17. Glossary

| term | meaning |
|---|---|
| EEG | electroencephalography, scalp voltage recordings |
| ZuCo | Zurich Cognitive Language Processing Corpus (EEG + eye tracking while reading) |
| SSL | self-supervised learning |
| Frozen encoder | pretrained model whose weights are not updated; only a small head is trained |
| Probe | simple (linear) classifier on frozen features that measures what information they contain |
| Top-k / MRR | retrieval metrics: share of queries whose true sentence is in the top k; mean reciprocal rank |
| Candidate pool | retrieval among the true sentence plus N-1 random distractors |
| Protocol A / B | subject-and-sentence-disjoint / subject-disjoint test splits |
| Pure-noise control | the same pipeline fed Gaussian noise instead of EEG |
| Shuffled-label control | the same pipeline trained with randomly permuted targets |
| NR / TSR / SR | ZuCo reading tasks: normal, task-specific, sentiment reading |
| Balanced accuracy | mean per-class recall; chance = 1 / number of classes |
| Channel dropout | zeroing a random subset of channels to simulate bad electrodes |
