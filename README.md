# Team 06 — Bearing Fault Diagnosis (Card A1)

**Course:** 22AIE304 — Deep Learning

**Team:** 06 · **Assignment:** Card A1 (Catalogue P32) · **Strategy:** S4

**Required fusion pair:** 1-D raw-vibration CNN + 2-D spectrogram CNN (validation-weighted, $\alpha_{\text{1D}} = 0.25$)

---

## Quick-Start Commands & Reproducibility Modes

Run all commands from the repository root (`~/Documents/A1-bearing`) using the pinned Python 3.13 virtual environment.

### 1. Bounded Smoke Test (Checkpoint Verification — ~4.5 seconds)

```bash
./venv/bin/python3.13 T06_A1_smoke_test.py

```

Runs all 12 end-to-end checks (environment, manifests, CWRU/Paderborn arrays, envelope baselines, 1-D CNNs, 2-D CNN no-attention ablation and frequency attention, and validation-weighted fusion) on bounded subsets without computing test metrics.

### 2. Mode A — Evaluate from Saved Checkpoints & Predictions (~2 seconds)

```bash
./venv/bin/python3.13 scripts/freeze_evaluate.py --confirm-freeze

```

Reproduces the locked final test evaluation tables (`results/freeze_2026_11_20/freeze_results.json`) directly from the saved validation checkpoints in `runs/` and saved test predictions in `data/processed/cwru/baseline/` and `data/processed/paderborn/baseline_official/`.

### 3. Mode B — Retrain Approved Configuration from Scratch (~2.7 minutes total)

```bash
# Classical envelope baselines (validation-only; test scoring disabled by default)
./venv/bin/python3.13 scripts/cwru_envelope_baseline.py
./venv/bin/python3.13 scripts/paderborn_envelope_baseline.py --output-dir data/processed/paderborn/baseline_official

# Core Experiment 1: CWRU 1-D CNN across 4 source loads (0, 1, 2, 3 hp)
./venv/bin/python3.13 scripts/train_cwru_1d_core.py

# CWRU 0-hp 2-D Spectrogram CNN (no-attention ablation and frequency-attention)
./venv/bin/python3.13 scripts/train_cwru_spectrogram_week1.py --source-load 0 --output-dir runs/cwru_spectrogram_week1
./venv/bin/python3.13 scripts/train_cwru_spectrogram_week1.py --source-load 0 --use-attention --output-dir runs/cwru_spectrogram_attn

# Core Experiment 2: Paderborn 1-D CNN (artificial-to-natural transfer)
./venv/bin/python3.13 scripts/train_paderborn_1d_week1.py

```

---

## Project Scope & Architecture

This project investigates bearing fault diagnosis under two distinct distribution shifts:

1. **Operating-condition shift (CWRU Bearing Data Center):** Four-class classification (`healthy`, `inner`, `outer`, `ball`) across motor loads (`0, 1, 2, 3` hp) using guarded 60/20/20 within-recording time blocks ($L = 2048$ samples at 12 kHz; `527 / 139 / 155` train/val/test windows).
2. **Damage-origin & bearing-population shift (Paderborn KAt, `N15_M07_F10`):** Three-class classification (`healthy`, `outer`, `inner`) trained and validated on healthy + artificially damaged bearings (`K001, K002, KA01, KA03, KI01` train; `K003, KA05, KI03` val) and evaluated on held-out healthy + naturally degraded bearings (`K004, KA04, KA15, KA22, KI04, KI16` test; `3,116 / 1,863 / 3,724` windows at 16 kHz).

Implemented components:

* **Classical Baselines:** Hilbert envelope spectrum energy around documented characteristic defect frequencies (`BPFO`, `BPFI`, `BSF` harmonics 1–3) + RMS + kurtosis with `StandardScaler` and `RandomForestClassifier` (300 trees, `random_state=22`).
* **1-D CNN (`Small1DCNN`, 56,260 / 56,131 params):** Three 1-D convolutional blocks (`32 -> 64 -> 128`, kernels `7, 7, 5`) with global average pooling; plus validation-selected development fits (`PB1D-DEV1` with per-window z-score normalization + BatchNorm + Dropout 0.3, and `C1D-0-DEV2` with per-window z-score normalization).
* **2-D CNN (`Small2DCNN`, 23,556 / 23,562 params):** Three 2-D convolutional blocks (`16 -> 32 -> 64`, `3x3` kernels) on per-window normalized log-power STFT spectrograms (`n_fft=128, hop_length=32`), with a `Conv1d(1, 1, kernel_size=5)` frequency-attention module and its no-attention ablation.
* **Validation-Weighted Fusion (`src/a1_fusion.py`):** Combines softmax probabilities of the no-attention 1-D and 2-D models at the CWRU 0-hp reference setting using $\alpha_{\text{1D}} \in \{0, 0.25, 0.5, 0.75, 1\}$ selected strictly on source validation Macro-F1 (ties broken closest to `0.5`).

---

## Repository Layout

```text
.
├── README.md
├── requirements.txt
├── cwru_recordings.json
├── T06_A1_cwru.csv
├── T06_A1_paderborn.csv
├── T06_A1_split_summary.csv
├── T06_A1_runlog.csv
├── T06_A1_smoke_test.py
├── T06_A1_smoke_log.txt
├── check_cwru.py
├── check_cwru_guards.py
├── generate_cwru_split.py
├── generate_split_ids.py
├── generate_split_summary.py
├── inspect_paderborn*.py
├── scripts/
│   ├── cwru_envelope_baseline.py
│   ├── cwru_1d_crossload_inference.py
│   ├── eda_paderborn.py
│   ├── export_split_ids.py
│   ├── freeze_evaluate.py
│   ├── paderborn_envelope_baseline.py
│   ├── preprocess_paderborn.py
│   ├── train_cwru_1d_core.py
│   ├── train_cwru_spectrogram_week1.py
│   ├── train_paderborn_1d_week1.py
│   └── validate_paderborn.py
├── src/
│   ├── a1_fusion.py
│   └── preprocess_cwru.py
└── results/
    └── freeze_2026_11_20/
        └── freeze_results.json

```

---

## Data Setup & Integrity

Place raw datasets locally (excluded from Git):

* `data/raw/cwru/`: 16 `.mat` recordings (`97.mat`–`100.mat` resampled from 48 kHz to 12 kHz; `105.mat`–`108.mat`, `118.mat`–`121.mat`, `130.mat`–`133.mat` at 12 kHz; `99.mat` reads `X099_DE_time` explicitly).
* `data/raw/paderborn/`: 14 approved bearing `.rar` archives (`2,356,527,381 B` transferred) extracted to `data/raw/paderborn/extracted/`, retaining only `N15_M07_F10` `vibration_1` records resampled from 64 kHz to 16 kHz (`~123 MB` retained float32 arrays).

Do not alter `T06_A1_cwru.csv`, `T06_A1_paderborn.csv`, or `T06_A1_split_summary.csv`; all experiments reproduce from those frozen split manifests.

---

## Environment Setup

Tested on openSUSE Tumbleweed (Intel Core i5-1340P, 16 logical CPUs, 16 GB RAM, CPU-only PyTorch 2.15.0, Python 3.13.15):

```bash
python3.13 -m venv venv
./venv/bin/python3.13 -m pip install --upgrade pip
./venv/bin/python3.13 -m pip install -r requirements.txt

```

---

## Protocol & Reproducibility Notes

* **Experiment Log:** `T06_A1_runlog.csv` records all 16 runs (20 columns), including the superseded pre-freeze Paderborn baseline (`PENV`, `component=superseded`, `test_scored=yes` on the old `2,613/1,565/3,125` split) disclosed alongside the official-split `PENV-OFF` evaluation (`3,116/1,863/3,724` split).
* **Error Analysis Caveat:** Paderborn test bearing `KI04` carries documented inner-ring pitting and outer-ring particle indentations (damage combination `M`) and is reported separately in `results/freeze_2026_11_20/freeze_results.json`.
* **Excluded Artifacts:** Raw recordings, processed `.npz` arrays, virtual environments, and `.pt` checkpoints are excluded from Git tracking.
