# Difficulty-Weighted Logit Adjustment for Rare-Class Recall on HAM10000

Course project for **CO3133 – Deep Learning** (HCMUT). We study whether adding a per-sample
difficulty weight to Logit Adjustment (**DH-LA**) improves recall of the rarest skin-lesion
classes (`df`, `vasc`, `akiec`) under a leakage-free, lesion-level protocol.

> Methodological study only. The models are **not** intended for clinical use.

## Key results (held-out test set, opened once)

ResNet-50, fixed lesion-level split (7145 / 1429 / 1441 images), mean ± std over seeds 42, 43, 44.

| Method | Macro-F1 | Rare-3 recall | Rare-3 F1 | ECE ×100 |
| --- | --- | --- | --- | --- |
| Cross-entropy (CE) | 55.81 ± 1.21 | 38.03 ± 1.53 | 40.80 | 4.47 |
| Weighted CE | **59.44 ± 1.36** | 64.20 ± 0.61 | **52.45** | 4.07 |
| Focal (γ=2) | 53.89 ± 0.52 | 34.81 ± 0.40 | 36.60 | 6.94 |
| Logit Adjustment (LA) | 54.87 ± 1.91 | 60.35 ± 4.83 | 39.49 | **2.33** |
| LDAM-style DRW | 56.87 ± 2.27 | 49.71 ± 7.68 | 43.43 | 4.05 |
| **DH-LA (ours)** | 55.36 ± 0.28 | **67.72 ± 5.08** | 41.64 | 3.42 |

- DH-LA has the highest Rare-3 recall: +7.38 points over LA (lesion bootstrap 95% CI [+1.96, +12.30]),
  but the gain varies strongly across seeds and Macro-F1 does not improve.
- Weighted CE remains the strongest baseline in Macro-F1 and Rare-3 F1.
- The test set has only 9 `df` images (one image = 11.1 recall points); rare-class conclusions are unstable.

Full tables: [`results/final/tables/`](results/final/tables/). Decision log: [`docs/DECISION.md`](docs/DECISION.md).

## Repository layout

```text
src/
  engine.py              data, losses (CE, WCE, Focal, LA, LDAM-DRW, DH-LA), training, evaluation, CLI
  figs.py                figures and LaTeX tables
notebooks/
  CO3133_final.ipynb     main notebook: rebuilds every table and figure from saved predictions
  archive/               earlier team notebooks, kept for traceability only
splits/                  fixed lesion-level split (CSV) + SHA-256 manifest
results/
  final/                 run registry, tables, figures, test predictions used in the report
  archive/               superseded results (mixed_split is INVALID, kept for transparency)
report/                  LNCS report (LaTeX, self-contained for Overleaf)
docs/                    decision log and weekly progress logs
requirements.txt         pinned dependencies (Python 3.11)
```

## Setup

```bash
py -3.11 -m venv .venv311                       # Linux/macOS: python3.11 -m venv .venv311
.venv311\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt` installs PyTorch built for CUDA 12.6. Without an NVIDIA GPU, replace `cu126` with `cpu`.

## Reproducing the results

**1. Tables and figures only (no GPU, no images).**
Open `notebooks/CO3133_final.ipynb` and run all cells. With the default flags
(`DOWNLOAD_IMAGES`, `RUN_TRAIN`, `EVAL_TEST` in section 1) it recomputes everything from the
predictions saved in `results/final/`.

**2. Training a single run.** Download HAM10000 (Kaggle `kmader/skin-cancer-mnist-ham10000`) into `images/`, then:

```bash
python src/engine.py --method ce --split lesion --seed 42
python src/engine.py --method dhla --tag dhla_conf_dyn --seed 42 \
    --loss_kwargs '{"hardness":"conf","mode":"dynamic","tau":1.0,"gamma":1.0}'
python src/engine.py --aggregate                 # mean ± std over runs
```

Methods: `ce`, `wce`, `focal`, `logit_adj`, `ldam_drw`, `dhla`. Shared settings: AdamW, lr 1e-4,
batch 32, 15 epochs, checkpoint by best validation Macro-F1. One run takes about 43 min on a T4.

Runs are written to `runs/`. **Project Drive** (run outputs, checkpoints): <https://drive.google.com/drive/folders/1UeX2VH0UGuzjLXitib8KuXWA9mZ_mGKq?usp=sharing>

## Evaluation protocol

- Split by `lesion_id` so no lesion appears in two splits; the split is read from fixed CSVs and checked by SHA-256.
- Method and hyper-parameters were chosen on validation only and recorded before the test set was opened once.
- Every checkpoint must reproduce ≥ 99.5% of its saved validation predictions before touching the test set.
- All runs are reported; none were dropped. Paired comparisons use per-seed t-intervals and a lesion-level bootstrap.

## Data

HAM10000 — Tschandl, Rosendahl & Kittler, *Scientific Data* 5, 180161 (2018).
Images are **not** redistributed in this repository; please obtain them from the original source and follow its license.

## Team

Dương Minh Huy · Trần Nhật Đăng · Phan Thanh Tấn · Nguyễn Phan Thanh Thiên

## Use of AI tools

Claude Code assisted with code review, refactoring, the analysis notebook and drafting documentation.
The team verified and is responsible for all results and conclusions.
