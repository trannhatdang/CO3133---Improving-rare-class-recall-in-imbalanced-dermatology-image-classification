# Difficulty-Weighted Logit Adjustment for Rare-Class Recall on HAM10000

Course project for **CO3133 – Deep Learning** (HCMUT, semester 1, 2026–2027).
Do the rarest skin-lesion classes (`df`, `vasc`, `akiec`) get higher recall when Logit Adjustment
gets a per-sample difficulty weight (**DH-LA**)? We test this with a leakage-free, lesion-level protocol.

> This is a methodological study. The models are **not** intended for clinical use.

**Contents:** [Key results](#key-results-held-out-test-set-opened-once) ·
[Layout](#repository-layout) · [Setup](#setup) · [Reproducing](#reproducing-the-results) ·
[Data](#data-and-checkpoints) · [Protocol](#evaluation-protocol) ·
[Attribution](#reused-code-and-attribution) · [Team](#team-and-task-allocation)

## Key results (held-out test set, opened once)

Setup: ResNet-50 on a fixed lesion-level split (7145 / 1429 / 1441 images); mean ± std over seeds 42, 43 and 44.

| Method | Macro-F1 | Rare-3 recall | Rare-3 F1 | ECE ×100 |
| --- | --- | --- | --- | --- |
| Cross-entropy (CE) | 55.81 ± 1.21 | 38.03 ± 1.53 | 40.80 | 4.47 |
| Weighted CE | **59.44 ± 1.36** | 64.20 ± 0.61 | **52.45** | 4.07 |
| Focal (γ=2) | 53.89 ± 0.52 | 34.81 ± 0.40 | 36.60 | 6.94 |
| Logit Adjustment (LA) | 54.87 ± 1.91 | 60.35 ± 4.83 | 39.49 | **2.33** |
| LDAM-style DRW | 56.87 ± 2.27 | 49.71 ± 7.68 | 43.43 | 4.05 |
| **DH-LA (ours)** | 55.36 ± 0.28 | **67.72 ± 5.08** | 41.64 | 3.42 |

- **Highest rare-class recall.** DH-LA beats LA on Rare-3 recall by +7.38 points (lesion bootstrap 95% CI [+1.96, +12.30]).
  The gain varies strongly across seeds, and Macro-F1 does not improve.
- **Not only a moved boundary.** At the same validation Rare-3 recall, DH-LA keeps 2–3 more Macro-F1 points than LA
  (post-hoc analysis).
- **Weighted CE stays the strongest baseline.** It leads in Macro-F1, Rare-3 F1 and across the whole validation
  trade-off curve. Adding the same difficulty weight to Weighted CE (post-hoc ablation) raises Rare-3 recall by
  +2.35 on validation and +2.87 on test, with no Macro-F1 cost. All intervals contain zero.
- **Rare-class conclusions are unstable.** The test set has only 9 `df` images, so one image moves `df` recall by 11.1 points.

Full tables: [`results/final/tables/`](results/final/tables/) · decision log: [`docs/DECISION.md`](docs/DECISION.md) ·
report: [`report/`](report/) (LNCS, LaTeX; build with `latexmk -pdf main.tex` in `report/`).

## Repository layout

```text
src/
  engine.py              data, losses (CE, WCE, Focal, LA, LDAM-DRW, DH-LA), training, evaluation, CLI
  figs.py                figures and LaTeX tables used by the notebook
  operating_point.py     post-hoc comparison at matched validation Rare-3 recall
  ablation_dhwce.py      post-hoc ablation: difficulty weight on top of Weighted CE
  cases.py               fixed-rule selection of test success/failure cases
  gradcam.py             Grad-CAM of WCE, LA and DH-LA (seed 44 checkpoints)
scripts/
  reproduce.py           one command: tests + notebook + post-hoc analyses, then checks every table against the published hashes
  train_dhwce.py         trains the WCE + difficulty-weight ablation (seeds 42-44, ~4.5 h on a GTX 1050 Ti)
  train_missing.py       exact script that trained 6 runs locally (30/11/2026)
  train_retrain.py       exact script that retrained 2 runs with corrupted checkpoints (02/12/2026)
notebooks/
  CO3133_final.ipynb     main notebook (Vietnamese comments): checks all 28 runs and rebuilds the tables
  archive/               earlier team notebooks, kept for traceability only
tests/                   pytest: losses, split SHA-256, saved predictions of every run (CPU, ~20 s)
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
Exact versions used for the final evaluation: [`results/final/environment.json`](results/final/environment.json).

## Reproducing the results

**One command (no GPU, no images, ~5 min):**

```bash
python scripts/reproduce.py              # add --figures to also rebuild cases and Grad-CAM (needs images, checkpoints)
```

It runs the unit tests, executes the notebook headless and the post-hoc scripts, then checks that every
table in `results/final/tables/` matches its SHA-256 in `results/final/tables.sha256` (Git not needed). It ends with `REPRODUCED` or names the
step that failed. The individual steps are below, ordered from cheapest to most expensive.

**Unit tests only (~20 s):** `python -m pytest -q`.

**1. Main tables (no GPU, no images, ~2 min).** Open `notebooks/CO3133_final.ipynb` and *Run All* with the
default flags (section 1). It validates every run in `results/final/registry/` (configuration, 15 epochs,
split order, recomputed metrics) and rebuilds the tables from the saved predictions.
We checked this on a fresh copy of the repository: the regenerated `main_val.csv`, `main_test.csv`,
`table_main_val.tex` and `table_main_test.tex` are byte-identical to the committed ones.

**2. Post-hoc analyses (no GPU, no images).**

```bash
python src/operating_point.py      # matched operating points: tables op_*.csv, figure fig_op_tradeoff
python src/ablation_dhwce.py       # WCE vs WCE + difficulty weight: tables/ablation_dhwce.csv
```

**3. Qualitative figures (needs images; Grad-CAM also needs checkpoints, CPU is enough).**

```bash
python src/cases.py                # fig_cases, tables/cases_test.csv
python src/gradcam.py              # fig_gradcam; asserts the recomputed logits equal the saved ones
```

**4. Training (needs images and a GPU; ~43 min per run on a T4, ~85 min on a GTX 1050 Ti).**

```bash
python src/engine.py --method ce --split lesion --seed 42
python src/engine.py --method dhla --tag dhla_conf_dyn --seed 42 \
    --loss_kwargs '{"hardness":"conf","mode":"dynamic","tau":1.0,"gamma":1.0}'
python src/engine.py --aggregate                 # mean ± std over runs
```

Methods: `ce`, `wce`, `focal`, `logit_adj`, `ldam_drw`, `dhla`. Shared settings: AdamW, lr 1e-4,
batch 32, 15 epochs, checkpoint by best validation Macro-F1. The configuration of every run (tag → method
and loss arguments) is the `CONFIGS` dictionary in section 7 of the notebook. Runs are written to `runs/`
and resume automatically if interrupted. 17 runs were trained on Colab through the notebook, 11 locally
through `scripts/` (see the report, Section 5). The scripts run on Windows, Linux and macOS.

### Where each report element comes from

| Report element | Produced by | Output |
| --- | --- | --- |
| Tab. main val/test, paired, per-class; Fig. EDA, confusion, reliability, curves, weights | notebook | `results/final/tables`, `figures` |
| Tab. matched operating points, Fig. trade-off curves | `src/operating_point.py` | `op_*.csv`, `fig_op_tradeoff` |
| Ablation "difficulty weight on top of WCE" (post hoc) | `scripts/train_dhwce.py`, `src/ablation_dhwce.py` | `ablation_dhwce.csv` |
| Fig. success/failure cases | `src/cases.py` | `cases_test.csv`, `fig_cases` |
| Fig. Grad-CAM | `src/gradcam.py` | `fig_gradcam` |

## Data and checkpoints

- **Images.** HAM10000 — Tschandl, Rosendahl & Kittler, *Scientific Data* 5, 180161 (2018), CC BY-NC 4.0
  (Harvard Dataverse, doi:10.7910/DVN/DBW86T). Images are **not** redistributed here. Set
  `DOWNLOAD_IMAGES = True` in the notebook (uses Kaggle `kmader/skin-cancer-mnist-ham10000` via `kagglehub`),
  or put all 10,015 `ISIC_*.jpg` files flat in `images/` (both Kaggle parts merged), or point
  `HAM_IMAGES_DIR` to them.
- **Checkpoints and raw run folders** (`best.pt`, `train.log`, `result.json`, `predictions.npz`):
  [project Google Drive](https://drive.google.com/drive/folders/1wMCP1QMGMqLrBE9Dy7hwzOG8JmzM6XY_?usp=drive_link).
  Copy a run folder into `runs/` (e.g. `runs/dhla_conf_dyn_lesion_s44/`). CE seed 44 has no checkpoint;
  its saved test logits are used instead (stated in the report).

## Evaluation protocol

- Split by `lesion_id` so no lesion appears in two splits; the split is read from fixed CSVs and checked by SHA-256.
- Method and hyper-parameters were chosen on validation only and recorded before the test set was opened once.
- Every checkpoint must reproduce ≥ 99.5% of its saved validation predictions before touching the test set.
- All runs are reported; none were dropped. Paired comparisons use per-seed t-intervals and a lesion-level bootstrap.
- Analyses added after the test set was opened (matched operating points, cases, Grad-CAM) are labelled as post hoc.

## Reused code and attribution

| Component | Source | Status |
| --- | --- | --- |
| ResNet-50, ImageNet weights | [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) | used unchanged |
| Transforms, data loading | torchvision (BSD-3) | used unchanged |
| Metric functions, transforms, `Dataset` in `engine.py` | team notebook `notebooks/archive/DL_TV1.ipynb` | reused verbatim (marked in code) |
| Focal loss | Lin et al., ICCV 2017 | own re-implementation, no α term |
| Logit Adjustment (loss and post-hoc) | Menon et al., ICLR 2021 | own re-implementation |
| LDAM + DRW | Cao et al., NeurIPS 2019; Cui et al., CVPR 2019 | own simplified re-implementation (linear head, s = 1) |
| Grad-CAM | Selvaraju et al., ICCV 2017 | own minimal implementation (`src/gradcam.py`) |
| **DH-LA** | this project | own |

No third-party code was copied into this repository. AI assistance (Claude Code) was used for code review,
refactoring, analysis scripts and drafting; it is disclosed in the report. No AI model produced predictions.

## Team and task allocation

The roles follow the team plan in the shared planning sheet ("btl deep learning"). That sheet defined
three lead roles; the fourth member took the support role shown below.

| Member | Student ID | Role | Main tasks |
| --- | --- | --- | --- |
| **Tran Nhat Dang**| 2310737 | Data & protocol lead | Download HAM10000 and its metadata; EDA and duplicate check (dHash); lesion-level split with `StratifiedGroupKFold`, plus a check that no `lesion_id` overlaps between splits; image-level vs. lesion-level leakage experiment; CE baseline; backing up checkpoints to Drive; checking the dataset license; opening the test set (with Huy) |
| **Duong Minh Huy** | 2411166 | Baseline & method lead | Weighted CE, Focal, Logit Adjustment and LDAM-DRW baselines; Macro-F1 and per-class recall metrics; implementing DH-LA; ablations (no hardness, static vs. dynamic, confidence vs. loss hardness); runs over 3 seeds; checking the 25 checkpoints and retraining the 2 corrupted runs; repository structure and final notebook |
| **Phan Thanh Tan** | 2213076 | Analysis & writing lead | Confusion matrices, ECE, subgroup and error analysis; matched operating points; failure cases and Grad-CAM; Weighted CE + difficulty-weight ablation; LNCS report; README, environment and reproduction scripts |
| **Nguyen Phan Thanh Thien**| 2313220 | Experiments & review | Help running experiments and seeds; draft of Related Work; checking references and visually re-checking the duplicate groups; proofreading the report and checking LNCS format |

Decisions that affect the method or the evaluation are recorded in [`docs/DECISION.md`](docs/DECISION.md) and discussed by the whole team.
