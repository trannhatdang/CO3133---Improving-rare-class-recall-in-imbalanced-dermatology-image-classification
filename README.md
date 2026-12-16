# Difficulty-Weighted Logit Adjustment for Rare-Class Recall on HAM10000

Course project for **CO3133 – Deep Learning** (HCMUT, semester 1, 2026–2027).
Do the rarest skin-lesion classes (`df`, `vasc`, `akiec`) get higher recall when Logit Adjustment
gets a per-sample difficulty weight (**DH-LA**)? We test this with a leakage-free, lesion-level protocol.

> This is a methodological study. The models are **not** intended for clinical use.

**Contents:** [Key results](#key-results) ·
[Layout](#repository-layout) · [Setup](#setup) · [Reproducing](#reproducing-the-results) ·
[Data](#data-and-checkpoints) · [Protocol](#evaluation-protocol) ·
[Attribution](#reused-code-and-attribution) · [Team](#team-and-task-allocation)

## Key results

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
  reproduce.py           verifies saved predictions -> all 19 tables (CPU), or + cases/Grad-CAM with --figures (auto-downloads images)
  train_all.py           trains all 28 report runs (or 18 main-table runs with --main-only) from scratch; resumable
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
.venv311\Scripts\activate                       # PowerShell: .venv311\Scripts\Activate.ps1 | Linux/macOS: source .venv311/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` installs PyTorch built for CUDA 12.6. Without an NVIDIA GPU, replace `cu126` with `cpu`.
Exact versions used for the final evaluation: [`results/final/environment.json`](results/final/environment.json).

## Reproducing the results

**What is already in this repository vs. external:**
- **Already included (`results/final/`):** pre-saved validation logits (28 runs, `registry/`), test logits (25 runs, `test_predictions/`), tables, and figures. No `.pt` model weights or raw images are stored in Git.
- **External — HAM10000 images (`images/`):** 10,015 JPGs from Kaggle; auto-downloaded by `python scripts/reproduce.py --download-images` (or `--figures`).
- **External — trained checkpoints (`runs/`):** `best.pt` weights (~90 MB each) hosted on [Google Drive](https://drive.google.com/drive/folders/1wMCP1QMGMqLrBE9Dy7hwzOG8JmzM6XY_?usp=drive_link), or generated by Option 2 / Option 3 below.

Choose **Option 1** to verify and rebuild every table and figure without retraining, **Option 2** to train a single run on a GPU to test/verify the training pipeline, or **Option 3** to retrain the full suite from scratch.

---

### Option 1 — Recreate tables & figures without retraining

#### 1a. From saved predictions only (CPU, no images, no checkpoints, ~5 min)

```bash
python scripts/reproduce.py
```

This does **not** train or run inference on any neural network. It verifies the code and analysis pipeline from the saved `.npz` logits already committed in `results/final/`:
1. Runs `pytest -q tests` (loss math unit tests, split SHA-256 & zero-overlap checks, recomputed val Macro-F1 for all 28 runs).
2. Executes `notebooks/CO3133_final.ipynb` headless (rebuilds validation/test tables, bootstrap CIs, and plots, then runs `src/operating_point.py` and `src/ablation_dhwce.py`), plus `src/cases.py --table-only` for `cases_test.csv`.
3. Compares all **19** regenerated tables in `results/final/tables/` against `results/final/tables.sha256` (Git not needed) and prints `REPRODUCED`.

*(Unit tests only, ~20 s: `python -m pytest -q`.)*

#### 1b. With images and existing checkpoints from Google Drive (no training)

1. Download the `runs/` folder from the [project Google Drive](https://drive.google.com/drive/folders/1wMCP1QMGMqLrBE9Dy7hwzOG8JmzM6XY_?usp=drive_link) (`DL_HAM10000/runs/`) and place it at **`runs/`** in the repository root so paths look like:
   ```text
   runs/
     wce_lesion_s44/best.pt
     logit_adj_lesion_s44/best.pt
     dhla_conf_dyn_lesion_s44/best.pt
     ...
   ```
   *(Do **not** put checkpoints inside `results/final/registry/`; all scripts load `best.pt` from `runs/` or `HAM_RUNS_DIR`. `ce_lesion_s44` has no `best.pt` and uses its saved test logits.)*
2. Run:
   ```bash
   python scripts/reproduce.py --figures
   ```
   This automatically downloads the 10,015 HAM10000 images via `kagglehub` into `images/` (if missing), runs everything in Option 1a, and builds `fig_cases` (`src/cases.py`) and `fig_gradcam` (`src/gradcam.py`, which loads the real seed-44 `best.pt` checkpoints and asserts recomputed test logits match the saved ones within `1e-2`).
3. **Optional — force full test-set re-inference from all downloaded checkpoints:** by default the notebook reuses cached `results/final/test_predictions/*.npz`. To recompute test logits from every `runs/*/best.pt` (each checkpoint is first checked for ≥ 99.5% validation agreement; GPU recommended):
   ```bash
   mv results/final/test_predictions results/final/test_predictions.bak
   python scripts/reproduce.py
   ```

**`scripts/reproduce.py` flags & environment variables:**

| Flag / Env var | Purpose |
| --- | --- |
| *(no flags)* | Run unit tests + notebook + post-hoc scripts + `cases.py --table-only` + SHA-256 check on all 19 tables (CPU, no downloads) |
| `--figures` | Also auto-download HAM10000 images (if missing) and rebuild `fig_cases` and `fig_gradcam` (requires seed-44 checkpoints in `runs/`) |
| `--download-images` | Only download the 10,015 HAM10000 JPGs into `images/` via `kagglehub` and exit |
| `--update-hashes` | Only rewrite `results/final/tables.sha256` after an intentional table change |
| `HAM_IMAGES_DIR` | Override image directory (default: `images/`) |
| `HAM_RUNS_DIR` | Override checkpoints/runs directory (default: `runs/`) |
| `HAM_OUT_DIR` | Override notebook output directory (default: `results/final/`) |

---

### Option 2 — Train a single run to test/verify training (GPU + HAM10000 images)

Use this to verify the training pipeline end-to-end on one method/seed (~43 min on an NVIDIA T4 or ~85 min on a GTX 1050 Ti) and compare its `result.json` metrics against the report.

**1. Download the 10,015 HAM10000 images into `images/`:**

```bash
python scripts/reproduce.py --download-images
```

*(Alternatively, place all 10,015 `ISIC_*.jpg` files flat in `images/`, or point `HAM_IMAGES_DIR` to an existing folder.)*

**2. Run any single method/seed with `src/engine.py`:**

```bash
# Main baselines & proposed method (repeat for --seed 42, 43, 44)
python src/engine.py --method ce --split lesion --seed 42
python src/engine.py --method wce --split lesion --seed 42
python src/engine.py --method focal --split lesion --seed 42 --loss_kwargs '{"gamma":2.0}'
python src/engine.py --method logit_adj --split lesion --seed 42 --loss_kwargs '{"tau":1.0}'
python src/engine.py --method ldam_drw --split lesion --seed 42
python src/engine.py --method dhla --tag dhla_conf_dyn --split lesion --seed 42 \
    --loss_kwargs '{"tau":1.0,"hardness":"conf","mode":"dynamic","gamma":1.0}'

# Summarise validation metrics (mean ± std) across finished runs in runs/
python src/engine.py --aggregate
```

> Runs write to `runs/<tag>_lesion_s<seed>/` and **resume automatically** if interrupted mid-epoch. If a run has already finished, `engine.py` refuses to delete it unless you pass `--overwrite`. Pass the exact `--loss_kwargs` above if you want the notebook's config validator (`check_run`) to accept the run.

**`src/engine.py` parameter reference:**

| Flag | Default | Purpose |
| --- | --- | --- |
| `--method` | `ce` | Loss family: `ce`, `wce`, `focal`, `logit_adj`, `ldam_drw`, `dhla` |
| `--tag` | same as `--method` | Run group name used for the output folder (`runs/<tag>_<split>_s<seed>/`) |
| `--split` | `lesion` | Split CSV prefix in `splits/` (`lesion` is the leakage-free protocol) |
| `--seed` | `42` | Training random seed (report uses `42`, `43`, `44`) |
| `--epochs` | `15` | Training epochs (AdamW, cosine LR decay, checkpointed by best val Macro-F1) |
| `--batch_size` | `32` | Mini-batch size |
| `--lr` | `1e-4` | Initial learning rate (weight decay is fixed at `1e-2`) |
| `--loss_kwargs` | `{}` | JSON dict of loss hyperparameters (see table below) |
| `--overwrite` | off | Delete existing artifacts for this run and train from epoch 1 (otherwise resumes or stops) |
| `--aggregate` | off | Skip training and print mean ± std over finished runs in `--out_dir` |
| `--which` | `val` | Split to summarise with `--aggregate` (`val` or `test`) |
| `--images_dir` / `--out_dir` | `images/` / `runs/` | Override input images folder or output runs folder |

**`--loss_kwargs` keys (exact `CONFIGS` used in the report):**

| Tag (`--tag`) | `--method` | `--loss_kwargs` | Meaning |
| --- | --- | --- | --- |
| `focal` / `focal_g1` | `focal` | `{"gamma":2.0}` / `{"gamma":1.0}` | Focusing exponent $\gamma$ (no $\alpha$ term) |
| `logit_adj` / `la_tau0.5` / `la_tau1.5` | `logit_adj` | `{"tau":1.0}` / `0.5` / `1.5` | Prior-adjustment strength $\tau$ |
| `dhla_conf_dyn` | `dhla` | `{"tau":1.0,"hardness":"conf","mode":"dynamic","gamma":1.0}` | Proposed DH-LA: confidence hardness, updated each batch after 1 warm-up epoch |
| `dhla_conf_static` | `dhla` | `{"tau":1.0,"hardness":"conf","mode":"static","gamma":1.0}` | Hardness fixed once after epoch 3 |
| `dhla_loss_dyn` | `dhla` | `{"tau":1.0,"hardness":"loss","mode":"dynamic","gamma":1.0}` | Normalised per-sample CE hardness (clipped at 5) |
| `dhwce_conf_dyn` | `dhla` | `{"tau":0.0,"hardness":"conf","mode":"dynamic","gamma":1.0,"class_weight":true}` | Post-hoc ablation: difficulty weight stacked on Weighted CE |

---

### Option 3 — Train the full suite from scratch (GPU + HAM10000 images)

Retrains all **28** report runs (25 core/ablation/sweep runs + 3 post-hoc `dhwce` runs) or the **18** main-table runs (~43 min/run on a T4 or ~85 min/run on a GTX 1050 Ti). Requires the HAM10000 images from Option 2 step 1.

```bash
python scripts/train_all.py                          # all 28 runs -> runs/ (skips finished, resumes interrupted)
python scripts/train_all.py --out_dir runs_repro     # write to a separate folder, leaving runs/ untouched
python scripts/train_all.py --main-only              # 18 main-table runs only (6 methods x 3 seeds)
python scripts/train_all.py --dry-run                # preview which runs would train, resume, or skip
```

- **Post-hoc ablation only (`dhwce_conf_dyn`, seeds 42–44):** `python scripts/train_dhwce.py`.
- **Via notebook (25 core, ablation, and sweep runs):** Open `notebooks/CO3133_final.ipynb`, set `RUN_TRAIN = True` in section 1, and point `HAM_OUT_DIR` to a fresh directory (e.g. `HAM_OUT_DIR=results/repro`) so the notebook does not skip runs already recorded in `results/final/registry/`. Then *Run All*.
- *(17 of the original runs were trained on Colab via the notebook and 11 locally via `scripts/train_missing.py`, `scripts/train_retrain.py`, and `scripts/train_dhwce.py`; see the report, Section 5.)*

### Where each report element comes from

| Report element | Produced by | Output |
| --- | --- | --- |
| Tab. main val/test, paired, per-class; Fig. EDA, confusion, reliability, curves, weights | `notebooks/CO3133_final.ipynb` | `results/final/tables`, `figures` |
| Tab. matched operating points, Fig. trade-off curves | `src/operating_point.py` | `op_*.csv`, `fig_op_tradeoff` |
| Ablation "difficulty weight on top of WCE" (post hoc) | `scripts/train_dhwce.py`, `src/ablation_dhwce.py` | `ablation_dhwce.csv` |
| Tab. & Fig. success/failure cases | `src/cases.py` | `cases_test.csv`, `fig_cases` |
| Fig. Grad-CAM | `src/gradcam.py` | `fig_gradcam` |

## Data and checkpoints

- **Images.** HAM10000 — Tschandl, Rosendahl & Kittler, *Scientific Data* 5, 180161 (2018), CC BY-NC 4.0
  (Harvard Dataverse, doi:10.7910/DVN/DBW86T). Images are **not** redistributed here. Use
  `python scripts/reproduce.py --download-images` (Kaggle `kmader/skin-cancer-mnist-ham10000` via `kagglehub`),
  or place all 10,015 `ISIC_*.jpg` files flat in `images/`, or point `HAM_IMAGES_DIR` to them.
- **Checkpoints and raw run folders** (`best.pt`, `train.log`, `result.json`, `predictions.npz`):
  [project Google Drive](https://drive.google.com/drive/folders/1wMCP1QMGMqLrBE9Dy7hwzOG8JmzM6XY_?usp=drive_link) (`DL_HAM10000/runs/`).
  Place the downloaded `runs/` folder at `runs/` in the repository root (e.g. `runs/dhla_conf_dyn_lesion_s44/best.pt`).
  CE seed 44 has no checkpoint; its saved test logits are used instead (stated in the report).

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
