"""Grad-CAM of weighted CE, LA and DH-LA on the same test images (qualitative).

Checkpoints: seed 44 is the only seed with local checkpoints for all three methods (runs/*_s44/best.pt).
Images (fixed rule, no hand picking): the first lesion by image ID in each group of src/cases.py
(A gained by DH-LA, B missed by both, C nv false alarm), plus the first rare-class test image that all
three seed-44 models classify correctly. Grad-CAM (Selvaraju et al., ICCV 2017) is computed on the last
ResNet stage (layer4) for the class each model predicts.

Sanity check: the logits recomputed here must match the saved test logits (results/final/test_predictions).

Usage: python src/gradcam.py   (needs images/ and runs/*_s44/best.pt; writes results/final/figures/fig_gradcam.*)
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = Path(os.environ.get("HAM_IMAGES_DIR", ROOT / "images"))
RUNS_DIR = Path(os.environ.get("HAM_RUNS_DIR", ROOT / "runs"))
import sys
sys.path.insert(0, str(ROOT / "src"))
from engine import CLASSES, VAL_TRANSFORM  # same preprocessing as evaluation

SEED = 44
METHODS = {"Weighted CE": "wce", "LA": "logit_adj", "DH-LA": "dhla_conf_dyn"}
RARE = {"df", "vasc", "akiec"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test = pd.read_csv(ROOT / "splits/lesion_test.csv")


def load_model(prefix):
    run = RUNS_DIR / f"{prefix}_lesion_s{SEED}"
    cfg = json.loads((run / "result.json").read_text(encoding="utf-8"))["config"]
    m = timm.create_model(cfg["backbone"], pretrained=False, num_classes=len(CLASSES))
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    return m.eval().to(device)


def gradcam(model, x):
    feats = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    logits = model(x)
    h.remove()
    a = feats["a"]
    a.retain_grad()
    c = logits.argmax(1).item()
    logits[0, c].backward()
    w = a.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
    return cam, c, logits.softmax(1)[0, c].item(), logits.detach().cpu().numpy()[0]


# ---- image selection (fixed rule)
cases = pd.read_csv(ROOT / "results/final/tables/cases_test.csv")
picked = [(g.split(":")[0], cases[cases.group == g].sort_values("image_id").iloc[0].image_id)
          for g in sorted(cases.group.unique())]
saved = {k: np.load(ROOT / f"results/final/test_predictions/{p}_lesion_s{SEED}.npz")["logits"] for k, p in METHODS.items()}
y = test.dx.to_numpy()
all_right = np.ones(len(test), bool)
for k in METHODS:
    all_right &= np.array(CLASSES)[saved[k].argmax(1)] == y
cand = test[all_right & test.dx.isin(RARE)].sort_values("image_id")
picked.append(("D", cand.image_id.iloc[0]))
row_name = {"A": "A: gained by DH-LA", "B": "B: missed by both", "C": "C: nv false alarm", "D": "D: all correct"}

models = {k: load_model(p) for k, p in METHODS.items()}
fig, axes = plt.subplots(len(picked), 1 + len(METHODS), figsize=(1.55 * (1 + len(METHODS)) + 0.5, 2.05 * len(picked)))
max_dev = 0.0
for r, (g, iid) in enumerate(picked):
    i = int(np.where(test.image_id == iid)[0][0])
    img = Image.open(IMAGES_DIR / f"{iid}.jpg").convert("RGB")
    x = VAL_TRANSFORM(img).unsqueeze(0).to(device).requires_grad_(False)
    shown = np.asarray(img.resize((224, 224))) / 255.0      # what the network sees (aspect ratio squashed)
    axes[r, 0].imshow(shown)
    axes[r, 0].set_title(f"{iid}\ntrue: {y[i]}", fontsize=8.5)
    axes[r, 0].set_ylabel(row_name[g].replace(": ", ":\n"), fontsize=9)
    for c, (k, m) in enumerate(models.items(), start=1):
        cam, pc, prob, logits = gradcam(m, x.clone())
        max_dev = max(max_dev, float(np.abs(logits - saved[k][i]).max()))
        ax = axes[r, c]
        ax.imshow(shown)
        im = ax.imshow(cam, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ok = CLASSES[pc] == y[i]
        ax.set_title(f"{k}\npred {CLASSES[pc]} ({prob:.2f})", fontsize=8.5, color="black" if ok else "crimson")
        if r == 0:
            pass
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("Grad-CAM (normalised per image)")
fig.savefig(ROOT / "results/final/figures/fig_gradcam.png", dpi=170, bbox_inches="tight")
fig.savefig(ROOT / "results/final/figures/fig_gradcam.pdf", bbox_inches="tight")
print("picked:", picked)
print(f"max |recomputed - saved| test logit = {max_dev:.4f}")
assert max_dev < 1e-2, "recomputed logits do not match saved predictions"
