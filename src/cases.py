"""Representative successes and failures of DH-LA vs LA on the test set (qualitative).

Selection rule (fixed before looking at any image): a test image's prediction for a method is the
majority vote over seeds 42-44 (>=2 of 3 seeds; images
without a majority in either method are excluded). Three groups:
  A  gained   : rare-class image (df/vasc/akiec), LA wrong, DH-LA right
  B  missed   : rare-class image, both LA and DH-LA wrong
  C  false alarm: nv image, LA right, DH-LA predicts a rare class
Within each group images are sorted by image_id and the first N are shown (no hand picking).

Usage:
  python src/cases.py               # writes results/final/tables/cases_test.csv and figures/fig_cases.{png,pdf} (needs images/)
  python src/cases.py --table-only  # writes only results/final/tables/cases_test.csv (no images needed)
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--table-only", action="store_true", help="only rebuild results/final/tables/cases_test.csv (no images needed)")
ARGS = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = Path(os.environ.get("HAM_IMAGES_DIR", ROOT / "images"))
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
RARE = {CLASSES.index(c) for c in ["df", "vasc", "akiec"]}
NV = CLASSES.index("nv")
N = 4

test = pd.read_csv(ROOT / "splits/lesion_test.csv")


def vote(prefix):
    p = np.stack([np.load(ROOT / f"results/final/test_predictions/{prefix}_lesion_s{s}.npz")["logits"].argmax(1)
                  for s in (42, 43, 44)])
    maj = np.array([np.bincount(col, minlength=7).argmax() for col in p.T])
    agree = (p == maj).sum(0)
    return maj, agree


la, la_agree = vote("logit_adj")
dh, dh_agree = vote("dhla_conf_dyn")
y = test.dx.map(CLASSES.index).to_numpy()
rare = np.isin(y, list(RARE))
# a real majority needs >=2 of 3 seeds; a 3-way split has no majority (argmax would silently pick akiec)
ok = (la_agree >= 2) & (dh_agree >= 2)
print("images without a majority in LA or DH-LA (excluded):", int((~ok).sum()))
rare &= ok
groups = {
    "A: rare, gained by DH-LA": rare & (la != y) & (dh == y),
    "B: rare, missed by both": rare & (la != y) & (dh != y),
    "C: nv, false rare alarm by DH-LA": ok & (y == NV) & (la == y) & np.isin(dh, list(RARE)),
}
rows = []
for g, m in groups.items():
    for i in np.where(m)[0]:
        rows.append(dict(group=g, image_id=test.image_id[i], lesion_id=test.lesion_id[i], true=CLASSES[y[i]],
                         la=CLASSES[la[i]], dhla=CLASSES[dh[i]], dhla_seed_agreement=int(dh_agree[i]),
                         dx_type=test.dx_type[i]))
cases = pd.DataFrame(rows)
cases.to_csv(ROOT / "results/final/tables/cases_test.csv", index=False)
print(cases.groupby("group").size().to_string())
print(cases.groupby(["group", "true"]).size().to_string())
if ARGS.table_only:
    raise SystemExit(0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

fig, axes = plt.subplots(3, N, figsize=(1.65 * N, 5.6))
for r, g in enumerate(groups):
    sub = cases[cases.group == g].sort_values("image_id").drop_duplicates("lesion_id").head(N)
    axes[r, 0].set_ylabel(f"{g.split(':')[0]}\n(n={int(groups[g].sum())})", fontsize=11)
    for c in range(N):
        ax = axes[r, c]
        ax.set_xticks([]); ax.set_yticks([])
        if c >= len(sub):
            ax.axis("off"); continue
        row = sub.iloc[c]
        img = Image.open(IMAGES_DIR / f"{row.image_id}.jpg").convert("RGB").resize((300, 225))
        ax.imshow(img)
        ax.set_title(f"true {row.true} | LA {row.la}\nDH-LA {row.dhla} ({row.dhla_seed_agreement}/3)", fontsize=9)
fig.suptitle("Test set, majority vote over 3 seeds; first images by ID in each group", fontsize=10.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / f"results/final/figures/fig_cases.{ext}", dpi=150)
