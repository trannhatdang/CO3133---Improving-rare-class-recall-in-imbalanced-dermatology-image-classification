"""Post-hoc ablation (added 12/12/2026, after the test set was opened on 07/12):
does the DH-LA difficulty weight help when stacked on Weighted CE instead of LA?

Compares wce vs dhwce_conf_dyn (and logit_adj vs dhla_conf_dyn for reference),
paired by seed, on validation (decision split) and test (reported only).
Lesion-level bootstrap (2000 resamples, rng seed 0) of the seed-averaged difference.
Writes results/final/tables/ablation_dhwce.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
RARE = [0, 3, 6]
SEEDS = [42, 43, 44]
PAIRS = [("wce", "dhwce_conf_dyn"), ("logit_adj", "dhla_conf_dyn")]
MET = ["macro_f1", "rare3_recall", "rare3_precision", "bal_acc"]


def load(tag, seed, split):
    if split == "val":
        d = np.load(ROOT / f"results/final/registry/{tag}_lesion_s{seed}/predictions.npz")
        return d["val_logits"], d["val_targets"]
    d = np.load(ROOT / f"results/final/test_predictions/{tag}_lesion_s{seed}.npz")
    return d["logits"], d["targets"]


def metrics(y, p):
    cm = np.bincount(y * 7 + p, minlength=49).reshape(7, 7).astype(float)
    tp = np.diag(cm); rec = tp / np.maximum(cm.sum(1), 1); pre = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(rec + pre > 0, 2 * rec * pre / np.maximum(rec + pre, 1e-12), 0)
    return dict(macro_f1=f1.mean(), rare3_recall=rec[RARE].mean(),
                rare3_precision=pre[RARE].mean(), bal_acc=rec.mean())


rows = []
for split in ("val", "test"):
    lesion = pd.read_csv(ROOT / f"splits/lesion_{split}.csv").lesion_id.to_numpy()
    groups = [np.flatnonzero(lesion == g) for g in pd.unique(lesion)]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(2000)]
    for base, new in PAIRS:
        P = {t: [load(t, s, split) for s in SEEDS] for t in (base, new)}
        y = P[base][0][1]
        assert all((P[t][i][1] == y).all() for t in P for i in range(3))
        pred = {t: [l.argmax(1) for l, _ in P[t]] for t in P}
        for m in MET:
            per = [metrics(y, pred[new][i])[m] - metrics(y, pred[base][i])[m] for i in range(3)]
            bd = [np.mean([metrics(y[b], pred[new][i][b])[m] - metrics(y[b], pred[base][i][b])[m]
                           for i in range(3)]) for b in boot]
            rows.append(dict(split=split, base=base, new=new, metric=m,
                             base_mean=100 * np.mean([metrics(y, q)[m] for q in pred[base]]),
                             new_mean=100 * np.mean([metrics(y, q)[m] for q in pred[new]]),
                             diff=100 * np.mean(per), diff_seeds=" ".join(f"{100*v:+.2f}" for v in per),
                             boot_lo=100 * np.percentile(bd, 2.5), boot_hi=100 * np.percentile(bd, 97.5)))
df = pd.DataFrame(rows).round(2)
df.to_csv(ROOT / "results/final/tables/ablation_dhwce.csv", index=False)
print(df.to_string(index=False))
