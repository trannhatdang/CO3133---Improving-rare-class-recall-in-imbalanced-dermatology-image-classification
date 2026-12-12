"""Matched operating-point analysis (no retraining).

Question: is DH-LA's Rare-3 recall gain more than a shift of the decision threshold
towards rare classes? Every method gets the same post-hoc tool: logits z - t*log(pi)
(pi = training-split class prior). t is chosen on VALIDATION only so that validation
Rare-3 recall reaches a target T; the same t is then applied to the test logits.
Comparing methods at equal Rare-3 recall shows which one pays less Macro-F1 / precision.

Usage: python src/operating_point.py   (writes results/final/tables/op_*.csv and figures/fig_op_*.png)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
RARE = [CLASSES.index(c) for c in ["df", "vasc", "akiec"]]
METHODS = {"CE": "ce", "Weighted CE": "wce", "LA": "logit_adj", "LDAM-style": "ldam_drw", "DH-LA": "dhla_conf_dyn"}
SEEDS = [42, 43, 44]
TARGETS = [70, 75, 80, 85]                     # validation Rare-3 recall targets (%)
GRID = np.round(np.arange(-2.0, 4.0001, 0.01), 2)
N_BOOT = 2000

train = pd.read_csv(ROOT / "splits/lesion_train.csv")
prior = train.dx.value_counts().reindex(CLASSES).to_numpy(float)
LOGPI = np.log(prior / prior.sum())
test_lesion = pd.read_csv(ROOT / "splits/lesion_test.csv").lesion_id.to_numpy()


def load(prefix, seed):
    v = np.load(ROOT / f"results/final/registry/{prefix}_lesion_s{seed}/predictions.npz")
    t = np.load(ROOT / f"results/final/test_predictions/{prefix}_lesion_s{seed}.npz")
    return v["val_logits"], v["val_targets"], t["logits"], t["targets"]


def metrics(y, pred):
    cm = np.bincount(y * 7 + pred, minlength=49).reshape(7, 7).astype(float)
    tp = np.diag(cm)
    p = np.divide(tp, cm.sum(0), out=np.zeros(7), where=cm.sum(0) > 0)
    r = np.divide(tp, cm.sum(1), out=np.zeros(7), where=cm.sum(1) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(7), where=(p + r) > 0)
    return dict(macro_f1=100 * f.mean(), rare3_recall=100 * r[RARE].mean(),
                rare3_precision=100 * p[RARE].mean(), rare3_f1=100 * f[RARE].mean())


def pick_t(logits, y, target):
    """Smallest shift t whose validation Rare-3 recall reaches the target."""
    for t in GRID:
        if metrics(y, (logits - t * LOGPI).argmax(1))["rare3_recall"] >= target:
            return t
    return None


# sanity: test targets must match split order
_, _, _, yt = load("ce", 42)
dx = pd.read_csv(ROOT / "splits/lesion_test.csv").dx.map(CLASSES.index).to_numpy()
assert (yt == dx).all(), "test prediction order does not match splits/lesion_test.csv"

rows, curves, preds = [], [], {}
for name, prefix in METHODS.items():
    for s in SEEDS:
        zv, yv, zt, yt = load(prefix, s)
        for t in GRID[::5]:                       # trade-off curves (validation and test)
            for split, z, y in (("val", zv, yv), ("test", zt, yt)):
                curves.append(dict(method=name, seed=s, t=t, split=split, **metrics(y, (z - t * LOGPI).argmax(1))))
        rows.append(dict(method=name, seed=s, target="native", t=0.0, **metrics(yt, zt.argmax(1))))
        preds[(name, s, "native")] = zt.argmax(1)
        for T in TARGETS:
            t = pick_t(zv, yv, T)
            if t is None:
                continue
            pt = (zt - t * LOGPI).argmax(1)
            preds[(name, s, T)] = pt
            rows.append(dict(method=name, seed=s, target=T, t=t, **metrics(yt, pt)))

per_seed = pd.DataFrame(rows)
out = ROOT / "results/final/tables"
per_seed.to_csv(out / "op_per_seed_test.csv", index=False)
pd.DataFrame(curves).to_csv(out / "op_curves.csv", index=False)

cols = ["t", "rare3_recall", "macro_f1", "rare3_precision", "rare3_f1"]
summ = per_seed.groupby(["target", "method"], sort=False)[cols].agg(["mean", "std"]).round(2)
summ.to_csv(out / "op_summary_test.csv")
print(summ.to_string())

# paired DH-LA minus baseline at each matched target: per-seed t-interval + lesion bootstrap
from scipy import stats
rng = np.random.default_rng(0)
uniq, inv = np.unique(test_lesion, return_inverse=True)
groups = [np.where(inv == g)[0] for g in range(len(uniq))]


BOOT_IDX = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]
MET = ["macro_f1", "rare3_f1", "rare3_precision", "rare3_recall"]


def boot_diff(base, T):
    """Same lesion resample for both methods and all seeds; returns {metric: (lo, hi)}."""
    vals = {m: [] for m in MET}
    for idx in BOOT_IDX:
        acc = {m: 0.0 for m in MET}
        for s in SEEDS:
            a, b = metrics(yt[idx], preds[("DH-LA", s, T)][idx]), metrics(yt[idx], preds[(base, s, T)][idx])
            for m in MET:
                acc[m] += (a[m] - b[m]) / len(SEEDS)
        for m in MET:
            vals[m].append(acc[m])
    return {m: np.percentile(v, [2.5, 97.5]) for m, v in vals.items()}


paired = []
for T in ["native"] + TARGETS:
    for base in ["LA", "Weighted CE", "CE", "LDAM-style"]:
        if not all((m, s, T) in preds for m in ("DH-LA", base) for s in SEEDS):
            continue
        ci = boot_diff(base, T)
        for metric in MET:
            a = per_seed[(per_seed.method == "DH-LA") & (per_seed.target == T)].sort_values("seed")[metric].to_numpy()
            b = per_seed[(per_seed.method == base) & (per_seed.target == T)].sort_values("seed")[metric].to_numpy()
            d = a - b
            ti = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
            lo, hi = ci[metric]
            paired.append(dict(target=T, baseline=base, metric=metric, diff=round(d.mean(), 2),
                               per_seed=" / ".join(f"{x:+.2f}" for x in d),
                               t_lo=round(ti[0], 2), t_hi=round(ti[1], 2), boot_lo=round(lo, 2), boot_hi=round(hi, 2)))
pd.DataFrame(paired).to_csv(out / "op_paired_test.csv", index=False)
print(pd.DataFrame(paired).to_string())

# figure: Macro-F1 vs Rare-3 recall as t varies (seed-averaged at each t)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cv = pd.DataFrame(curves).groupby(["split", "method", "t"])[["rare3_recall", "macro_f1", "rare3_precision"]].mean().reset_index()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)   # ~LNCS text width, so fonts print near size
for ax, split in zip(axes, ["val", "test"]):
    for name in METHODS:
        c = cv[(cv.split == split) & (cv.method == name)].sort_values("t")
        c = c[(c.rare3_recall >= 30) & (c.rare3_recall <= 95)]
        ax.plot(c.rare3_recall, c.macro_f1, label=name, lw=2 if name == "DH-LA" else 1.3)
        n = c[c.t == 0]
        ax.scatter(n.rare3_recall, n.macro_f1, s=25, zorder=3)
    ax.set_title(f"{split} (mean of 3 seeds)")
    ax.set_xlabel("Rare-3 recall (%)"); ax.grid(alpha=.3)
axes[0].set_ylabel("Macro-F1 (%)"); axes[1].legend()
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / f"results/final/figures/fig_op_tradeoff.{ext}", dpi=200)
json.dump({"targets": TARGETS, "grid": [float(GRID[0]), float(GRID[-1]), 0.01], "n_boot": N_BOOT,
           "rule": "t = smallest grid value with validation Rare-3 recall >= target; applied unchanged to test"},
          open(out / "op_protocol.json", "w"), indent=1)
