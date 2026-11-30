"""
figs.py - hinh va bang cho bai bao LNCS (HAM10000 long-tail, DH-LA).

Quy uoc:
  * Moi hinh luu 2 ban vao <fig_dir>: .pdf (vector, nhung font TrueType - Springer khong nhan Type 3)
    va .png (300 dpi, de xem nhanh). Trong LaTeX dung ban .pdf.
  * Kich thuoc theo LNCS: be rong chu 12.2 cm = 4.8 inch. Font 8 pt de khi chen vao van doc duoc.
  * Mau theo bang Okabe-Ito (an toan cho nguoi mu mau, in den trang van phan biet nho hatch/marker).
  * Moi ham nhan DataFrame tu load_runs(); thanh so/std tinh theo seed (ddof=1), khong co std neu chi 1 seed.

Dung trong notebook:
    import figs
    figs.set_paper_style()
    d = figs.load_runs(RUNS, "lesion", "test")
    figs.fig_per_class_recall(d, MAIN, FIG_DIR)
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]          # giong TV1
BY_FREQ = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]            # thu tu giam dan theo tan suat (train)
RARE3 = ["df", "vasc", "akiec"]
PROTOCOL_VERSION = "tv2-val-only-v4"
COL_W = 4.8                                                              # inch, be rong chu cua LNCS

PRETTY = {
    "ce": "CE", "wce": "Weighted CE", "focal": "Focal ($\\gamma$=2)", "focal_g1": "Focal ($\\gamma$=1)",
    "logit_adj": "LA", "la_tau0.5": "LA ($\\tau$=0.5)", "la_tau1.5": "LA ($\\tau$=1.5)", "ldam_drw": "LDAM-style DRW (linear)",
    "dhla_conf_dyn": "DH-LA (ours)", "dhla_conf_static": "DH-LA static", "dhla_loss_dyn": "DH-LA loss-hard",
    "dhla_g0.5": "DH-LA ($\\gamma$=0.5)", "dhla_g2": "DH-LA ($\\gamma$=2)",
}
# Okabe-Ito
_C = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "pink": "#CC79A7", "grey": "#7F7F7F"}
COLORS = {
    "ce": _C["grey"], "wce": _C["orange"], "focal": _C["sky"], "focal_g1": _C["sky"], "logit_adj": _C["green"],
    "la_tau0.5": _C["green"], "la_tau1.5": _C["green"], "ldam_drw": _C["pink"], "dhla_conf_dyn": _C["verm"],
    "dhla_conf_static": _C["blue"], "dhla_loss_dyn": "#B59F00", "dhla_g0.5": _C["verm"], "dhla_g2": _C["verm"],
}
MARKERS = {"ce": "o", "wce": "s", "focal": "^", "focal_g1": "^", "logit_adj": "D", "la_tau0.5": "D", "la_tau1.5": "D",
           "ldam_drw": "v", "dhla_conf_dyn": "*", "dhla_conf_static": "P", "dhla_loss_dyn": "X", "dhla_g0.5": "*", "dhla_g2": "*"}
HATCHES = {"ce": "", "wce": "//", "focal": "\\\\", "focal_g1": "\\\\", "logit_adj": "xx", "la_tau0.5": "xx", "la_tau1.5": "xx",
           "ldam_drw": "..", "dhla_conf_dyn": "", "dhla_conf_static": "--", "dhla_loss_dyn": "||", "dhla_g0.5": "", "dhla_g2": ""}


def pretty(n):
    return PRETTY.get(n, n)


def set_paper_style():
    """Goi 1 lan dau notebook (sau khi xong co the goi matplotlib.rcdefaults())."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "grid.linewidth": 0.4, "grid.alpha": 0.4, "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "hatch.linewidth": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42,                  # font TrueType, tranh Type 3 (Springer tu choi)
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 110,
    })


def save_fig(fig, name, fig_dir):
    """Luu <name>.pdf + <name>.png (300 dpi) vao fig_dir (nen la thu muc tren Drive)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf")
    fig.savefig(fig_dir / f"{name}.png", dpi=300)
    print(f"  da luu: {fig_dir / (name + '.pdf')}  (+ .png)")


# ----------------------------------------------------------------------------- doc ket qua
def load_runs(runs_dir, split="lesion", which="val"):
    """Moi dong = 1 run (tag, seed). which in {'val', 'test'}."""
    rows = []
    for f in sorted(Path(runs_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if c["split"] != split or c.get("protocol_version") != PROTOCOL_VERSION or c.get("is_smoke", False):
            continue
        m = r.get(which)
        if m is None:  # test chua duoc mo o giai doan chon method
            continue
        rows.append(dict(name=c["method"], seed=c["seed"], macro_f1=m["macro_f1"], rare3=m["rare3_mean_recall"],
                         bal_acc=m["balanced_acc"], ece=m["ece"], acc=m["overall_acc"],
                         **{f"rec_{k}": m["per_class_recall"][k] for k in CLASSES}))
    return pd.DataFrame(rows)


def load_histories(runs_dir, names, split="lesion"):
    """{tag: DataFrame(epoch, val_macro_f1, ... , seed)} gop moi seed."""
    out = {}
    for n in names:
        parts = []
        for f in sorted(Path(runs_dir).glob(f"{n}_{split}_s*/result.json")):
            r = json.loads(f.read_text())
            c = r.get("config", {})
            if c.get("protocol_version") != PROTOCOL_VERSION or c.get("is_smoke", False):
                continue
            h = pd.DataFrame(r["history"])
            h["seed"] = r["config"]["seed"]
            parts.append(h)
        if parts:
            out[n] = pd.concat(parts)
    return out


def _mean_std(d, names, col):
    g = d[d.name.isin(names)].groupby("name")[col]
    m, s = g.mean().reindex(names) * 100, g.std(ddof=1).reindex(names) * 100
    return m, s


def _present(d, names):
    have = set(d.name)
    miss = [n for n in names if n not in have]
    if miss:
        print("  (bo qua, chua co ket qua):", miss)
    return [n for n in names if n in have]


# ----------------------------------------------------------------------------- hinh
def fig_per_class_recall(d, names, fig_dir, which="test", name="fig_per_class_recall", height=2.5):
    """Recall tung lop (sap xep theo tan suat), nen xam danh dau 3 lop hiem. Thanh loi = std theo seed."""
    names = _present(d, names)
    fig, ax = plt.subplots(figsize=(COL_W, height))
    n_m, w = len(names), 0.84 / len(names)
    x = np.arange(len(BY_FREQ))
    for j, n in enumerate(names):
        sub = d[d.name == n]
        mu = np.array([sub[f"rec_{c}"].mean() * 100 for c in BY_FREQ])
        sd = np.array([sub[f"rec_{c}"].std(ddof=1) * 100 for c in BY_FREQ]) if len(sub) > 1 else None
        ax.bar(x + (j - (n_m - 1) / 2) * w, mu, w, yerr=sd, capsize=1.5, label=pretty(n), color=COLORS.get(n, "grey"),
               hatch=HATCHES.get(n, ""), edgecolor="black", linewidth=0.4, error_kw=dict(elinewidth=0.5, capthick=0.5))
    rare_x = [BY_FREQ.index(c) for c in RARE3]
    ax.axvspan(min(rare_x) - 0.5, max(rare_x) + 0.5, color="#000000", alpha=0.07, zorder=0, lw=0)
    ax.text((min(rare_x) + max(rare_x)) / 2, 101.5, "rare-3", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(BY_FREQ)
    ax.set_xlabel("Class (decreasing training frequency)")
    ax.set_ylabel(f"Recall (%), {which}")
    ax.set_ylim(0, 108)
    ax.legend(ncol=min(n_m, 3), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    save_fig(fig, name, fig_dir)
    return fig


def fig_tradeoff(d, names, fig_dir, which="test", name="fig_tradeoff", height=2.8):
    """Macro-F1 (x) vs Rare-3 recall (y), diem = trung binh theo seed, thanh = +-1 std."""
    names = _present(d, names)
    fig, ax = plt.subplots(figsize=(COL_W * 0.75, height))
    for n in names:
        mx, sx = _mean_std(d, [n], "macro_f1")
        my, sy = _mean_std(d, [n], "rare3")
        xerr = float(sx[n]) if np.isfinite(sx[n]) else None
        yerr = float(sy[n]) if np.isfinite(sy[n]) else None
        ax.errorbar(mx[n], my[n], xerr=xerr, yerr=yerr, fmt=MARKERS.get(n, "o"), color=COLORS.get(n, "grey"),
                    markersize=8 if n.startswith("dhla_conf_dyn") else 5.5, markeredgecolor="black", markeredgewidth=0.4,
                    elinewidth=0.6, capsize=1.5, label=pretty(n))
    ax.set_xlabel(f"Macro-F1 (%), {which}")
    ax.set_ylabel(f"Rare-3 mean recall (%), {which}")
    ax.legend(frameon=False, loc="best", handletextpad=0.2)
    save_fig(fig, name, fig_dir)
    return fig


def fig_ablation(d, names, fig_dir, which="test", name="fig_ablation", height=1.9):
    """Hai o canh nhau (Macro-F1, Rare-3 recall). Dung cham + thanh sai so (khong dung bar) vi truc x khong bat dau tu 0:
    bar tren truc cat cut se lam chenh lech trong lon hon thuc te. Thanh = +-1 std theo seed."""
    names = _present(d, names)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, height), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, col, title in zip(axes, ("macro_f1", "rare3"), ("Macro-F1 (%)", "Rare-3 mean recall (%)")):
        m, s = _mean_std(d, names, col)
        for yi, n in zip(y, names):
            xerr = float(s[n]) if np.isfinite(s[n]) else None
            ax.errorbar(m[n], yi, xerr=xerr, fmt=MARKERS.get(n, "o"), color=COLORS.get(n, "grey"),
                        markersize=7 if n == "dhla_conf_dyn" else 5, markeredgecolor="black", markeredgewidth=0.4,
                        elinewidth=0.8, capsize=2)
            ax.text(m[n], yi + 0.28, f"{m[n]:.1f}", ha="center", va="bottom", fontsize=6.5)
        err = s.fillna(0.0)
        pad = max(1.0, 0.15 * float(np.nanmax(m.values + err.values) - np.nanmin(m.values - err.values)))
        ax.set_xlim(float(np.nanmin(m.values - err.values)) - pad, float(np.nanmax(m.values + err.values)) + pad)
        ax.set_ylim(-0.6, len(names) - 0.2)
        ax.set_xlabel(title + f", {which}")
        ax.grid(axis="y", alpha=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([pretty(n) for n in names])
    save_fig(fig, name, fig_dir)
    return fig


def fig_curves(hist, fig_dir, col="val_macro_f1", name="fig_val_curves", height=2.3):
    """Duong val Macro-F1 theo epoch (trung binh theo seed, vung mo = +-1 std). hist = load_histories(...)."""
    fig, ax = plt.subplots(figsize=(COL_W * 0.8, height))
    for n, h in hist.items():
        g = h.groupby("epoch")[col]
        m, s = g.mean() * 100, g.std(ddof=1) * 100
        ax.plot(m.index, m.values, color=COLORS.get(n, "grey"), marker=MARKERS.get(n, "o"), markersize=3,
                linewidth=1.6 if n == "dhla_conf_dyn" else 0.9, label=pretty(n))
        if h["seed"].nunique() > 1:
            s = s.fillna(0)
            ax.fill_between(m.index, m - s, m + s, color=COLORS.get(n, "grey"), alpha=0.12, lw=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel({"val_macro_f1": "Validation Macro-F1 (%)", "val_rare3": "Validation rare-3 recall (%)"}.get(col, col))
    ax.legend(ncol=2, frameon=False)
    save_fig(fig, name, fig_dir)
    return fig


def fig_weights_by_class(runs_dir, tag, seed, fig_dir, split="lesion", name="fig_dhla_weights", height=2.3):
    """Trong so hardness trung binh theo lop qua cac epoch (chi DH-LA). Cho thay phuong phap dua trong so ve
    lop nao: dung de GIAI THICH tai sao DH-LA (khong) hieu qua trong muc Analysis."""
    r = json.loads((Path(runs_dir) / f"{tag}_{split}_s{seed}" / "result.json").read_text())
    st = r.get("loss_stats")
    if not st:
        print("  (run nay khong co loss_stats - chi DH-LA moi co)")
        return None
    eps = sorted(int(e) for e in st)
    fig, ax = plt.subplots(figsize=(COL_W * 0.8, height))
    for c in BY_FREQ:
        i = CLASSES.index(c)
        y = [st[str(e)][i] if str(e) in st else st[e][i] for e in eps]
        rare = c in RARE3
        ax.plot(eps, y, marker="o", markersize=2.5, linewidth=1.5 if rare else 0.8,
                color={"akiec": _C["verm"], "vasc": _C["blue"], "df": _C["green"]}.get(c, "#9a9a9a"),
                alpha=1.0 if rare else 0.8, label=c)
    ax.axhline(1.0, color="black", lw=0.5, ls="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean sample weight $w_i$")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save_fig(fig, name, fig_dir)
    return fig


# ----------------------------------------------------------------------------- bang LaTeX
def latex_table(d, names, out_path, which="test", caption="", label="tab:main",
                cols=(("macro_f1", "Macro-F1"), ("rare3", "Rare-3"), ("rec_df", "df"), ("rec_vasc", "vasc"),
                      ("rec_akiec", "akiec"), ("ece", "ECE"))):
    """Bang LNCS (khong dung resizebox/doi co chu). In dam gia tri tot nhat moi cot (ECE: nho nhat tot nhat).
    Gia tri la % (ECE x100). Dung \\cite/\\ref... tu viet them vao caption."""
    names = _present(d, names)
    means, stds = {}, {}
    for c, _ in cols:
        means[c], stds[c] = _mean_std(d, names, c)
    best = {c: (means[c].idxmin() if c == "ece" else means[c].idxmax()) for c, _ in cols}
    seed_counts = d[d.name.isin(names)].groupby("name").size().to_dict()
    lines = [r"\begin{table}[t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\hline",
             "Method & " + " & ".join(t for _, t in cols) + r" \\", r"\hline"]
    for n in names:
        cells = []
        for c, _ in cols:
            has_std = seed_counts.get(n, 0) > 1 and np.isfinite(stds[c][n])
            txt = f"{means[c][n]:.2f}" + (rf" $\pm$ {stds[c][n]:.2f}" if has_std else "")
            cells.append(rf"\textbf{{{txt}}}" if n == best[c] else txt)
        lines.append(f"{pretty(n).replace('$', '$')} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(tex, encoding="utf-8")
    print(f"  da luu bang LaTeX: {out_path}")
    return tex
