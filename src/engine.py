"""
engine.py - shared training/evaluation module for long-tailed HAM10000 (CO3133).

Reused (unchanged) from the team's first notebook (notebooks/archive/DL_TV1.ipynb): CLASSES, image
transforms, Dataset and metric functions, so that all numbers stay comparable.
New in this module: interchangeable losses (CE, WCE, Focal, LA, LDAM-DRW, DH-LA), per-run seeding,
resumable checkpoints, checkpoint selection on validation, a single test evaluation afterwards,
and saved logits for later analysis (confusion matrix, ECE, matched operating points).

Chay 1 thi nghiem:
    python src/engine.py --method ce --split lesion --seed 42
    python src/engine.py --method logit_adj --split lesion --seed 42
    python src/engine.py --method dhla --tag dhla_loss_dyn --seed 42 \\
        --loss_kwargs '{"hardness":"loss","mode":"dynamic"}'
(--tag = group name in the summary table; --loss_kwargs = loss parameters as JSON)
Mean +- std over runs:
    python src/engine.py --aggregate

Used to train all 25 runs in the report (NVIDIA T4 and GTX 1050 Ti).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, recall_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from tqdm.auto import tqdm
except Exception:  # no tqdm: run without a progress bar
    def tqdm(it, **kw):
        return it

# ----------------------------------------------------------------------------- constants
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # same order as TV1; do NOT change
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
RARE3 = ["df", "vasc", "akiec"]

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent if _HERE.name == "src" else _HERE  # on Drive/Colab the file sits directly in the work folder
SPLITS_DIR = PROJECT_ROOT / "splits"  # lesion_train/val/test.csv (from TV1)
IMAGES_DIR = PROJECT_ROOT / "images"
OUT_DIR = PROJECT_ROOT / "runs"

METHODS = ["ce", "wce", "focal", "logit_adj", "ldam_drw", "dhla"]


# ----------------------------------------------------------------------------- reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# ----------------------------------------------------------------------------- data (from TV1)
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class HAM10000Dataset(Dataset):
    """As in TV1, but a MISSING IMAGE raises an error (TV1 returned a grey image, which trains silently on garbage)."""

    def __init__(self, df, images_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = self.images_dir / f"{row['image_id']}.jpg"
        if not p.exists():
            raise FileNotFoundError(p)
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, LABEL_TO_IDX[row["dx"]], idx


def load_split(split: str, splits_dir=SPLITS_DIR):
    """split in {'lesion','image'}. Returns (train_df, val_df, test_df)."""
    d = Path(splits_dir)
    tr, va, te = (pd.read_csv(d / f"{split}_{p}.csv") for p in ("train", "val", "test"))
    if split == "lesion":  # re-check: no lesion_id may appear in two splits
        a, b, c = set(tr.lesion_id), set(va.lesion_id), set(te.lesion_id)
        assert a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c), "lesion_id overlap!"
    return tr, va, te


def class_counts(train_df) -> np.ndarray:
    vc = train_df["dx"].value_counts()
    return np.array([vc.get(c, 0) for c in CLASSES], dtype=np.float64)


# ----------------------------------------------------------------------------- metrics (VERBATIM from TV1, cell 30)
# Not modified at all, so that every team member's numbers remain comparable.
def compute_ece(probs, targets, n_bins=10):
    '''Expected Calibration Error (ECE) with 10 bins.'''
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == targets

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece

def evaluate_predictions(y_true, y_pred, y_probs):
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=range(len(CLASSES)), zero_division=0)

    # Rare-3 indices: df, vasc, akiec
    rare3_idx = [LABEL_TO_IDX['df'], LABEL_TO_IDX['vasc'], LABEL_TO_IDX['akiec']]
    rare3_recall = np.mean([per_class_rec[i] for i in rare3_idx])
    ece = compute_ece(y_probs, y_true)

    return {
        'macro_f1': macro_f1,
        'rare3_mean_recall': rare3_recall,
        'balanced_acc': balanced_acc,
        'overall_acc': acc,
        'ece': ece,
        'per_class_recall': {CLASSES[i]: per_class_rec[i] for i in range(len(CLASSES))}
    }


# ----------------------------------------------------------------------------- losses
class _Loss(nn.Module):
    needs_static_loader = False  # True if the loss needs a pass over the training set (DH-LA static)
    weight_stats = None          # DH-LA: {epoch: [mean weight per class]} -> saved in result.json for the analysis figure

    def set_epoch(self, epoch: int):  # DRW / warm-up need the current epoch (1-based)
        pass

    def on_epoch_end(self, epoch, model, static_loader, device):
        pass


class CELoss(_Loss):
    def forward(self, logits, y, idx=None):
        return F.cross_entropy(logits, y)


class WeightedCE(_Loss):
    """Class-weighted CE: weights inversely proportional to class frequency, normalised to sum to K."""

    def __init__(self, counts):
        super().__init__()
        w = 1.0 / torch.tensor(counts, dtype=torch.float32)
        self.register_buffer("w", w / w.sum() * len(counts))

    def forward(self, logits, y, idx=None):
        return F.cross_entropy(logits, y, weight=self.w)


class FocalLoss(_Loss):
    """Focal loss, Lin et al. 2017, without the alpha term (gamma only)."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, y, idx=None):
        ce = F.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class LogitAdjustedLoss(_Loss):
    """Menon et al. 2021 (loss version): CE(logits + tau * log prior). At inference the
    RAW logits are used (no log prior added)."""

    def __init__(self, counts, tau=1.0):
        super().__init__()
        prior = torch.tensor(counts / counts.sum(), dtype=torch.float32)
        self.register_buffer("adj", tau * torch.log(prior))

    def forward(self, logits, y, idx=None):
        return F.cross_entropy(logits + self.adj, y)


class LDAMDRWLoss(_Loss):
    """Cao et al. 2019. Margin m_c ~ n_c^(-1/4), max margin = max_m. DRW: from epoch drw_start
    switch to 'effective number' class weights (Cui et al. 2019, beta=0.9999).
    NOTE: the original uses a NormedLinear head with s=30. We keep timm's ordinary linear head,
    hence s defaults to 1.0 (a simplified variant, stated in the report)."""

    def __init__(self, counts, epochs, max_m=0.5, s=1.0, beta=0.9999, drw_frac=0.75):
        super().__init__()
        m = 1.0 / np.power(counts, 0.25)
        m = m * (max_m / m.max())
        self.register_buffer("m", torch.tensor(m, dtype=torch.float32))
        eff = (1.0 - beta) / (1.0 - np.power(beta, counts))
        eff = eff / eff.sum() * len(counts)
        self.register_buffer("drw_w", torch.tensor(eff, dtype=torch.float32))
        self.s = s
        self.drw_start = int(drw_frac * epochs)
        self.use_drw = False

    def set_epoch(self, epoch):  # 1-based epoch
        self.use_drw = epoch > self.drw_start

    def forward(self, logits, y, idx=None):
        onehot = F.one_hot(y, logits.size(1)).bool()
        out = torch.where(onehot, logits - self.m[y].unsqueeze(1), logits)
        w = self.drw_w if self.use_drw else None
        return F.cross_entropy(self.s * out, y, weight=w)


class DHLALoss(_Loss):
    """DH-LA (proposed): Logit Adjustment + a per-sample 'hardness' weight.
        loss_i = w_i * CE(z_i + tau*log(prior), y_i)
    - hardness='conf': h_i = 1 - p_i[y_i]  (p from the adjusted logits, detached)
      hardness='loss': h_i = l_i / mean(l)  (l_i = per-sample CE, detached, clipped at `clip`)
    - w_i = 1 + gamma * h_i, then normalised to mean 1 (keeps the loss scale of LA)
    - mode='dynamic': h_i recomputed every iteration from the current model (per batch).
      mode='static' : h_i computed ONCE after epoch `static_epoch` (eval mode, no augmentation)
                      over the whole training set, then fixed. Before that w_i = 1.
      mode='none'   : w_i = 1 -> plain Logit Adjustment.
    - warmup_epochs: first epochs (dynamic mode) use w_i = 1 because hardness is not yet reliable.
    - class_weight=True (post-hoc ablation, default False): multiply each sample's CE by the
      inverse-frequency class weight of Weighted CE and normalise by the sum of those weights, as
      F.cross_entropy(weight=...) does. With tau=0 this is "Weighted CE + difficulty weight", and with
      gamma=0 it reduces exactly to WeightedCE.
    Implementation of Eq. (2) in the report (Section 4).
    """

    def __init__(self, counts, n_train, tau=1.0, hardness="conf", mode="dynamic",
                 gamma=1.0, warmup_epochs=1, static_epoch=3, clip=5.0, class_weight=False):
        super().__init__()
        assert hardness in ("conf", "loss") and mode in ("dynamic", "static", "none")
        prior = torch.tensor(counts / counts.sum(), dtype=torch.float32)
        self.register_buffer("adj", tau * torch.log(prior))
        cw = 1.0 / torch.tensor(counts, dtype=torch.float32)        # same weights as WeightedCE
        self.register_buffer("cw", cw / cw.sum() * len(counts) if class_weight else torch.ones(len(counts)))
        self.hardness, self.mode, self.gamma, self.clip = hardness, mode, gamma, clip
        self.warmup_epochs, self.static_epoch = warmup_epochs, static_epoch
        self.register_buffer("table", torch.ones(n_train))
        self.register_buffer("_ws", torch.zeros(len(counts)))   # sum of weights per class (for the figure)
        self.register_buffer("_wc", torch.zeros(len(counts)))   # number of samples per class
        self.weight_stats = {}
        self.epoch = 0
        self.table_ready = False
        self.needs_static_loader = (mode == "static")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _weights(self, ce, adj_logits, y):
        with torch.no_grad():
            if self.hardness == "conf":
                h = 1.0 - torch.softmax(adj_logits, 1).gather(1, y[:, None]).squeeze(1)
            else:
                h = (ce.detach() / (ce.detach().mean() + 1e-8)).clamp(max=self.clip)
            w = 1.0 + self.gamma * h
        return w

    def _reduce(self, ce, y, w=None):
        """Mean of w_i * cw[y_i] * ce_i over sum of cw[y_i]; with cw = 1 this is the plain mean."""
        c = self.cw[y]
        return ((c * ce) if w is None else (w * c * ce)).sum() / c.sum()

    def forward(self, logits, y, idx=None):
        adj_logits = logits + self.adj
        ce = F.cross_entropy(adj_logits, y, reduction="none")
        if self.mode == "none":
            return self._reduce(ce, y)
        if self.mode == "dynamic":
            if self.epoch <= self.warmup_epochs:
                return self._reduce(ce, y)
            w = self._weights(ce, adj_logits, y)
            w = w / w.mean()
            self._accumulate(w, y)
            return self._reduce(ce, y, w)
        # static
        if not self.table_ready:
            return self._reduce(ce, y)
        w = self.table[idx.to(ce.device)]
        self._accumulate(w, y)
        return self._reduce(ce, y, w)

    @torch.no_grad()
    def _accumulate(self, w, y):
        self._ws.index_add_(0, y, w.detach().float())
        self._wc.index_add_(0, y, torch.ones_like(w, dtype=torch.float32))

    @torch.no_grad()
    def on_epoch_end(self, epoch, model, static_loader, device):
        if float(self._wc.sum()) > 0:  # store mean weight per class of the finished epoch
            self.weight_stats[epoch] = (self._ws / self._wc.clamp(min=1)).cpu().tolist()
            self._ws.zero_(); self._wc.zero_()
        if self.mode != "static" or self.table_ready or epoch != self.static_epoch:
            return
        model.eval()
        parts = []
        for x, y, idx in static_loader:
            x, y = x.to(device), y.to(device)
            adj_logits = model(x).float() + self.adj
            ce = F.cross_entropy(adj_logits, y, reduction="none")
            parts.append((idx, self._weights(ce, adj_logits, y).cpu()))
        w_all = torch.ones_like(self.table.cpu())
        for idx, w in parts:
            w_all[idx] = w
        self.table = (w_all / w_all.mean()).to(self.table.device)  # mean = 1
        self.table_ready = True
        print(f"[DH-LA static] weights fixed after epoch {epoch}: "
              f"min {self.table.min():.2f} max {self.table.max():.2f}")


def make_loss(method, counts, epochs, n_train=None, **kw):
    if method == "ce":
        return CELoss()
    if method == "wce":
        return WeightedCE(counts, **kw)
    if method == "focal":
        return FocalLoss(**kw)
    if method == "logit_adj":
        return LogitAdjustedLoss(counts, **kw)
    if method == "ldam_drw":
        return LDAMDRWLoss(counts, epochs, **kw)
    if method == "dhla":
        return DHLALoss(counts, n_train, **kw)
    raise ValueError(f"invalid method: {method}. Choose from {METHODS}")


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, targets = [], []
    for x, y, _ in loader:
        logits.append(model(x.to(device)).float().cpu())
        targets.append(y)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy()


def _metrics_from_logits(logits, targets):
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    return evaluate_predictions(targets, probs.argmax(1), probs)


class RunLogger:
    """Print and append to train.log (flushed per line, so the log survives a Colab disconnect)."""

    def __init__(self, path=None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, msg=""):
        print(msg, flush=True)
        if self.f:
            self.f.write(msg + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def _secs(t):
    t = int(t)
    return f"{t // 3600}h{t % 3600 // 60:02d}m" if t >= 3600 else f"{t // 60}m{t % 60:02d}s"


def _box(lines, w=84):
    out = ["+" + "=" * (w - 2) + "+"]
    out += ["| " + l.ljust(w - 4)[: w - 4] + " |" for l in lines]
    out.append("+" + "=" * (w - 2) + "+")
    return "\n".join(out)


def run_experiment(method="ce", split="lesion", seed=42, epochs=15, batch_size=32, lr=1e-4,
                   weight_decay=1e-2, backbone="resnet50", pretrained=True, num_workers=0,
                   splits_dir=SPLITS_DIR, images_dir=IMAGES_DIR, out_dir=OUT_DIR,
                   loss_kwargs=None, tag=None, resume=True):
    """Train one run; resume from the last completed epoch if a checkpoint exists."""
    import timm

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = tag or method
    loss_kwargs = loss_kwargs or {}
    run_dir = Path(out_dir) / f"{name}_{split}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "last_checkpoint.pt"
    if not resume:
        for filename in ("best.pt", "predictions.npz", "result.json", "last_checkpoint.pt",
                         "best.pt.tmp", "predictions.npz.tmp", "result.json.tmp", "last_checkpoint.pt.tmp",
                         "train.log"):
            (run_dir / filename).unlink(missing_ok=True)
    elif not checkpoint_path.exists():
        existing = [run_dir / name for name in ("best.pt", "predictions.npz", "result.json")
                    if (run_dir / name).exists()]
        if existing:
            names = ", ".join(p.name for p in existing)
            raise RuntimeError(
                f"Run {name}/s{seed} has artifacts ({names}) but no last_checkpoint.pt. "
                "Results are never deleted automatically. Check your backup, or pass --overwrite "
                "(resume=False) to start the run again on purpose."
            )
    has_checkpoint = resume and checkpoint_path.exists()
    log = RunLogger(run_dir / "train.log")

    tr_df, va_df, te_df = load_split(split, splits_dir)
    counts = class_counts(tr_df)

    g = torch.Generator()
    g.manual_seed(seed)
    kw = dict(batch_size=batch_size, num_workers=num_workers, worker_init_fn=_worker_init)
    tr_loader = DataLoader(HAM10000Dataset(tr_df, images_dir, TRAIN_TRANSFORM),
                           shuffle=True, generator=g, **kw)
    va_loader = DataLoader(HAM10000Dataset(va_df, images_dir, VAL_TRANSFORM), shuffle=False, **kw)

    model = timm.create_model(backbone, pretrained=(pretrained and not has_checkpoint),
                              num_classes=len(CLASSES)).to(device)
    criterion = make_loss(method, counts, epochs, n_train=len(tr_df), **loss_kwargs).to(device)
    static_loader = None
    if criterion.needs_static_loader:
        static_loader = DataLoader(HAM10000Dataset(tr_df, images_dir, VAL_TRANSFORM),
                                   shuffle=False, **kw)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    config = dict(method=name, base_method=method, loss_kwargs=loss_kwargs, split=split, seed=seed,
                  epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                  backbone=backbone, pretrained=pretrained, protocol_version="tv2-val-only-v4",
                  is_smoke=name.startswith("smoke_"),
                  n_train=len(tr_df), n_val=len(va_df), n_test=len(te_df),
                  train_class_counts=dict(zip(CLASSES, counts.tolist())))
    history, best_f1, best_epoch, start_epoch = [], -1.0, 0, 1

    if has_checkpoint:
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
        if ckpt.get("config") != config:
            raise ValueError(
                f"Checkpoint of {name}/s{seed} does not match the current configuration. "
                "Not overwriting; change the tag or delete the checkpoint to start again."
            )
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        criterion.load_state_dict(ckpt["criterion"])
        history = ckpt.get("history", [])
        best_f1, best_epoch = ckpt.get("best_f1", -1.0), ckpt.get("best_epoch", 0)
        start_epoch = int(ckpt["epoch"]) + 1
        criterion.weight_stats = ckpt.get("weight_stats", {})
        if hasattr(criterion, "table_ready"):
            criterion.table_ready = ckpt.get("table_ready", False)
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in ckpt["cuda_rng"]])
        g.set_state(ckpt["loader_rng"].cpu())
        if ckpt.get("best_is_current", False):
            best_tmp = run_dir / "best.pt.tmp"
            torch.save(ckpt["model"], best_tmp)
            os.replace(best_tmp, run_dir / "best.pt")
        log(f"RESUME {name} s{seed}: resuming at epoch {start_epoch}/{epochs} "
            f"({start_epoch - 1} epochs completed)")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(_box([
        f"RUN  {name}   (loss = {method}, {loss_kwargs if loss_kwargs else 'default'})",
        f"split={split}  seed={seed}  backbone={backbone}  epochs={epochs}  bs={batch_size}  lr={lr:g}  wd={weight_decay:g}",
        f"train/val/test = {len(tr_df)}/{len(va_df)}/{len(te_df)} images   device = {gpu}",
        f"saving to: {run_dir}",
    ]))
    head = f"{'Epoch':>9} | {'loss':>7} | {'valF1':>6} | {'rare3':>6} | {'BalAcc':>6} | {'ECE':>6} | {'lr':>8} | {'time':>6} | {'ETA':>6}"
    log(head)
    log("-" * len(head))

    t0 = time.time()
    for ep in range(start_epoch, epochs + 1):
        t_ep = time.time()
        criterion.set_epoch(ep)
        model.train()
        tot = 0.0
        bar = tqdm(tr_loader, desc=f"  train {ep:02d}/{epochs:02d}", leave=False, ncols=96)
        for x, y, idx in bar:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = criterion(model(x), y, idx)
            loss.backward()
            optim.step()
            tot += loss.item() * len(y)
        cur_lr = optim.param_groups[0]["lr"]
        sched.step()
        criterion.on_epoch_end(ep, model, static_loader, device)
        v_logits, v_targets = predict(model, va_loader, device)
        v_m = _metrics_from_logits(v_logits, v_targets)
        tr_loss = tot / len(tr_loader.dataset)
        ep_s = time.time() - t_ep
        history.append({"epoch": ep, "train_loss": tr_loss, "val_macro_f1": float(v_m["macro_f1"]),
                        "val_rare3": float(v_m["rare3_mean_recall"]), "val_bal_acc": float(v_m["balanced_acc"]),
                        "val_ece": float(v_m["ece"]), "lr": cur_lr, "seconds": ep_s})
        improved = v_m["macro_f1"] > best_f1
        star = ""
        if improved:
            best_f1, best_epoch = v_m["macro_f1"], ep
            star = "  * best"

        ckpt = {
            "config": config, "epoch": ep, "model": model.state_dict(),
            "optimizer": optim.state_dict(), "scheduler": sched.state_dict(),
            "criterion": criterion.state_dict(), "history": history,
            "best_f1": best_f1, "best_epoch": best_epoch, "best_is_current": improved,
            "weight_stats": criterion.weight_stats,
            "table_ready": getattr(criterion, "table_ready", False),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader_rng": g.get_state(),
        }
        ckpt_tmp = run_dir / "last_checkpoint.pt.tmp"
        torch.save(ckpt, ckpt_tmp)
        os.replace(ckpt_tmp, checkpoint_path)
        if improved:
            best_tmp = run_dir / "best.pt.tmp"
            torch.save(model.state_dict(), best_tmp)
            os.replace(best_tmp, run_dir / "best.pt")

        eta = (time.time() - t0) / max(1, ep - start_epoch + 1) * (epochs - ep)
        log(f"{ep:>4}/{epochs:<4} | {tr_loss:7.4f} | {100*v_m['macro_f1']:6.2f} | {100*v_m['rare3_mean_recall']:6.2f} | "
            f"{100*v_m['balanced_acc']:6.2f} | {v_m['ece']:6.4f} | {cur_lr:8.2e} | {_secs(ep_s):>6} | {_secs(eta):>6}{star}")

    if not (run_dir / "best.pt").exists():
        raise RuntimeError(f"No best.pt in {run_dir}; the run may not have completed any epoch.")

    try:
        best_state = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    except TypeError:
        best_state = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best_state)
    v_logits, v_targets = predict(model, va_loader, device)
    npz_tmp = run_dir / "predictions.npz.tmp"
    with open(npz_tmp, "wb") as f:
        np.savez_compressed(f, val_logits=v_logits, val_targets=v_targets)
    os.replace(npz_tmp, run_dir / "predictions.npz")

    result = {
        "config": config,
        "env": {"torch": torch.__version__, "device": str(device), "gpu": gpu},
        "best_epoch": best_epoch,
        "val": _metrics_from_logits(v_logits, v_targets),
        "test": None,
        "history": history,
        "loss_stats": criterion.weight_stats,
        "minutes": sum(h.get("seconds", 0) for h in history) / 60,
    }
    result_tmp = run_dir / "result.json.tmp"
    result_tmp.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    os.replace(result_tmp, run_dir / "result.json")
    checkpoint_path.unlink(missing_ok=True)

    log("")
    log(f"RESULT {name} | seed {seed} | best epoch (by val Macro-F1): {best_epoch}/{epochs}")
    log.close()
    return result


def evaluate_saved_run(tag, split="lesion", seed=42, splits_dir=SPLITS_DIR,
                       images_dir=IMAGES_DIR, out_dir=OUT_DIR, batch_size=None,
                       num_workers=0):
    """Evaluate the test set from the checkpoint selected on validation."""
    import timm

    run_dir = Path(out_dir) / f"{tag}_{split}_s{seed}"
    result_path = run_dir / "result.json"
    prediction_path = run_dir / "predictions.npz"
    best_path = run_dir / "best.pt"
    if not all(p.exists() and p.stat().st_size > 0 for p in (result_path, prediction_path, best_path)):
        raise FileNotFoundError(f"No completed training results in {run_dir}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    config = result["config"]
    if config.get("method") != tag or config.get("split") != split or config.get("seed") != seed:
        raise ValueError(f"result.json configuration does not match {tag}/{split}/s{seed}")
    if config.get("protocol_version") != "tv2-val-only-v4":
        raise ValueError(f"Run {tag}/s{seed} has an invalid protocol version")

    with np.load(prediction_path) as data:
        val_logits = data["val_logits"]
        val_targets = data["val_targets"]
        has_test = "test_logits" in data.files and "test_targets" in data.files
        test_logits = data["test_logits"] if has_test else None
        test_targets = data["test_targets"] if has_test else None

    _, _, te_df = load_split(split, splits_dir)
    if has_test and len(test_targets) != len(te_df):
        has_test = False
    if result.get("test") is not None and has_test:
        return result

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_batch_size = batch_size or config.get("batch_size", 32)
    loader = DataLoader(
        HAM10000Dataset(te_df, images_dir, VAL_TRANSFORM),
        batch_size=test_batch_size, shuffle=False, num_workers=num_workers,
    )

    if not has_test:
        model = timm.create_model(config["backbone"], pretrained=False, num_classes=len(CLASSES)).to(device)
        try:
            state = torch.load(best_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(best_path, map_location=device)
        model.load_state_dict(state)
        test_logits, test_targets = predict(model, loader, device)

        npz_tmp = prediction_path.with_suffix(".npz.tmp")
        with open(npz_tmp, "wb") as f:
            np.savez_compressed(f, val_logits=val_logits, val_targets=val_targets,
                                test_logits=test_logits, test_targets=test_targets)
        os.replace(npz_tmp, prediction_path)

    result["test"] = _metrics_from_logits(test_logits, test_targets)
    result["test_confusion_matrix"] = confusion_matrix(
        test_targets, test_logits.argmax(1), labels=range(len(CLASSES))).tolist()
    result_tmp = result_path.with_suffix(".json.tmp")
    result_tmp.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    os.replace(result_tmp, result_path)
    return result


# ----------------------------------------------------------------------------- aggregation
def aggregate(out_dir=OUT_DIR, which="test"):
    rows = []
    for f in sorted(Path(out_dir).glob("*/result.json")):
        r = json.loads(f.read_text())
        c, m = r["config"], r.get(which)
        if m is None:
            continue
        rows.append({"method": c["method"], "split": c["split"], "seed": c["seed"],
                     "macro_f1": m["macro_f1"], "rare3_mean_recall": m["rare3_mean_recall"],
                     "balanced_acc": m["balanced_acc"], "acc": m["overall_acc"], "ece": m["ece"],
                     **{f"rec_{k}": v for k, v in m["per_class_recall"].items()}})
    if not rows:
        print("No result.json found.")
        return None
    df = pd.DataFrame(rows)
    g = df.groupby(["split", "method"]).agg(["mean", "std", "count"])
    out = Path(out_dir) / f"summary_{which}.csv"
    g.to_csv(out)
    print(g[["macro_f1", "rare3_mean_recall"]].round(4).to_string())
    print(f"Saved {out}")
    return g


# ----------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="ce", choices=METHODS)
    ap.add_argument("--split", default="lesion", choices=["lesion", "image"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    ap.add_argument("--images_dir", default=str(IMAGES_DIR))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--loss_kwargs", default="{}", help='JSON, e.g. {"tau":1.5}')
    ap.add_argument("--overwrite", action="store_true", help="delete existing artifacts for this run and train from scratch")
    ap.add_argument("--aggregate", action="store_true", help="summarise finished runs in --out_dir instead of training")
    ap.add_argument("--which", default="val", choices=["val", "test"], help="split to aggregate with --aggregate (default: val)")
    ap.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (default: 0)")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.out_dir, which=a.which)
    else:
        run_experiment(a.method, a.split, a.seed, a.epochs, a.batch_size, a.lr,
                       splits_dir=a.splits_dir, images_dir=a.images_dir, out_dir=a.out_dir,
                       loss_kwargs=json.loads(a.loss_kwargs), tag=a.tag, resume=not a.overwrite,
                       num_workers=a.num_workers)
