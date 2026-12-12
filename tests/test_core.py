"""Fast CPU checks of the losses, the split and the saved predictions. Run: python -m pytest -q

No images, GPU or checkpoints are needed.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import engine  # noqa: E402

COUNTS = np.array([244, 358, 780, 79, 814, 4769, 101], dtype=float)   # training class counts (akiec..vasc)
K = len(COUNTS)


def batch(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, K, generator=g), torch.randint(0, K, (n,), generator=g)


def dhla(**kw):
    loss = engine.make_loss("dhla", COUNTS, epochs=15, n_train=100, **kw)
    loss.set_epoch(5)                                    # past warm-up
    return loss


# ----------------------------------------------------------------------------- losses
def test_logit_adjustment_formula():
    z, y = batch()
    adj = torch.log(torch.tensor(COUNTS / COUNTS.sum(), dtype=torch.float32))
    got = engine.make_loss("logit_adj", COUNTS, 15, tau=1.0)(z, y)
    assert torch.allclose(got, F.cross_entropy(z + adj, y), atol=1e-6)


@pytest.mark.parametrize("kw", [dict(gamma=0.0), dict(mode="none")])
def test_dhla_reduces_to_la(kw):
    """With gamma = 0 or mode 'none', DH-LA must equal Logit Adjustment."""
    z, y = batch()
    la = engine.make_loss("logit_adj", COUNTS, 15, tau=1.0)(z, y)
    assert torch.allclose(dhla(tau=1.0, **kw)(z, y), la, atol=1e-6)


def test_dhla_weight_formula():
    """loss = mean(w_i * ce_i) with w_i = 1 + gamma * (1 - p_i[y_i]) normalised to mean 1."""
    z, y = batch()
    adj = torch.log(torch.tensor(COUNTS / COUNTS.sum(), dtype=torch.float32))
    ce = F.cross_entropy(z + adj, y, reduction="none")
    w = 1 + 2.0 * (1 - torch.softmax(z + adj, 1).gather(1, y[:, None]).squeeze(1))
    want = (w / w.mean() * ce).mean()
    assert torch.allclose(dhla(tau=1.0, gamma=2.0)(z, y), want, atol=1e-6)


def test_dhla_no_gradient_through_weight():
    """The weight is detached: the gradient equals that of sum(w_i * ce_i) with w fixed."""
    z, y = batch()
    z1, z2 = z.clone().requires_grad_(), z.clone().requires_grad_()
    dhla(tau=1.0, gamma=1.0)(z1, y).backward()
    adj = torch.log(torch.tensor(COUNTS / COUNTS.sum(), dtype=torch.float32))
    with torch.no_grad():
        w = 1 + (1 - torch.softmax(z + adj, 1).gather(1, y[:, None]).squeeze(1))
        w = w / w.mean()
    (w * F.cross_entropy(z2 + adj, y, reduction="none")).mean().backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-6)


def test_warmup_epoch_uses_unit_weights():
    z, y = batch()
    loss = engine.make_loss("dhla", COUNTS, 15, n_train=100, tau=1.0, gamma=1.0)
    loss.set_epoch(1)
    la = engine.make_loss("logit_adj", COUNTS, 15, tau=1.0)(z, y)
    assert torch.allclose(loss(z, y), la, atol=1e-6)


@pytest.mark.parametrize("kw", [dict(gamma=0.0), dict(mode="none")])
def test_wce_plus_hardness_reduces_to_wce(kw):
    """The post-hoc ablation (tau = 0, class_weight) must equal Weighted CE when the weight is off."""
    z, y = batch()
    wce = engine.make_loss("wce", COUNTS, 15)(z, y)
    assert torch.allclose(dhla(tau=0.0, class_weight=True, **kw)(z, y), wce, atol=1e-6)


def test_all_losses_finite():
    z, y = batch()
    for m in engine.METHODS:
        kw = dict(n_train=100) if m == "dhla" else {}
        assert torch.isfinite(engine.make_loss(m, COUNTS, 15, **kw)(z, y)), m


# ----------------------------------------------------------------------------- split
def test_split_matches_manifest():
    manifest = json.loads((ROOT / "splits" / "manifest_TV2.json").read_text(encoding="utf-8"))
    for part, digest in manifest["sha256"].items():
        data = (ROOT / "splits" / f"lesion_{part}.csv").read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, f"lesion_{part}.csv changed"


def test_split_sizes_and_no_lesion_overlap():
    tr, va, te = engine.load_split("lesion", ROOT / "splits")       # asserts no shared lesion_id
    assert (len(tr), len(va), len(te)) == (7145, 1429, 1441)
    assert np.array_equal(engine.class_counts(tr), COUNTS)


# ----------------------------------------------------------------------------- saved predictions
REGISTRY = ROOT / "results" / "final" / "registry"
RUNS = sorted(p.name for p in REGISTRY.iterdir() if p.is_dir()) if REGISTRY.exists() else []


@pytest.mark.parametrize("run", RUNS)
def test_saved_val_predictions_reproduce_reported_metrics(run):
    """Every registered run: saved validation logits give the Macro-F1 stored in result.json."""
    result = json.loads((REGISTRY / run / "result.json").read_text(encoding="utf-8"))
    with np.load(REGISTRY / run / "predictions.npz") as f:
        m = engine._metrics_from_logits(f["val_logits"].astype(np.float32), f["val_targets"])
    assert abs(m["macro_f1"] - result["val"]["macro_f1"]) < 1e-3
    assert result["config"]["protocol_version"] == "tv2-val-only-v4"
    assert len(result["history"]) == 15
