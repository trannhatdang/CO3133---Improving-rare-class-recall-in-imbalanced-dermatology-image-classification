"""Post-hoc ablation: Weighted CE + per-sample difficulty weight ("dhwce"), seeds 42, 43, 44.

Question: does the difficulty weight of DH-LA also help the strongest baseline, Weighted CE?
Added on 12/12/2026, AFTER the test set was opened (07/12/2026): conclusions are drawn on validation;
test numbers are reported as post hoc. All other settings equal the main runs and DH-LA's weight
settings are reused unchanged (conf hardness, dynamic, gamma = 1, warm-up 1 epoch); nothing is tuned.

Run from the repo root: python scripts/train_dhwce.py   (needs images/ and a CUDA GPU).
Re-running resumes an interrupted run and skips finished ones.
"""
import sys
import traceback
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "src"))
import engine  # noqa: E402
import torch  # noqa: E402

TAG = "dhwce_conf_dyn"
KW = {"tau": 0.0, "hardness": "conf", "mode": "dynamic", "gamma": 1.0, "class_weight": True}

assert torch.cuda.is_available(), "a CUDA GPU is required"
if sys.platform == "win32":  # keep Windows awake while training
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
engine.tqdm = lambda it, **k: it

for seed in (42, 43, 44):
    d = R / "runs" / f"{TAG}_lesion_s{seed}"
    if (d / "result.json").exists() and not (d / "last_checkpoint.pt").exists():
        print("SKIP (done)", TAG, seed, flush=True)
        continue
    try:
        engine.run_experiment("dhla", "lesion", seed, epochs=15, batch_size=32, lr=1e-4, num_workers=0,
                              loss_kwargs=KW, tag=TAG)
    except Exception:
        traceback.print_exc()
        torch.cuda.empty_cache()
print("ALL DONE", flush=True)
