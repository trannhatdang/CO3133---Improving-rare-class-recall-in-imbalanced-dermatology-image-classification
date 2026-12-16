"""Train all 28 report runs (or the 18 main-table runs) from scratch.

Matches the exact CONFIGS and PLAN in notebooks/CO3133_final.ipynb and scripts/train_dhwce.py.
Finished runs are skipped; interrupted runs resume automatically from last_checkpoint.pt.

Examples:
    python scripts/train_all.py                          # all 28 runs -> runs/
    python scripts/train_all.py --out_dir runs_repro     # all 28 runs -> runs_repro/ (keeps runs/ untouched)
    python scripts/train_all.py --main-only              # 18 main-table runs only (6 methods x 3 seeds)
    python scripts/train_all.py --dry-run                # list what would run or be skipped
"""
import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import engine  # noqa: E402
import torch  # noqa: E402

DH = lambda **k: ("dhla", {"tau": 1.0, "hardness": "conf", "mode": "dynamic", "gamma": 1.0, **k})

CONFIGS = {
    "ce": ("ce", {}),
    "wce": ("wce", {}),
    "focal": ("focal", {"gamma": 2.0}),
    "logit_adj": ("logit_adj", {"tau": 1.0}),
    "ldam_drw": ("ldam_drw", {}),
    "dhla_conf_dyn": DH(),
    "dhla_conf_static": DH(mode="static"),
    "dhla_loss_dyn": DH(hardness="loss"),
    "la_tau0.5": ("logit_adj", {"tau": 0.5}),
    "la_tau1.5": ("logit_adj", {"tau": 1.5}),
    "focal_g1": ("focal", {"gamma": 1.0}),
    "dhwce_conf_dyn": DH(tau=0.0, class_weight=True),
}

MAIN_METHODS = ("ce", "wce", "focal", "logit_adj", "ldam_drw", "dhla_conf_dyn")
MAIN_PLAN = [(t, s) for s in (42, 43, 44) for t in MAIN_METHODS]
FULL_PLAN = (
    MAIN_PLAN
    + [(t, s) for s in (42, 43) for t in ("dhla_conf_static", "dhla_loss_dyn")]
    + [(t, 42) for t in ("la_tau0.5", "la_tau1.5", "focal_g1")]
    + [(t, s) for s in (42, 43, 44) for t in ("dhwce_conf_dyn",)]
)


def main():
    ap = argparse.ArgumentParser(description="Train all 28 report runs (or 18 main runs).")
    ap.add_argument("--out_dir", default=str(engine.OUT_DIR), help="output directory (default: runs/)")
    ap.add_argument("--images_dir", default=str(engine.IMAGES_DIR), help="HAM10000 images directory (default: images/)")
    ap.add_argument("--main-only", action="store_true", help="train only the 18 main-table runs (6 methods x 3 seeds)")
    ap.add_argument("--epochs", type=int, default=15, help="epochs per run (default: 15)")
    ap.add_argument("--batch_size", type=int, default=32, help="batch size (default: 32)")
    ap.add_argument("--lr", type=float, default=1e-4, help="initial learning rate (default: 1e-4)")
    ap.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (default: 0)")
    ap.add_argument("--overwrite", action="store_true", help="delete existing artifacts and retrain from epoch 1")
    ap.add_argument("--dry-run", action="store_true", help="print plan without training")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    plan = MAIN_PLAN if args.main_only else FULL_PLAN

    if not args.dry_run:
        assert torch.cuda.is_available(), "A CUDA/ROCm GPU is required to train."

    failed = []
    for i, (tag, seed) in enumerate(plan, 1):
        run_dir = out_dir / f"{tag}_lesion_s{seed}"
        done = (run_dir / "result.json").exists() and not (run_dir / "last_checkpoint.pt").exists()
        if done and not args.overwrite:
            print(f"[{i:2d}/{len(plan)}] SKIP (done)   {tag}_lesion_s{seed}", flush=True)
            continue
        state = "RESUME" if (run_dir / "last_checkpoint.pt").exists() and not args.overwrite else "TRAIN"
        print(f"[{i:2d}/{len(plan)}] {state:12s} {tag}_lesion_s{seed}", flush=True)
        if args.dry_run:
            continue
        method, kw = CONFIGS[tag]
        try:
            engine.run_experiment(
                method,
                "lesion",
                seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                num_workers=args.num_workers,
                images_dir=args.images_dir,
                out_dir=out_dir,
                loss_kwargs=kw,
                tag=tag,
                resume=not args.overwrite,
            )
        except KeyboardInterrupt:
            print("\nInterrupted by user; re-run the same command to resume.", flush=True)
            sys.exit(130)
        except Exception:
            traceback.print_exc()
            failed.append((tag, seed))
            torch.cuda.empty_cache()

    if not args.dry_run:
        print("\n=== Validation summary ===", flush=True)
        engine.aggregate(out_dir, which="val")
        if failed:
            print(f"\nFAILED ({len(failed)}): {failed}", flush=True)
            sys.exit(1)
        print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
