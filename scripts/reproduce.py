"""Rebuild and verify every table of the report from the saved predictions (no model training).

    python scripts/reproduce.py                   # CPU, no downloads (~5 min): tests + notebook + all 19 tables
    python scripts/reproduce.py --figures         # also auto-downloads HAM10000 images (Kaggle) + builds cases & Grad-CAM
                                                  # (needs seed-44 checkpoints in runs/ from Google Drive)
    python scripts/reproduce.py --download-images # only download the 10,015 HAM10000 JPGs into images/ (via kagglehub)

Steps:
  1. unit tests (tests/test_core.py): losses, split SHA-256 hashes, saved validation logits of all 28 runs;
  2. executes notebooks/CO3133_final.ipynb headless (notebook file is not modified), validating all 28 runs,
     rebuilding tables/figures from saved logits, and running operating_point.py and ablation_dhwce.py;
     also rebuilds cases_test.csv via src/cases.py --table-only (or full fig_cases + fig_gradcam with --figures);
  3. compares all 19 tables in results/final/tables against results/final/tables.sha256 (line endings ignored).
     Git is not needed, so this also works from a ZIP of the source code.
     After an intended table change: python scripts/reproduce.py --update-hashes
Note: figures and results/final/environment.json are regenerated in place and not hash-compared.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
TABLES = ROOT / "results" / "final" / "tables"
HASHES = ROOT / "results" / "final" / "tables.sha256"
KAGGLE_DATASET = "kmader/skin-cancer-mnist-ham10000"
GDRIVE_URL = "https://drive.google.com/drive/folders/1wMCP1QMGMqLrBE9Dy7hwzOG8JmzM6XY_?usp=drive_link"
GRADCAM_RUNS = ("wce_lesion_s44", "logit_adj_lesion_s44", "dhla_conf_dyn_lesion_s44")


def table_hashes():
    """{file name: SHA-256} of all tables, with CRLF normalised to LF so that Windows and Linux agree."""
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(TABLES.iterdir()) if p.suffix in (".csv", ".tex", ".json")}


def check_tables():
    want = dict(reversed(line.split("  ", 1)) for line in HASHES.read_text(encoding="utf-8").splitlines())
    got = table_hashes()
    bad = [f"  {n}: " + ("missing" if n not in got else "unexpected file" if n not in want else "content differs")
           for n in sorted(want.keys() | got.keys()) if want.get(n) != got.get(n)]
    if bad:
        print("\n".join(bad))
        sys.exit("FAILED: tables differ from the published version")
    print(f"--- OK: all {len(want)} tables identical to the published files")


def ensure_images():
    """Download the 10,015 HAM10000 images from Kaggle into HAM_IMAGES_DIR (default: images/) if missing."""
    import pandas as pd

    images_dir = Path(os.environ.get("HAM_IMAGES_DIR", ROOT / "images"))
    ids = [i for part in ("train", "val", "test")
           for i in pd.read_csv(SPLITS / f"lesion_{part}.csv")["image_id"].tolist()]
    missing = [i for i in ids if not (images_dir / f"{i}.jpg").exists()]
    if not missing:
        print(f"--- OK: all {len(ids)} images already present in {images_dir}")
        return

    print(f"\n=== downloading HAM10000 images via kagglehub ({len(missing)} missing -> {images_dir})")
    t = time.time()
    try:
        import kagglehub
    except ImportError:
        sys.exit("FAILED: kagglehub is not installed (run: pip install -r requirements.txt)")
    src = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    images_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in src.rglob("*.jpg"):
        dst = images_dir / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
            copied += 1
    still_missing = [i for i in ids if not (images_dir / f"{i}.jpg").exists()]
    if still_missing:
        sys.exit(f"FAILED: still missing {len(still_missing)}/{len(ids)} images in {images_dir}")
    print(f"--- OK: {len(ids)} images ready ({copied} copied, {time.time() - t:.0f} s)")


def check_gradcam_checkpoints():
    """Verify the 3 seed-44 checkpoints needed by src/gradcam.py are present before running --figures."""
    runs_dir = Path(os.environ.get("HAM_RUNS_DIR", ROOT / "runs"))
    missing = [r for r in GRADCAM_RUNS
               if not ((runs_dir / r / "best.pt").exists() and (runs_dir / r / "best.pt").stat().st_size > 0
                       and (runs_dir / r / "result.json").exists())]
    if missing:
        sys.exit(
            f"FAILED: --figures requires checkpoints in {runs_dir} for: {', '.join(missing)}\n"
            f"Download the runs/ folder from Google Drive:\n  {GDRIVE_URL}\n"
            f"and place it at {runs_dir} (or set HAM_RUNS_DIR)."
        )


def step(title, cmd, **kw):
    print(f"\n=== {title}")
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT, **kw)
    if r.returncode != 0:
        sys.exit(f"FAILED: {title}")
    print(f"--- OK ({time.time() - t:.0f} s)")


def run_notebook():
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(ROOT / "notebooks" / "CO3133_final.ipynb", as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true",
                    help="also rebuild image-based figures (cases, Grad-CAM); auto-downloads HAM10000 images if missing")
    ap.add_argument("--download-images", action="store_true",
                    help="only download the 10,015 HAM10000 images via kagglehub into images/ and exit")
    ap.add_argument("--update-hashes", action="store_true",
                    help="only rewrite tables.sha256 from the current tables")
    args = ap.parse_args()
    if args.update_hashes:
        HASHES.write_text("".join(f"{h}  {n}\n" for n, h in table_hashes().items()), encoding="utf-8", newline="\n")
        return
    if args.download_images:
        ensure_images()
        return

    if args.figures:
        check_gradcam_checkpoints()
        ensure_images()

    step("1/3 unit tests", [sys.executable, "-m", "pytest", "-q", "tests"])

    print("\n=== 2/3 notebook (validates runs, rebuilds tables and figures, runs post-hoc analyses)")
    t = time.time()
    run_notebook()
    print(f"--- OK ({time.time() - t:.0f} s)")
    if args.figures:
        step("2b cases figure + table", [sys.executable, "src/cases.py"])
        step("2c Grad-CAM figure (verifies seed-44 checkpoints)", [sys.executable, "src/gradcam.py"])
    else:
        step("2b cases table (CPU, no images)", [sys.executable, "src/cases.py", "--table-only"])

    print("\n=== 3/3 compare tables with the published version")
    check_tables()
    print("\nREPRODUCED")


if __name__ == "__main__":
    main()
