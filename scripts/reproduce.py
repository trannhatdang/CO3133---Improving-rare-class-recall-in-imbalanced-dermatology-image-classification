"""Rebuild every table of the report from the saved predictions and check it against the committed files.

    python scripts/reproduce.py              # tests + notebook + post-hoc analyses (CPU, no images, ~5 min)
    python scripts/reproduce.py --figures    # also cases and Grad-CAM figures (needs images/ and checkpoints in runs/)

Steps:
  1. unit tests (tests/test_core.py): losses, split hashes, saved predictions of every run;
  2. executes notebooks/CO3133_final.ipynb headless (the notebook file itself is not modified), which
     validates the 28 runs and rewrites results/final/tables and figures, and runs the post-hoc scripts;
  3. compares every table in results/final/tables with the committed version (git): they must be identical.
Figures are regenerated but not compared byte by byte (PDF/PNG files embed creation dates).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = "results/final/tables"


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
    ap.add_argument("--figures", action="store_true", help="also rebuild the image-based figures (cases, Grad-CAM)")
    args = ap.parse_args()

    step("1/3 unit tests", [sys.executable, "-m", "pytest", "-q", "tests"])

    print("\n=== 2/3 notebook (validates runs, rebuilds tables and figures, runs post-hoc analyses)")
    t = time.time()
    run_notebook()
    print(f"--- OK ({time.time() - t:.0f} s)")
    if args.figures:
        step("2b cases figure", [sys.executable, "src/cases.py"])
        step("2c Grad-CAM figure", [sys.executable, "src/gradcam.py"])

    print("\n=== 3/3 compare tables with the committed version")
    changed = subprocess.run(["git", "status", "--porcelain", "--", TABLES], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
    tables = sorted(p.name for p in (ROOT / TABLES).iterdir() if p.suffix in (".csv", ".tex"))
    if changed:
        print(changed)
        sys.exit(f"FAILED: tables differ from the committed version (see `git diff -- {TABLES}`)")
    print(f"--- OK: all {len(tables)} tables identical to the committed files")
    print("\nREPRODUCED")


if __name__ == "__main__":
    main()
