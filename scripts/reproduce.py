"""Rebuild every table of the report from the saved predictions and check it against the published files.

    python scripts/reproduce.py              # tests + notebook + post-hoc analyses (CPU, no images, ~5 min)
    python scripts/reproduce.py --figures    # also cases and Grad-CAM figures (needs images/ and checkpoints in runs/)

Steps:
  1. unit tests (tests/test_core.py): losses, split hashes, saved predictions of every run;
  2. executes notebooks/CO3133_final.ipynb headless (the notebook file itself is not modified), which
     validates the 28 runs and rewrites results/final/tables and figures, and runs the post-hoc scripts;
  3. compares every table in results/final/tables with the SHA-256 list in results/final/tables.sha256
     (line endings ignored). Git is not needed, so this also works from a ZIP of the source code.
     After an intended change of the tables: python scripts/reproduce.py --update-hashes
Figures are regenerated but not compared byte by byte (PDF/PNG files embed creation dates).
"""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "final" / "tables"
HASHES = ROOT / "results" / "final" / "tables.sha256"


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
    ap.add_argument("--update-hashes", action="store_true", help="only rewrite tables.sha256 from the current tables")
    args = ap.parse_args()
    if args.update_hashes:
        HASHES.write_text("".join(f"{h}  {n}\n" for n, h in table_hashes().items()), encoding="utf-8", newline="\n")
        return

    step("1/3 unit tests", [sys.executable, "-m", "pytest", "-q", "tests"])

    print("\n=== 2/3 notebook (validates runs, rebuilds tables and figures, runs post-hoc analyses)")
    t = time.time()
    run_notebook()
    print(f"--- OK ({time.time() - t:.0f} s)")
    if args.figures:
        step("2b cases figure", [sys.executable, "src/cases.py"])
        step("2c Grad-CAM figure", [sys.executable, "src/gradcam.py"])

    print("\n=== 3/3 compare tables with the published version")
    check_tables()
    print("\nREPRODUCED")


if __name__ == "__main__":
    main()
