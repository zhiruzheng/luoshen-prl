"""Verify the revision without writing into the checkout or needing event caches."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def check_hash(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")


def compare_csv(original, new):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.reader(handle))
    a, b = read(original), read(new)
    if len(a) != len(b) or not a or a[0] != b[0]:
        raise ValueError(f"Shape or header changed for {original}")
    for counter, (r, s) in enumerate(zip(a, b), 1):
        if len(r) != len(s):
            raise ValueError(f"Row length differs at {original}:{counter}")
        for x, y in zip(r, s):
            if x == y:
                continue
            if not math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"Numerical difference at {original}:{counter}: {x} / {y}")
    print(f"Verified {len(a)-1} rows in {original.name}")


def main():
    for line in (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, rel = line.split("  ", 1)
        check_hash(HERE / rel, digest)
    for key, digest in json.loads((HERE / "expected/input_hashes.json").read_bytes()).items():
        check_hash(ROOT / key, digest)
    print("Revision and allocation inputs passed the checksum check.")
    with tempfile.TemporaryDirectory() as scratch:
        dest = Path(scratch)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(dest / "mpl"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("PYTHONOPTIMIZE", None)
        def run(script, *args):
            proc = subprocess.run([sys.executable, "-B", str(HERE / "audit" / script), *args],
                                  env=env, cwd=dest, stdout=subprocess.PIPE, text=True)
            if proc.returncode:
                print(proc.stdout)
                proc.check_returncode()
        shutil.copyfile(HERE / "ibu/aggregate_draws.npz", dest / "aggregate_draws.npz")
        run("allocation_results.py", ROOT, dest)
        run("ibu_transfer.py", dest)
        run("ibu_panels.py", dest, ROOT / "verification/evidence/07", dest)
        for name in ("summary.csv", "comparisons.csv", "response_cells.csv"):
            compare_csv(HERE / "ibu" / name, dest / name)
        for file in sorted((HERE / "expected").glob("*.csv")):
            compare_csv(file, dest / file.name)
        for name in ("fig1.png", "fig4.png", "trial_s4.png", "figS7.png"):
            if not (dest / name).is_file():
                raise ValueError("Missing figure " + name)
    print("Aggregate replay passed. Event-level replay requires the two restricted caches.")


if __name__ == "__main__":
    main()
