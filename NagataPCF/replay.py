"""Reproduce the comparisons for the plane Couette existence paper.

Run with Python -B. The default uses the saved column transcript.
Use --full to generate and verify all columns from scratch.
"""
import argparse
from contextlib import redirect_stdout
from decimal import Decimal as Dec, localcontext
import hashlib
from io import StringIO
from pathlib import Path
import os
import sys
import unittest
for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
from large_r.localized import envelope, observe, residual, adjoint_tables
from large_r.localized import test_columns as candidates, verify_columns as verify
from large_r.localized.rational import CORE
from momentum import transport
from comparisons import transfers, lower_forms
from src.rig.energy import check
from src.rig.planes import Planes
from src.rig.roll import inflate
import numpy as np

def manifest():
    for row in Path("SHA256SUMS").read_text().splitlines():
        expected, filename = row.split("  ", 1)
        check(hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected,
              "file differs from snapshot: " + filename)
    check(hashlib.sha256(CORE.read_bytes()).hexdigest() ==
          "3adca5093cb7fc2cc9ac41b4126bf10a909871d73093406ff06bcfda2a9944f5",
          "profile identity")
    print("Bundle and reference profile match the manifest.")

def short_comparisons():
    suite = unittest.defaultTestLoader.discover("tests")
    check(suite.countTestCases() == 4, "expected four consistency tests")
    check(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(),
          "consistency checks")
    rows = StringIO()
    with redirect_stdout(rows):
        total = residual.verify(workers=1)
    print(rows.getvalue(), end="")
    out = rows.getvalue().splitlines()
    trace = float(next(s for s in out if s.startswith("joints ")).split()[1])
    terms = next(s for s in out if s.startswith("interiors ")).split()
    check(trace < 2.766e-11 and float(terms[1]) < 6.098e-12 and
          float(terms[-1]) < 1.245e-14 and total < 3.4e-11, "paper residual bounds")
    envelope.verify()
    transfers(*transport())
    lower_forms()
    blocks = observe.all_observations()
    count = sum(len(b.P) for b in blocks)
    quality = max(b.discrepancy for b in blocks)
    print("Observations:", count, "maximum reported comparison error:", quality)
    check(count == 957 and quality < 1.84e-7, "paper observation checks")
    _, _, tail = adjoint_tables.reduced()
    check(0 <= tail < 2.738e-6, "discarded base")
    print("Truncation bound:", tail)

def recorded_totals():
    print("Checking the consistency of rounded recorded totals only.")
    lines = CORE.with_name("verify_columns.out").read_text().splitlines()
    rows = [line.split() for line in lines[1:-2]]
    check([int(r[0]) for r in rows] == list(range(60)), "batch list")
    check(all(len(r) == 5 for r in rows), "batch shape")
    # Allow one part in 10^7 for the eight significant digits printed per batch.
    with localcontext() as ctx:
        ctx.prec = 50
        vals = [sum(Dec(row[i])**2 for row in rows).sqrt()*Dec('1.0000001')
                for i in range(1,5)]
        bounds = [Dec(t) for t in ('730','.008710','.010198','.000428')]
        check(all(v < b for v,b in zip(vals,bounds)), "recorded components")
        total = sum(vals[1:]) + vals[0]*Dec('0.000002738')
        check(total < Dec('0.022'), 'recorded adjoint defect')
        print("From the rounded record:", *(str(v)[:14] for v in vals))
        print("Estimated aggregate with the paper truncation allowance:", total)
    print("SHORT RUN ONLY. The 957 adjoint actions were not recomputed.")

def replay_columns(path):
    # prepare() recomputes observations with the energy comparison. Each call
    # to batch() checks the digest of those rows against its proposed tests.
    setup = verify.prepare()
    d, rows, digest, panels, truncation = setup
    check(len(rows)==957 and 0 <= truncation < 2.738e-6, "paper set of tests")
    check(max(b.discrepancy for b,j in rows) < 1.84e-7, "paper row comparison")
    print("Recomputed row digest:",digest,flush=True)
    chunks = []
    native = Planes(1, quarters=False)
    try:
        for i in range((len(rows)+candidates.WIDTH-1)//candidates.WIDTH):
            values = verify.batch(native, path, setup, i)
            print(i, *values, flush=True)
            chunks.append(values)
    finally:
        native.close()
    grad, joint, interior, arithmetic = inflate(
        np.sqrt(np.sum(np.array(chunks)**2,axis=0)+1.e-280),10000)
    defect = inflate(joint+interior+arithmetic+grad*truncation,1000)
    print("Gradient, joint, interior, arithmetic and defect:",
          grad,joint,interior,arithmetic,defect)
    check(grad < 730 and joint < .008710 and interior < .010198
          and arithmetic < .000428 and defect < .022, "paper adjoint bounds")
    print("FULL RUN. All adjoint bounds used in the paper passed.")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization flags.")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", type=Path, metavar="NEW_DIRECTORY",
                       help="generate 957 tests in a new directory, then check them")
    group.add_argument("--verify", type=Path, metavar="EXISTING_DIRECTORY",
                       help="check a complete set of previously generated tests")
    args = parser.parse_args()
    manifest()
    short_comparisons()
    if args.full is not None:
        args.full.mkdir(exist_ok=False)
        candidates.run(args.full)
        replay_columns(args.full)
    elif args.verify is not None:
        replay_columns(args.verify)
    else:
        recorded_totals()
