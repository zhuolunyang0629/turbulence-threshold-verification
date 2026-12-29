"""Run all the finite inequalities in the pipe argument from their inputs.

Fresh checks are always required for success. Existing *.z files in the work
directory are used only as proposed test vectors. Delete those files or pass
--recompute to generate proposals again. The solver has no role in verification.
"""
from __future__ import annotations
import argparse, os, platform, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipe-inverse"))
from combine import check_files, aggregate, JOBS

PROFILE = ROOT / "pipe-compute/profiles/dyadic16.npz"
PARTS = ["analysis", "profile", *JOBS]
THREADS = ["VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]

def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, help="Working directory for proposals and check logs")
    cli.add_argument("--workers", type=int, default=2,
                     help="Native workers in each verifier")
    cli.add_argument("--only", choices=PARTS, nargs="+",
                     help="Partial diagnostic run, never a full verification")
    cli.add_argument("--full-transform", action="store_true",
                     help="Use the unpaired angular transform in the adjoint tests")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Require all proposed test vectors")
    mode.add_argument("--recompute", action="store_true", help="Regenerate the test vectors")
    return cli.parse_args()

def main():
    a = arguments()
    if not (1 <= a.workers <= 32):
        raise ValueError("Expected a positive worker count at most 32")
    if sys.float_info.radix != 2 or sys.float_info.mant_dig != 53 or sys.byteorder != "little":
        raise RuntimeError("Use a little-endian platform with IEEE binary64")
    work = a.work.resolve() if a.work else Path(tempfile.mkdtemp(prefix="pipe-proof-")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="checks-", dir=work))
    print("Using",work,"and fresh logs in",logs,flush=True)
    env = os.environ.copy()
    env.update(dict.fromkeys(THREADS, "1"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE", "PYTHONINSPECT"):
        env.pop(key, None)
    os.environ.update(dict.fromkeys(THREADS, "1"))
    import numpy, scipy
    print(platform.platform(), sys.version, "NumPy", numpy.__version__, "SciPy", scipy.__version__)
    print("Compiler paths", shutil.which("cc"), shutil.which("c++"))
    check_files()
    start = time.monotonic()
    def run(name, module, *args):
        code = ROOT / module
        cmd = [sys.executable, "-B", "-u", code.name, *map(str, args)]
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), name, *cmd, flush=True)
        t = time.monotonic()
        with (logs / (name+".log")).open("x", encoding="utf-8") as out:
            with subprocess.Popen(cmd,cwd=code.parent,env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                                  errors="backslashreplace") as job:
                for line in job.stdout:
                    out.write(line)
                    out.flush()
                    if " CERT " not in line:
                        print(line,end="",flush=True)
                if job.wait():
                    raise SystemExit("FAILED "+name+" in "+str(logs))
        print(name,"elapsed %.1f s"%(time.monotonic()-t),flush=True)
    active = set(a.only or PARTS)
    if "analysis" in active:
        run("constants","pipe-analysis/constant_checks.py")
        run("exterior","pipe-analysis/envelopes.py",PROFILE)
        run("compact","pipe-analysis/compact_envelopes.py",PROFILE)
        run("observations","pipe-analysis/compact_observations.py","--replay","measurements.npz")
    if "profile" in active:
        run("profile","pipe-compute/verify.py","--workers",a.workers)
        run("pressure","pipe-compute/verify_pressure.py")
    flags = []
    if a.full_transform: flags.append("--full-transform")
    if a.replay: flags.append("--replay")
    if a.recompute: flags.append("--again")
    for name in JOBS:
        if name in active:
            run(name,"pipe-inverse/production.py",name,"--quiet","--save",work,
                "--workers",a.workers,*flags)
    if a.only:
        print("Partial run only. No result on the combined conditions.")
    else:
        check_files()
        aggregate(logs)
        print("All finite comparisons passed for the pipe proof.")
    print("Elapsed %.1f s"%(time.monotonic()-start),"logs",logs,flush=True)

if __name__ == "__main__":
    main()
