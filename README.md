# On the turbulence threshold for plane Couette flow and pipe Poiseuille flow

This repository contains the programs, numerical inputs and saved adjoint
bounds for the computer-assisted estimates in Appendices A and B. The two
calculations share the real Fourier basis and arithmetic routines in
[`NagataPCF`](NagataPCF). Keep it alongside [`InverseReynolds`](InverseReynolds).

| Part of the paper | Program | Input |
| --- | --- | --- |
| Section 3 and Appendix A, Couette equilibria | [replay.py](NagataPCF/replay.py) | [core.npz](NagataPCF/large_r/localized/core.npz) |
| Section 5, lower bounds for the pipe | [pipe-analysis](InverseReynolds/pipe-analysis) | [compact.dat](InverseReynolds/pipe-analysis/compact.dat) and [measurements.npz](InverseReynolds/pipe-analysis/measurements.npz) |
| Section 6 and Appendix B, pipe travelling waves | [verify_pipe.py](InverseReynolds/verify_pipe.py) | [Reference, tangent and refined profiles](InverseReynolds/pipe-compute/profiles) |
| Section 6.6, axial and angular dependence of the pressure | [verify_pressure.py](InverseReynolds/pipe-compute/verify_pressure.py) | The interval [4, 5] in `int34.npz` |

The [Couette notes](NagataPCF/README.md) and their checksum are preserved
from the earlier standalone calculation. Their section numbers refer to
that version. The table above refers to the joint paper.

## Environment

Run the commands below from the repository root. Use a 64-bit little-endian
machine, Python 3.11 or later, a C11 compiler (`cc`) supporting signed and
unsigned 128-bit integers, and a C++17 compiler (`c++`). The pipe solver uses
Accelerate on macOS. On Linux it needs `cblas.h` and a BLAS library with
CBLAS support linkable as `-lblas`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
shasum -a 256 -c SHA256SUMS
```

On systems with GNU coreutils, `sha256sum -c SHA256SUMS` also checks the
files. The short checks were tested on arm64 macOS with Python 3.13.7,
NumPy 2.5.5, SciPy 1.18.1 and Apple clang 21.0.0. Use ordinary Python
without `-O` or `PYTHONOPTIMIZE`. The verification routines assume IEEE
binary64 with rounding to nearest, ties to even, and gradual underflow.
See Appendices A.2 and B.1 for the arithmetic assumptions.

## Short checks

```sh
python3 -B NagataPCF/replay.py
python3 -B InverseReynolds/pipe-inverse/combine.py
python3 -B InverseReynolds/pipe-inverse/combine.py --directory InverseReynolds/pipe-inverse/checks/full
python3 -B InverseReynolds/pipe-compute/verify_pressure.py
```

The Couette run recomputes the residual, moments, pointwise bounds and
matrix comparisons. It sums the 60 recorded batches with a rounding
allowance. The resulting defect bound is below 0.022.

The two pipe commands check row coverage and the scalar inequalities
for the original and unpaired transforms. Each record covers 3,365
measurements and the phase row. Both give a Lipschitz bound of 0.018845984.
These checks use saved adjoint bounds. Recomputing the actions requires
the full runs below.

The last command evaluates the mixed Fourier coefficient of the pressure
source by exact rational arithmetic. It checks that the value at the left
endpoint lies between 0.0932 and 0.0933 and that the weighted integral of
its absolute value exceeds 0.000007.

## Full computations

Choose a local scratch directory with several GiB free. The computations
can take hours. The large candidate arrays are generated locally.

```sh
work=$(mktemp -d)
echo "$work"
python3 -B NagataPCF/replay.py --full "$work/channel"
python3 -B InverseReynolds/verify_pipe.py --work "$work/pipe"
```

The Couette program requires a new directory. It generates 957 adjoint
tests in 60 batches (about 1.4 GiB) and verifies each against its
observation rows. A change of eigensolver can change the basis, so the
row digests must match. The pipe program checks the coefficient tables,
profiles, pressure coefficient, phase row and all the adjoint residuals.
It uses the supplied `compact.dat` to choose polynomial orders for the
candidate tests. Each invocation creates a fresh log directory.

To check the same candidates again, keep the work directory and run

```sh
python3 -B NagataPCF/replay.py --verify "$work/channel"
python3 -B InverseReynolds/verify_pipe.py --work "$work/pipe" --replay --full-transform
```

The second command evaluates the angular transforms without pairing
reflections. Use `--recompute` in place of `--replay` to regenerate the
pipe candidates. The option `--only analysis` restricts the run to the
coefficient and observation checks. Any run with `--only` is partial.

## Figure 1

The four [data files](figures/data) illustrate the Couette profile at
height 64. Run `python3 -B figures/sample.py NagataPCF` to regenerate them
in place from `core.npz`.
