# Plane Couette equilibria · verification material

This local bundle accompanies the paper **Three-dimensional equilibria in plane Couette flow at large Reynolds number**. It contains the exact dyadic input, the project verification programs and their imports, four consistency tests, four saved output files and a convenience script. It does not include the large generated adjoint arrays. They can be reconstructed by the full command below.

## Running the comparisons

Use a little-endian machine with Python, NumPy, SciPy and a C11 compiler named cc with signed 128-bit integer support. Native libraries are built in a temporary directory. The short run was tested on arm64 macOS with Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1 and Apple clang 21.0.0. Do not use Python optimization flags. The binary64 computations assume nearest rounding, gradual underflow, no fast math and the explicit product bounds in the source. The fixed-point transforms use checked integer ranges. No network connection or project checkout is needed once the prerequisites are present.

From the extracted verification directory, run

    python3 -B replay.py

This verifies file digests, runs all four tests, recomputes the force, strain boxes, exact stress and shear work integrals, observation inequalities and reduced-profile error, and checks the saved batch totals with an allowance for the printed digits. The final message explicitly identifies a short run. It does not apply the adjoint operator to the 957 proposed tests. The file short-run.txt contains the short run used for this draft.

For a complete fresh computation, choose a **new** subdirectory for generated arrays and run

    python3 -B replay.py --full generated-tests

This is a much longer calculation. The raw arrays alone occupy about 1.4 GiB. The command first repeats the short mathematical comparisons, then generates and checks 60 batches, verifying their observation digests. It keeps generated arrays in the chosen directory. A pre-existing directory is refused to avoid replacing previous work. To check all batches again without recomputing the numerical candidates, use

    python3 -B replay.py --verify generated-tests

Use the same numerical environment for generation and verification. Eigensolver signs or rotations can change the observation arrays. A mismatch requires a new matched set, even when the number of rows agrees. The included project checker originally accepted the looser bounds 1200 and 0.12. The wrapper checks the stricter bounds 730 and 0.022 and the component bounds quoted in the paper. It calls the original preparation and batch routines directly. The additional comparisons.py uses rational upper bounds on inverse square roots to recheck the transition coefficients, the energy costs of all omitted modes in the finite rectangle and the two contributions to the energy transfer. The wrapper is new to this paper. Its short path has been exercised. The full path has not been run here.

## What to inspect

The main verification modules are in large_r/localized. The paths for momentum.py, comparisons.py and src/rig are relative to this directory containing replay.py.

| Paper | Input or method | Saved output |
| --- | --- | --- |
| §3 and Appendix A, central field | core.npz, rational.py, mesh.py, elements.py, angles.py | residual.out |
| §5 and Appendix A, transport and mean shear work | momentum.py and comparisons.py (exact rational integrals and bounds) | short-run.txt |
| §9 and Appendix B, weak force | residual.py and the fixed point routines in src/rig | residual.out |
| §§8–9 and Appendix C, strain and exterior bounds | envelope.py | envelope.out |
| §§8–9 and Appendix C, finite lower forms | minor.py, observe.py, comparisons.py | observe.out |
| §§7, 9 and Appendix D, adjoints | test_columns.py generates candidates, verify_columns.py checks them using adjoint.py and adjoint_tables.py | verify_columns.out |

The 24 intervals, spectral cutoffs and 548,738 raw coefficients are the arrays points, cuts and raw in core.npz. The dyadic denominator divides 2^88. The input SHA-256 is 3adca5093cb7fc2cc9ac41b4126bf10a909871d73093406ff06bcfda2a9944f5. Replacing it changes the mathematical input. The source snapshot is identified by SHA256SUMS. File identity and numerical consistency tests cannot establish the mathematical inequalities by themselves.

## Reading the outputs

- The joint contribution includes the outer trace at height 26. Do not add that trace twice. The full force must be below 3.4e-11.
- The strain comparison uses interpolation loss on a 64 by 128 grid and the 18 exterior rows. The observation comparison uses a tolerance of 2^-18. The reported maximum among contributing blocks is below 1.84e-7. The count 957 includes 13 exterior traces.
- In verify_columns.out each batch row gives index, gradient, joint, interior and arithmetic bounds. Take the square root of the sum of squares down each column separately. Add the three defect norms and the gradient norm times the reduced-profile bound. The original output reports 0.02133096275810499. The paper uses the safe upper bound 0.022.
- Regenerating the observation arrays can change low digits. Each full verification recomputes the positive matrix comparison and checks the same rows against its columns. A fresh energy run cannot be combined with unmatched saved columns.

The manuscript relies on the existing full adjoint transcript. The present packaging and the new rational comparisons have not had an independent audit.
