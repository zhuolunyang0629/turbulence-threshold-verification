"""Check the mixed Fourier coefficient of the pressure source in Section 6.6."""
from fractions import Fraction

from pipe_profile import E, S0, Slab, check, endpoint, read_dyadic
from verify import DIRECTORY, validated


def sine_weights(cutoff):
    """Yield (i, j, 4*d_ij) for the nonzero first-sine averages.

    Index k >= 0 denotes cos(kx), and -l < 0 denotes sin(lx). Both orders
    contribute to the product. The constant mode has twice the usual weight.
    """
    for k in range(cutoff + 1):
        for l in (k - 1, k + 1):
            if 1 <= l <= cutoff:
                weight = (l - k) * (2 if k == 0 else 1)
                yield k, -l, weight
                yield -l, k, weight


def mixed_coefficient(slab):
    h = slab.h
    check((slab.l, slab.r, h.M, h.N, slab.e.L) == (4, 5, 9, 10, 24),
          "unexpected interval or polynomial cutoffs")
    check(slab.G.num.shape == (3, 3, 19 * 21, 32), "gradient degree or dimensions")

    # Evaluate P_j(-1) = (-1)^j on this slab, then restore the base shear.
    coeff = endpoint(slab.G, -1)
    shear = coeff.den * S0 * (1 - E * slab.l)
    check(shear.denominator == 1, "base shear denominator")
    coeff.num[0, 1, h.coord(0, 0)] += shear.numerator

    # Each trace uses C_mn[a,b] C_kl[b,a]. Keep a common denominator
    # throughout the sum. The two factors 4 in the weights give 16.
    total = 0
    for m, k, x in sine_weights(h.M):
        for n, l, z in sine_weights(h.N):
            i, j = h.coord(m, n), h.coord(k, l)
            trace = sum(int(coeff.num[a, b, i]) * int(coeff.num[b, a, j])
                        for a in range(3) for b in range(3))
            total += x * z * trace
    return Fraction(total, 16 * coeff.den**2)


def main():
    path = validated(DIRECTORY, "int34.npz")
    mesh, data, speed, bits = read_dyadic(path, lean=True)
    (indices, element), = [(idx, e) for idx, e in mesh.elements if e.l == 4]
    value = mixed_coefficient(Slab(element, data[indices], speed, bits))
    check(Fraction("0.0932") < value < Fraction("0.0933"), "mixed coefficient")

    # On [4,5], J >= 7/22 and deg H_* <= 62. The Legendre sum is 63^2.
    minimum = 1 - E * 5
    check(minimum == Fraction(7, 22), "minimum of J")
    lower = minimum * abs(value) / 63**2
    check(lower > Fraction("7e-6"), "weighted integral")
    print("0.0932 < H_*(4+) < 0.0933  (approximately %.15g)" % float(value))
    print("Integral of J |H_*| on [4,5] > 7e-6. Both rational checks passed.")


if __name__ == "__main__":
    main()
