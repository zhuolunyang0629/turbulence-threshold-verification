"""Rational checks after the integral, strain and observation calculations."""
from fractions import Fraction as Q
from math import isqrt
from large_r.localized.envelope import MINOR, OUTER, POINTS
from large_r.localized.minor import cut, needed
from large_r.localized.observe import ORDERS
from src.rig.energy import check


def transfers(flux, work, amp):
    r = Q(1, 10**6)
    eta = r/Q(3, 4)
    # 1.05 is an upper bound for sqrt(1.1).
    check(Q('1.05')**2 > Q('1.1') and amp < 1600, 'energy inputs')
    check(r**2 < Q(3, 4), 'slice norm increment')
    err = (80+eta)*eta
    e0, e1 = Q('.00011'), Q('.18')
    check(err < e0 and 1200*err+Q('1.05')*r*1002*(40+eta) < e1,
          'propagating errors to the two shears')
    check(work[0] > e1 and work[1] < -e1, 'actual mean work signs')
    # Use the same generous interval endpoints as in equation (5.7).
    small, large = Q('2.577')-e0, Q('2.578')+e0
    low, high = Q('88.065')-e0-large, Q('88.066')+e0-small
    check(0 < low < sum(flux)-2*e0 < sum(flux)+2*e0 < high, 'net work')
    check(Q('.0301') < small/high < large/low < Q('.0302'),
          'production ratio relative to unit shear')
    print("Unit shear return fraction in (0.0301, 0.0302). Actual mean signs (+, -).")


def reciprocal_root_upper(a):
    # Strict rational upper bound for 1/sqrt(a).
    s = 10**12
    v = Q(isqrt(s*s*a.denominator//a.numerator)+1, s)
    check(v*v*a > 1, 'outward square root')
    return v


def transition(i, m, n, lam, ell):
    A, B, D, G = map(lambda v: Q(str(v)), OUTER[i-6])
    p, q = Q(3*m, 4), Q(3*n, 2)
    K = p*p+q*q
    tor = not n and m%2 == 1
    r = 0 if tor else reciprocal_root_upper(K)
    alpha, beta = Q('.74'), Q('1.48')
    P = A+D/alpha
    def chi(t):
        return t*t*(Q(3, 2)-t)
    def slope(t):
        return Q(3, 2)*t*(1-t)
    for j in range(16):
        a = Q(16*(i-6)+j, 64)
        b = a+Q(1, 64)
        U = 162+330*a
        check(U > P and not a < Q(1, 2) < b, 'endpoint bounds')
        c = chi(b)
        d = max(slope(a), slope(b))
        dd = max(abs(Q(3, 4)-Q(3, 2)*t) for t in (a,b))
        z, g = (c+r*d)/p, (2*d+r*dd)/p
        bound = chi(a)*(U-P)-d*P/beta-Q(165,2)*c/p-G/8-(2*G+8*B*B)*z*z-4*g*g
        loss = 0 if tor else (max(0, Q(3,4)-Q(3,2)*a)*(U+Q(330,64))+495*d)/(2*K)
        check(lam <= bound and ell >= loss, 'transition coefficient')


def lower_forms():
    points = list(map(lambda x: Q(float(x)), POINTS))
    moments = [Q(0),Q(0)]
    for i in range(16,len(points)-1):
        a,b = points[i]-10, points[i+1]-10
        G = Q(str(OUTER[i-6,3]))
        moments[0] += G*(b-a)
        moments[1] += G*(b*b-a*a)/2
    check(moments == [Q('.043244'),Q('.050308')], 'exterior gradient moments')
    unused, tails, retained = [], [], 0
    for m in range(33):
        for n in range(17):
            values, slack = [], []
            K = Q(9*m*m,16)+Q(9*n*n,4)
            for i in range(10 if m else 16):
                gamma,x,y,z,s,lam,ell = [Q(float(a)) for a in cut(i,m,n)]
                check(gamma == (Q(27,32) if i<6 else Q(3,4)), 'gradient fraction')
                if i < 12:
                    check([x,y,z,s] == [Q(float(a)) for a in MINOR[i]], 'strain entries')
                else:
                    check(x==y==z and x>=Q(str(OUTER[i-6,3])) and s==Q(165,2), 'late strain')
                if i < 6:
                    check(lam==ell==0, 'central potential')
                elif not m:
                    check(lam<=-Q(str(OUTER[i-6,3]))/8 and ell==0, 'mean potential')
                else:
                    transition(i,m,n,lam,ell)
                mu = max(x+s,y+s+ell,z)-gamma*K-lam
                J = ORDERS[i]
                radius = (points[i+1]-points[i])/2
                values.append(mu)
                slack.append(gamma*J*(J+1)/(2*radius**2)-mu)
            check(bool(needed(m,n))==(max(values)>0), 'block selection')
            if max(values)>0:
                retained += 1
                tails.extend(slack)
            else:
                unused.append(-max(values))
    check(retained==124 and min(unused)==Q('2.75') and min(tails)==Q('18.75'),
          'finite rectangle and vertical tail margins')
    print("Rational checks passed for 561 blocks. Matrices required for 124 blocks.")


if __name__=='__main__':
    from momentum import transport
    transfers(*transport())
    lower_forms()
