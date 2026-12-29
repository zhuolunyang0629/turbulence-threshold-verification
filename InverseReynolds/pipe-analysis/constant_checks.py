"""Exact rational checks of scalar margins in exterior.md and compact.md.

The spatial estimates and harmonic identities are in the accompanying notes.
This file checks just the numerical inequalities and spare margins.
"""
from fractions import Fraction as Q
from math import factorial

satisfied = 0


def check(value, name):
    global satisfied
    if not value:
        raise ArithmeticError(name)
    satisfied += 1


def q(x):
    return Q(str(x))


def verify():
    e, b, a, S = Q(3,22), Q(3,2), Q(25,32), Q(210)
    g = b-e
    h = 1+10*e
    # Strict upper bound by a truncation of the exponential series.
    log_h = q(.861)
    check(sum(log_h**i/factorial(i) for i in range(10))>h,"log h0")
    # Wave test and fixed-coefficient transitions.
    k = q(1.24)
    check(2*a>=k and a*a+(b/(1+4*e))**2>=k*k,"horizontal gap")
    check((q(.3)*(2+3*e/k/(1-4*e))+q(.48)/k)/a<=q(1.55),"transition d")
    check(1+q(.64)+q(1.55)/a<4,"global test norm")
    check(1/(2*a)<=q(.64) and 1+q(.64)**2<=q(1.19)**2,"wave phase")
    check(q(1.19)/a<q(1.53),"wave correction")
    check(4*q(.64)**2*(q(.125)**2+q(.475)**2)<q(.4),"mixed transport")
    check((q(2.19)*q(.25))**2<4*q(.002)*38,"mixed stretch")
    for y, Qmax, Gmax in [(-4,70,75),(4,10,10)]:
        rho, J = abs(y-e*y*y/2),1-e*y
        cost = Q(130+Qmax,2)+q(.6)*(210*J+10)+q(1.2)*(Gmax+q(.25))+39
        check(101*rho-cost>0,"compact wave transfer")
        if y<0:
            check(101*J/e>q(.6)*210, "outward increasing wave margin")
    J = 1-6*e
    check((g/J)**2>=q(56.25),"axis angular gap")
    check(((210*J+q(.1))/2+q(.012))/(g/J)**2<Q(15,16)-Q(1,2),
          "axis roll and streak")
    check(q(.012)*J**2/e<1/Q(16**2) and
          q(.012)*J**2/(2*e**2)<Q(15,16)-Q(1,2),"axis mean trace")
    # Coercivity polynomial after subtracting .28(X+E).
    j = Q(121)
    check(2*j-94-q(.28)*(4*j+68)==q(-6.56),"clamped linear coefficient")
    check((j-9)*(j-25)-q(.28)*(2*j*j+60*j+578)>350
          and q(.88)*j>q(50.8),"clamped constant and its monotonicity")
    check(q(6.56)**2<4*q(.44)*350,"clamped discriminant")
    # The row ratios decrease with angular order, as shown in the note.
    for l,cap in [(Q(10),q(1.71)),(Q(450),q(1.011))]:
        L=l*l*(3*l*l-7*l+34)/((l-2)*(l-3)*(l-4))
        R=4*l*(l+2)/((l-2)*(l-3))
        B=(l+2)**2/(l-2)
        check((L+R)/(3*l)<cap**2 and (B+R)/(l+2)<cap**2,
              "Stokes extension ratios")
        z=l-4
        check((L+R)/(3*l)==1+(24*z*z+140*z+216)/(3*z*(z+1)*(z+2)),
              "row one simplification")
    check((h*h-1)/(2*e)>16,"outer mass")
    r0=q(.56)-2*q(.03)/g
    r1=q(.56)-2*q(.055)/g
    check(1/r0<q(1.94) and q(.56)*q(1.71)/r0<q(1.86)
          and q(.000025)/r0<q(.00005),"strong roll estimate")
    check(1500/r1<3140 and 1500*q(.000025)/r1<q(.08),
          "weak roll error coefficients")
    check((1500*q(.56)*q(1.71)/r1)**2*3*b<6400**2 and
          1500*q(.56)*q(1.011)/(41**2*r1)<q(1.06),
          "weak roll high/low traces")
    check(1-2*q(.03)/g>q(.95) and
          1-e/b-e*q(.03)/b**2>q(.90),"outer mean diagonal")
    u=(S*h**3+h**2*q(24.15))/(g*b)
    v=12*h*h/(2*e*g)
    w2=(4*12*h*h/g)**2/(2*e)
    check(u*u+v*v+w2<1500**2,"lift and angular streak coefficient")
    check(1+2*e/b<q(1.19),"mean test norm")
    # L0=1+2t^2, r=1+t, t in [0,1/4]. Minimum of L0-.89r.
    check(q(.11)-q(.89)**2/8>0 and 1-Q(1,8)/Q(5,4)>q(.89),
          "continuous outer cutoff")
    check(4*e/h<q(.231) and (12+16)*(e/h)**2<q(.094),
          "outer multiplier derivatives")
    check(q(.231)*q(1.53)<q(.355) and
          q(.231)*q(1.19)+(q(.094)+q(.231)*e/h)*q(1.53)<q(.45),
          "outer correction gradient")
    check(q(1.19)+q(.355)<q(1.55) and q(1.19)+q(.355)+q(.45)/a<q(2.2),
          "outer wave test norm")
    check(1-q(.355)-q(.1)>=q(.54) and q(.45)**2/(4*q(.1))<q(.51),
          "weighted diffusion")
    check(q(.231)*q(1.19)/2<q(.138) and
          q(.595)+q(.231)*q(1.53)<q(.95),"weighted transport corrections")
    check((q(2.55)*q(.02505))**2/(4*q(.04))<q(.03),"lower-order transport")
    rho=(h*h-1)/(2*e)
    cost=(q(.362)*130+q(.638)*12+q(.95)*(210*h+q(.15))+
          q(1.55)*q(12.0002)+q(.54))
    check((q(.362)*210-10)*rho>cost and
          (q(.362)*210-10)*h/e>q(.95)*210,"outer wave coefficient")
    check(q(.89)**4/2>q(.30) and q(.89)**4*10>6,"outer wave fraction")
    check(h/g<q(1.74) and h/b<q(1.58),"mixed angular gaps")
    check((h/b)**2+h*h/(4*e)*(16+1/(2*e))<q(14.5)**2,
          "outer mean norm")
    check((1+2*e/b)**2+1<q(1.56)**2,"mixed test correction")
    check((q(2.55)*q(.0002)*q(14.5)+q(2.55)*q(.00005)
           +2*q(.00005)*q(1.56))/4<q(.003),"mixed energy cost")
    check(q(1.06)**2<=4*q(.60)*q(.47) and 6400**2<=4*7500**2*q(.20)
          and q(.08)**2<=4*q(.16)*q(.01),"closing squares")
    check(3140**2*(1+log_h/(16*e))<3800**2,"trial mean norm")
    check(q(1.86)**2/q(.26)+q(1.94)**2/3+q(.00005)**2/q(.001)<16,
          "strong roll absorption")
    check(q(.95)-q(.005)-q(.60)>q(.26) and
          q(.90)-q(.005)-q(.47)-q(.20)-q(.01)>Q(1,16),
          "closed energy fractions")
    # Fourier product constants, using pi < 22/7.
    cp,cq,cw = q(2.58),q(2.46),q(2.12)
    check(Q(2)/e*(h/g)**2<cp**4 and Q(2)/e*(h/b)**2<cq**4 and
          Q(22,7)**2/(6*e*a*a)<cw**4,"Sobolev constants")
    d2=(log_h+Q(1,2))/e
    check(1/(4*e**3)<q(3.16)**4,"inner mean bound")
    check(d2*(h/g)**2+q(3.16)**2*cp**2<q(9.9)**2 and
          d2/a**2+q(3.16)**2*cw**2<q(7.9)**2,"mean products")
    check(cp**4+((cp*cq)**2+q(9.9)**2)/4<9**2 and
          2*cw**4<9**2,"mean quadratic constant")
    check((cp*cw)**2+(cq*cw)**2+q(7.9)**2<11**2 and cw**2<q(4.5),
          "wave quadratic constant")
    check(11**2<=q(13.5)*(q(13.5)-q(4.5)) and 9**2+q(13.5)**2<17**2,
          "joint quadratic constant")
    check(1/a<=q(1.28),"speed variation")
    check(Q(47000,2*(1<<25))+Q(2*2048,1<<23)+Q(242,2*(1<<25))+
          Q(1,2*512)<Q(4,512),"grid integer errors")
    check((2049*(1<<25)+241)*(1<<23)+(1<<22)<2**63 and
          6*2**57<2**63,"grid integer range")
    print(f"{satisfied} coefficient comparisons passed with exact rational arithmetic.")


if __name__=="__main__":
    verify()
