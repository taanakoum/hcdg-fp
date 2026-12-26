"""The executable reference checks of the V4 specification (part IV), copied as they stand. They test conventions, not a model."""


def test_the_reference_block_of_the_specification():
    from math import exp, expm1, isclose, log, log1p
    def check(a,b): assert isclose(a,b,abs_tol=1e-8,rel_tol=1e-7),(a,b)
    r,k,dt=12.,.4,.05
    shape=r*dt/k
    check(shape*k,r*dt)
    check(shape*k*k,r*k*dt)
    check(2*(r*dt/2/k),shape)
    assert 1+64+32+16+16+64==193 and 1+64+16==81
    def R(u):
        a,b,s=.7,1.3,1.4
        return s*(s*u*u+a*u*(1-u))/(s+(a+b-2*s)*u*(1-u))
    check(R(0),0)
    check(R(1),1.4)
    assert all(R(i/100)<R((i+1)/100) for i in range(100))
    def inc(e):return r*dt*log1p(exp(e))
    for e in [-3.,0.,3.]:
        check(log(expm1(inc(e)/(r*dt))),e)
        check((inc(e+1e-5)-inc(e-1e-5))/2e-5,r*dt/(1+exp(-e)))
    p=[.2,.3,.5]
    q=[.8,.1,.1]
    mix=[.9*x+.1*y for x,y in zip(q,p)]
    lik=[.7,.3,.1]
    check(sum(m*a/m*b for m,a,b in zip(mix,p,lik)),sum(a*b for a,b in zip(p,lik)))
    W=[90,95,101,110,115]
    hits=[next(i for i,w in enumerate(W) if w>=x) for x in [100,110,114]]
    assert hits==[2,3,4]


def test_the_package_uses_the_same_conventions():
    """The same numbers from the functions of the package."""
    import math

    import torch

    from wp12_research.v4 import increments, splines, state
    assert state.B == 193 and state.Prior(state.Scales()).size == 81
    r, k, d = (torch.tensor([v], dtype=torch.float64) for v in (12.0, 0.4, 0.05))
    x = torch.linspace(1e-6, 12, 400_001, dtype=torch.float64)
    p = torch.exp(increments.gamma_log_density(x, r, k, d))
    h = x[1] - x[0]
    mean = torch.trapezoid(p * x, dx=h) / torch.trapezoid(p, dx=h)
    assert math.isclose(float(mean), 12 * 0.05, rel_tol=1e-4)
    # one bin with the slopes and the steepness of the reference, by the closed formula of the package
    w, height, a, b = 1.0, 1.4, 0.7, 1.3
    s = height / w
    for u in (0.0, 0.2, 0.5, 0.9, 1.0):
        want = s * (s * u * u + a * u * (1 - u)) / (s + (a + b - 2 * s) * u * (1 - u))
        assert math.isclose(_bin(splines, u, a, b, s), want, abs_tol=1e-6)


def _bin(splines, u, a, b, s):
    """The package's spline with eight equal bins of width one on [-4, 4], whose bin on [0, 1] has steepness s and end slopes a and b."""
    import math

    import torch
    height = torch.tensor([1.0, 1, 1, 1, s, 1, 1, 8 - 6 - s], dtype=torch.float64)
    least = 1e-9
    raw_h, raw_d = torch.log(height - least), torch.zeros(7, dtype=torch.float64)
    one = splines._ONE
    raw_d[3], raw_d[4] = math.log(math.expm1(a - least)) - one, math.log(math.expm1(b - least)) - one
    raw = torch.cat([torch.zeros(8, dtype=torch.float64), raw_h, raw_d])
    y0 = splines.spline(torch.tensor(1e-13, dtype=torch.float64), raw, bound=4.0, least=least)[0]
    return float(splines.spline(torch.tensor(min(max(u, 1e-13), 1 - 1e-13), dtype=torch.float64), raw, bound=4.0, least=least)[0] - y0)
