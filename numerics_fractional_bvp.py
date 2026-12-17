"""Numerical results for the manuscript on sharp Lipschitz thresholds for
Riemann-Liouville Dirichlet problems (A. T. Zaidi).

Requirements: see requirements.txt (Python 3.9 or later, NumPy, SciPy, mpmath,
Matplotlib and python-flint).
Run:  python numerics_fractional_bvp.py
All outputs are written to the folder numerical_results beside this script.

Precision. Special-function evaluations use mpmath with 45 decimal digits.
The certified enclosures of z_alpha use ball arithmetic (Arb, through
python-flint) with 400-bit working precision. Matrix computations and scalar
optimization are carried out in double precision; the working precision is not
a guarantee of the accuracy of a computed extremal value.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import csv
import platform
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import scipy
from scipy.special import gamma
from scipy.linalg import eig, svdvals
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import flint
from flint import arb, arb_series, ctx

OUT = Path(__file__).resolve().parent / 'numerical_results'
OUT.mkdir(exist_ok=True)
mp.mp.dps = 45

ORDERS = [1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 1.75, 1.8, 1.9, 2.0]
NEAR_ONE = [1.05, 1.02, 1.01, 1.005, 1.002, 1.001]


def save(name, header, rows):
    with open(OUT / (name + '.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Reference constants on the unit interval
# ---------------------------------------------------------------------------
def _ml(a, z, terms):
    """Truncated series of E_{a,a}(-z) with the given number of terms."""
    return mp.fsum((-z) ** j / mp.gamma(a * (j + 1)) for j in range(terms))


def z_alpha(a, zmax=60, terms=160, details=False):
    """Smallest positive zero of E_{a,a}(-z).

    A scan of step 0.1 from z = 0 (at most up to zmax) finds the first sign
    change of the truncated series; the root is then located by bisection
    inside that bracket, and the result is checked to lie in the bracket.
    The truncation is checked by re-evaluating the series at the root with
    more terms and 15 more digits. These checks are numerical, not a proof;
    the certified enclosures below confirm the first zero independently.
    """
    a = mp.mpf(str(a))
    if a == 2:
        z = mp.pi ** 2
        return (z, (z, z), 0.0) if details else z
    x = mp.mpf(0)
    step = mp.mpf('0.1')
    while _ml(a, x, terms) > 0:
        x += step
        if x > zmax:
            raise RuntimeError(f'no sign change of E_(a,a)(-z) below z = {zmax} for alpha = {a}')
    lo, hi = x - step, x
    z = mp.findroot(lambda t: _ml(a, t, terms), (lo, hi), solver='bisect')
    if not lo <= z <= hi:
        raise RuntimeError(f'root outside its bracket for alpha = {a}')
    with mp.workdps(mp.mp.dps + 15):
        residual = abs(_ml(a, z, terms + 120))
    if residual > mp.mpf(10) ** (-25):
        raise RuntimeError(f'large residual {residual} for alpha = {a}')
    return (z, (lo, hi), float(residual)) if details else z


def sup_constant(a):
    """V_alpha = ||A_alpha||_{C->C} on [0,1]."""
    a = mp.mpf(str(a))
    return (a - 1) ** (a - 1) / (mp.gamma(a) * a ** (a + 1))


def hs_squared(a):
    """H_alpha = squared Hilbert-Schmidt norm of the Green function on [0,1]."""
    a = mp.mpf(str(a))
    F = mp.hyp3f2(1 - a, 1, 2 * a, a + 1, 2 * a + 1, 1)
    return (1 / (2 * a - 1) ** 2 + 1 / (2 * a * (2 * a - 1)) - F / a ** 2) / mp.gamma(a) ** 2


def beta_bound(a):
    """Beta-function upper bound b(alpha)/Gamma(alpha)^2 for H_alpha."""
    a = mp.mpf(str(a))
    return mp.beta(a + 1, 2 * a - 1) / ((2 * a - 1) * mp.gamma(a) ** 2)


def _maximize(func, grid, halfwidth):
    """Grid search followed by a bounded scalar search (double precision).

    Returns the largest value found, including the end points of [0,1] given in
    the grid. The result is a numerical estimate of the maximum, not a bound.
    """
    vals = [float(func(x)) for x in grid]
    i = int(np.argmax(vals))
    res = minimize_scalar(lambda x: -float(func(x)),
                          bounds=(max(grid[i] - halfwidth, 1e-12), min(grid[i] + halfwidth, 1 - 1e-12)),
                          method='bounded', options={'xatol': 1e-14})
    if not res.success:
        raise RuntimeError('scalar maximization failed')
    return max(mp.mpf(-res.fun), mp.mpf(max(vals)))


def W_alpha(a):
    """Numerical estimate of the constant W_alpha of the elementary bound."""
    a = mp.mpf(str(a))

    def f(x):
        x = mp.mpf(x)
        if x == 1:
            return a - 1
        return (1 - x ** a) / (1 - x) - x ** a
    grid = np.concatenate(([0.0], np.linspace(1e-3, 1 - 1e-3, 999), [1.0]))
    return mp.beta(a, a) / (2 * mp.gamma(a)) * _maximize(f, grid, 2e-3)


def V2_constant(a):
    """Numerical estimate of V^(2) = ||A^2 1||_inf^{1/2} on [0,1]."""
    a = mp.mpf(str(a))

    def g(x):
        x = mp.mpf(x)
        return x ** (a - 1) * (1 - 2 * x ** a + x ** (a + 1))
    grid = np.concatenate(([0.0], np.linspace(1e-4, 1 - 1e-4, 4000), [1.0]))
    return mp.sqrt(mp.beta(a, a) / (2 * mp.gamma(a) * mp.gamma(a + 1)) * _maximize(g, grid, 1e-3))


def thresholds():
    rows = []
    for a in ORDERS:
        rows.append((a, float(1 / sup_constant(a)), float(1 / mp.sqrt(hs_squared(a))),
                     float(z_alpha(a))))
    return rows


def zero_checks():
    """Bracket and residual of each reference zero."""
    rows = []
    for a in ORDERS + NEAR_ONE:
        z, (lo, hi), res = z_alpha(a, details=True)
        rows.append((a, mp.nstr(z, 20), float(lo), float(hi), res, mp.mp.dps, 160, 280, mp.mp.dps + 15, 60))
    return rows


def elementary_bounds():
    rows = []
    for a in ORDERS:
        am = mp.mpf(str(a))
        upper = 2 * mp.gamma(am) / ((am - 1) * mp.beta(am, am))
        rows.append((a, float(1 / sup_constant(a)), float(1 / mp.sqrt(beta_bound(a))),
                     float(1 / V2_constant(a)), float(1 / mp.sqrt(hs_squared(a))),
                     float(1 / W_alpha(a)), float(z_alpha(a)), float(upper)))
    return rows


def dense_W_versus_HS():
    """Compare the numerically evaluated threshold 1/W with 1/sqrt(H) on a dense grid."""
    rows = []
    for k in range(1, 101):
        a = 1 + k / 100
        rows.append((a, float(1 / W_alpha(a)), float(1 / mp.sqrt(hs_squared(a)))))
    return rows


def admissible_regions():
    """Dense thresholds on [0,1] for the shaded admissibility figure (Figure 1)."""
    rows = []
    for k in range(1, 51):
        a = 1 + k / 50
        rows.append((a, float(1 / sup_constant(a)), float(1 / mp.sqrt(hs_squared(a))),
                     float(1 / W_alpha(a)), float(z_alpha(a))))
    return rows


def lyapunov_bound(a):
    """Lower bound Gamma(alpha) 4^(alpha-1) for z_alpha from the Lyapunov-type inequality."""
    a = mp.mpf(str(a))
    return mp.gamma(a) * 4 ** (a - 1)


def minimum_of_z():
    """Numerical minimum of z_alpha: scan on 1.02, 1.04, ..., 1.98, then golden-section search.

    This locates a local minimum of the computed values; it is not a proof of
    global minimality. The tolerance study refines with two iteration counts.
    """
    grid = [mp.mpf(1) + mp.mpf(k) / 50 for k in range(1, 50)]
    vals = [z_alpha(a) for a in grid]
    i = min(range(len(vals)), key=lambda j: vals[j])
    out = []
    for iters in (40, 70):
        lo, hi = grid[i - 1], grid[i + 1]
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(iters):
            c = hi - gr * (hi - lo)
            d = lo + gr * (hi - lo)
            if z_alpha(c) < z_alpha(d):
                hi = d
            else:
                lo = c
        amin = (lo + hi) / 2
        out.append((iters, float(amin), float(z_alpha(amin)), float(grid[i - 1]), float(grid[i + 1])))
    return out


# ---------------------------------------------------------------------------
# Mixed norms N_{p,q} of the Green function
# ---------------------------------------------------------------------------
P_RANGE = (1.05, 61.0)


def green(a, t, s):
    return (t ** (a - 1) * (1 - s) ** (a - 1) - np.maximum(t - s, 0) ** (a - 1)) / gamma(a)


def row_norm(a, t, q):
    v1 = quad(lambda s: green(a, t, s) ** q, 0, t, limit=200, epsabs=1e-15, epsrel=1e-13)[0]
    v2 = quad(lambda s: green(a, t, s) ** q, t, 1, limit=200, epsabs=1e-15, epsrel=1e-13)[0]
    return (v1 + v2) ** (1 / q)


def mixed_norm(a, p, nodes=200):
    xg, wg = np.polynomial.legendre.leggauss(nodes)
    tg, wg = (xg + 1) / 2, wg / 2
    q = p / (p - 1)
    r = np.array([row_norm(a, t, q) for t in tg])
    return np.sum(wg * r ** p) ** (1 / p)


def best_mixed_pair(a, nodes=200, prange=P_RANGE):
    """Numerical minimization of N_{p,q} over log(p-1), p in prange (not a global certificate)."""
    res = minimize_scalar(lambda lp: mixed_norm(a, np.exp(lp) + 1.0, nodes),
                          bounds=(np.log(prange[0] - 1), np.log(prange[1] - 1)), method='bounded',
                          options={'xatol': 1e-7})
    if not res.success:
        raise RuntimeError('mixed-norm minimization failed')
    p = float(np.exp(res.x) + 1.0)
    if min(p - prange[0], prange[1] - p) < 1e-3:
        raise RuntimeError('optimized exponent at the end of the search range')
    return p, float(res.fun)


# ---------------------------------------------------------------------------
# Product integration
# ---------------------------------------------------------------------------
def matrix(a, n):
    """Midpoint data, Green function integrated exactly on each cell."""
    b = np.linspace(0, 1, n + 1)
    x = (b[:-1] + b[1:]) / 2
    C = ((1 - b[:-1]) ** a - (1 - b[1:]) ** a)[None, :]
    V = np.maximum(x[:, None] - b[:-1], 0) ** a - np.maximum(x[:, None] - b[1:], 0) ** a
    A = (x[:, None] ** (a - 1) * C - V) / gamma(a + 1)
    return x, A


def perron(A, stats=None):
    """Perron root and positive right/left eigenvectors, with checks.

    The sign of each eigenvector is fixed by its largest entry; any entry of
    the opposite sign is reported (not removed). Residuals are recorded.
    """
    vals, l, r = eig(A, left=True, right=True)
    i = np.argmax(vals.real)
    lam = vals[i]
    if abs(lam.imag) > 1e-10 or abs(lam) < max(abs(vals)) - 1e-10:
        raise RuntimeError('dominant eigenvalue is not real and simple')
    phi, psi = r[:, i].real, l[:, i].real
    phi = phi / phi[np.argmax(abs(phi))]
    psi = psi / psi[np.argmax(abs(psi))]
    rho = lam.real
    res_r = np.max(abs(A @ phi - rho * phi))
    res_l = np.max(abs(A.T @ psi - rho * psi))
    if phi.min() <= 0 or psi.min() <= 0:
        raise RuntimeError(f'Perron vector with nonpositive entries: {phi.min()}, {psi.min()}')
    if stats is not None:
        stats.append((A.shape[0], rho, res_r, res_l, phi.min(), psi.min()))
    return rho, phi, psi


def picard(A, f, tol=1e-12, maxit=20000):
    """Iteration u_{k+1} = A f(u_k) from u_0 = 0.

    Stops when the sup-norm of successive differences is below tol (a stopping
    rule, not an error bound). Returns the iterate, the number of steps and the
    last difference; raises if maxit is reached.
    """
    u = np.zeros(A.shape[0])
    for k in range(1, maxit + 1):
        v = A @ f(u)
        d = np.max(abs(v - u))
        u = v
        if d < tol:
            return u, k, d
    raise RuntimeError('iteration limit reached')


# ---------------------------------------------------------------------------
# Certified enclosures of z_alpha from the power-sum iterates (Appendix D)
# ---------------------------------------------------------------------------
# varpi_n = A^n varpi with varpi(x) = x^beta (1-x) is written as
#   varpi_n(x) = sum_j w_j (x^beta - x^(beta + d_j)) = x^beta (1-x) R_n(x),
#   R_n(x) = sum_j w_j g_{d_j}(x),  g_d(x) = (1 - x^d)/(1 - x),  g_d(1) = d,
# with exact rational exponents d_j > 1. By the action on powers,
#   A (x^beta - x^(beta+d)) = b(beta)(x^beta - x^(beta+alpha)) - b(beta+d)(x^beta - x^(beta+d+alpha)),
#   b(c) = Gamma(c+1)/Gamma(c+alpha+1).
# For an exact rational candidate c we prove S = c R_n - R_{n+1} >= 0 (upper side) or
# S = R_{n+1} - c R_n >= 0 (lower side) on [0,1]:
#   * first cell [0, x1]: each g_d is increasing with g_d(0) = 1, so g_d([0,x1]) is in [1, g_d(x1)];
#   * any other cell [x0, x1] (x0 > 0): Taylor polynomial of degree K-1 about the midpoint m plus
#     the remainder J_K(I) (x-m)^K, where J_K(I) encloses S^(K)(xi)/K! for xi in the cell.
#     For x > 0, g_d^(k)(x) = d(d-1)...(d-k) int_0^1 tau^k (1-(1-x)tau)^(d-1-k) dtau has a fixed
#     sign, so g_d^(K)/K! is monotone on the cell and lies between its values at x0 and x1;
#     at x = 1 that value is binom(d, K+1). No derivative is evaluated at x = 0.
# All operations use ball arithmetic; a cell is accepted only if the lower end of the
# enclosure of S is strictly positive. Sampled ratios are used only to choose candidates.
CERT_PREC = 400          # bits
CERT_ORDER = 12          # K: remainder derivative order; Taylor polynomial degree K - 1 = 11
CERT_RTOL = Fr(2, 10 ** 7)
CERT_DIGITS = 12         # significant digits of the exact decimal candidates


def _aq(q):
    """Ball containing the exact rational q."""
    return arb(q.numerator) / q.denominator


def certified_iterates(alpha_q, nmax):
    a = _aq(alpha_q)
    beta = alpha_q - 1
    cache = {}

    def b(c):
        if c not in cache:
            cc = _aq(c)
            cache[c] = (cc + 1).gamma() / (cc + a + 1).gamma()
        return cache[c]
    W = {Fr(1): arb(1)}
    out = [W]
    for _ in range(nmax):
        new = {}
        for d, w in W.items():
            new[alpha_q] = new.get(alpha_q, arb(0)) + w * b(beta)
            new[d + alpha_q] = new.get(d + alpha_q, arb(0)) - w * b(beta + d)
        W = new
        out.append(W)
    return out


def _g_series(d, c, K):
    """Normalized Taylor coefficients g_d^(k)(c)/k!, k = 0..K, about the point 0 < c < 1."""
    x = arb_series([c, 1], prec=K + 1)
    p = list((x ** d).coeffs()) + [arb(0)] * (K + 1)
    num = [1 - p[0]] + [-p[k] for k in range(1, K + 1)]
    e = 1 / (1 - c)
    inv = [e]
    for _ in range(K):
        inv.append(inv[-1] * e)
    return [sum((num[i] * inv[k - i] for i in range(k + 1)), arb(0)) for k in range(K + 1)]


def _binom_K(d, K):
    """g_d^(K)(1)/K! = binom(d, K+1) = d(d-1)...(d-K)/(K+1)!."""
    p = arb(1)
    for i in range(K + 1):
        p *= d - i
    return p / arb(K + 2).gamma()          # Gamma(K+2) = (K+1)!


def _self_test():
    """Regression tests of the endpoint coefficient and of the Taylor coefficients."""
    old = ctx.prec, ctx.cap
    ctx.prec, ctx.cap = CERT_PREC, CERT_ORDER + 1
    try:
        # g_2(x) = 1 + x, so g_2'(1)/1! = 1
        if not (_binom_K(arb(2), 1) - 1).is_zero():
            raise RuntimeError('endpoint coefficient test failed for d = 2, K = 1')
        K = CERT_ORDER
        for d in (Fr(1001, 1000), Fr(3003, 1000), Fr(5, 2)):
            ref = mp.binomial(mp.mpf(d.numerator) / d.denominator, K + 1)
            val = _binom_K(_aq(d), K)
            if abs(float(val.mid()) - float(ref)) > 1e-12 * max(1.0, abs(float(ref))):
                raise RuntimeError(f'endpoint coefficient disagrees with binom(d, K+1) at d = {d}')
            # independent check against the integral formula (A4), at x = 1 and at x = 999/1000
            fall = mp.mpf(1)
            dm = mp.mpf(d.numerator) / d.denominator
            for i in range(K + 1):
                fall *= dm - i

            def integral_coef(x):
                return fall / mp.factorial(K) * mp.quad(lambda t: t ** K * (1 - (1 - x) * t) ** (dm - 1 - K), [0, 1])
            if abs(integral_coef(mp.mpf(1)) - ref) > 1e-20 * max(1, abs(ref)):
                raise RuntimeError(f'integral formula disagrees with binom(d, K+1) at d = {d}')
            x = Fr(999, 1000)
            ser = _g_series(_aq(d), _aq(x), K)[K]
            ref_x = integral_coef(mp.mpf(999) / 1000)
            if abs(float(ser.mid()) - float(ref_x)) > 1e-12 * max(1e-30, abs(float(ref_x))):
                raise RuntimeError(f'Taylor coefficient disagrees with the integral formula at d = {d}')
    finally:
        ctx.prec, ctx.cap = old


def _sci_down(x, digits=5):
    """Positive arb lower endpoint, written in scientific notation and rounded down."""
    v = _to_frac(x.lower())
    if v <= 0:
        return '0'
    e = int(mp.floor(mp.log10(float(v))))
    t = v / Fr(10) ** (e - digits + 1)
    m = t.numerator // t.denominator
    if m >= 10 ** digits:
        e += 1
        m //= 10
    ms = str(m)
    return f"{ms[0]}.{ms[1:]}e{e}"


class _Certifier:
    def __init__(self, alpha_q, n, K):
        ws = certified_iterates(alpha_q, n + 1)
        self.A, self.B, self.K = ws[n], ws[n + 1], K
        self.ds = sorted(set(self.A) | set(self.B))
        if min(self.ds) <= 1:
            raise RuntimeError('exponent d <= 1: monotonicity argument not available')
        self.dar = {d: _aq(d) for d in self.ds}
        self.sc, self.kc = {}, {}

    def series(self, c):
        if not 0 < c < 1:
            raise ValueError('Taylor coefficients are only evaluated in (0,1)')
        if c not in self.sc:
            C = _aq(c)
            self.sc[c] = {d: _g_series(self.dar[d], C, self.K) for d in self.ds}
        return self.sc[c]

    def coef_K(self, x):
        if x not in self.kc:
            self.kc[x] = ({d: _binom_K(self.dar[d], self.K) for d in self.ds} if x == 1
                          else {d: s[self.K] for d, s in self.series(x).items()})
        return self.kc[x]

    def ratio_at(self, c):
        S = self.series(c)
        num = sum((w * S[d][0] for d, w in self.B.items()), arb(0))
        den = sum((w * S[d][0] for d, w in self.A.items()), arb(0))
        return num / den

    def lower_bound(self, co, x0, x1):
        """Rigorous lower bound of sum_d co_d g_d(x) on [x0, x1]."""
        if x0 == 0:
            C = _aq(x1)
            v = arb(0)
            for d in self.ds:
                v += co[d] * arb(1).union((1 - C ** self.dar[d]) / (1 - C))
            return v.lower()
        c = (x0 + x1) / 2
        u = arb(0, _aq((x1 - x0) / 2))                     # x - m in [-h, h]
        S = self.series(c)
        k0, k1 = self.coef_K(x0), self.coef_K(x1)
        val = sum((co[d] * k0[d].union(k1[d]) for d in self.ds), arb(0))   # J_K(I)
        for k in range(self.K - 1, -1, -1):                 # Horner: degree K-1 plus remainder
            val = val * u + sum((co[d] * S[d][k] for d in self.ds), arb(0))
        return val.lower()


def _cells(x_first):
    cells = [(Fr(0), x_first)]
    x = x_first
    while x < Fr(1, 2):
        y = min(2 * x, Fr(1, 2))
        cells.append((x, y))
        x = y
    cells += [(Fr(1, 2) + Fr(i, 64), Fr(1, 2) + Fr(i + 1, 64)) for i in range(32)]
    return cells


def _prove_side(cz, c_exact, upper, cells, maxcells=400000):
    """Try to prove S >= 0 on [0,1] for the exact rational c_exact. Returns (status, info, accepted)."""
    cval = _aq(c_exact)
    z = arb(0)
    co = {d: cval * cz.A.get(d, z) - cz.B.get(d, z) for d in cz.ds}
    if not upper:
        co = {d: -v for d, v in co.items()}
    stack, accepted = list(cells), []
    while stack:
        x0, x1 = stack.pop()
        lb = cz.lower_bound(co, x0, x1)
        if lb > 0:
            accepted.append((x0, x1, lb))
            continue
        if x0 == 0:
            return 'first_cell', None, accepted
        xm = (x0 + x1) / 2
        q = cz.ratio_at(xm)
        if (upper and q > cval) or ((not upper) and q < cval):
            return 'candidate_too_tight', q.mid(), accepted
        if x1 - x0 < Fr(1, 10 ** 15) or len(accepted) + len(stack) > maxcells:
            return 'stuck', (x0, x1), accepted
        stack += [(x0, xm), (xm, x1)]
    return 'proved', None, accepted


def _to_frac(x):
    """Exact rational value of an arb number with zero radius (an endpoint)."""
    man, exp = x.mid().man_exp()
    return Fr(int(man)) * Fr(2) ** int(exp)


def _decimal(x, up, digits=CERT_DIGITS):
    """Exact decimal rational with `digits` significant digits, rounded up or down from the arb x."""
    v = _to_frac(x.upper() if up else x.lower())
    e = int(mp.floor(mp.log10(abs(float(v))))) - digits + 1
    scale = Fr(10) ** (-e)
    t = v * scale
    k = -((-t.numerator) // t.denominator) if up else t.numerator // t.denominator
    return Fr(k) / scale


def _covers(cells):
    """Check that the accepted cells tile [0,1] exactly, without gaps or overlaps."""
    cs = sorted((a, b) for a, b, _ in cells)
    if cs[0][0] != 0 or cs[-1][1] != 1:
        return False
    return all(cs[i][1] == cs[i + 1][0] for i in range(len(cs) - 1))


def certified_enclosure(alpha_q, n, K=CERT_ORDER, rtol=CERT_RTOL, prec=CERT_PREC, nsample=400):
    """Proved bounds c_- varpi_n <= varpi_{n+1} <= c_+ varpi_n on (0,1), hence 1/c_+ <= z_alpha <= 1/c_-.

    The candidates c_+ and c_- are exact decimal rationals chosen from sampled ratios (sampling
    is only a heuristic). A candidate is accepted only when the corresponding inequality has
    been proved on every cell of a partition of [0,1]; if a midpoint shows that a candidate is
    too tight, it is moved outward and the whole partition is tested again from the start.
    Raises RuntimeError (and no row is written) if a step cannot be proved.
    """
    old_prec, old_cap = ctx.prec, ctx.cap
    ctx.prec, ctx.cap = prec, K + 1
    try:
        t0 = time.time()
        cz = _Certifier(alpha_q, n, K)
        rt = _aq(rtol)
        xs = [Fr(i, nsample) for i in range(1, nsample)] + [Fr(1, 10 ** k) for k in range(3, 13)]
        vals = [cz.ratio_at(x) for x in xs]
        vals.append(sum(cz.B.values(), arb(0)) / sum(cz.A.values(), arb(0)))           # limit at 0
        vals.append(sum((w * cz.dar[d] for d, w in cz.B.items()), arb(0))
                    / sum((w * cz.dar[d] for d, w in cz.A.items()), arb(0)))             # limit at 1
        result = {}
        for upper in (True, False):
            ext = max(v.mid() for v in vals) if upper else min(v.mid() for v in vals)
            for _attempt in range(50):
                c_exact = _decimal(ext * (1 + rt), True) if upper else _decimal(ext * (1 - rt), False)
                if c_exact <= 0:
                    raise RuntimeError('nonpositive candidate')
                x_first = Fr(1, 10 ** 12)
                while True:
                    status, info, accepted = _prove_side(cz, c_exact, upper, _cells(x_first))
                    if status == 'first_cell' and x_first > Fr(1, 10 ** 40):
                        x_first /= 10 ** 4
                        continue
                    break
                if status == 'candidate_too_tight':
                    ext = info
                    continue
                if status != 'proved':
                    raise RuntimeError(f'certification failed: {status} {info}')
                if not _covers(accepted):
                    raise RuntimeError('accepted cells do not cover [0,1]')
                min_lb = min(lb for _, _, lb in accepted)
                result['upper' if upper else 'lower'] = (c_exact, len(accepted), min_lb, x_first, _attempt)
                break
            else:
                raise RuntimeError('too many candidate adjustments')
        c_plus, c_minus = result['upper'][0], result['lower'][0]
        if not 0 < c_minus <= c_plus:
            raise RuntimeError('inconsistent candidates')
        return dict(status='proved', alpha=alpha_q, n=n, c_plus=c_plus, c_minus=c_minus,
                    z_lower=1 / c_plus, z_upper=1 / c_minus,
                    cells_upper=result['upper'][1], cells_lower=result['lower'][1],
                    min_S_upper=result['upper'][2], min_S_lower=result['lower'][2],
                    first_cell=min(result['upper'][3], result['lower'][3]),
                    adjustments=result['upper'][4] + result['lower'][4],
                    seconds=time.time() - t0)
    finally:
        ctx.prec, ctx.cap = old_prec, old_cap


def round_q(q, digits, up):
    """Outward decimal rounding of an exact rational (down for lower ends, up for upper ends)."""
    s = 10 ** digits
    v = q * s
    k = -((-v.numerator) // v.denominator) if up else v.numerator // v.denominator
    return Fr(k, s)


def fmt_q(q, digits):
    """Exact decimal string of a rational with at most `digits` decimals (q must be such a decimal)."""
    s = 10 ** digits
    k = q * s
    assert k.denominator == 1
    k = k.numerator
    sign = '-' if k < 0 else ''
    k = abs(k)
    return f"{sign}{k // s}.{k % s:0{digits}d}"


def fmt_dec(q):
    """Exact decimal string of a decimal rational."""
    d = 0
    while (q * 10 ** d).denominator != 1:
        d += 1
    return fmt_q(q, max(d, 1))


# Orders as exact decimal strings (converted to rationals without binary rounding).
ORDERS_EXACT = ['1.1', '1.2', '1.25', '1.3', '1.4', '1.5', '1.6', '1.7', '1.75', '1.8', '1.9', '2']
NEAR_ONE_EXACT = ['1.05', '1.02', '1.01', '1.005', '1.002', '1.001']


def certified_table(orders, n, digits):
    rows = []
    for a in orders:
        q = Fr(a)
        r = certified_enclosure(q, n)
        lo, up = round_q(r['z_lower'], digits, False), round_q(r['z_upper'], digits, True)
        if not (lo <= r['z_lower'] and r['z_upper'] <= up):
            raise RuntimeError('outward rounding check failed')
        rows.append((a, f'{q.numerator}/{q.denominator}', n, CERT_PREC, CERT_ORDER,
                     fmt_dec(r['c_minus']), fmt_dec(r['c_plus']),
                     fmt_q(round_q(r['z_lower'], 15, False), 15), fmt_q(round_q(r['z_upper'], 15, True), 15),
                     fmt_q(lo, digits), fmt_q(up, digits),
                     f"{float((r['z_upper'] - r['z_lower']) / r['z_lower']):.3e}",
                     r['cells_upper'], r['cells_lower'],
                     _sci_down(r['min_S_upper']), _sci_down(r['min_S_lower']),
                     f"1e-{len(str(r['first_cell'].denominator)) - 1}", r['adjustments'],
                     f"{r['seconds']:.2f}", r['status']))
    return rows


CERT_HEADER = ['alpha', 'alpha_exact', 'n', 'precision_bits', 'remainder_order_K',
               'c_lower', 'c_upper', 'z_lower_15_digits_down', 'z_upper_15_digits_up',
               'z_lower_rounded_down', 'z_upper_rounded_up', 'relative_width_unrounded',
               'cells_upper', 'cells_lower', 'min_cell_lower_bound_upper_side_rounded_down',
               'min_cell_lower_bound_lower_side_rounded_down', 'first_cell_right_end', 'candidate_adjustments',
               'seconds_approx', 'verification_status']


def sup_constant_arb(q):
    """V_alpha in ball arithmetic."""
    a = _aq(q)
    b = a - 1
    return b ** b / (a.gamma() * a ** (a + 1)) if q != 1 else None


def hs_squared_arb(q, N=4000):
    """H_alpha in ball arithmetic, with a proved bound for the tail of the 3F2(1) series.

    F = sum_k t_k, t_k = (1-a)_k/(a+1)_k * 2a/(2a+k). For 1 < a < 2 all t_k with k >= 1 have
    the same sign and |t_{k+1}/t_k| <= (k+1-a)/(k+1+a) <= exp(-2a/(k+1)), which gives
    |sum_{k>N} t_k| <= |t_N| (N+1)/(2a-1).
    """
    a = _aq(q)
    t = arb(2) * a / (2 * a)
    F = t
    for k in range(N):
        t = t * (k + 1 - a) / (a + 1 + k) * (2 * a + k) / (2 * a + k + 1)
        F += t
    tail = abs(t) * (N + 1) / (2 * a - 1)
    F = F + arb(0, tail.upper())
    return (1 / (2 * a - 1) ** 2 + 1 / (2 * a * (2 * a - 1)) - F / a ** 2) / a.gamma() ** 2


def near_one_table(cert_rows):
    rows = []
    for row in cert_rows:
        a = row[0]
        lo, up = float(Fr(row[9])), float(Fr(row[10]))
        zlo_exact = Fr(row[7])
        z = z_alpha(a)
        if not Fr(row[7]) <= Fr(mp.nstr(z, 30)) <= Fr(row[8]):
            raise RuntimeError(f'reference zero outside the certified enclosure at alpha = {a}')
        v = sup_constant(a)
        h = mp.sqrt(hs_squared(a))
        old = ctx.prec
        ctx.prec = 200
        Va, Ha = sup_constant_arb(Fr(a)), hs_squared_arb(Fr(a)).sqrt()
        rb_lo = (_aq(zlo_exact) * Va).lower()
        rhs_lo = (_aq(zlo_exact) * Ha).lower()
        ctx.prec = old
        rb_txt, rhs_txt = _sci_down(rb_lo, digits=8), _sci_down(rhs_lo, digits=8)
        # the exported decimals must not exceed the proved lower endpoints
        if not (Fr(rb_txt) <= _to_frac(rb_lo.lower()) and Fr(rhs_txt) <= _to_frac(rhs_lo.lower())):
            raise RuntimeError('downward rounding check of the gain bounds failed')
        rows.append((a, float(1 / v), float(1 / h), row[9], float(z), row[10], float(z * v), float(z * h),
                     rb_txt, rhs_txt))
    return rows


def example_near_one():
    """-D^a u = 10 sin(u) + t(1-t), a = 1.001, by Picard iteration."""
    rows = []
    for n in [128, 256, 512, 1024]:
        x, A = matrix(1.001, n)
        r = max(abs(np.linalg.eigvals(A)))
        rhs = lambda u: 10 * np.sin(u) + x * (1 - x)
        u, k, d = picard(A, rhs)
        rows.append((n, 1 / r, k, max(u), np.interp(.5, x, u), max(abs(u - A @ rhs(u))), d))
    return rows


def versions():
    return [('python', platform.python_version()), ('numpy', np.__version__), ('scipy', scipy.__version__),
            ('mpmath', mp.__version__), ('matplotlib', matplotlib.__version__),
            ('python-flint', flint.__version__), ('platform', platform.platform())]


def example_certificate(row):
    """Example 7.2: check c_+ < 1/10.650 in exact rational arithmetic and write a short certificate."""
    c_plus = Fr(row[6])
    bound = Fr(10650, 1000)
    ok = c_plus * bound < 1
    text = (f"Example 7.2 certificate (alpha = {row[1]}, n = {row[2]}, {row[3]}-bit ball arithmetic)\n"
            f"Proved on [0,1]: c_+ R_12(x) - R_13(x) >= 0, i.e. varpi_13 <= c_+ varpi_12 on (0,1),\n"
            f"with the exact decimal c_+ = {row[6]} ({row[12]} accepted cells, status {row[19]}).\n"
            f"Exact check c_+ * 10.650 < 1: {ok} (c_+ * 10.650 = {float(c_plus * bound):.12f}).\n"
            f"Hence z_1.001 >= 1/c_+ >= {row[7]} > 10.650 > 10 = K*.\n")
    if not ok:
        raise RuntimeError('Example 7.2: c_+ >= 1/10.650')
    (OUT / 'certificate_example_7_2.txt').write_text(text)
    print(text)


def main():
    t_start = time.time()
    _self_test()
    save('versions', ['package', 'version'], versions())

    # Certified enclosures (Proposition 7.2 with Lemma 7.1, proved in ball arithmetic).
    cert_main = certified_table(ORDERS_EXACT, 20, 6)
    save('certified_enclosures', CERT_HEADER, cert_main)
    cert_near = certified_table(NEAR_ONE_EXACT, 20, 4)
    save('certified_near_one', CERT_HEADER, cert_near)
    cert_12 = certified_table(['1.001'], 12, 3)
    save('near_one_n12', CERT_HEADER, cert_12)
    example_certificate(cert_12[0])
    if CERT_ONLY:
        print(f'certificates written; total time {time.time() - t_start:.0f} s')
        return

    T = thresholds()
    for (a, _v, _h, zf), c in zip(T, cert_main):
        z = Fr(repr(zf))
        if not Fr(c[7]) <= z <= Fr(c[8]):
            raise RuntimeError(f'reference zero outside the certified enclosure at alpha = {a}')
    save('thresholds', ['alpha', 'one_over_V', 'one_over_sqrtH', 'z_alpha'], T)
    save('zero_checks', ['alpha', 'z_alpha', 'bracket_lo', 'bracket_hi', 'residual_more_terms', 'digits',
                         'terms', 'check_terms', 'check_digits', 'scan_limit'],
         zero_checks())
    save('elementary_bounds', ['alpha', 'one_over_V', 'beta_bound', 'one_over_V2',
                               'one_over_sqrtH', 'one_over_W', 'z_alpha', 'upper_enclosure'],
         elementary_bounds())
    regions = admissible_regions()
    save('admissible_regions', ['alpha', 'one_over_V', 'one_over_sqrtH', 'one_over_W', 'z_alpha'], regions)
    save('lyapunov', ['alpha', 'lyapunov_lower', 'one_over_W', 'z_alpha'],
         [(a, float(lyapunov_bound(a)), float(1 / W_alpha(a)), float(z_alpha(a))) for a in ORDERS])
    dense = dense_W_versus_HS()
    save('dense_W_vs_HS', ['alpha', 'one_over_W', 'one_over_sqrtH'], dense)
    save('z_minimum', ['golden_iterations', 'alpha_min', 'z_min', 'bracket_lo', 'bracket_hi'], minimum_of_z())

    mixed = []
    for a in [1.25, 1.5, 1.75, 2.0]:
        p, N = best_mixed_pair(a)
        mixed.append((a, float(1 / mp.sqrt(hs_squared(a))), p, p / (p - 1), 1 / N,
                      next(r[3] for r in T if r[0] == a), 200, P_RANGE[0], P_RANGE[1]))
    save('mixed_norms', ['alpha', 'one_over_sqrtH', 'p_opt', 'q_opt', 'one_over_N_opt',
                         'z_alpha', 'gauss_nodes', 'p_min', 'p_max'], mixed)
    p, N = best_mixed_pair(1.5, nodes=300, prange=(1.02, 200.0))
    save('mixed_norms_sensitivity', ['alpha', 'gauss_nodes', 'p_min', 'p_max', 'p_opt', 'one_over_N_opt'],
         [(1.5, 300, 1.02, 200.0, p, 1 / N)])

    grid, norms, conv, manufactured, nonlinear, traces, branch, pstats = [], [], [], [], [], [], [], []
    for a in [1.25, 1.5, 1.75, 2.0]:
        z = next(row[3] for row in T if row[0] == a)
        for n in [64, 128, 256, 512]:
            x, A = matrix(a, n)
            if A.min() < 0:
                raise RuntimeError('negative matrix entry')
            r, phi, psi = perron(A, pstats)
            grid.append((a, n, 1 / r, abs(1 / r - z)))
            if n == 256:
                D = np.sqrt(psi / phi)
                norms.append((a, 1 / r, svdvals(A)[0], svdvals(D[:, None] * A / D[None, :])[0], r))
            if a == 1.5:
                exact = x ** (a - 1) * (1 - x * x)
                K = 4.0
                rhs = lambda u: K * (np.sin(u) - np.sin(exact)) + gamma(a + 2) * x
                u, k, dlast = picard(A, rhs)
                manufactured.append((n, max(abs(u - exact)), k, max(abs(u - A @ rhs(u))), dlast))
                rhs2 = lambda u: 4 * np.sin(u) + x * (1 - x)
                u, k, dlast = picard(A, rhs2)
                nonlinear.append((n, k, max(u), np.interp(.5, x, u), max(abs(u - A @ rhs2(u))), dlast))
                if n == 512:
                    # Figure B2: nodal values at the cell midpoints, with the boundary values appended.
                    save('solution', ['t', 'u'], [(0.0, 0.0)] + list(zip(x, u)) + [(1.0, 0.0)])
        # Linear eigenmode experiment on a fixed grid (Figure B1).
        x, A = matrix(a, 256)
        r, phi, psi = perron(A)
        D = np.sqrt(psi / phi)
        for theta in [.5, .9, .99, 1.0, 1.05]:
            K = theta / r
            u = phi.copy()
            err = []
            for j in range(61):
                err.append(np.linalg.norm(D * u) / np.linalg.norm(D * phi))
                u = K * (A @ u)
            conv.append((a, theta, err[20] / err[19], err[60]))
            if a == 1.5:
                traces.extend((theta, j, v) for j, v in enumerate(err))
    # Positive branch of u = K A tanh(u): monotone iteration from the supersolution K A 1 (Figure B3).
    x, A = matrix(1.5, 256)
    r, phi, psi = perron(A)
    C = np.sqrt(3 * np.dot(psi, phi) / np.dot(psi, phi ** 3))
    for theta in [1.005, 1.01, 1.02, 1.05, 1.1, 1.2]:
        K = theta / r
        u = K * A.sum(axis=1)
        for j in range(1, 30001):
            v = K * (A @ np.tanh(u))
            d = max(abs(v - u))
            u = v
            if d < 1e-13:
                break
        else:
            raise RuntimeError('branch iteration limit reached')
        prediction = C * np.sqrt((theta - 1) / theta)
        branch.append((theta, max(u), prediction, j, max(abs(u - K * (A @ np.tanh(u)))),
                       100 * (max(u) - prediction) / prediction))
    save('branch', ['theta', 'amplitude', 'prediction', 'iterations', 'residual',
                    'discrepancy_percent_of_prediction'], branch)
    save('branch_coefficient', ['C_alpha_N'], [(C,)])
    save('near_one', ['alpha', 'one_over_V', 'one_over_sqrtH', 'z_lower_n20_certified', 'z_alpha',
                      'z_upper_n20_certified', 'R_B_numerical', 'R_HS_numerical',
                      'R_B_proved_lower_bound', 'R_HS_proved_lower_bound'],
         near_one_table(cert_near))
    save('example_near_one', ['N', 'lambda_N', 'iterations', 'max', 'u_half', 'residual', 'last_difference'],
         example_near_one())
    save('grid', ['alpha', 'N', 'lambda_N', 'abs_error'], grid)
    save('perron_checks', ['N', 'rho', 'right_residual', 'left_residual', 'min_phi', 'min_psi'], pstats)
    save('norms', ['alpha', 'lambda_N', 'norm2', 'weighted_norm2', 'radius'], norms)
    save('contraction', ['alpha', 'theta', 'observed_ratio', 'amplitude60'], conv)
    save('manufactured', ['N', 'max_error', 'iterations', 'residual', 'last_difference'], manufactured)
    save('nonlinear', ['N', 'iterations', 'max', 'midpoint', 'residual', 'last_difference'], nonlinear)
    save('traces', ['theta', 'iteration', 'relative_norm'], traces)

    d = np.array(regions)
    plt.figure(figsize=(6, 4))
    plt.fill_between(d[:, 0], 0, d[:, 1], color='tab:green', alpha=0.35, label='All three criteria')
    plt.fill_between(d[:, 0], d[:, 1], d[:, 2], color='tab:blue', alpha=0.35,
                     label='Hilbert-Schmidt and spectral')
    plt.fill_between(d[:, 0], d[:, 2], d[:, 4], color='tab:orange', alpha=0.35, label='Spectral only')
    plt.plot(d[:, 0], d[:, 3], 'k--', lw=1, label='Elementary bound 1/W (numerical)')
    plt.plot([1.5, 2.0], [4.0, 9.8], 'k*', ms=9, label='Examples')
    plt.xlabel('Order alpha')
    plt.ylabel('Lipschitz constant K on [0,1]')
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / 'thresholds.pdf')
    plt.close()
    q = np.array(traces)
    plt.figure(figsize=(6, 4))
    for theta in [.5, .9, .99, 1., 1.05]:
        pth = q[q[:, 0] == theta]
        plt.semilogy(pth[:, 1], pth[:, 2], label=f'{theta:g}')
    plt.xlabel('Iteration')
    plt.ylabel('Relative weighted norm')
    plt.legend(title='K r_N')
    plt.tight_layout()
    plt.savefig(OUT / 'contraction.pdf')
    plt.close()
    for name in ['certified_enclosures', 'certified_near_one', 'near_one_n12', 'thresholds', 'zero_checks',
                 'elementary_bounds', 'lyapunov', 'near_one', 'example_near_one', 'z_minimum', 'mixed_norms',
                 'mixed_norms_sensitivity', 'grid', 'perron_checks', 'norms', 'manufactured', 'nonlinear',
                 'branch', 'branch_coefficient', 'versions']:
        print(name)
        print((OUT / (name + '.csv')).read_text())
    dd = np.array(dense)
    print('dense grid: min of (1/W)/(1/sqrt(H)) =', (dd[:, 1] / dd[:, 2]).min())
    print(f'total time {time.time() - t_start:.0f} s')


CERT_ONLY = '--certificates-only' in sys.argv

if __name__ == '__main__':
    main()
