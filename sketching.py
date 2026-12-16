"""sketching.py -- certifiable discrete-Gaussian JLT and the lambda (privacy) search.

Implements the algorithms of "Certifiable Differentially Private
Johnson-Lindenstrauss Transform":

    Figure 1  Sample1D          -> class Sample1D           (sampler="paper")
    Figure 2  BernExp           -> class BernExp
    Figure 3  SampleD (GPV)     -> sample_d
    Figure 4  SampleDG          -> sample_dg
    Figure 5  DiscreteGaussianJLT -> discrete_gaussian_jlt (reference)
                                     discrete_gaussian_jlt_fast (same law, O(m^2)/row)

Two older 1-D samplers are kept for comparison only (they are NOT in the
paper):  sampler="karney" (Karney's original algorithm) and sampler="cks"
(Canonne-Kamath-Steinke).

Public API used by main.py:
    discrete_gaussian_jlt_fast(A, r, lam, ell, seed=None, sampler="paper",
                               delta_samp=1e-6)
    find_min_lambda(target_epsilon, r_out, ell, m, delta_conv, delta_samp)

Notes on fidelity
-----------------
* BernExp is exact fixed-point integer arithmetic (tables, Taylor polynomial,
  cutoff Q), as in Figure 2.  The table for t and the uniform offset j use
  fixed-point integer randomness, as in Figure 1.
* The argument q of BernExp is computed in float64 (the paper computes it in
  fixed point).  This only matters for the zero-knowledge certification, not
  for simulating the mechanism.
* Randomness comes from numpy's PCG64, which is NOT the committed fair coins
  of the certification protocol.
"""

import bisect
import functools
import math
from decimal import Decimal, localcontext

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq


class SamplingFailure(RuntimeError):
    """A sampler returned the failure symbol (bottom)."""


# ======================================================================
# Randomness / exact-exponential helpers
# ======================================================================

def _rand_bits(rng, nbits):
    """Uniform integer in [0, 2**nbits) (Python int, any nbits >= 0)."""
    x, got = 0, 0
    while got < nbits:
        take = min(32, nbits - got)
        x = (x << take) | int(rng.integers(0, 1 << take))
        got += take
    return x


def _dec_exp_neg(x):
    """exp(-x) for a nonnegative Decimal x, to ~100 digits."""
    with localcontext() as ctx:
        ctx.prec = 110
        return (-Decimal(x)).exp()


def _to_fixed(value, L):
    """Round a Decimal in [0, 1] to an integer in [0, 2**L]."""
    with localcontext() as ctx:
        ctx.prec = 110
        v = int((value * (Decimal(2) ** L)).to_integral_value())
    return min(max(v, 0), 1 << L)


# ======================================================================
# Figure 2: certifiable exponential Bernoulli sampler
# ======================================================================

class BernExp:
    """BernExp(q, delta_B): returns 1 with probability ~ exp(-q).

    Public parameters (Figure 2): integer cutoff Q, fixed-point precision L,
    fractional table size k = 2**k_log2, even polynomial degree d, chosen so
        2^-Q + (1/k)^(d+1)/(d+1)! + 3*2^-L <= delta_B.
    q = a + j/k + r  with  e^-q = e^-a * e^-(j/k) * e^-r;  the first two
    factors come from public tables, the last from a Taylor polynomial.
    """

    def __init__(self, delta_b, k_log2=8):
        if not 0 < delta_b < 1:
            raise ValueError("delta_b must lie in (0, 1).")
        self.delta_b = delta_b
        self.k_log2 = k_log2
        self.k = 1 << k_log2
        self.Q = max(1, math.ceil(math.log2(3.0 / delta_b)))
        self.L = max(math.ceil(math.log2(9.0 / delta_b)), k_log2 + 1)
        d = 0
        while (1.0 / self.k) ** (d + 1) / math.factorial(d + 1) > delta_b / 3.0:
            d += 2
        self.d = d
        bound = (2.0 ** -self.Q
                 + (1.0 / self.k) ** (d + 1) / math.factorial(d + 1)
                 + 3.0 * 2.0 ** -self.L)
        assert bound <= delta_b * (1 + 1e-12), "BernExp parameters violate Fig. 2"

        L, k = self.L, self.k
        self.ONE = 1 << L
        # integer table: 1, e^-1, ..., e^-(Q-1), 0
        self.int_table = ([_to_fixed(_dec_exp_neg(a), L) for a in range(self.Q)]
                          + [0])
        # fractional table: 1, e^-1/k, ..., e^-(k-1)/k
        self.frac_table = [_to_fixed(_dec_exp_neg(Decimal(j) / Decimal(k)), L)
                           for j in range(k)]

    def __call__(self, q, rng):
        if q < 0:
            raise ValueError("q must be nonnegative.")
        L, ONE = self.L, self.ONE
        q = min(float(q), float(self.Q))                  # q <- min{q, Q}
        u = _rand_bits(rng, L)                            # 1. u in [0,1), 2^-L grid

        qfix = int(q * ONE)                               # 2(a). q = a + j/k + r
        a = qfix >> L
        frac = qfix & (ONE - 1)
        shift = L - self.k_log2
        j = frac >> shift
        rfix = frac & ((1 << shift) - 1)                  # r*2^L, 0 <= r < 1/k

        h = (self.int_table[a] * self.frac_table[j]) >> L # 2(b). table lookups
        p = ONE                                           # 2(c). P_d(r), Horner
        for i in range(self.d, 0, -1):
            p = ONE - (rfix * p) // (i * ONE)
        h = (h * p) >> L
        return 1 if u < h else 0                          # 3. b = 1{u < h}


def bern_exp(q, rng):
    """Floating-point reference: 1 with probability exp(-q).  (Not Figure 2.)"""
    if q < 0:
        raise ValueError("q must be nonnegative.")
    return int(rng.random() < math.exp(-q))


# ======================================================================
# Figure 1: Sample1D (the paper's block-based 1-D discrete-Gaussian sampler)
# ======================================================================

class Sample1D:
    """Sample1D(c, s, delta_1D) of Figure 1.

    Candidate z = cbar + t*sbar + j, with t from a public table, j uniform on
    {0,...,sbar-1}, accepted with probability exp(-q) via BernExp.
    Returns an integer, or None (the failure symbol) if none of the N
    iterations accepts.  For s >= 15 each iteration accepts w.p. >= 2/3 - delta.

    delta_1d is split as delta_trunc = delta_B = delta_1d / 2.
    """

    MIN_S = 15.0

    def __init__(self, delta_1d, N):
        if not 0 < delta_1d < 0.1:
            raise ValueError("delta_1d must lie in (0, 0.1).")
        if N < 1:
            raise ValueError("N must be at least 1.")
        self.delta_1d = delta_1d
        self.N = int(N)
        self.delta_trunc = self.delta_b = delta_1d / 2.0
        self.bern = BernExp(self.delta_b)

        # ---- public table for t:  Pr[t] = exp(-tbar^2/2)/C,
        #      tbar = |t+1/2| - 1/2  (each tbar = k >= 0 occurs for t=k and t=-k-1)
        weights = [_dec_exp_neg(Decimal(k * k) / 2) for k in range(80)]
        C = 2 * sum(weights)
        dt = self.delta_trunc
        T, tail = 1, None
        while True:
            tail = 2 * sum(weights[T:]) / C
            if tail <= Decimal(dt) / 3:
                break
            T += 1
        self.T = T
        self.LT = math.ceil(math.log2(3.0 * 2 * T / dt)) + 1
        self.ts, self.cum, run = [], [], 0
        for k in range(T):
            w = _to_fixed(weights[k] / C, self.LT)
            for t in (k, -k - 1):
                run = min(run + w, 1 << self.LT)
                self.ts.append(t)
                self.cum.append(run)                       # h+ of this entry
        # U >= cum[-1] is the overflow outcome (iteration rejected)

        # ---- uniform offset j: j = floor(sbar*U / 2^LU),  error <= sbar/(4*2^LU)
        self.LU_extra = math.ceil(math.log2(3.0 / (4.0 * dt))) + 1

    def __call__(self, c, s, rng):
        if s <= 0:
            raise ValueError("s must be positive.")
        cbar = math.floor(c + 1)
        sbar = math.ceil(s)
        d0 = min(c - cbar + 1.0, cbar - c)
        LU = sbar.bit_length() + self.LU_extra
        two_s2 = 2.0 * s * s

        for _ in range(self.N):                            # fixed schedule
            idx = bisect.bisect_right(self.cum, _rand_bits(rng, self.LT))
            j = (sbar * _rand_bits(rng, LU)) >> LU
            overflow = idx >= len(self.ts)
            if overflow:                                   # dummy values, forced reject
                t, tbar = 0, 0.0
            else:
                t = self.ts[idx]
                tbar = abs(t + 0.5) - 0.5
            z = cbar + t * sbar + j
            q = ((z - c) ** 2 - d0 * d0) / two_s2 - tbar * tbar / 2.0
            b = self.bern(max(q, 0.0), rng)                # q >= 0 up to rounding
            if b == 1 and not overflow:
                return int(z)
        return None


# ======================================================================
# Older 1-D samplers, kept only for comparison (NOT in the paper)
# ======================================================================

def karney_1d(c, s, delta_samp=None, rng=None):
    """Karney's original discrete-Gaussian rejection sampler (float arithmetic).

    This is NOT the paper's Figure 1.  delta_samp is ignored.
    """
    if s <= 0:
        raise ValueError("s must be positive.")
    if rng is None:
        rng = np.random.default_rng()
    ceil_s = math.ceil(s)
    while True:
        u = rng.random()
        k = math.floor(-2.0 * math.log1p(-u))
        if bern_exp(k * (k - 1) / 2.0, rng) == 0:
            continue
        sigma = -1 if rng.integers(0, 2) == 0 else 1
        i = math.ceil(s * k + sigma * c)
        j = int(rng.integers(0, ceil_s))
        x = max((i - s * k - sigma * c + j) / s, 0.0)
        if x >= 1:
            continue
        if k == 0 and x == 0 and sigma == -1:
            continue
        if bern_exp(x * (2.0 * k + x) / 2.0, rng) == 0:
            continue
        return int(sigma * (i + j))


def _discrete_laplace_1(t, rng):
    """One sample with Pr[y] ∝ exp(-|y|/t) on Z."""
    p = 1.0 - math.exp(-1.0 / t)
    while True:
        u = int(rng.geometric(p)) - 1
        sgn = 1 if rng.integers(0, 2) == 1 else -1
        if u == 0 and sgn == -1:
            continue
        return u * sgn


def cks_1d(c, s, delta_samp=None, rng=None):
    """Canonne-Kamath-Steinke sampler (discrete Laplace proposal).  Not in the paper."""
    if s <= 0:
        raise ValueError("s must be positive.")
    if rng is None:
        rng = np.random.default_rng()
    m0 = round(c)
    e = c - m0
    t = math.floor(s) + 1
    while True:
        d = _discrete_laplace_1(t, rng)
        log_acc = (-(d - e) ** 2 / (2.0 * s * s)
                   + (abs(d) - abs(e)) / t
                   - s * s / (2.0 * t * t))
        if rng.random() < math.exp(log_acc):
            return int(m0 + d)


SAMPLERS = ("paper", "karney", "cks")


# ======================================================================
# Error budgets (Figure 3) and 1-D sampler factory
# ======================================================================

def gpv_budgets(delta_samp, d, delta_gpv=None, delta_fp=None):
    """Split delta_samp as in Figure 3.

    Returns (delta_gpv, delta_fp, delta_1d, N) with
        delta_gpv + delta_fp + d*delta_1d < delta_samp
        d * (1/3 + 2/3*delta_1d)^N <= delta_samp - delta_gpv - delta_fp - d*delta_1d.
    """
    if not 0 < delta_samp < 1:
        raise ValueError("delta_samp must lie in (0, 1).")
    if delta_gpv is None:
        delta_gpv = delta_samp / 4.0
    if delta_fp is None:
        delta_fp = delta_samp / 4.0
    rem = delta_samp - delta_gpv - delta_fp
    if rem <= 0:
        raise ValueError("delta_gpv + delta_fp must be < delta_samp.")
    delta_1d = min(rem / (2.0 * d), 0.099)
    fail_budget = delta_samp - delta_gpv - delta_fp - d * delta_1d
    x = 1.0 / 3.0 + (2.0 / 3.0) * delta_1d
    N = max(1, math.ceil(math.log(fail_budget / d) / math.log(x)))
    return delta_gpv, delta_fp, delta_1d, N


@functools.lru_cache(maxsize=16)
def _paper_sampler(delta_1d, N):
    return Sample1D(delta_1d, N)


def make_1d_sampler(sampler, delta_1d, N):
    """Return f(c, s, rng) -> int (or None for the failure symbol)."""
    if callable(sampler):
        return sampler
    if sampler == "paper":
        return _paper_sampler(float(delta_1d), int(N))
    if sampler == "karney":
        return lambda c, s, rng: karney_1d(c, s, rng=rng)
    if sampler == "cks":
        return lambda c, s, rng: cks_1d(c, s, rng=rng)
    raise ValueError(f"unknown sampler {sampler!r}; choose from {list(SAMPLERS)}")


def _check_min_s(s_values, sampler):
    """The paper assumes 1/||b~_i|| >= 15 (Figure 3); enforce it for Sample1D."""
    if sampler == "paper" and np.min(s_values) < Sample1D.MIN_S:
        raise ValueError(
            f"Figure 3 requires every s_i >= {Sample1D.MIN_S:g}, but min s_i = "
            f"{float(np.min(s_values)):.4g}. Increase ell or lambda "
            "(s_i >= 2**ell * sqrt(lambda)).")


def sample_1d(c, s, delta_samp=None, rng=None, sampler="paper"):
    """Convenience wrapper: one 1-D discrete-Gaussian sample D_{Z,c,s}."""
    if rng is None:
        rng = np.random.default_rng()
    d1 = 1e-12 if delta_samp is None else min(float(delta_samp), 0.099)
    out = make_1d_sampler(sampler, d1, 64)(c, s, rng)
    if out is None:
        raise SamplingFailure("Sample1D returned the failure symbol.")
    return out


# ======================================================================
# Figure 3: GPV SampleD (reference implementation, numerical Gram-Schmidt)
# ======================================================================

def sample_d(B, delta_samp, rng=None, sampler="paper",
             delta_gpv=None, delta_fp=None):
    """GPV sampling of D_{L(B),I} for a basis B (columns).  Returns (y, k) or None.

    Gram-Schmidt is recomputed numerically.  Samples k_d, ..., k_1 in this order.
    """
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("B must be a square matrix.")
    d = B.shape[0]
    if rng is None:
        rng = np.random.default_rng()
    _, _, delta_1d, N = gpv_budgets(delta_samp, d, delta_gpv, delta_fp)
    f1d = make_1d_sampler(sampler, delta_1d, N)

    B_star = np.zeros_like(B)
    for i in range(d):
        b_i = B[:, i].copy()
        for j in range(i):
            b_i -= (np.dot(B[:, i], B_star[:, j]) / np.dot(B_star[:, j], B_star[:, j])
                    ) * B_star[:, j]
        if np.linalg.norm(b_i) <= np.finfo(float).eps:
            raise ValueError("B is numerically rank-deficient.")
        B_star[:, i] = b_i
    norm_sq = np.einsum("ij,ij->j", B_star, B_star)
    _check_min_s(1.0 / np.sqrt(norm_sq), sampler)

    c_vec = np.zeros(d)
    k = np.zeros(d, dtype=np.int64)
    for i in range(d - 1, -1, -1):
        c_prime = np.dot(c_vec, B_star[:, i]) / norm_sq[i]
        s_i = 1.0 / math.sqrt(norm_sq[i])
        k_i = f1d(c_prime, s_i, rng)
        if k_i is None:
            return None                                    # bottom
        k[i] = k_i
        c_vec -= k_i * B[:, i]
    return B @ k, k


# ======================================================================
# Figure 4: SampleDG (reference implementation)
# ======================================================================

def _positive_r_factor(M):
    """Thin-QR upper-triangular factor R with R_ii > 0 and R^T R = M^T M."""
    R = np.linalg.qr(M, mode="r")
    sign = np.where(np.diag(R) < 0, -1.0, 1.0)
    R = sign[:, None] * R
    if np.min(np.diag(R)) <= np.finfo(float).eps:
        raise ValueError("M is numerically rank-deficient.")
    return R


def sample_dg(M, r_outer, ell, delta_samp, seed=None, sampler="paper"):
    """Figure 4.  Returns an (r_outer, m) array of rows z_j in 2^-ell Z^m,
    or None if any row sampler fails (the failure symbol)."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("M must be a matrix.")
    n, m = M.shape
    if n < m:
        raise ValueError("M must have at least as many rows as columns.")
    if r_outer < 1:
        raise ValueError("r_outer must be at least 1.")
    if not isinstance(ell, (int, np.integer)) or ell < 0:
        raise ValueError("ell must be a nonnegative integer.")

    R = _positive_r_factor(M)
    B = (2.0 ** (-int(ell))) * solve_triangular(R.T, np.eye(m), lower=True)  # 2^-l (R^T)^-1
    BJ = B[:, ::-1]                                        # B J  (reverse the columns)

    rng = np.random.default_rng(seed)
    out = np.empty((r_outer, m))
    for j in range(r_outer):
        res = sample_d(BJ, delta_samp / r_outer, rng=rng, sampler=sampler)
        if res is None:
            return None
        _, k_prime = res
        k = k_prime[::-1]                                  # k = J k'
        out[j] = (2.0 ** (-int(ell))) * k
    return out


# ======================================================================
# Figure 5: DiscreteGaussianJLT
# ======================================================================

def discrete_gaussian_jlt(A, r, lam, ell, delta_samp=1e-6, seed=None, sampler="paper"):
    """Figure 5, reference version (numerical Gram-Schmidt).  Returns Z in R^{r x m}."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("A must be a matrix.")
    if lam <= 0:
        raise ValueError("lam must be positive.")
    m = A.shape[1]
    M = np.vstack([A, math.sqrt(lam) * np.eye(m)])
    Zs = sample_dg(M, r, ell, delta_samp, seed=seed, sampler=sampler)
    if Zs is None:
        raise SamplingFailure("SampleDG returned the failure symbol.")
    return Zs / math.sqrt(r)


def discrete_gaussian_jlt_fast(A, r, lam, ell, seed=None, sampler="paper",
                               delta_samp=1e-6):
    """Same distribution as `discrete_gaussian_jlt`, using the closed-form
    Gram-Schmidt data of Section 3.3 (no numerical Gram-Schmidt).

    Running GPV on B J, the Gram-Schmidt vectors are b~_i = (2^-l / R_ii) e_i,
    so  s_i = 2^l R_ii  and  c'_i = 2^l R_ii * (c_vec)_i,  and the columns are
    processed in the original order i = 1, ..., m  (equivalently i = m..1 of BJ).

    A: (n, m) augmented matrix [X | y].  Returns Z of shape (r, m).
    Raises SamplingFailure if any 1-D sampler returns the failure symbol
    (probability <= delta_samp).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("A must be a matrix.")
    if lam <= 0:
        raise ValueError("lam must be positive.")
    if not isinstance(ell, (int, np.integer)) or ell < 0:
        raise ValueError("ell must be a nonnegative integer.")
    ell = int(ell)
    m = A.shape[1]

    M = np.vstack([A, math.sqrt(lam) * np.eye(m)])
    R = _positive_r_factor(M)
    h = 2.0 ** (-ell)
    B = h * solve_triangular(R.T, np.eye(m), lower=True)   # 2^-l (R^T)^-1, lower triangular
    scale = (2.0 ** ell) * np.diag(R)                       # = s_i = 1/||b~_i||
    _check_min_s(scale, sampler)

    _, _, delta_1d, N = gpv_budgets(delta_samp / r, m)
    f1d = make_1d_sampler(sampler, delta_1d, N)

    rng = np.random.default_rng(seed)
    out = np.empty((r, m))
    for row in range(r):
        c_vec = np.zeros(m)
        k = np.zeros(m, dtype=np.int64)
        for i in range(m):
            k_i = f1d(c_vec[i] * scale[i], scale[i], rng)
            if k_i is None:
                raise SamplingFailure("Sample1D returned the failure symbol.")
            k[i] = k_i
            c_vec[i:] -= k_i * B[i:, i]
        out[row] = h * k
    return out / math.sqrt(r)


# ======================================================================
# Privacy accounting: find lambda for a target epsilon (Theorem 4)
# ======================================================================

def epsilon_raw(alpha, lam, r_out, ell, m, delta_conv=1e-3):
    """The expression inside max{0, ...} in epsilon_DP (Theorem 4).

    Requires alpha > 1 and lambda > alpha - 1.
    """
    if alpha <= 1 or lam <= alpha - 1:
        return np.inf

    U = (-1.0 / (2.0 * (alpha - 1.0)) * np.log1p(-(alpha - 1.0) / lam)
         - 0.5 * np.log1p(1.0 / lam))

    x = 2.0 * np.pi ** 2 * (4.0 ** ell) * lam / alpha
    exp_neg_x = np.exp(-x)
    lattice_term = np.log1p(exp_neg_x) - np.log(-np.expm1(-x))

    B = U + (alpha * m / (alpha - 1.0)) * lattice_term

    return (r_out * B
            + np.log((alpha - 1.0) / alpha)
            - (np.log(delta_conv) + np.log(alpha)) / (alpha - 1.0))


def find_lambda_for_epsilon(alpha, target_epsilon, r_out, ell, m, delta_conv):
    """Find lambda with epsilon_DP = target_epsilon for fixed alpha (None if none)."""
    if alpha <= 1 or target_epsilon < 0:
        return None

    def f(lam):
        return epsilon_raw(alpha, lam, r_out, ell, m, delta_conv) - target_epsilon

    lambda_low = np.nextafter(alpha - 1.0, np.inf)        # need lambda > alpha - 1
    lambda_high = max(1.0, 2.0 * alpha)
    while f(lambda_high) > 0:
        lambda_high *= 2.0
        if lambda_high > 1e15:
            return None
    if f(lambda_low) <= 0:
        return None
    try:
        return brentq(f, lambda_low, lambda_high, xtol=1e-12, rtol=1e-12)
    except ValueError:
        return None


def delta_dp(target_epsilon, delta_conv, delta_samp):
    return delta_conv + (1.0 + np.exp(target_epsilon)) * delta_samp


def find_min_lambda(target_epsilon, r_out, ell, m, delta_conv, delta_samp,
                    alpha_values=None):
    """Grid over alpha; return the smallest lambda achieving target_epsilon.

    Returns dict(min_lambda, best_alpha, delta_DP, table) where table is a
    list of {alpha, lambda, epsilon_DP, delta_DP} rows.
    """
    if alpha_values is None:
        alpha_values = np.linspace(1.01, 100, 1000)

    d_dp = delta_dp(target_epsilon, delta_conv, delta_samp)
    if d_dp >= 1:
        raise ValueError(f"delta_DP = {d_dp:.6g} >= 1. "
                         "The theorem does not provide a valid DP guarantee.")

    table = []
    for alpha in alpha_values:
        lam = find_lambda_for_epsilon(alpha=alpha, target_epsilon=target_epsilon,
                                      r_out=r_out, ell=ell, m=m,
                                      delta_conv=delta_conv)
        if lam is None:
            continue
        table.append({"alpha": float(alpha), "lambda": float(lam),
                      "epsilon_DP": float(target_epsilon),
                      "delta_DP": float(d_dp)})

    if not table:
        raise RuntimeError("No feasible lambda found for the given parameters.")

    best = min(table, key=lambda row: row["lambda"])
    return {"min_lambda": best["lambda"], "best_alpha": best["alpha"],
            "delta_DP": float(d_dp), "table": table}