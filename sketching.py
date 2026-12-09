"""sketching.py -- discrete-Gaussian JLT sketch and the lambda (privacy) search."""

import math

import numpy as np
from scipy.optimize import brentq


# ======================================================================
# Helpers
# ======================================================================

def bern_exp(q, rng):
    """Return 1 with probability exp(-q), and 0 otherwise (q >= 0)."""
    if q < 0:
        raise ValueError("q must be nonnegative.")
    return int(rng.random() < math.exp(-q))


# ======================================================================
# 1-D discrete Gaussian samplers: Pr[z] ∝ exp(-(z-c)^2 / (2 s^2))
# ======================================================================

def karney_1d(c, s, delta_samp=None, rng=None):
    """Karney's 1-D discrete-Gaussian rejection sampler (Figure 1).

    delta_samp is kept for interface compatibility only; this floating-point
    implementation has no certified error bound.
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
    """Canonne-Kamath-Steinke rejection sampler (discrete Laplace proposal)."""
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


SAMPLERS_1D = {"karney": karney_1d, "cks": cks_1d}


def sample_1d(c, s, delta_samp=None, rng=None, sampler="karney"):
    """Dispatch to a 1-D discrete-Gaussian sampler by name."""
    try:
        fn = SAMPLERS_1D[sampler]
    except KeyError:
        raise ValueError(f"unknown sampler {sampler!r}; choose from {list(SAMPLERS_1D)}")
    return fn(c, s, delta_samp=delta_samp, rng=rng)


# ======================================================================
# Figure 2: GPV SampleD (reference implementation, recomputes Gram-Schmidt)
# ======================================================================

def sample_d(B, delta_samp, rng=None, sampler="karney",
             delta_gpv=None, delta_fp=None):
    """GPV sampling over a general lattice basis (columns of B). Returns (y, k)."""
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("B must be a square matrix.")
    if not 0 < delta_samp < 1:
        raise ValueError("delta_samp must lie in (0, 1).")

    d = B.shape[0]
    if rng is None:
        rng = np.random.default_rng()

    if delta_gpv is None:
        delta_gpv = delta_samp / 3.0
    if delta_fp is None:
        delta_fp = delta_samp / 3.0
    delta_1d = (delta_samp - delta_gpv - delta_fp) / d
    if delta_1d <= 0:
        raise ValueError("delta_gpv + delta_fp must be < delta_samp.")

    B_star = np.zeros_like(B)
    for i in range(d):
        b_i = B[:, i].copy()
        for j in range(i):
            denom = np.dot(B_star[:, j], B_star[:, j])
            if denom <= 0:
                raise ValueError("B is rank-deficient.")
            b_i -= (np.dot(B[:, i], B_star[:, j]) / denom) * B_star[:, j]
        if np.linalg.norm(b_i) <= np.finfo(float).eps:
            raise ValueError("B is numerically rank-deficient.")
        B_star[:, i] = b_i

    c_vec = np.zeros(d, dtype=float)
    k = np.zeros(d, dtype=np.int64)

    for i in range(d - 1, -1, -1):
        b_star_i = B_star[:, i]
        norm_sq = np.dot(b_star_i, b_star_i)
        c_prime = np.dot(c_vec, b_star_i) / norm_sq
        s_i = 1.0 / math.sqrt(norm_sq)
        k[i] = sample_1d(c_prime, s_i, delta_samp=delta_1d, rng=rng, sampler=sampler)
        c_vec -= k[i] * B[:, i]

    return B @ k, k


# ======================================================================
# Figure 3: SampleDG / JLT (reference implementation)
# ======================================================================

def sample_dg(M, r_outer, ell, delta_samp, seed=None, sampler="karney"):
    """Sample r_outer vectors z_j = 2^(-ell) k_j. Returns shape (r_outer, m)."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("M must be a matrix.")
    n, m = M.shape
    if n < m:
        raise ValueError("M must have at least as many rows as columns.")
    if r_outer < 1:
        raise ValueError("r_outer must be at least 1.")
    if ell < 0 or not isinstance(ell, (int, np.integer)):
        raise ValueError("ell must be a nonnegative integer.")
    if not 0 < delta_samp < 1:
        raise ValueError("delta_samp must lie in (0, 1).")

    Q, R = np.linalg.qr(M, mode="reduced")
    if np.min(np.abs(np.diag(R))) <= np.finfo(float).eps:
        raise ValueError("M is numerically rank-deficient.")

    B = (2.0 ** (-ell)) * np.linalg.solve(R.T, np.eye(m))

    rng = np.random.default_rng(seed)
    samples = np.zeros((r_outer, m), dtype=float)
    for j in range(r_outer):
        _, k_j = sample_d(B=B, delta_samp=delta_samp / r_outer, rng=rng, sampler=sampler)
        samples[j, :] = (2.0 ** (-ell)) * k_j
    return samples


def discrete_gaussian_jlt(A, r, lam, ell, delta_samp, seed=None, sampler="karney"):
    """Reference JLT (slow: recomputes Gram-Schmidt per sample). Returns Z in R^{r x m}."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError("A must be a matrix.")
    if lam <= 0:
        raise ValueError("lam must be positive.")
    n, m = A.shape

    M = np.vstack([A, math.sqrt(lam) * np.eye(m)])
    Zs = sample_dg(M, r, ell, delta_samp, seed=seed, sampler=sampler)
    return Zs / math.sqrt(r)


def discrete_gaussian_jlt_fast(A, r, lam, ell, seed=None, sampler="karney"):
    """Same distribution as discrete_gaussian_jlt, but Gram-Schmidt is done once.

    A: (n, m) augmented matrix [X | y]. Returns Z of shape (r, m).
    """
    A = np.asarray(A, dtype=float)
    m = A.shape[1]
    M = np.vstack([A, math.sqrt(lam) * np.eye(m)])

    R = np.linalg.qr(M, mode="r")
    B = 2.0 ** (-ell) * np.linalg.solve(R.T, np.eye(m))

    Qb, Rb = np.linalg.qr(B)              # Gram-Schmidt of the columns of B
    diag = np.diag(Rb)
    B_star = Qb * diag                    # column i = b~_i (up to sign)
    norm_sq = diag ** 2

    rng = np.random.default_rng(seed)
    out = np.empty((r, m))
    for j in range(r):
        c_vec = np.zeros(m)
        k = np.zeros(m, dtype=np.int64)
        for i in range(m - 1, -1, -1):
            c_prime = (c_vec @ B_star[:, i]) / norm_sq[i]
            k[i] = sample_1d(c_prime, 1.0 / math.sqrt(norm_sq[i]), rng=rng, sampler=sampler)
            c_vec -= k[i] * B[:, i]
        out[j] = 2.0 ** (-ell) * k
    return out / math.sqrt(r)


# ======================================================================
# Privacy accounting: find lambda for a target epsilon
# ======================================================================

# def epsilon_raw(alpha, lam, r_out, ell, m, delta_conv=1e-3):
#     """The quantity inside max{0, ...} in epsilon_DP."""
#     term = 1.0 - (alpha * (alpha - 1) / (lam * (lam + 1)))
#     if term <= 0:
#         return np.inf

#     # U = -1.0 / (2.0 * (alpha - 1)) * np.log(term)
#     U = (
#     -1.0 / (2.0 * (alpha - 1.0))
#     * np.log1p(-(alpha - 1.0) / lam)
#     - 0.5 * np.log1p(1.0 / lam)
#     )
    

#     x = 2.0 * np.pi ** 2 * (4.0 ** ell) * lam / alpha
#     exp_neg_x = np.exp(-x)

#     B = U + (alpha * m / (alpha - 1)) * np.log((1.0 + exp_neg_x) / (1.0 - exp_neg_x))

#     return (r_out * B
#             + np.log((alpha - 1) / alpha)
#             - (np.log(delta_conv) + np.log(alpha)) / (alpha - 1))


# def find_lambda_for_epsilon(alpha, target_epsilon, r_out, ell, m, delta_conv):
#     """Find lambda with epsilon_DP = target_epsilon for fixed alpha (None if none)."""
#     # lambda_low = alpha * (alpha - 1) * (1.0 + 1e-10)   # need lam strictly above this
#     lambda_low = alpha - 1.0 + 1e-12
#     def f(lam):
#         return epsilon_raw(alpha=alpha, lam=lam, r_out=r_out, ell=ell, m=m,
#                            delta_conv=delta_conv) - target_epsilon

#     lambda_high = max(1.0, lambda_low * 2)
#     while f(lambda_high) > 0:
#         lambda_high *= 2
#         if lambda_high > 1e12:
#             return None

#     try:
#         return brentq(f, lambda_low, lambda_high)
#     except ValueError:
#         return None


# def delta_dp(target_epsilon, delta_conv, delta_samp):
#     return delta_conv + (1.0 + np.exp(target_epsilon)) * delta_samp


# def find_min_lambda(target_epsilon, r_out, ell, m, delta_conv, delta_samp,
#                     alpha_values=None):
#     """Grid over alpha; return the smallest lambda achieving target_epsilon.

#     Returns dict(min_lambda, best_alpha, delta_DP, table) where table is a
#     list of {alpha, lambda, epsilon_DP, delta_DP} rows.
#     """
#     if alpha_values is None:
#         alpha_values = np.linspace(1.01, 100, 1000)

#     d_dp = delta_dp(target_epsilon, delta_conv, delta_samp)
#     table = []
#     for alpha in alpha_values:
#         lam = find_lambda_for_epsilon(alpha, target_epsilon, r_out, ell, m, delta_conv)
#         if lam is None:
#             continue
#         table.append({"alpha": float(alpha), "lambda": float(lam),
#                       "epsilon_DP": target_epsilon, "delta_DP": float(d_dp)})

#     if not table:
#         raise RuntimeError("No feasible lambda found for the given parameters.")

#     best = min(table, key=lambda row: row["lambda"])
#     return {"min_lambda": best["lambda"], "best_alpha": best["alpha"],
#             "delta_DP": float(d_dp), "table": table}




def epsilon_raw(alpha, lam, r_out, ell, m, delta_conv=1e-3):
    """
    Computes the expression inside max{0, ...} in epsilon_DP.

    Requires alpha > 1 and lambda > alpha - 1.
    """

    if alpha <= 1 or lam <= alpha - 1:
        return np.inf

    # U_alpha(lambda), directly from the theorem
    U = (
        -1.0 / (2.0 * (alpha - 1.0))
        * np.log1p(-(alpha - 1.0) / lam)
        - 0.5 * np.log1p(1.0 / lam)
    )

    # Lattice correction term
    x = 2.0 * np.pi**2 * (4.0**ell) * lam / alpha
    exp_neg_x = np.exp(-x)

    lattice_term = (
        np.log1p(exp_neg_x)
        - np.log(-np.expm1(-x))
    )

    B = U + (alpha * m / (alpha - 1.0)) * lattice_term

    # Expression inside max{0, ...}
    return (
        r_out * B
        + np.log((alpha - 1.0) / alpha)
        - (np.log(delta_conv) + np.log(alpha)) / (alpha - 1.0)
    )


def find_lambda_for_epsilon(
    alpha, target_epsilon, r_out, ell, m, delta_conv
):
    """
    Find lambda such that epsilon_DP = target_epsilon
    for fixed alpha.

    Returns None if no finite solution exists.
    """

    if alpha <= 1 or target_epsilon < 0:
        return None

    def f(lam):
        raw = epsilon_raw(
            alpha, lam, r_out, ell, m, delta_conv
        )
        return raw - target_epsilon

    # Strictly satisfy lambda > alpha - 1
    lambda_low = np.nextafter(alpha - 1.0, np.inf)

    # Find an upper bound
    lambda_high = max(1.0, 2.0 * alpha)

    while f(lambda_high) > 0:
        lambda_high *= 2.0

        if lambda_high > 1e15:
            return None

    # Check the lower endpoint
    if f(lambda_low) <= 0:
        return None

    try:
        return brentq(
            f,
            lambda_low,
            lambda_high,
            xtol=1e-12,
            rtol=1e-12
        )
    except ValueError:
        return None


def delta_dp(target_epsilon, delta_conv, delta_samp):
    return (
        delta_conv
        + (1.0 + np.exp(target_epsilon)) * delta_samp
    )


def find_min_lambda(
    target_epsilon,
    r_out,
    ell,
    m,
    delta_conv,
    delta_samp,
    alpha_values=None
):
    """
    Grid search over alpha to find the minimum lambda
    achieving the target (epsilon_DP, delta_DP)-DP guarantee.

    Returns:
        min_lambda
        best_alpha
        delta_DP
        table
    """

    if alpha_values is None:
        alpha_values = np.linspace(1.01, 100, 1000)

    # Check delta_DP < 1
    d_dp = delta_dp(
        target_epsilon, delta_conv, delta_samp
    )

    if d_dp >= 1:
        raise ValueError(
            f"delta_DP = {d_dp:.6g} >= 1. "
            "The theorem does not provide a valid DP guarantee."
        )

    table = []

    for alpha in alpha_values:

        lam = find_lambda_for_epsilon(
            alpha=alpha,
            target_epsilon=target_epsilon,
            r_out=r_out,
            ell=ell,
            m=m,
            delta_conv=delta_conv
        )

        if lam is None:
            continue

        table.append({
            "alpha": float(alpha),
            "lambda": float(lam),
            "epsilon_DP": float(target_epsilon),
            "delta_DP": float(d_dp)
        })

    if not table:
        raise RuntimeError(
            "No feasible lambda found for the given parameters."
        )

    best = min(table, key=lambda row: row["lambda"])

    return {
        "min_lambda": best["lambda"],
        "best_alpha": best["alpha"],
        "delta_DP": float(d_dp),
        "table": table
    }
