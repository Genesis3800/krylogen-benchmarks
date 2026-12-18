"""Small, dependency-free statistics used by the analysis and the reconciliation.

Everything here is deterministic: functions that resample take an explicit seed.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Hashable, Iterable, Sequence

Z95 = 1.959963984540054


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (the same rule as numpy's default, 'type 7')."""
    if not values:
        raise ValueError("quantile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    xs = sorted(values)
    h = (len(xs) - 1) * q
    lo = math.floor(h)
    hi = math.ceil(h)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def median(values: Sequence[float]) -> float:
    return quantile(values, 0.5)


def iqr(values: Sequence[float]) -> tuple[float, float]:
    return quantile(values, 0.25), quantile(values, 0.75)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of an empty sequence")
    return math.fsum(values) / len(values)


def ecdf(values: Iterable[float]) -> list[tuple[float, float]]:
    """Points (x, F(x)) of the empirical CDF, one per distinct value."""
    xs = sorted(values)
    n = len(xs)
    out: list[tuple[float, float]] = []
    for i, x in enumerate(xs, start=1):
        if out and out[-1][0] == x:
            out[-1] = (x, i / n)
        else:
            out.append((x, i / n))
    return out


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = median,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for stat(values)."""
    if not values:
        raise ValueError("bootstrap of an empty sequence")
    rng = random.Random(seed)
    n = len(values)
    reps = [stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot)]
    return quantile(reps, alpha / 2), quantile(reps, 1 - alpha / 2)


def cluster_bootstrap_ci(
    clusters: dict[str, Sequence[float]],
    stat: Callable[[Sequence[float]], float] = median,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap that resamples whole clusters (for example physical hosts).

    Jobs on one host are not independent, so intervals that resample jobs are too narrow.
    """
    keys = sorted(k for k, v in clusters.items() if v)
    if not keys:
        raise ValueError("no non-empty clusters")
    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        sample: list[float] = []
        for _ in keys:
            sample.extend(clusters[keys[rng.randrange(len(keys))]])
        reps.append(stat(sample))
    return quantile(reps, alpha / 2), quantile(reps, 1 - alpha / 2)


def ols(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    """Ordinary least squares y = intercept + slope * x. Returns (slope, intercept, r_squared)."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need two equal-length sequences with at least 2 points")
    mx, my = mean(xs), mean(ys)
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("all x values are equal")
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = math.fsum((y - my) ** 2 for y in ys)
    ss_res = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2


def ols_bootstrap_ci(
    xs: Sequence[float], ys: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Pairs bootstrap intervals for the OLS slope and intercept."""
    rng = random.Random(seed)
    n = len(xs)
    slopes, intercepts = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        bx = [xs[i] for i in idx]
        if len(set(bx)) < 2:
            continue
        s, c, _ = ols(bx, [ys[i] for i in idx])
        slopes.append(s)
        intercepts.append(c)
    if not slopes:
        raise ValueError("bootstrap produced no usable resamples")
    return {
        "slope": (quantile(slopes, alpha / 2), quantile(slopes, 1 - alpha / 2)),
        "intercept": (quantile(intercepts, alpha / 2), quantile(intercepts, 1 - alpha / 2)),
    }


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting. Raises on a singular system."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ZeroDivisionError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            if f:
                for c in range(col, n + 1):
                    a[r][c] -= f * a[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (a[r][n] - math.fsum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x


def nnls(a: Sequence[Sequence[float]], b: Sequence[float], max_iter: int = 500, tol: float = 1e-10) -> list[float]:
    """Non-negative least squares (Lawson-Hanson): minimise ||A x - b|| subject to x >= 0.

    Meant for small problems (a handful of columns), such as estimating billed seconds
    per start regime from hourly invoice buckets.
    """
    m = len(a)
    if m == 0 or m != len(b):
        raise ValueError("A must have one row per element of b")
    n = len(a[0])

    def residual(x: list[float]) -> list[float]:
        return [b[i] - math.fsum(a[i][j] * x[j] for j in range(n)) for i in range(m)]

    def gradient(r: list[float]) -> list[float]:
        return [math.fsum(a[i][j] * r[i] for i in range(m)) for j in range(n)]

    def least_squares(cols: list[int]) -> list[float]:
        ata = [[math.fsum(a[i][p] * a[i][q] for i in range(m)) for q in cols] for p in cols]
        atb = [math.fsum(a[i][p] * b[i] for i in range(m)) for p in cols]
        sol = _solve(ata, atb)
        z = [0.0] * n
        for k, j in enumerate(cols):
            z[j] = sol[k]
        return z

    x = [0.0] * n
    passive: list[int] = []
    w = gradient(residual(x))
    for _ in range(max_iter):
        active = [j for j in range(n) if j not in passive]
        if not active:
            break
        t = max(active, key=lambda j: w[j])
        if w[t] <= tol:
            break
        passive.append(t)
        for _ in range(max_iter):
            z = least_squares(sorted(passive))
            if all(z[j] > tol for j in passive):
                x = z
                break
            ratios = [x[j] / (x[j] - z[j]) for j in passive if z[j] <= tol and x[j] - z[j] != 0]
            alpha = min(ratios) if ratios else 0.0
            x = [x[j] + alpha * (z[j] - x[j]) for j in range(n)]
            passive = [j for j in passive if x[j] > tol]
            for j in range(n):
                if j not in passive:
                    x[j] = 0.0
        w = gradient(residual(x))
    return [max(0.0, v) for v in x]


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact test on [[a, b], [c, d]] for 'row 1 has the larger first-column share'.

    Returns P(X >= a) where X is hypergeometric with the table's margins.
    """
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")
    n_total = a + b + c + d
    col1 = a + c
    row1 = a + b
    denom = math.comb(n_total, row1)
    if denom == 0:
        return 1.0
    p = Fraction(0)
    for k in range(a, min(row1, col1) + 1):
        p += Fraction(math.comb(col1, k) * math.comb(n_total - col1, row1 - k), denom)
    return float(p)


@dataclass(frozen=True)
class PermutationResult:
    """The outcome of share_difference_permutation.

    `observed` is the statistic under the actual labels; `p_value` the share of the assignments
    evaluated whose statistic is at least the observed one (the observed assignment included);
    `assignments` the number of label assignments that keep every stratum's label counts;
    `evaluated` how many were evaluated: all of them when `exact`, else `draws` seeded draws.
    """

    observed: float
    p_value: float
    assignments: int
    evaluated: int
    exact: bool
    seed: int | None


def stratified_assignments(strata: Iterable[tuple[int, int]]) -> int:
    """How many ways to put the treated label on k of n units in every stratum, the product of
    comb(n, k): the size of the exact permutation distribution."""
    total = 1
    for n, k in strata:
        if not 0 <= k <= n:
            raise ValueError("need 0 <= k <= n in every stratum")
        total *= math.comb(n, k)
    return total


def share_difference_permutation(
    units: Sequence[tuple[Hashable, bool, int, int]],
    *,
    max_exact: int = 100_000,
    draws: int = 10_000,
    seed: int = 0,
) -> PermutationResult:
    """Permutation test of a pooled share difference, with the label shuffled within strata.

    Why it exists: C2's Fisher test treats starts as independent, but resumes may cluster by
    endpoint and host (PROTOCOL 8), so PROTOCOL 7 adds a sensitivity analysis over endpoints.
    Each unit is (stratum, treated, k, n): one endpoint, its model as the stratum, whether it
    ran with the treatment (FlashBoot on), and k successes among its n starts (n >= 1). The
    statistic is sum(k)/sum(n) over treated units minus the same over the others. Every
    assignment keeps each stratum's number of treated units, so a model's endpoints only trade
    labels among themselves. When the exact distribution has at most `max_exact` assignments,
    all are enumerated; otherwise `draws` assignments are drawn with random.Random(seed). The
    p-value is the share of evaluated assignments whose statistic is >= the observed one,
    compared exactly (the shares are rationals), so float noise never decides a tie.
    """
    if max_exact < 1 or draws < 1:
        raise ValueError("max_exact and draws must be at least 1")
    cleaned = [_permutation_unit(unit) for unit in units]
    if not any(on for _, on, _, _ in cleaned) or all(on for _, on, _, _ in cleaned):
        raise ValueError("need at least one treated and one untreated unit")
    keys = sorted({stratum for stratum, _, _, _ in cleaned}, key=repr)
    members = {key: [i for i, unit in enumerate(cleaned) if unit[0] == key] for key in keys}
    treated = {key: sum(1 for i in members[key] if cleaned[i][1]) for key in keys}
    ks = [unit[2] for unit in cleaned]
    ns = [unit[3] for unit in cleaned]
    observed = _share_difference({i for i, unit in enumerate(cleaned) if unit[1]}, ks, ns)
    total = stratified_assignments((len(members[key]), treated[key]) for key in keys)
    if total <= max_exact:
        choices = [itertools.combinations(members[key], treated[key]) for key in keys]
        assignments: Iterable[set[int]] = ({i for chosen in combo for i in chosen} for combo in itertools.product(*choices))
        exact, used_seed = True, None
    else:
        rng = random.Random(seed)
        assignments = ({i for key in keys for i in rng.sample(members[key], treated[key])} for _ in range(draws))
        exact, used_seed = False, seed
    evaluated = hits = 0
    for on in assignments:
        evaluated += 1
        if _share_difference(on, ks, ns) >= observed:
            hits += 1
    return PermutationResult(float(observed), hits / evaluated, total, evaluated, exact, used_seed)


def _permutation_unit(unit: tuple[Hashable, bool, int, int]) -> tuple[Hashable, bool, int, int]:
    stratum, on, k, n = unit
    if not isinstance(on, bool):
        raise TypeError("the treated flag must be a bool")
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise TypeError("k and n must be ints")
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need n >= 1 and 0 <= k <= n for every unit")
    return stratum, on, k, n


def _share_difference(on: set[int], ks: Sequence[int], ns: Sequence[int]) -> Fraction:
    k_on = sum(ks[i] for i in on)
    n_on = sum(ns[i] for i in on)
    k_off = sum(ks) - k_on
    n_off = sum(ns) - n_on
    return Fraction(k_on, n_on) - Fraction(k_off, n_off)
