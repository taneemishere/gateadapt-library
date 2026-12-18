"""Paired measurement + decision statistics.

The pairing is the point: every in-scope item produces a (base, mutated)
score pair from the same task, and the diff distribution, not the pass
rate, is what the test consumes. Binary scores decide by exact McNemar
(the two-sided sign test on discordant pairs); continuous scores use the
paired z-test, with the sign test as the small-count fallback.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

# below this many discordant pairs the paired z-test is anti-conservative
_MIN_DISCORDANT = 8


@dataclass
class PairedResult:
    n: int
    wins: int
    losses: int
    diff: float
    diff_se: float
    per_item: list[dict[str, Any]]
    # every score in {0, 1}: the panel is a 2x2 table and exact McNemar
    # (the sign test on discordant pairs) is the valid test at any size
    binary: bool = False

    @property
    def base_mean(self) -> float:
        if not self.per_item:
            return 0.0
        return sum(r["base"] for r in self.per_item) / len(self.per_item)

    @property
    def robust_se(self) -> float:
        """The diff se, floored by a smoothed estimate that adds one
        pseudo-pair on each side. A panel with no discordant pairs reports
        se 0, which would read as certainty; the floor keeps comparisons
        and intervals honest there. Scores live in [0, 1], so |diff| <= 1
        per item and the floor is never loose by more than that bound."""
        if self.n == 0:
            return float("inf")
        m = self.n + 2
        disc = self.wins + self.losses + 2
        var = disc / m - ((self.wins - self.losses) / m) ** 2
        return max(self.diff_se, math.sqrt(max(var, 0.0) / m))

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        """Two-sided interval on the paired diff at `level`, clipped to the
        [-1, 1] range a [0, 1] score allows. At level = 1 - alpha the
        interval excludes 0 exactly when the deciding test rejects at
        alpha, because it is built from the statistic that decides:

        - sign-test decisions (binary panels always, anything below
          _MIN_DISCORDANT discordant pairs): the endpoint facing 0 comes
          from the exact Clopper-Pearson interval on the discordant split,
          the interval the sign test inverts. That inversion is conditional
          on the discordant count, which pins its far endpoint to the
          observed diff, so the far side takes the wider of it and the
          normal interval on robust_se. With no discordant pairs the rule
          of three bounds the discordance rate.
        - z-test decisions: the plain normal interval on diff_se, the same
          standard error the test consumes, so it is the test's inversion
          by construction.
        """
        if self.n == 0:
            return (-1.0, 1.0)
        z = NormalDist().inv_cdf(0.5 + level / 2)
        if not self.decides_by_sign_test:
            half = z * self.diff_se
            return (max(-1.0, self.diff - half), min(1.0, self.diff + half))
        half = z * self.robust_se
        n_lo, n_hi = self.diff - half, self.diff + half
        d = self.wins + self.losses
        if d == 0:
            b = min(1.0, 3.0 / self.n)
            return (max(-b, n_lo, -1.0), min(b, n_hi, 1.0))
        cp_lo, cp_hi = clopper_pearson(self.wins, d, level)
        # the inversion is on the +-1 sign scale, so rescale it by the mean
        # magnitude of the discordant diffs. Binary panels measure exactly
        # +-1 and are unaffected; continuous ones put the endpoints on the
        # scale the panel actually measured, otherwise the interval can sit
        # further from 0 than the observed diff itself. Scaling by a
        # positive constant never moves an endpoint across 0, so the
        # inversion agreement is exact either way.
        mags = [abs(r["diff"]) for r in self.per_item if r["diff"] != 0]
        # a hand-built result may carry no rows; the +-1 scale is the fallback
        mag = sum(mags) / len(mags) if mags else 1.0
        e_lo = d / self.n * mag * (2 * cp_lo - 1)
        e_hi = d / self.n * mag * (2 * cp_hi - 1)
        # the inversion faces the win/loss majority, the direction the sign
        # test itself reads. On binary panels that is always the sign of the
        # mean diff too; on continuous ones they can diverge (a few big wins
        # against many small losses), and the test's direction is the honest
        # one because the sign statistic is what decided
        if self.wins > self.losses:
            n_lo, n_hi = e_lo, max(e_hi, n_hi)
        elif self.losses > self.wins:
            n_lo, n_hi = min(e_lo, n_lo), e_hi
        else:
            n_lo, n_hi = min(e_lo, n_lo), max(e_hi, n_hi)
        lo, hi = max(-1.0, n_lo), min(1.0, n_hi)
        # a confidence interval that excludes its own point estimate is
        # nonsense under any reading, so the observed diff is always inside.
        # This never weakens the inversion agreement: every rejecting panel
        # is binary or all-same-sign, where the diff is inside already, so
        # the clamp only widens non-rejecting intervals
        return min(lo, self.diff), max(hi, self.diff)

    def non_inferiority_ci(self, level: float = 0.95) -> tuple[float, float]:
        """Two-sided interval at `level` whose endpoints invert
        `non_inferiority_p` and `inferiority_p` at one-sided alpha/2 = (1 - level) / 2:
        `lo > -margin` holds iff `non_inferiority_p(self, margin) < (1 - level) / 2`,
        and `hi < -margin` holds iff `inferiority_p(self, margin) < (1 - level) / 2`.

        Binary panels use the exact Clopper-Pearson bound when one discordant
        side is empty and a Student-t/boundary-guarded Tango (1998) score
        interval otherwise; continuous bounded panels (diffs in [-1, 1]) use
        Maurer-Pontil (2009) empirical Bernstein for non-asymptotic coverage."""
        if self.n == 0:
            return (-1.0, 1.0)
        if self.binary:
            lo = _binary_ni_lower(self.wins, self.losses, self.n, level)
            hi = -_binary_ni_lower(self.losses, self.wins, self.n, level)
            return min(lo, self.diff), max(hi, self.diff)
        if self.n == 1:
            return (-1.0, 1.0)
        delta = (1.0 - level) / 2.0
        hw = _eb_half_width(self.diff_se, self.n, delta)
        lo = max(-1.0, self.diff - hw)
        hi = min(1.0, self.diff + hw)
        return min(lo, self.diff), max(hi, self.diff)

    @property
    def decides_by_sign_test(self) -> bool:
        """Whether `p` is the exact sign test: always for binary scores
        (the z-test drifts above nominal on discrete diffs, ~6% at a 5%
        alpha on 100 items), otherwise below _MIN_DISCORDANT discordant
        pairs or on a degenerate diff distribution."""
        discordant = self.wins + self.losses
        return (
            self.binary
            or self.diff_se <= 0
            or math.isinf(self.diff_se)
            or discordant < _MIN_DISCORDANT
        )

    @property
    def p(self) -> float:
        """Two-sided normal p on the paired diff. With fewer than
        _MIN_DISCORDANT discordant pairs the z tail reads anti-
        conservative (a handful of wins or losses looks like a tight se),
        so the exact sign test, the McNemar statistic, is the bound. The
        same fallback covers a degenerate diff distribution."""
        if self.decides_by_sign_test:
            return sign_test_p(self.wins, self.losses)
        z = abs(self.diff) / self.diff_se
        return math.erfc(z / math.sqrt(2))


def eval_pair(
    items: list[Any],
    outcome: Callable[[Any, Any], tuple[float, float]],
) -> PairedResult:
    """Pair base vs mutated on the same items. `outcome(item)` returns
    (base_score, mutated_score); the caller chooses the shared draw slot."""
    rows = []
    wins = losses = 0
    for it in items:
        base, mut = outcome(it)
        d = mut - base
        if d > 0:
            wins += 1
        elif d < 0:
            losses += 1
        rows.append({"id": getattr(it, "id", str(it)), "base": base, "mut": mut, "diff": d})
    n = len(rows)
    if not n:
        return PairedResult(0, 0, 0, 0.0, 0.0, [])
    diff = sum(r["diff"] for r in rows) / n
    diffs = [r["diff"] for r in rows]
    se = 0.0
    if n > 1:
        mu = diff
        var = sum((d - mu) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    binary = all(r["base"] in (0.0, 1.0) and r["mut"] in (0.0, 1.0) for r in rows)
    return PairedResult(n, wins, losses, diff, se, rows, binary)


@dataclass
class ConditionalResult:
    """4-arm interaction estimate between artifact x and partner y.

    Per item, one draw slot drives all four arms, base (committed minus the
    pair), partner alone, x alone, joint, so the only thing that varies is
    which configs the draw sees:

        gain_i = (joint - x_solo) - (partner - base)

    The partner's own marginal is subtracted: without that term a strong
    partner would read as interaction. `solo_diff`/`joint_diff` are x's
    marginal without / with the partner (both vs the pair-free baseline).

    `expected` is the naive additive expectation base + x_marginal +
    y_marginal, `joint_mean` the realized joint. `shortfall` is the gap
    between the joint and the expectation the score ceiling permits. A
    saturated pair lands on the cap and shows ~0; real cancellation stays
    below it. Mere subadditivity, which every bounded score shows once
    arms saturate, is not itself a conflict."""
    n: int
    solo_diff: float
    joint_diff: float
    gain: float
    gain_se: float
    pos: int = 0
    neg: int = 0
    joint_mean: float = 0.0
    expected: float = 0.0

    @property
    def shortfall(self) -> float:
        return min(1.0, self.expected) - self.joint_mean


def eval_conditional(
    items: list[Any],
    quad: Callable[[Any], tuple[float, float, float, float]],
) -> ConditionalResult:
    """Paired 4-arm conditional estimate. `quad(item)` returns
    (base, partner_only, x_solo, joint) at the caller-chosen shared slot."""
    gains = []
    pos = neg = 0
    solo_sum = joint_sum = 0.0
    partner_sum = joint_raw = 0.0
    for it in items:
        b, partner, solo, joint = quad(it)
        g = (joint - solo) - (partner - b)
        gains.append(g)
        if g > 0:
            pos += 1
        elif g < 0:
            neg += 1
        solo_sum += solo - b
        joint_sum += joint - b
        partner_sum += partner
        joint_raw += joint
    n = len(gains)
    if n == 0:
        return ConditionalResult(0, 0.0, 0.0, 0.0, math.inf)
    mean = sum(gains) / n
    se = 0.0
    if n > 1:
        var = sum((g - mean) ** 2 for g in gains) / (n - 1)
        se = math.sqrt(var / n)
    return ConditionalResult(
        n, solo_sum / n, joint_sum / n, mean, se, pos, neg,
        joint_raw / n, (solo_sum + partner_sum) / n,
    )


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test over discordant pairs; 1.0 when there are none."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def sign_needed(wins: int, losses: int, alpha: float = 0.05) -> int:
    """Smallest number of additional decisive pairs for the exact sign test
    to pass at two-sided `alpha`, assuming the new items all land on the
    observed majority side. 0 when the current count already decides."""
    if not 0 < alpha < 1:
        return 0
    hi, lo = max(wins, losses), min(wins, losses)
    k = 0
    while sign_test_p(hi + k, lo) >= alpha:
        k += 1
    return k


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), summed in log space."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        )
    return min(1.0, total)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided binomial interval for k successes in n trials."""
    a = (1 - level) / 2

    def solve(f) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda q: _binom_tail_ge(k, n, q) >= a)
    upper = 1.0 if k == n else solve(lambda q: 1 - _binom_tail_ge(k + 1, n, q) <= a)
    return lower, upper


def below_target_p(measure: PairedResult, target: float) -> float:
    """One-sided p for H0 `true diff >= target` against `true diff < target`.
    Small means the measurement sits credibly below the target."""
    if measure.n == 0:
        return 1.0
    z = (target - measure.diff) / measure.robust_se
    return 1 - NormalDist().cdf(z)


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t_val: float, df: int) -> float:
    """One-sided upper tail P(T >= t_val) for Student-t with `df` degrees of freedom."""
    if df <= 0:
        return 1.0
    if t_val == 0.0:
        return 0.5
    x = df / (df + t_val * t_val)
    half_two_tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    return half_two_tail if t_val > 0 else 1.0 - half_two_tail


def _t_inv(prob: float, df: int) -> float:
    """Inverse CDF of Student-t(df) for prob in (0.5, 1.0)."""
    lo, hi = 0.0, 1.0
    while 1.0 - _t_sf(hi, df) < prob:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 1.0 - _t_sf(mid, df) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _tango_z(wins: int, losses: int, n: int, theta: float) -> float:
    """Tango (1998) constrained-null paired risk-difference score statistic for
    H0: p_win - p_loss <= theta vs H1: p_win - p_loss > theta, with a full-unit
    continuity correction (wins - losses steps by 2 when ties == 0)."""
    if theta >= 0.0:
        a = 2.0 * n
        b = 2.0 * (n - wins) * theta - (wins + losses) * (1.0 - theta)
        c = -losses * theta * (1.0 - theta)
        disc = max(0.0, b * b - 4.0 * a * c)
        q = max(0.0, min((1.0 - theta) / 2.0, (-b + math.sqrt(disc)) / (2.0 * a)))
        var_i = 2.0 * q + theta * (1.0 - theta)
    else:
        d = -theta
        a = 2.0 * n
        b = 2.0 * (n - losses) * d - (wins + losses) * (1.0 - d)
        c = -wins * d * (1.0 - d)
        disc = max(0.0, b * b - 4.0 * a * c)
        u = max(0.0, min((1.0 - d) / 2.0, (-b + math.sqrt(disc)) / (2.0 * a)))
        var_i = 2.0 * u + d * (1.0 - d)
    if var_i <= 0.0:
        return 0.0
    cc = 1.0 + 0.5 * abs(theta)
    return ((wins - losses) - n * theta - cc) / math.sqrt(n * var_i)


def _binary_ni_p(wins: int, losses: int, n: int, theta: float) -> float:
    """One-sided p for H0: p_win - p_loss <= theta vs H1: p_win - p_loss > theta."""
    if theta <= -1.0:
        return 0.0
    if theta >= 1.0:
        return 1.0
    if wins == 0 and theta < 0.0:
        return max(0.0, 1.0 - _binom_tail_ge(losses + 1, n, -theta))
    if wins == 0 or n <= 1:
        return 1.0
    p_tango = _t_sf(_tango_z(wins, losses, n, theta), n - 1)
    # Exact boundary guard when ties == 0 (wins + losses == n):
    # W ~ Bin(n, (1 + theta) / 2).
    if wins + losses == n:
        return max(p_tango, _binom_tail_ge(wins, n, 0.5 * (1.0 + theta)))
    return p_tango


def _binary_ni_lower(wins: int, losses: int, n: int, level: float) -> float:
    """Exact inversion of `_binary_ni_p`: largest theta in [-1, 1] such that
    `_binary_ni_p(wins, losses, n, theta) < (1 - level) / 2`."""
    if wins == 0:
        return max(-1.0, -clopper_pearson(losses, n, level)[1])
    delta = (1.0 - level) / 2.0
    if _binary_ni_p(wins, losses, n, -1.0 + 1e-12) >= delta:
        return -1.0
    lo, hi = -1.0 + 1e-12, (wins - losses) / n
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binary_ni_p(wins, losses, n, mid) < delta:
            lo = mid
        else:
            hi = mid
    return lo


def _eb_half_width(diff_se: float, n: int, delta: float) -> float:
    """Maurer-Pontil (2009) empirical Bernstein one-sided half-width at tail
    probability `delta` for paired differences bounded in [-1, 1]."""
    if n <= 1 or delta <= 0.0 or delta >= 1.0:
        return 2.0
    u = math.log(2.0 / delta)
    return diff_se * math.sqrt(2.0 * u) + (14.0 / 3.0) * u / (n - 1)


def _eb_p(diff_se: float, n: int, gap: float) -> float:
    """Exact inversion of `_eb_half_width`: smallest `delta` in (0, 1] with
    `_eb_half_width(diff_se, n, delta) <= gap`."""
    if n <= 1 or gap <= 0.0:
        return 1.0
    a = 14.0 / (3.0 * (n - 1))
    b = diff_se * math.sqrt(2.0)
    t = (-b + math.sqrt(b * b + 4.0 * a * gap)) / (2.0 * a)
    return min(1.0, 2.0 * math.exp(-t * t))


def non_inferiority_p(measure: PairedResult, margin: float) -> float:
    """One-sided p for H0 `true diff <= -margin` against `true diff > -margin`.
    Small (< alpha / 2) certifies non-inferiority at two-sided level 1 - alpha
    and matches `measure.non_inferiority_ci(1 - alpha)[0] > -margin` exactly."""
    if measure.n == 0 or margin <= 0:
        return 1.0
    if margin >= 1.0:
        return 0.0
    if measure.binary:
        return _binary_ni_p(measure.wins, measure.losses, measure.n, -margin)
    if measure.n == 1:
        return 1.0
    return _eb_p(measure.diff_se, measure.n, measure.diff + margin)


def inferiority_p(measure: PairedResult, margin: float) -> float:
    """One-sided p for H0 `true diff >= -margin` against `true diff < -margin`.
    Small (< alpha / 2) certifies regression beyond `-margin` at two-sided
    level 1 - alpha and matches `measure.non_inferiority_ci(1 - alpha)[1] < -margin`
    exactly."""
    if measure.n == 0 or margin <= 0:
        return 1.0
    if margin >= 1.0:
        return 1.0
    if measure.binary:
        return _binary_ni_p(measure.losses, measure.wins, measure.n, margin)
    if measure.n == 1:
        return 1.0
    return _eb_p(measure.diff_se, measure.n, -margin - measure.diff)


def non_inferiority_needed(
    measure: PairedResult,
    margin: float,
    alpha: float = 0.05,
) -> int:
    """Additional in-scope items needed to certify non-inferiority at `margin`
    and two-sided look `alpha` (one-sided alpha / 2), assuming the observed
    diff holds. Returns 0 when already certified."""
    if margin <= 0 or not 0 < alpha < 1:
        return 0
    if measure.n > 0 and non_inferiority_p(measure, margin) < alpha / 2:
        return 0
    if measure.binary and measure.wins == 0 and measure.losses == 0:
        # Exact zero-loss threshold: (1 - margin)^N < alpha / 2
        total = math.ceil(math.log(alpha / 2) / math.log1p(-margin))
        return max(total - measure.n, 1)
    # Observed margin headroom: if diff is positive, headroom > margin; if diff
    # is already below -margin, estimate for a zero-diff panel at `margin`.
    headroom = measure.diff + margin if measure.diff > -margin else margin
    if measure.n > 1 and measure.diff_se > 0:
        z = NormalDist().inv_cdf(1 - alpha / 2)
        var = (measure.diff_se**2) * measure.n
        total = math.ceil((z**2 * var) / (headroom**2))
        return max(total - measure.n, 1)
    total = tasks_needed(effect=headroom, base=max(measure.base_mean, 0.05), alpha=alpha)
    return max(total - measure.n, 1)


def gap_p(a: PairedResult, b: PairedResult) -> float:
    """One-sided p that `a`'s effect exceeds `b`'s (independent panels).
    Small means the two regions really differ, not just by noise."""
    if a.n == 0 or b.n == 0:
        return 1.0
    se = math.sqrt(a.robust_se**2 + b.robust_se**2)
    return 1 - NormalDist().cdf((a.diff - b.diff) / se)


def fisher_p(p1: float, p2: float) -> float:
    """Fisher's method for combining two independent p-values."""
    stat = -2 * (math.log(max(p1, 1e-12)) + math.log(max(p2, 1e-12)))
    z = stat / 2.0
    return math.exp(-z) * (1 + z)


def tasks_needed(
    effect: float,
    base: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
    stat: str = "z",
) -> int:
    """Paired-item count needed to resolve an effect of size `effect` on a
    Bernoulli outcome around base rate `base`, at two-sided alpha, with the
    given power. `stat='z'` mirrors the gate's paired z-test; 'sign' uses the
    McNemar discordant-pair approximation."""
    effect = abs(effect)
    if effect <= 0:
        return 0
    p_b = min(max(base, 0.0), 1.0)
    p_m = min(max(p_b + effect, 0.0), 1.0)
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    if stat == "sign":
        p10 = (1 - p_b) * p_m
        p01 = p_b * (1 - p_m)
        num = (za + zb) ** 2 * (p10 + p01)
        den = (p10 - p01) ** 2
        return math.ceil(num / den) if den > 0 else 0
    var = p_b * (1 - p_b) + p_m * (1 - p_m)
    if var <= 0:
        return 0
    return math.ceil(((za + zb) ** 2 * var) / (effect**2))
