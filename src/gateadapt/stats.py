"""Paired measurement + decision statistics.

The pairing is the point: every in-scope item produces a (base, mutated)
score pair from the same task, and the diff distribution, not the pass
rate, is what the test consumes. Binary scores decide by exact McNemar
(the two-sided sign test on discordant pairs); continuous and multi-trial
scores use the sign-flip permutation test (exact under per-task arm
exchangeability for <= 20 non-zero diffs, Phipson-Smyth Monte Carlo above
that), with the sign test as the fallback when per-item rows are absent.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any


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
    # True when any task has > 1 paired trial: the task remains the paired unit
    # and superiority uses an exact sign-flip permutation test on per-task mean diffs
    clustered: bool = False
    # Informational multi-trial summary (trials per task, unbiased pass@k / pass^k);
    # never used in verdict decisions.
    trials_info: dict[str, Any] | None = None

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

        - sign-test decisions (binary panels, or hand-built continuous
          results without per-item rows): the endpoint facing 0 comes
          from the exact Clopper-Pearson interval on the discordant split,
          the interval the sign test inverts. That inversion is conditional
          on the discordant count, which pins its far endpoint to the
          observed diff, so the far side takes the wider of it and the
          normal interval on robust_se. With no discordant pairs the rule
          of three bounds the discordance rate.
        - sign-flip permutation decisions (continuous and multi-trial
          panels carrying per-item diffs): the level-matched inversion of
          `sign_flip_p` (exact under per-task arm exchangeability for
          <= 20 non-zero diffs, deterministic Phipson-Smyth Monte Carlo
          above that), pinned at 0 to agree with `p < 1 - level`.
        """
        if self.n == 0:
            return (-1.0, 1.0)
        if self.decides_by_sign_flip:
            diffs = [r["diff"] for r in self.per_item]
            lo, hi = sign_flip_ci(diffs, level=level)
            return min(lo, self.diff), max(hi, self.diff)
        z = NormalDist().inv_cdf(0.5 + level / 2)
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

        Binary panels with per-item rows use the exact Clopper-Pearson bound when
        one discordant side is empty and the exact Waudby-Smith & Ramdas (2024)
        diversified betting martingale on {-1, 0, +1} (in canonical hashed
        task-ID order) when mixed; aggregate-only binary counts without per-item
        rows fall back to the Student-t/boundary-guarded Tango (1998) score
        interval. Continuous bounded panels (diffs in [-1, 1]) use diversified
        betting (falling back to Maurer-Pontil empirical Bernstein only without
        per-item scores)."""
        if self.n == 0:
            return (-1.0, 1.0)
        delta = (1.0 - level) / 2.0
        if self.binary:
            if len(self.per_item) == self.n:
                diffs = _ordered_betting_diffs(self)
                lo = (
                    max(-1.0, -clopper_pearson(self.losses, self.n, level)[1])
                    if self.wins == 0
                    else _betting_ni_lower_diff(diffs, delta)
                )
                hi = (
                    min(1.0, clopper_pearson(self.wins, self.n, level)[1])
                    if self.losses == 0
                    else -_betting_ni_lower_diff([-d for d in diffs], delta)
                )
                return min(lo, self.diff), max(hi, self.diff)
            lo = _binary_ni_lower(self.wins, self.losses, self.n, level)
            hi = -_binary_ni_lower(self.losses, self.wins, self.n, level)
            return min(lo, self.diff), max(hi, self.diff)
        if self.n == 1 and len(self.per_item) != self.n:
            return (-1.0, 1.0)
        if len(self.per_item) == self.n:
            diffs = _ordered_betting_diffs(self)
            lo, hi = _betting_ni_ci(diffs, delta)
            return min(lo, self.diff), max(hi, self.diff)
        hw = _eb_half_width(self.diff_se, self.n, delta)
        lo = max(-1.0, self.diff - hw)
        hi = min(1.0, self.diff + hw)
        return min(lo, self.diff), max(hi, self.diff)

    @property
    def decides_by_sign_flip(self) -> bool:
        """Whether `p` and `ci` use the finite-sample sign-flip permutation
        test (exact under the null that both arms are exchangeable per task):
        true for multi-trial clustered panels and non-binary continuous panels
        that carry per-item diffs."""
        if self.n == 0 or self.binary:
            return False
        if self.clustered:
            return True
        return len(self.per_item) == self.n

    @property
    def decides_by_sign_test(self) -> bool:
        """Whether `p` is the exact McNemar sign test: always for binary
        panels, and as the finite-sample fallback for hand-built non-binary
        results without per-item rows."""
        return not self.decides_by_sign_flip

    @property
    def p(self) -> float:
        """Two-sided p on the paired diff. Non-binary continuous and multi-trial
        clustered panels use the sign-flip permutation test on per-task diffs
        (exact under per-task arm exchangeability for <= 20 non-zero diffs,
        deterministic Phipson-Smyth Monte Carlo above that); binary panels (and
        hand-built results without per-item rows) use the exact McNemar sign
        test."""
        if self.decides_by_sign_flip:
            return sign_flip_p([r["diff"] for r in self.per_item])
        return sign_test_p(self.wins, self.losses)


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


_SIGN_FLIP_EXACT_MAX = 20
_SIGN_FLIP_MC_SAMPLES = 10_000


def _signed_sums(vals: Sequence[float]) -> list[float]:
    sums = [0.0]
    for v in vals:
        sums = [s + v for s in sums] + [s - v for s in sums]
    return sums


def _sign_flip_seed(mags: Sequence[float]) -> int:
    # Seed deterministically from the sorted ancillary magnitude multiset so the
    # resampling distribution is 100% invariant to task order and overall sign.
    key = ",".join(f"{x:.12g}" for x in mags)
    return int.from_bytes(
        hashlib.sha256(f"gateadapt-sign-flip-{len(mags)}-{key}".encode()).digest()[:8],
        "big",
    )


def _sign_flip_one_sided_p(
    diffs: Sequence[float],
    *,
    mc_signs: list[list[int]] | None = None,
) -> float:
    """One-sided upper tail P(sum(s_i * d_i) >= sum(d_i)) under uniform random
    sign flips s_i in {-1, +1}. Exact via meet-in-the-middle for <= 20 non-zero
    diffs; order-invariant Phipson-Smyth Monte Carlo for larger panels."""
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = sum(nz)
    if m <= _SIGN_FLIP_EXACT_MAX:
        half = m // 2
        left = _signed_sums(nz[:half])
        right = sorted(_signed_sums(nz[half:]))
        n_r = len(right)
        ge = sum(n_r - bisect.bisect_left(right, obs - 1e-12 - s_l) for s_l in left)
        return ge / (1 << m)
    if mc_signs is None:
        mags = sorted(abs(d) for d in nz)
        total_mag = sum(mags)
        rng = random.Random(_sign_flip_seed(mags))
        ge = 0
        # sum(s_i * mag_i) = total_mag - 2 * sum_{s_i = -1} mag_i >= obs
        thresh = 0.5 * (total_mag - obs) + 1e-12
        for _ in range(_SIGN_FLIP_MC_SAMPLES):
            bits = rng.getrandbits(m)
            s_neg = 0.0
            for i, d in enumerate(mags):
                if not ((bits >> i) & 1):
                    s_neg += d
            if s_neg <= thresh:
                ge += 1
        return (ge + 1) / (_SIGN_FLIP_MC_SAMPLES + 1)
    # When mc_signs is provided, rows correspond to all len(diffs) items
    obs_all = sum(diffs)
    ge = 0
    for signs in mc_signs:
        s = sum(sg * d for sg, d in zip(signs, diffs, strict=True))
        if s >= obs_all - 1e-12:
            ge += 1
    return (ge + 1) / (len(mc_signs) + 1)


_BYTE_POS: tuple[tuple[int, ...], ...] = tuple(
    tuple((b >> i) & 1 for i in range(8)) for b in range(256)
)
_BYTE_NEG: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 - ((b >> i) & 1) for i in range(8)) for b in range(256)
)
_BYTE_POP: tuple[int, ...] = tuple(b.bit_count() for b in range(256))
_SIGN_FLIP_BC_H = 200
_SIGN_FLIP_CI_MIN_MC = 2_000


def _build_signed_chunks(mags: Sequence[float]) -> list[tuple[float, ...]]:
    """Precompute exact 8-element signed-sum lookup tables (bit=1 -> +v, bit=0 -> -v)."""
    chunks: list[tuple[float, ...]] = []
    n = len(mags)
    for i in range(0, n, 8):
        c = mags[i : i + 8]
        tbl = [0.0] * (1 << len(c))
        tbl[0] = -math.fsum(c)
        for k, v in enumerate(c):
            bit = 1 << k
            dv = 2.0 * v
            for m in range(bit):
                tbl[m | bit] = tbl[m] + dv
        chunks.append(tuple(tbl))
    return chunks


def _build_subset_chunks(arr: Sequence[float]) -> list[tuple[float, ...]]:
    """Precompute 8-element subset-sum lookup tables (bit=0 -> +v, matching neg_sel)."""
    chunks: list[tuple[float, ...]] = []
    n = len(arr)
    for i in range(0, n, 8):
        c = arr[i : i + 8]
        tbl = [0.0] * (1 << len(c))
        for k, v in enumerate(c):
            bit = 1 << k
            for m in range(bit):
                tbl[m | bit] = tbl[m] + v
        chunks.append(tuple(tbl))
    return chunks


def sign_flip_p(diffs: Sequence[float]) -> float:
    """Two-sided sign-flip permutation p-value on per-task diffs (exact under
    the null that both arms are exchangeable per task). Exact via meet-in-the-
    middle for <= 20 non-zero diffs; order-invariant Besag-Clifford (1991)
    sequential Monte Carlo (h=200, max B=10,000) on canonicalized magnitudes
    above 20, with exact Shewchuk math.fsum tie-breaking."""
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    obs = math.fsum(nz)
    if abs(obs) <= 1e-12:
        return 1.0
    m = len(nz)
    if m <= _SIGN_FLIP_EXACT_MAX:
        tail = _sign_flip_one_sided_p(nz if obs > 0 else [-d for d in nz])
        return min(1.0, 2.0 * tail)
    mags = sorted(abs(d) for d in nz)
    neg_mags = [-d for d in mags]
    obs_abs = abs(obs)
    total_mag = math.fsum(mags)
    tie_tol = math.ulp(obs_abs)
    n_bytes = (m + 7) // 8
    n_full = m // 8
    rem = m % 8
    chunks = _build_signed_chunks(mags)
    full_chunks = chunks[:n_full]
    rem_chunk = chunks[n_full] if rem else None
    rem_mask = (1 << rem) - 1
    fast_tol = max(1e-11 * total_mag, 16.0 * n_bytes * math.ulp(total_mag))

    rng = random.Random(_sign_flip_seed(mags))
    randbytes = rng.randbytes
    fsum = math.fsum
    compress = itertools.compress
    chain = itertools.chain
    from_iterable = chain.from_iterable
    pos_get = _BYTE_POS.__getitem__
    neg_get = _BYTE_NEG.__getitem__

    ge = 0
    for step in range(1, _SIGN_FLIP_MC_SAMPLES + 1):
        rb = randbytes(n_bytes)
        s = sum(tbl[b] for tbl, b in zip(full_chunks, rb, strict=False))
        if rem_chunk is not None:
            s += rem_chunk[rb[n_full] & rem_mask]
        sa = abs(s)
        if sa > obs_abs + fast_tol:
            ge += 1
        elif sa >= obs_abs - fast_tol:
            exact_s = abs(
                fsum(
                    chain(
                        compress(mags, from_iterable(map(pos_get, rb))),
                        compress(neg_mags, from_iterable(map(neg_get, rb))),
                    )
                )
            )
            if exact_s >= obs_abs - tie_tol:
                ge += 1
        if ge >= _SIGN_FLIP_BC_H:
            return _SIGN_FLIP_BC_H / step
    return (ge + 1) / (_SIGN_FLIP_MC_SAMPLES + 1)


def sign_flip_ci(diffs: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    """Two-sided confidence interval inverting `sign_flip_p` at `level`:
    `lo > 0` iff `sign_flip_p(diffs) < 1 - level` and `mean(diffs) > 0`,
    `hi < 0` iff `sign_flip_p(diffs) < 1 - level` and `mean(diffs) < 0`.

    Uses exact tail inversion for `n <= 20` and order-invariant, arm-mirroring
    8-bit-chunked algebraic subset-mean Monte Carlo inversion above 20
    (scaling draws from 2,000 at standard levels up to 10,000 for strict
    SAFFRON look alphas)."""
    n = len(diffs)
    if n == 0:
        return (-1.0, 1.0)
    sorted_diffs = sorted(float(d) for d in diffs)
    mean_d = math.fsum(sorted_diffs) / n
    alpha = 1.0 - level
    alpha_half = alpha / 2.0
    if n <= _SIGN_FLIP_EXACT_MAX:
        def _p_lower(theta: float) -> float:
            if abs(theta) <= 1e-15:
                nz = [d for d in sorted_diffs if abs(d) > 1e-12]
                return _sign_flip_one_sided_p(nz) if nz else 1.0
            return _sign_flip_one_sided_p([d - theta for d in sorted_diffs])

        def _p_upper(theta: float) -> float:
            if abs(theta) <= 1e-15:
                nz = [-d for d in sorted_diffs if abs(d) > 1e-12]
                return _sign_flip_one_sided_p(nz) if nz else 1.0
            return _sign_flip_one_sided_p([theta - d for d in sorted_diffs])

        # Lower bound: largest theta in [-1, mean_d] with _p_lower(theta) < alpha_half
        if _p_lower(-1.0) >= alpha_half:
            lo = -1.0
        else:
            a, b = -1.0, mean_d
            for _ in range(22):
                mid = 0.5 * (a + b)
                if _p_lower(mid) < alpha_half:
                    a = mid
                else:
                    b = mid
            lo = a

        # Upper bound: smallest theta in [mean_d, 1] with _p_upper(theta) < alpha_half
        if _p_upper(1.0) >= alpha_half:
            hi = 1.0
        else:
            a, b = mean_d, 1.0
            for _ in range(22):
                mid = 0.5 * (a + b)
                if _p_upper(mid) < alpha_half:
                    b = mid
                else:
                    a = mid
            hi = b
    else:
        # Order-invariant, sign-mirroring algebraic inversion of the Monte Carlo
        # sign-flip test: compute valid independent-mask CIs on both sorted_diffs
        # and reversed(sorted_diffs), then take their union envelope so mirroring
        # never narrows coverage below nominal.
        mags = sorted(abs(d) for d in sorted_diffs if abs(d) > 1e-12)
        seed = _sign_flip_seed(mags)
        n_mc = min(
            _SIGN_FLIP_MC_SAMPLES,
            max(_SIGN_FLIP_CI_MIN_MC, math.ceil(100.0 / max(alpha, 1e-12))),
        )
        n_bytes = (n + 7) // 8
        n_full = n // 8
        rem = n % 8
        rem_mask = (1 << rem) - 1
        pop_get = _BYTE_POP.__getitem__
        rev_diffs = list(reversed(sorted_diffs))
        max_ge = math.ceil(alpha_half * (n_mc + 1) - 1e-12) - 2

        def _dir_bounds(arr: Sequence[float]) -> tuple[float, float]:
            chunks = _build_subset_chunks(arr)
            full_chunks = chunks[:n_full]
            rem_chunk = chunks[n_full] if rem else None
            rng = random.Random(seed)
            randbytes = rng.randbytes
            subs: list[float] = []
            append = subs.append
            n_zero_cnt = 0
            for _ in range(n_mc):
                rb = randbytes(n_bytes)
                if rem:
                    k = sum(map(pop_get, rb[:-1])) + _BYTE_POP[rb[-1] & rem_mask]
                else:
                    k = sum(map(pop_get, rb))
                if k == 0:
                    n_zero_cnt += 1
                else:
                    s = sum(tbl[b] for tbl, b in zip(full_chunks, rb, strict=False))
                    if rem_chunk is not None:
                        s += rem_chunk[rb[n_full] & rem_mask]
                    append(s / k)
            subs.sort()
            allow = max_ge - n_zero_cnt
            if allow < 0:
                return -1.0, 1.0
            if allow >= len(subs):
                return mean_d, mean_d
            return subs[allow], subs[len(subs) - 1 - allow]

        lo_f, hi_f = _dir_bounds(sorted_diffs)
        lo_r, hi_r = _dir_bounds(rev_diffs)
        lo, hi = min(lo_f, lo_r), max(hi_f, hi_r)

    # Pin sign agreement at 0 so Monte Carlo variance never disagrees with sign_flip_p
    p0 = sign_flip_p(diffs)
    if p0 >= 1.0 - level:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    elif mean_d > 0:
        lo = max(lo, 1e-9)
    elif mean_d < 0:
        hi = min(hi, -1e-9)
    return max(-1.0, min(lo, mean_d)), min(1.0, max(hi, mean_d))


def pass_at_k(trials_per_task: Sequence[Sequence[float]], k: int) -> tuple[float | None, int]:
    """Unbiased Chen et al. (2021) pass@k estimator averaged over tasks that
    have at least `k` binary ({0, 1}) trials. Returns (estimate_or_None, eligible_tasks)."""
    if k < 1:
        return None, 0
    vals: list[float] = []
    for scores in trials_per_task:
        n = len(scores)
        if n < k or not all(s in (0.0, 1.0) for s in scores):
            continue
        c = sum(1 for s in scores if s == 1.0)
        vals.append(1.0 - math.comb(n - c, k) / math.comb(n, k))
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def pass_power_k(trials_per_task: Sequence[Sequence[float]], k: int) -> tuple[float | None, int]:
    """Unbiased pass^k (all k trials pass) estimator averaged over tasks that
    have at least `k` binary ({0, 1}) trials. Returns (estimate_or_None, eligible_tasks)."""
    if k < 1:
        return None, 0
    vals: list[float] = []
    for scores in trials_per_task:
        n = len(scores)
        if n < k or not all(s in (0.0, 1.0) for s in scores):
            continue
        c = sum(1 for s in scores if s == 1.0)
        vals.append(math.comb(c, k) / math.comb(n, k))
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def summarize_trials(
    base_trials: Sequence[Sequence[float]],
    cand_trials: Sequence[Sequence[float]],
    *,
    k: int | None = None,
) -> dict[str, Any]:
    """Informational multi-trial summary (trial counts + unbiased pass@k and
    pass^k when tasks have >= k binary trials). Never affects verdicts."""
    counts = [min(len(b), len(c)) for b, c in zip(base_trials, cand_trials, strict=True)]
    if not counts:
        return {"tasks": 0, "min_trials": 0, "max_trials": 0, "total_trials": 0}
    target_k = k if k is not None else min(counts)
    info: dict[str, Any] = {
        "tasks": len(counts),
        "min_trials": min(counts),
        "max_trials": max(counts),
        "total_trials": sum(counts),
    }
    if target_k >= 2:
        info["k"] = target_k
        paired_b: list[Sequence[float]] = []
        paired_c: list[Sequence[float]] = []
        for b, c in zip(base_trials, cand_trials, strict=True):
            if (
                len(b) >= target_k
                and len(c) >= target_k
                and all(s in (0.0, 1.0) for s in b)
                and all(s in (0.0, 1.0) for s in c)
            ):
                paired_b.append(b)
                paired_c.append(c)
        if paired_b:
            b_at, n_elig = pass_at_k(paired_b, target_k)
            c_at, _ = pass_at_k(paired_c, target_k)
            b_pow, _ = pass_power_k(paired_b, target_k)
            c_pow, _ = pass_power_k(paired_c, target_k)
            if b_at is not None and c_at is not None:
                info["pass_at_k"] = {
                    "k": target_k,
                    "base": b_at,
                    "cand": c_at,
                    "eligible_tasks": n_elig,
                }
            if b_pow is not None and c_pow is not None:
                info["pass_power_k"] = {
                    "k": target_k,
                    "base": b_pow,
                    "cand": c_pow,
                    "eligible_tasks": n_elig,
                }
        elif k is not None:
            info["pass_k_skipped_reason"] = (
                f"0 binary tasks with >= {target_k} trials eligible "
                "(pass@k and pass^k require binary {0, 1} trial outcomes)"
            )
    return info


def eval_pair_trials(
    items: list[Any],
    outcome_trials: Callable[[Any], tuple[Sequence[float], Sequence[float]]],
    *,
    k: int | None = None,
) -> PairedResult:
    """Pair base vs mutated with k >= 1 paired trials per task. The task
    remains the paired unit (n == len(items), never total trials)."""
    rows: list[dict[str, Any]] = []
    base_all: list[list[float]] = []
    mut_all: list[list[float]] = []
    wins = losses = 0
    max_t = 0
    for it in items:
        b_seq, m_seq = outcome_trials(it)
        b_list = [float(x) for x in b_seq]
        m_list = [float(x) for x in m_seq]
        t_cnt = min(len(b_list), len(m_list))
        if t_cnt == 0:
            continue
        b_list = b_list[:t_cnt]
        m_list = m_list[:t_cnt]
        max_t = max(max_t, t_cnt)
        b_mean = sum(b_list) / t_cnt
        m_mean = sum(m_list) / t_cnt
        d = m_mean - b_mean
        if d > 1e-12:
            wins += 1
        elif d < -1e-12:
            losses += 1
        row: dict[str, Any] = {
            "id": getattr(it, "id", str(it)),
            "base": b_mean,
            "mut": m_mean,
            "diff": d,
        }
        if t_cnt > 1:
            row["trials"] = t_cnt
        rows.append(row)
        base_all.append(b_list)
        mut_all.append(m_list)
    n = len(rows)
    if not n:
        return PairedResult(0, 0, 0, 0.0, 0.0, [])
    diffs = [r["diff"] for r in rows]
    diff = sum(diffs) / n
    se = 0.0
    if n > 1:
        var = sum((d - diff) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(var / n)
    if max_t <= 1:
        binary = all(r["base"] in (0.0, 1.0) and r["mut"] in (0.0, 1.0) for r in rows)
        return PairedResult(n, wins, losses, diff, se, rows, binary)
    trials_info = summarize_trials(base_all, mut_all, k=k)
    return PairedResult(
        n, wins, losses, diff, se, rows, binary=False, clustered=True, trials_info=trials_info
    )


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


# Fixed, data-independent grid of Kelly betting fractions f in (0, 1) for the
# diversified betting martingale of Waudby-Smith & Ramdas (2024, JRSS-B).
# For each f_g, lam_g = f_g / m in (0, 1/m) is a constant predictable bet, so
# prod_i (1 + lam_g (X_i - m)) = prod_i (1 - f_g + f_g X_i / m) is an exact
# nonnegative e-value under H0: E[X] <= m for ANY bounded X_i in [0, 1] and ANY
# sample size n >= 1. The uniform mixture over the grid is an exact,
# permutation-invariant, strictly decreasing e-value in m.
_BETTING_FRACTIONS: tuple[float, ...] = (
    0.005, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.29, 0.37,
    0.46, 0.55, 0.64, 0.72, 0.79, 0.85, 0.90, 0.94, 0.97, 0.99,
)
_LOG_BETTING_GRID = math.log(len(_BETTING_FRACTIONS))


def _ordered_betting_diffs(measure: PairedResult) -> list[float]:
    """Return paired diffs in canonical SHA-256(task_id) order before any score
    is consumed by a betting martingale, preventing order-dependent cherry-picking."""
    if len(measure.per_item) == measure.n and measure.n > 0:
        keyed = sorted(
            (
                hashlib.sha256(str(r.get("id", "")).encode("utf-8")).digest(),
                str(r.get("id", "")),
                idx,
                float(r["diff"]),
            )
            for idx, r in enumerate(measure.per_item)
        )
        return [d for _, _, _, d in keyed]
    if measure.binary and measure.n > 0:
        ties = max(0, measure.n - measure.wins - measure.losses)
        return [1.0] * measure.wins + [0.0] * ties + [-1.0] * measure.losses
    return []


def _betting_log_e(xs: Sequence[float], m: float) -> float:
    """Log e-value log K_n^+(m) for H0: E[X] <= m with X_i in [0, 1]."""
    if not xs or m >= 1.0:
        return 0.0
    if m <= 0.0:
        return math.inf if any(x > 0.0 for x in xs) else 0.0
    inv_m = 1.0 / m
    log_vals: list[float] = []
    for f in _BETTING_FRACTIONS:
        one_minus_f = 1.0 - f
        f_over_m = f * inv_m
        lk = math.fsum(math.log(one_minus_f + f_over_m * x) for x in xs)
        log_vals.append(lk)
    mx = max(log_vals)
    avg = sum(math.exp(v - mx) for v in log_vals) / len(_BETTING_FRACTIONS)
    return mx + math.log(avg)


def _exp_evalue(log_e: float) -> float:
    if not math.isfinite(log_e):
        return math.inf if log_e > 0.0 else 0.0
    if log_e > 709.0:
        return math.inf
    return math.exp(log_e)


def _betting_zero_diff_log_e(n: int, margin: float) -> float:
    """Exact log e-value for an ideal zero-diff panel (all D_i = 0, X_i = 0.5)
    at H0: E[D] <= -margin, computed in O(G) via log1p without cancellation."""
    if n <= 0 or margin <= 0.0:
        return 0.0
    if margin >= 1.0:
        return math.inf
    ratio = margin / (1.0 - margin)
    if not math.isfinite(ratio):
        return math.inf
    log_vals = [n * math.log1p(f * ratio) for f in _BETTING_FRACTIONS]
    mx = max(log_vals)
    avg = sum(math.exp(v - mx) for v in log_vals) / len(_BETTING_FRACTIONS)
    return mx + math.log(avg)


def _betting_ni_lower_m(xs: Sequence[float], delta: float) -> float:
    """Exact lower confidence bound on E[X] in [0, 1] at one-sided tail `delta`,
    dual to `_betting_log_e(xs, m) > -log(delta)`."""
    if not xs or not (0.0 < delta < 1.0):
        return 0.0
    target = -math.log(delta)
    if _betting_log_e(xs, 1e-12) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _betting_log_e(xs, mid) > target:
            lo = mid
        else:
            hi = mid
    return lo


def _betting_ni_lower_diff(diffs: Sequence[float], delta: float) -> float:
    """Exact one-sided lower confidence bound on E[D], D_i in [-1, 1], at tail `delta`."""
    if not diffs or not (0.0 < delta < 1.0):
        return -1.0
    xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
    lo_m = _betting_ni_lower_m(xs, delta)
    return max(-1.0, 2.0 * lo_m - 1.0)


def _betting_ni_ci(diffs: Sequence[float], delta: float) -> tuple[float, float]:
    """Two-sided finite-sample betting CI for E[D], D_i in [-1, 1], with each
    tail controlled at `delta` (two-sided level 1 - 2 * delta)."""
    if not diffs or not (0.0 < delta < 1.0):
        return (-1.0, 1.0)
    xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
    xs_neg = [1.0 - x for x in xs]
    lo_m = _betting_ni_lower_m(xs, delta)
    lo_neg_m = _betting_ni_lower_m(xs_neg, delta)
    return (max(-1.0, 2.0 * lo_m - 1.0), min(1.0, 1.0 - 2.0 * lo_neg_m))


def _betting_ni_p(diffs: Sequence[float], margin: float) -> float:
    """One-sided betting p-value for H0: E[D] <= -margin (D_i in [-1, 1])."""
    if not diffs or margin <= 0.0:
        return 1.0
    if margin >= 1.0:
        return 0.0
    xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
    le = _betting_log_e(xs, 0.5 * (1.0 - margin))
    if le <= 0.0:
        return 1.0
    return math.exp(-le)


def _betting_inf_p(diffs: Sequence[float], margin: float) -> float:
    """One-sided betting p-value for H0: E[D] >= -margin (D_i in [-1, 1])."""
    if not diffs or margin <= 0.0 or margin >= 1.0:
        return 1.0
    xs_neg = [min(1.0, max(0.0, 0.5 * (1.0 - d))) for d in diffs]
    le = _betting_log_e(xs_neg, 0.5 * (1.0 + margin))
    if le <= 0.0:
        return 1.0
    return math.exp(-le)


def betting_ni_e(measure: PairedResult, margin: float) -> float:
    """Exact finite-sample betting e-value for H0: E[D] <= -margin (D_i in [-1, 1]).

    Task order is fixed by SHA-256(task_id) before any score is read. Satisfies
    E_{H0}[E] <= 1 for any bounded paired diffs (binary, continuous, multi-trial)
    and any sample size n >= 1. Returns 1.0 when per-item rows are unavailable
    for non-binary data."""
    if measure.n == 0 or not (math.isfinite(margin) and margin > 0.0):
        return 1.0
    if margin >= 1.0:
        return math.inf
    diffs = _ordered_betting_diffs(measure)
    if not diffs:
        return 1.0
    xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
    return _exp_evalue(_betting_log_e(xs, 0.5 * (1.0 - margin)))


def betting_superiority_e(measure: PairedResult) -> float:
    """Exact finite-sample betting e-value for H0: E[D] <= 0 (D_i in [-1, 1]).

    Task order is fixed by SHA-256(task_id) before any score is read. Satisfies
    E_{H0}[E] <= 1 for any bounded paired diffs (binary, continuous, multi-trial)
    and any sample size n >= 1."""
    if measure.n == 0:
        return 1.0
    diffs = _ordered_betting_diffs(measure)
    if not diffs:
        return 1.0
    xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
    return _exp_evalue(_betting_log_e(xs, 0.5))


def betting_inferiority_e(measure: PairedResult, margin: float = 0.0) -> float:
    """Exact finite-sample betting e-value for H0: E[D] >= -margin (D_i in [-1, 1])."""
    if measure.n == 0 or not (math.isfinite(margin) and 0.0 <= margin < 1.0):
        return 1.0
    diffs = _ordered_betting_diffs(measure)
    if not diffs:
        return 1.0
    xs_neg = [min(1.0, max(0.0, 0.5 * (1.0 - d))) for d in diffs]
    return _exp_evalue(_betting_log_e(xs_neg, 0.5 * (1.0 + margin)))


def _betting_zero_diff_min_n(margin: float, delta: float) -> int | None:
    """Smallest integer N >= 1 with `_betting_zero_diff_log_e(N, margin) > -log(delta)`."""
    if not (math.isfinite(margin) and 0.0 < margin < 1.0):
        return None
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        return None
    ratio = margin / (1.0 - margin)
    if not math.isfinite(ratio) or ratio <= 0.0:
        return None
    target = -math.log(delta)
    f_max = _BETTING_FRACTIONS[-1]
    step_max = math.log1p(f_max * ratio)
    if not (math.isfinite(step_max) and step_max > 0.0):
        return None
    raw_hi = (target + _LOG_BETTING_GRID) / step_max
    if not math.isfinite(raw_hi):
        return None
    hi = max(1, int(math.ceil(raw_hi)) + 2)
    while _betting_zero_diff_log_e(hi, margin) <= target:
        nxt = _step_int_ulp(hi)
        if nxt == hi or hi > 10**300:
            return None
        hi = nxt
    lo = 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _betting_zero_diff_log_e(mid, margin) > target:
            hi = mid
        else:
            lo = mid
    return hi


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
        if len(measure.per_item) == measure.n:
            if measure.wins == 0:
                return _binary_ni_p(0, measure.losses, measure.n, -margin)
            return _betting_ni_p(_ordered_betting_diffs(measure), margin)
        return _binary_ni_p(measure.wins, measure.losses, measure.n, -margin)
    if len(measure.per_item) == measure.n:
        return _betting_ni_p(_ordered_betting_diffs(measure), margin)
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
        if len(measure.per_item) == measure.n:
            if measure.losses == 0:
                return _binary_ni_p(0, measure.wins, measure.n, margin)
            return _betting_inf_p(_ordered_betting_diffs(measure), margin)
        return _binary_ni_p(measure.losses, measure.wins, measure.n, margin)
    if len(measure.per_item) == measure.n:
        return _betting_inf_p(_ordered_betting_diffs(measure), margin)
    if measure.n == 1:
        return 1.0
    return _eb_p(measure.diff_se, measure.n, -margin - measure.diff)


MIN_NI_MARGIN = 1e-9


def _step_int_ulp(n: int) -> int:
    """Advance positive integer `n` by at least 1 and at least 1 float64 ULP so
    float comparisons remain strictly monotone even when `n > 2**53`."""
    nxt = math.nextafter(float(n), math.inf)
    return max(n + 1, int(math.ceil(nxt))) if math.isfinite(nxt) else n + 1


def _binary_zero_diff_min_n(margin: float, delta: float) -> int | None:
    """Smallest integer N >= 1 with (1 - margin)^N < delta, computed in log
    space via log1p(-margin) so near-zero margins (where 1.0 - margin == 1.0)
    never stall. Returns None if N overflows float64."""
    if not (math.isfinite(margin) and 0.0 < margin < 1.0):
        return None
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        return None
    log_q = math.log1p(-margin)
    log_d = math.log(delta)
    if not (math.isfinite(log_q) and log_q < 0.0 and math.isfinite(log_d)):
        return None
    raw = log_d / log_q
    if not math.isfinite(raw):
        return None
    n = max(1, int(math.floor(raw)) + 1)
    for _ in range(8):
        if n * log_q < log_d:
            break
        n = _step_int_ulp(n)
    return n


def non_inferiority_feasibility(
    n: int,
    margin: float,
    *,
    binary: bool,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Zero-difference feasibility floor for non-inferiority certification at
    two-sided look level `alpha` (one-sided threshold `alpha / 2`).

    Returns the smallest margin certifiable at `n` and the smallest `n` that can
    certify `margin` under an ideal zero-diff, zero-variance panel.
    """
    method = "binary_exact" if binary else "betting_martingale"
    if (
        not (math.isfinite(alpha) and 0.0 < alpha < 1.0)
        or not (math.isfinite(margin) and 0.0 < margin < 1.0)
    ):
        return {
            "method": method,
            "n": n,
            "margin": margin,
            "alpha": alpha,
            "zero_diff_feasible": False,
            "min_margin_at_n": 1.0,
            "min_n_for_margin": None,
        }
    delta = alpha / 2.0
    if binary:
        min_margin = 1.0 - (delta ** (1.0 / n)) if n >= 1 else 1.0
        min_n = _binary_zero_diff_min_n(margin, delta)
        return {
            "method": method,
            "n": n,
            "margin": margin,
            "alpha": alpha,
            "zero_diff_feasible": (min_n is not None) and (n >= min_n),
            "min_margin_at_n": min_margin,
            "min_n_for_margin": min_n,
        }
    target = -math.log(delta)
    if n < 1:
        min_margin = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _betting_zero_diff_log_e(n, mid) > target:
                hi = mid
            else:
                lo = mid
        min_margin = hi
    min_n = _betting_zero_diff_min_n(margin, delta)
    return {
        "method": method,
        "n": n,
        "margin": margin,
        "alpha": alpha,
        "zero_diff_feasible": (min_n is not None) and (n >= min_n),
        "min_margin_at_n": min_margin,
        "min_n_for_margin": min_n,
    }


def non_inferiority_needed(
    measure: PairedResult,
    margin: float,
    alpha: float = 0.05,
) -> int:
    """Additional in-scope items needed to certify non-inferiority at `margin`
    and two-sided look `alpha` (one-sided alpha / 2), assuming the observed
    diff holds. Returns 0 when already certified or unrepresentably large."""
    if (
        not (math.isfinite(margin) and 0.0 < margin < 1.0)
        or not (math.isfinite(alpha) and 0.0 < alpha < 1.0)
    ):
        return 0
    if measure.n > 0 and non_inferiority_p(measure, margin) < alpha / 2:
        return 0
    if measure.binary and measure.wins == 0 and measure.losses == 0:
        # Exact zero-loss threshold in log space: N * log1p(-margin) < log(alpha / 2)
        total = _binary_zero_diff_min_n(margin, alpha / 2)
        if total is None:
            return 0
        return max(total - measure.n, 1)
    # Observed margin headroom: if diff is positive, headroom > margin; if diff
    # is already below -margin, estimate for a zero-diff panel at `margin`.
    headroom = measure.diff + margin if measure.diff > -margin else margin
    if not (math.isfinite(headroom) and headroom > 0.0):
        return 0
    uses_betting = (not measure.binary) or (
        measure.binary and measure.wins > 0 and len(measure.per_item) == measure.n
    )
    if uses_betting:
        delta = alpha / 2.0
        target = -math.log(delta)
        if len(measure.per_item) == measure.n and measure.n >= 1 and measure.diff > -margin:
            diffs = _ordered_betting_diffs(measure)
            if all(abs(d) <= 1e-15 for d in diffs):
                total = _betting_zero_diff_min_n(margin, delta)
                if total is None:
                    return 0
                return max(total - measure.n, 1)
            xs = [min(1.0, max(0.0, 0.5 * (d + 1.0))) for d in diffs]
            m0 = 0.5 * (1.0 - margin)
            inv_m0 = 1.0 / m0
            rates = [
                math.fsum(math.log(1.0 - f + f * inv_m0 * x) for x in xs) / measure.n
                for f in _BETTING_FRACTIONS
            ]
            max_rate = max(rates)
            if math.isfinite(max_rate) and max_rate > 0.0:
                def _scaled_log_e(total_n: int) -> float:
                    vals = [total_n * r for r in rates]
                    mx = max(vals)
                    avg = sum(math.exp(v - mx) for v in vals) / len(_BETTING_FRACTIONS)
                    return mx + math.log(avg)

                raw_hi = (target + _LOG_BETTING_GRID) / max_rate
                if not math.isfinite(raw_hi):
                    return 0
                hi = max(measure.n + 1, int(math.ceil(raw_hi)) + 2)
                while hi <= 10**300 and _scaled_log_e(hi) <= target:
                    hi = max(hi * 2, _step_int_ulp(hi))
                if hi > 10**300:
                    return 0
                lo = measure.n
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if _scaled_log_e(mid) > target:
                        hi = mid
                    else:
                        lo = mid
                return max(hi - measure.n, 1)
        if len(measure.per_item) == measure.n or measure.diff <= -margin:
            total = _betting_zero_diff_min_n(margin, delta)
            if total is None:
                return 0
            return max(total - measure.n, 1)
        u = math.log(2.0 / delta)
        var = (measure.diff_se**2) * measure.n if measure.n > 1 and measure.diff_se > 0 else 0.0
        raw_lo = (14.0 / 3.0) * u / headroom
        if not math.isfinite(raw_lo):
            return 0
        lo = max(2, int(math.floor(raw_lo)) + 1)
        hi = max(lo * 2, 4)
        while hi <= 10**300 and _eb_half_width(math.sqrt(var / hi), hi, delta) >= headroom:
            lo = hi
            hi *= 2
        if hi > 10**300:
            return 0
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _eb_half_width(math.sqrt(var / mid), mid, delta) < headroom:
                hi = mid
            else:
                lo = mid
        return max(hi - measure.n, 1)
    if measure.n > 1 and measure.diff_se > 0:
        z = NormalDist().inv_cdf(1 - alpha / 2)
        var = (measure.diff_se**2) * measure.n
        denom = headroom * headroom
        if denom <= 0.0 or not math.isfinite(denom):
            return 0
        raw_bin = (z**2 * var) / denom
        if not math.isfinite(raw_bin):
            return 0
        total = math.ceil(raw_bin)
        return max(total - measure.n, 1)
    total = tasks_needed(effect=headroom, base=max(measure.base_mean, 0.05), alpha=alpha)
    return max(total - measure.n, 1) if total > 0 else 0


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


def min_exact_n(alpha: float = 0.05) -> int:
    """Smallest number of paired tasks n at which a two-sided exact sign or
    sign-flip test can reject at level `alpha` (2 * 2^-n < alpha)."""
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        return 1
    return max(1, int(math.floor(1.0 - math.log2(alpha))) + 1)


def parse_bounds(raw: str | tuple[float, float] | list[float]) -> tuple[float, float]:
    """Parse declared score bounds `LO:HI` or `(lo, hi)` with finite `lo < hi`."""
    from .errors import InputError

    if isinstance(raw, tuple | list):
        if len(raw) != 2 or any(isinstance(v, bool) for v in raw):
            raise InputError(f"bounds must be a 2-tuple (lo, hi), got {raw!r}")
        lo_s, hi_s = raw
        try:
            lo, hi = float(lo_s), float(hi_s)
        except (TypeError, ValueError) as e:
            raise InputError(f"bounds must be finite numbers, got {raw!r}") from e
    elif isinstance(raw, str):
        parts = [p.strip() for p in raw.strip().split(":")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise InputError(f"invalid --bounds {raw!r}: expected 'LO:HI' (e.g. '1:5' or '0:100')")
        try:
            lo, hi = float(parts[0]), float(parts[1])
        except ValueError as e:
            raise InputError(f"invalid --bounds {raw!r}: expected numeric 'LO:HI'") from e
    else:
        raise InputError(f"bounds must be 'LO:HI' or (lo, hi), got {raw!r}")
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise InputError(f"bounds must be finite with lo < hi, got [{lo!r}, {hi!r}]")
    return (lo, hi)


def tasks_needed(
    effect: float,
    base: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
    stat: str = "z",
    rho: float = 0.0,
    diff_sd: float | None = None,
    min_n: int = 1,
) -> int:
    """Paired-item count planning approximation to resolve an effect of size
    `effect` at two-sided `alpha` with the given `power`.

    When `diff_sd` (empirical SD of paired per-task diffs from a pilot run) is
    provided, uses `((z_a + z_b) * diff_sd / effect)^2` directly. Otherwise
    models Bernoulli outcomes around `base` with paired arm correlation `rho`
    in [-1, 1] (`rho = 0.0` recovers the independent-arm approximation; positive
    `rho` shrinks paired variance). Always floors any positive recommendation
    at `max(min_exact_n(alpha), min_n)` so it never recommends a sample size
    below what the exact test or gate `min_n` can decide."""
    effect = abs(effect)
    if (
        not (math.isfinite(effect) and effect > 0.0)
        or not (math.isfinite(alpha) and 0.0 < alpha < 1.0)
        or not (math.isfinite(power) and 0.0 < power < 1.0)
        or not (math.isfinite(rho) and -1.0 <= rho <= 1.0)
    ):
        return 0
    floor_n = max(min_exact_n(alpha), max(1, int(min_n)))
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    denom = effect * effect
    if denom <= 0.0 or not math.isfinite(denom):
        return 0
    if diff_sd is not None:
        if not (math.isfinite(diff_sd) and diff_sd > 0.0):
            return 0
        raw_emp = ((za + zb) ** 2 * (diff_sd * diff_sd)) / denom
        return max(floor_n, math.ceil(raw_emp)) if math.isfinite(raw_emp) else 0
    p_b = min(max(base, 0.0), 1.0)
    p_m = min(max(p_b + effect, 0.0), 1.0)
    delta = abs(p_m - p_b)
    cov = rho * math.sqrt(p_b * (1 - p_b) * p_m * (1 - p_m))
    fh_hi = min(1.0, p_b + p_m, 2.0 - p_b - p_m)
    p_disc = min(fh_hi, max(delta, p_b * (1 - p_m) + p_m * (1 - p_b) - 2.0 * cov))
    if stat == "sign":
        num = (za + zb) ** 2 * p_disc
        den = delta * delta
        if den <= 0.0 or not math.isfinite(den):
            return 0
        raw_sign = num / den
        return max(floor_n, math.ceil(raw_sign)) if math.isfinite(raw_sign) else 0
    var = max(0.0, p_disc - delta * delta)
    if var <= 0.0:
        return 0
    raw = ((za + zb) ** 2 * var) / denom
    return max(floor_n, math.ceil(raw)) if math.isfinite(raw) else 0
