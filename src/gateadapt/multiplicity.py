"""Multiplicity control for sequential and cross-PR evaluation streams.

Provides four explicit, provable policies:

1. ``AlphaPool`` (default): fixed per-family look budget priced in equal shares
   (``wealth / looks``) with optional refund-on-decision. Under valid
   conditional p-values, a family's expected false decisions satisfy
   ``E[D] <= looks * alpha / (1 - alpha)``.

2. ``SAFFRON`` (Ramdas, Zrnic, Wainwright & Jordan, NeurIPS 2018): genuine
   online FDR control with wealth replenishment on discoveries (commits).
   Adapts to the proportion of non-nulls via candidate threshold ``lam``.
   Requires independent (or conditionally super-uniform) null p-values.

3. ``ELOND`` (Xu & Ramdas, AISTATS 2024, PMLR v238): online FDR control under
   **arbitrary, unknown dependence** across PRs (including repeated reuse of a
   single static evaluation panel), consuming true e-values ``E_t >= 0``
   satisfying ``E_{H0}[E_t] <= 1`` at threshold ``1 / alpha_t`` where
   ``alpha_t = alpha * gamma_t * (|R_{t-1}| + 1)``.

4. ``ADDIS`` (Tian & Ramdas, NeurIPS 2019): standalone online FDR controller
   with adaptive discarding (``tau``) in addition to candidate thresholding
   (``lam``). Requires null p-values to be conditionally super-uniform given
   ``P <= tau`` (Tian & Ramdas 2019, Eq. 6), which holds for continuous or
   randomized p-values but not arbitrary discrete tests (e.g. exact sign tests);
   ``Gate`` therefore uses ``SAFFRON`` (``tau = 1.0``) or ``ELOND`` for online FDR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .errors import InputError

# Discount sequence gamma_j = c / j^1.6 (Ramdas et al. 2018, Tian & Ramdas 2019).
# Since zeta(1.6) = 2.2857656335839..., c = 0.437490165 < 1 / zeta(1.6) guarantees
# sum_{j=1}^inf gamma_j < 1 strictly.
_GAMMA_C = 0.437490165
_GAMMA_EXP = 1.6


def _gamma(j: int) -> float:
    if j < 1:
        return 0.0
    return _GAMMA_C / (j**_GAMMA_EXP)


@dataclass
class AlphaPool:
    """Shared per-family test budget.

    `refund_decided` is the refund-on-decision switch: when True a decided
    look returns its spent alpha (decisive tests keep the family alive, only
    indecision drains it); when False every look is consumed regardless.
    """

    wealth: float = 0.10
    looks: int = 4
    refund_decided: bool = True
    _spent: float = field(init=False, default=0.0, repr=False)
    _look_index: int = field(init=False, default=0, repr=False)

    @property
    def remaining_wealth(self) -> float:
        return self.wealth - self._spent

    @property
    def looks_left(self) -> int:
        return self.looks - self._look_index

    def allocate(self) -> float:
        """Alpha for the next look: a full equal-quarter, or nothing when the
        family's wealth can no longer fund a powered look."""
        alpha = self.wealth / self.looks
        if self.remaining_wealth < alpha - 1e-12:
            return 0.0
        self._look_index += 1
        return alpha

    def spend(self, alpha: float) -> None:
        self._spent += alpha

    def refund(self, alpha: float) -> None:
        """A decided look returns its spent alpha to the pool."""
        if not self.refund_decided:
            return
        self._spent = max(0.0, self._spent - alpha)


@dataclass
class OnlineFDRPool:
    """Unified exact online FDR controller implementing SAFFRON (tau = 1.0)
    and ADDIS (0 < lam < tau < 1).

    For every prefix t >= 1, the empirical FDP estimator satisfies
    ``fdp_hat <= alpha`` identically, guaranteeing ``FDR(t) <= alpha`` under
    independent (or conditionally super-uniform) null p-values.
    """

    alpha: float = 0.05
    tau: float = 1.0
    lam: float = 0.5
    w0: float | None = None
    _non_cand_total: int = field(init=False, default=0, repr=False)
    _discovery_non_cand: list[int] = field(init=False, default_factory=list, repr=False)
    _steps: int = field(init=False, default=0, repr=False)
    _candidates: int = field(init=False, default=0, repr=False)
    _discarded: int = field(init=False, default=0, repr=False)
    _fdp_num: float = field(init=False, default=0.0, repr=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise InputError(f"online FDR alpha must be in (0, 1), got {self.alpha!r}")
        if not (math.isfinite(self.tau) and 0.0 < self.tau <= 1.0):
            raise InputError(f"online FDR tau must be in (0, 1], got {self.tau!r}")
        if not (math.isfinite(self.lam) and 0.0 < self.lam < self.tau):
            raise InputError(
                f"online FDR lam must be in (0, tau={self.tau}), got {self.lam!r}"
            )
        reward = (self.tau - self.lam) * self.alpha
        if self.w0 is None:
            self.w0 = 0.5 * reward
        elif not (math.isfinite(self.w0) and 0.0 < self.w0 < reward):
            raise InputError(
                f"online FDR w0 must be in (0, (tau - lam) * alpha = {reward:.6g}), "
                f"got {self.w0!r}"
            )

    @property
    def algorithm(self) -> str:
        return "saffron" if self.tau >= 1.0 else "addis"

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def discoveries(self) -> int:
        return len(self._discovery_non_cand)

    @property
    def candidates(self) -> int:
        return self._candidates

    @property
    def discarded(self) -> int:
        return self._discarded

    @property
    def fdp_hat(self) -> float:
        denom = (self.tau - self.lam) * max(1, len(self._discovery_non_cand))
        return self._fdp_num / denom

    def peek_alpha(self) -> float:
        """Exact test level alpha_t for the next hypothesis without mutating state."""
        assert self.w0 is not None
        reward = (self.tau - self.lam) * self.alpha
        val = self.w0 * _gamma(1 + self._non_cand_total)
        if self._discovery_non_cand:
            val += (reward - self.w0) * _gamma(
                1 + self._non_cand_total - self._discovery_non_cand[0]
            )
            for nc in self._discovery_non_cand[1:]:
                val += reward * _gamma(1 + self._non_cand_total - nc)
        return min(self.lam, val)

    def allocate(self) -> float:
        return self.peek_alpha()

    def observe(
        self,
        p: float,
        *,
        discovered: bool | None = None,
    ) -> tuple[float, bool]:
        """Record one hypothesis test outcome `p` in [0, 1] at the current
        level `alpha_t`, updating wealth/candidate/discarding state.

        `discovered` may only suppress a discovery (e.g. guardrail reject or
        insufficient `min_n`), never invent one when `p > alpha_t`.
        Returns `(alpha_t, is_discovery)`.
        """
        alpha_t = self.peek_alpha()
        p_val = min(1.0, max(0.0, float(p))) if math.isfinite(p) else 1.0
        is_disc = (p_val <= alpha_t) if discovered is None else bool(discovered and p_val <= alpha_t)
        self._steps += 1
        if p_val > self.tau:
            self._discarded += 1
        elif p_val <= self.lam:
            self._candidates += 1
            if is_disc:
                self._discovery_non_cand.append(self._non_cand_total)
        else:
            # Non-discarded, non-candidate: lam < p <= tau
            self._fdp_num += alpha_t
            self._non_cand_total += 1
        return alpha_t, is_disc

    def snapshot(self) -> dict[str, Any]:
        return {
            "non_cand_total": self._non_cand_total,
            "discovery_non_cand": list(self._discovery_non_cand),
            "steps": self._steps,
            "candidates": self._candidates,
            "discarded": self._discarded,
            "fdp_num": self._fdp_num,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self._non_cand_total = int(snap["non_cand_total"])
        self._discovery_non_cand = list(snap["discovery_non_cand"])
        self._steps = int(snap["steps"])
        self._candidates = int(snap["candidates"])
        self._discarded = int(snap["discarded"])
        self._fdp_num = float(snap["fdp_num"])


class SAFFRON(OnlineFDRPool):
    """SAFFRON online FDR controller (Ramdas et al., NeurIPS 2018)."""

    def __init__(
        self,
        alpha: float = 0.05,
        lam: float = 0.5,
        w0: float | None = None,
    ) -> None:
        super().__init__(alpha=alpha, tau=1.0, lam=lam, w0=w0)


class ADDIS(OnlineFDRPool):
    """ADDIS online FDR controller with adaptive discarding (Tian & Ramdas, NeurIPS 2019)."""

    def __init__(
        self,
        alpha: float = 0.05,
        tau: float = 0.5,
        lam: float = 0.25,
        w0: float | None = None,
    ) -> None:
        super().__init__(alpha=alpha, tau=tau, lam=lam, w0=w0)


@dataclass
class ELOND:
    """e-LOND online FDR controller under arbitrary dependence (Xu & Ramdas,
    AISTATS 2024, PMLR v238, arXiv:2311.06412).

    At step t >= 1, sets ``alpha_t = min(1, alpha * gamma_t * (|R_{t-1}| + 1))``
    with ``gamma_t = 0.437490165 / t^1.6`` (sum_t gamma_t < 1), and declares a
    discovery iff a true e-value ``E_t >= 0`` (``E_{H0}[E_t] <= 1``) satisfies
    ``E_t >= 1 / alpha_t``. Guarantees ``FDR(t) <= alpha`` at every step t
    under arbitrary, unknown dependence across PRs (including static panel reuse).
    """

    alpha: float = 0.05
    _steps: int = field(init=False, default=0, repr=False)
    _discoveries: int = field(init=False, default=0, repr=False)
    _alpha_sum: float = field(init=False, default=0.0, repr=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise InputError(f"e-LOND alpha must be in (0, 1), got {self.alpha!r}")

    @property
    def algorithm(self) -> str:
        return "e_lond"

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def discoveries(self) -> int:
        return self._discoveries

    @property
    def fdp_hat(self) -> float:
        return self._alpha_sum / max(1, self._discoveries)

    def peek_alpha(self) -> float:
        """Exact e-LOND level alpha_t = min(1, alpha * gamma_t * (|R_{t-1}| + 1))."""
        t = self._steps + 1
        return min(1.0, self.alpha * _gamma(t) * (self._discoveries + 1))

    def peek_e_threshold(self) -> float:
        """Minimum e-value E_t required for a discovery at the next step (1 / alpha_t)."""
        a = self.peek_alpha()
        return math.inf if a <= 0.0 else 1.0 / a

    def allocate(self) -> float:
        return self.peek_alpha()

    def observe(
        self,
        e_value: float,
        *,
        discovered: bool | None = None,
    ) -> tuple[float, bool]:
        """Record one hypothesis test e-value ``e_value >= 0`` at level ``alpha_t``.

        ``discovered`` may only suppress a discovery (e.g. guardrail reject or
        insufficient ``min_n``), never invent one when ``e_value < 1 / alpha_t``.
        Returns ``(alpha_t, is_discovery)``.
        """
        alpha_t = self.peek_alpha()
        if isinstance(e_value, bool) or math.isnan(float(e_value)):
            e_val = 0.0
        else:
            e_val = max(0.0, float(e_value))
        if math.isinf(e_val):
            passes = alpha_t > 0.0
        else:
            passes = (e_val * alpha_t) >= (1.0 - 1e-12)
        is_disc = passes if discovered is None else bool(discovered and passes)
        self._steps += 1
        self._alpha_sum += alpha_t
        if is_disc:
            self._discoveries += 1
        return alpha_t, is_disc

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps": self._steps,
            "discoveries": self._discoveries,
            "alpha_sum": self._alpha_sum,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self._steps = int(snap["steps"])
        self._discoveries = int(snap["discoveries"])
        self._alpha_sum = float(snap["alpha_sum"])


def __getattr__(name: str):
    # the pre-rename alias still imports, with a warning, until 1.0
    if name == "SaffronPool":
        import warnings

        warnings.warn(
            "SaffronPool is deprecated, use AlphaPool (or SAFFRON / ADDIS for online FDR)",
            DeprecationWarning,
            stacklevel=2,
        )
        return AlphaPool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
