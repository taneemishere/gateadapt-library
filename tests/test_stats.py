
from gateadapt import Task, eval_pair, sign_needed, sign_test_p, tasks_needed
from gateadapt.stats import fisher_p


def test_eval_pair_pairs_items():
    items = [Task(id=str(i)) for i in range(6)]
    effects = {str(i): (0.0, 1.0) for i in range(4)}  # wins
    effects.update({str(i): (1.0, 0.0) for i in (4, 5)})  # losses
    res = eval_pair(items, lambda it: effects[it.id])
    assert res.n == 6 and res.wins == 4 and res.losses == 2
    assert abs(res.diff - (4 - 2) / 6) < 1e-9
    assert res.diff_se > 0


def test_eval_pair_empty():
    assert eval_pair([], lambda it: (0, 0)).n == 0


def test_degenerate_all_wins_is_significant():
    """se=0 must not read p=1: an all-wins run is the most significant
    outcome, resolved by the exact sign test (caught by the live substrate,
    a +1.0 unanimous effect abstained under the old rule)."""
    items = [Task(id=str(i)) for i in range(7)]
    m = eval_pair(items, lambda it: (0.0, 1.0))
    assert m.diff_se == 0.0 and m.p < 0.025
    items_tie = items[:5]
    assert eval_pair(items_tie, lambda it: (0.5, 0.5)).p == 1.0


def test_sign_test_p():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(9, 1) < 0.05
    assert sign_test_p(5, 5) == 1.0


def test_ztest_p_significant():
    items = [Task(id=str(i)) for i in range(20)]
    res = eval_pair(items, lambda it: (0.0, 1.0) if int(it.id) < 15 else (1.0, 1.0))
    assert res.p < 0.001


def test_tasks_needed_monotone():
    assert tasks_needed(0.10) > tasks_needed(0.20) > tasks_needed(0.40)
    assert tasks_needed(0.0) == 0
    assert tasks_needed(0.10, power=0.9) > tasks_needed(0.10, power=0.5)


def test_sign_needed_four_zero_case():
    # the live strict_answers abstain: 4 wins 0 losses at the 0.05 look.
    # 5-0 gives p=0.0625, still over alpha; 6-0 gives p=0.03125, decisive.
    assert sign_needed(4, 0, 0.05) == 2


def test_sign_needed_boundaries():
    assert sign_needed(6, 0, 0.05) == 0  # already decisive
    assert sign_needed(4, 0, 0.025) == 3  # tighter look needs 7-0 (p=0.0156)
    assert sign_needed(0, 0, 0.05) == 6  # first 6 decisive items, all one way
    assert sign_needed(2, 4, 0.05) == 6  # majority side grows to 10-2 (p≈0.039)


def test_fisher_p_combines():
    assert fisher_p(0.05, 0.05) < 0.05
    assert fisher_p(0.5, 0.5) > 0.3
    assert 0 < fisher_p(0.0, 1.0) < 1


def _panel(outcomes):
    """A PairedResult over synthetic items. `outcomes` is a list of
    (base, mut) score pairs."""
    items = [Task(id=str(i)) for i in range(len(outcomes))]
    return eval_pair(items, lambda it: outcomes[int(it.id)])


def _agrees(res, alpha):
    """The interval at level 1 - alpha excludes 0 exactly when the deciding
    test rejects at alpha. It must also contain its own point estimate:
    a confidence interval that excludes the observed diff is nonsense
    under any reading (the binary-scale inversion did exactly that on
    continuous panels, caught in review)."""
    lo, hi = res.ci(level=1 - alpha)
    if not lo <= res.diff <= hi:
        return False
    excludes = lo > 0 or hi < 0
    return excludes == (res.p < alpha)


def test_ci_agrees_with_sign_test_binary_sweep():
    """Every win/loss/tie split of a binary panel at three look alphas.
    Binary panels always decide by exact McNemar; the interval inverts it."""
    alphas = (0.05, 0.025, 0.01)
    checked = 0
    for n in (10, 24, 48):
        for wins in range(n + 1):
            for losses in range(n - wins + 1):
                ties = n - wins - losses
                outcomes = [(0.0, 1.0)] * wins + [(1.0, 0.0)] * losses + [(0.0, 0.0)] * ties
                res = _panel(outcomes)
                assert res.binary
                for alpha in alphas:
                    assert _agrees(res, alpha), (n, wins, losses, ties, alpha)
                    checked += 1
    assert checked > 3000


def test_ci_agrees_on_continuous_sign_flip():
    """Continuous panels decide by the finite-sample sign-flip permutation test
    (exact under per-task arm exchangeability); the reviewer's case of 6 wins
    of +0.1 among 42 ties commits at p=0.03125 and its CI excludes 0."""
    alphas = (0.05, 0.025, 0.01)
    for wins in range(8):
        for losses in range(8 - wins):
            for mag in (0.1, 0.5):
                outcomes = (
                    [(0.0, mag)] * wins
                    + [(mag, 0.0)] * losses
                    + [(0.3, 0.3)] * (48 - wins - losses)
                )
                res = _panel(outcomes)
                assert not res.binary and res.decides_by_sign_flip
                for alpha in alphas:
                    assert _agrees(res, alpha), (wins, losses, mag, alpha)


def test_ci_agrees_on_divergent_continuous_panel():
    """1 win of +0.9 against 6 losses of -0.05: the mean diff is positive
    but the win/loss majority is negative. Under the sign-flip permutation
    test, flipping the single +0.9 determines the sign of the sum (64/128
    upper tail, two-sided p = 1.0), so the interval keeps 0."""
    outcomes = [(0.0, 0.9)] + [(0.5, 0.45)] * 6 + [(0.5, 0.5)] * 41
    res = _panel(outcomes)
    assert res.decides_by_sign_flip and res.diff > 0 and res.losses > res.wins
    assert res.p == 1.0
    lo, hi = res.ci(level=0.95)
    assert lo <= 0 <= hi


def test_ci_agrees_with_sign_flip_random_panels():
    """Continuous panels decide by the sign-flip permutation test; the level-
    matched inversion CI must agree with p < alpha at 0 across panel sizes."""
    import random

    rng = random.Random(7)
    checked = 0
    for _ in range(30):
        outcomes = []
        for _i in range(rng.choice((12, 20, 48, 80))):
            base = rng.random()
            mut = min(1.0, max(0.0, base + rng.uniform(-0.4, 0.4)))
            outcomes.append((base, mut))
        res = _panel(outcomes)
        assert res.decides_by_sign_flip
        for alpha in (0.05, 0.025, 0.01):
            assert _agrees(res, alpha)
            checked += 1
    assert checked == 90


def test_reviewer_cases():
    """The two printed examples from the review, verbatim."""
    # continuous: 6 pairs of +0.1 and 42 ties commits at alpha .05
    # (p = .03125); at level .95 the interval must now exclude 0
    res = _panel([(0.4, 0.5)] * 6 + [(0.4, 0.4)] * 42)
    assert res.p == 0.03125 and res.p < 0.05
    lo, hi = res.ci(level=0.95)
    assert lo > 0, (lo, hi)
    # and the second-round review case: small-magnitude continuous wins
    # must keep the interval on the measured scale, containing the diff
    res = _panel([(0.4, 0.45)] * 6 + [(0.4, 0.4)] * 42)
    lo, hi = res.ci(level=0.95)
    assert lo <= res.diff <= hi and lo > 0, (res.diff, lo, hi)
    # binary: 6 wins and 42 ties at the .025 look abstains
    # (p = .03125 > .025); at level .975 the interval must include 0
    res = _panel([(0.0, 1.0)] * 6 + [(1.0, 1.0)] * 42)
    assert res.p == 0.03125 and res.p > 0.025
    lo, hi = res.ci(level=0.975)
    assert lo <= 0 <= hi, (lo, hi)
