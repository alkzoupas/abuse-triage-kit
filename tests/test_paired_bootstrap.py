"""Known answers for paired detector comparisons on synthetic scores."""

import numpy as np
import pytest

from triage_kit.eval import metrics


@pytest.mark.parametrize("metric", ["ap", "roc"])
def test_identical_detectors_have_zero_difference(metric: str) -> None:
    y = [1, 1, 0, 0]
    scores = [0.8, 0.4, 0.6, 0.2]
    result = metrics.paired_bootstrap(y, scores, scores, list("abcd"), 200, 4, metric)
    assert result == (0.0, (0.0, 0.0))


@pytest.mark.parametrize("metric", ["ap", "roc"])
def test_perfect_ranking_beats_reversed_ranking(metric: str) -> None:
    y = [1] * 10 + [0] * 10
    result = metrics.paired_bootstrap(
        y, y, [1 - v for v in y], list(map(str, range(20))), 500, 4, metric
    )
    assert result[0] > 0
    assert result[1][0] > 0


def test_fixed_seed_is_deterministic() -> None:
    args = ([1, 1, 0, 0], [0.8, 0.4, 0.6, 0.2], [0.7, 0.3, 0.5, 0.1], list("abcd"), 100, 9)
    assert metrics.paired_bootstrap(*args, "ap") == metrics.paired_bootstrap(*args, "ap")


@pytest.mark.parametrize("metric", ["ap", "roc"])
def test_paired_interval_is_narrower_for_correlated_scores(metric: str) -> None:
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(40), np.zeros(40)]
    scores = rng.normal(y, 1)
    other = scores + rng.normal(0, 0.1, len(y))
    units = [str(i) for i in range(len(y))]
    paired = metrics.paired_bootstrap(y, scores, other, units, 1000, 7, metric)[1]
    continuity = metric == "roc"
    a = metrics.bootstrap_metrics(y, scores, units, 1000, 7, continuity)[metric]
    b = metrics.bootstrap_metrics(y, other, units, 1000, 8, continuity)[metric]
    unpaired = metrics.percentile_interval(a - b, 0.05)
    assert paired[1] - paired[0] < unpaired[1] - unpaired[0]
