"""Checks for paired statistics."""
import numpy as np
import pytest

from src.stats import paired_summary


def test_hand_computed_interval():
    """Differences [1, 2, 3]: mean 2, sample std 1,
    95% t interval = 2 +/- 4.3027 / sqrt(3)."""
    s = paired_summary([0, 0, 0], [1, 2, 3])
    assert s["n"] == 3 and s["wins"] == 3
    assert s["mean"] == pytest.approx(2.0)
    assert s["std"] == pytest.approx(1.0)
    half = 4.302652729911275 / np.sqrt(3)
    assert s["ci_low"] == pytest.approx(2.0 - half)
    assert s["ci_high"] == pytest.approx(2.0 + half)


def test_identical_methods_give_zero_difference():
    x = np.array([5.0, 7.0, 9.0])
    s = paired_summary(x, x)
    assert s["mean"] == 0.0 and s["ci_low"] == 0.0 and s["ci_high"] == 0.0


def test_non_finite_pairs_are_dropped_and_counted():
    s = paired_summary([1.0, np.nan, 1.0], [2.0, 2.0, 3.0])
    assert s["n"] == 2 and s["n_dropped"] == 1
    assert s["mean"] == pytest.approx(1.5)
