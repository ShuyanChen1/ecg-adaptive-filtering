"""Checks for evaluation metrics using hand-computable examples."""
import numpy as np
import pytest

from src.metrics import mse, snr_db


def test_perfect_estimate():
    clean = np.array([1.0, -2.0, 3.0])
    assert mse(clean, clean) == 0.0
    assert snr_db(clean, clean) == float("inf")


def test_hand_computed_values():
    """clean = [1,1,1,1], error 0.5 everywhere:
    MSE = 0.25; SNR = 10 log10(4 / 1) = 6.0206 dB."""
    clean = np.ones(4)
    estimate = clean + 0.5
    assert mse(estimate, clean) == pytest.approx(0.25)
    assert snr_db(estimate, clean) == pytest.approx(10 * np.log10(4.0))


def test_warmup_excludes_initial_samples():
    clean = np.ones(5)
    estimate = clean.copy()
    estimate[0] = 100.0  # large error only in the warm-up sample
    assert mse(estimate, clean, warmup=1) == 0.0
    assert snr_db(estimate, clean, warmup=1) == float("inf")


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        mse(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        snr_db(np.ones(3), np.ones(3), warmup=3)