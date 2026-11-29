"""Checks for the synthetic ECG generator."""
import numpy as np

from src.data import make_ecg


def test_shapes_match_duration():
    clean, measured, reference = make_ecg(seed=0, seconds=12, fs=250)
    assert clean.shape == measured.shape == reference.shape == (3000,)


def test_same_seed_is_reproducible():
    a = make_ecg(seed=0)
    b = make_ecg(seed=0)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_different_seeds_differ():
    clean0, _, _ = make_ecg(seed=0)
    clean1, _, _ = make_ecg(seed=1)
    assert not np.array_equal(clean0, clean1)


def test_outputs_are_finite():
    for signal in make_ecg(seed=0):
        assert np.all(np.isfinite(signal))


def test_scale_changes_reference_only():
    """Scale multiplies the reference; the clean ECG is unchanged."""
    clean1, _, ref1 = make_ecg(seed=0, scale=1.0)
    clean2, _, ref2 = make_ecg(seed=0, scale=2.0)
    np.testing.assert_allclose(clean1, clean2)
    np.testing.assert_allclose(ref2, 2.0 * ref1)