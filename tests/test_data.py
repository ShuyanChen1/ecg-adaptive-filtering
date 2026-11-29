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


def test_leakage_changes_reference_only():
    clean, d0, r0 = make_ecg(seed=0)
    _, d1, r1 = make_ecg(seed=0, leakage=0.2)
    assert np.array_equal(d0, d1)  # interference is unaffected
    np.testing.assert_allclose(r1 - r0, 0.2 * clean, atol=1e-12)


def test_pathway_change_only_after_switch_time():
    _, d0, r0 = make_ecg(seed=0)
    _, d1, r1 = make_ecg(seed=0, change_at=6.0)
    switch = 6 * 250
    assert np.array_equal(d0[:switch], d1[:switch])
    assert not np.allclose(d0[switch:], d1[switch:])
    assert np.array_equal(r0, r1)  # reference is unaffected


def test_defaults_match_no_stress():
    a = make_ecg(seed=3)
    b = make_ecg(seed=3, change_at=None, leakage=0.0)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)