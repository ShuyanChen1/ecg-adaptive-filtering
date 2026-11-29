"""Checks for the LMS baseline."""
import numpy as np
import pytest

from src.baseline import lms
from src.data import make_ecg


def test_hand_computed_single_tap():
    """Course guide example: d = r = [1, 1], M = 1, mu = 0.5."""
    e, w = lms(np.array([1.0, 1.0]), np.array([1.0, 1.0]), M=1, mu=0.5)
    np.testing.assert_allclose(e, [1.0, 0.5])
    np.testing.assert_allclose(w, [0.75])


def test_hand_computed_two_taps():
    """Checks tap order and zero-padding before the recording.

    n=0: x=[1,0], y=0,   e=1,   w=[0.5, 0]
    n=1: x=[1,1], y=0.5, e=1.5, w=[1.25, 0.75]
    """
    e, w = lms(np.array([1.0, 2.0]), np.array([1.0, 1.0]), M=2, mu=0.5)
    np.testing.assert_allclose(e, [1.0, 1.5])
    np.testing.assert_allclose(w, [1.25, 0.75])


def test_zero_reference_leaves_input_unchanged():
    d = np.array([0.3, -1.2, 0.7, 2.0])
    e, w = lms(d, np.zeros(4), M=3, mu=0.1)
    np.testing.assert_allclose(e, d)
    np.testing.assert_allclose(w, np.zeros(3))


def test_inputs_not_mutated_and_output_shape():
    _, d, r = make_ecg(seed=0, seconds=2)
    d_copy, r_copy = d.copy(), r.copy()
    e, w = lms(d, r, M=4, mu=0.01)
    assert np.array_equal(d, d_copy) and np.array_equal(r, r_copy)
    assert e.shape == d.shape and w.shape == (4,)
    assert np.all(np.isfinite(e))


def test_learns_pathway_on_synthetic_ecg():
    """With M=3 the filter should approach the true pathway
    [0.35, -0.15, 0.08] and improve SNR well above the input."""
    clean, d, r = make_ecg(seed=0)
    e, w = lms(d, r, M=3, mu=0.05)
    np.testing.assert_allclose(w, [0.35, -0.15, 0.08], atol=0.03)
    s = slice(250, None)  # skip 1 s warm-up
    snr_in = 10 * np.log10(np.sum(clean[s]**2) / np.sum((d[s] - clean[s])**2))
    snr_out = 10 * np.log10(np.sum(clean[s]**2) / np.sum((e[s] - clean[s])**2))
    assert snr_out > snr_in + 10


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        lms(np.ones(5), np.ones(4), M=2, mu=0.1)