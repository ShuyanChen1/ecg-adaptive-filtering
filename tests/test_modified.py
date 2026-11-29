"""Checks for the NLMS modification."""
import numpy as np
import pytest

from src.baseline import lms
from src.data import make_ecg
from src.metrics import snr_db
from src.modified import nlms


def test_hand_computed_single_tap():
    """d = [1, 1], r = [2, 2], M = 1, mu = 0.5, eps = 0.

    n=0: x=2, y=0,   e=1,   w = 0    + 0.5*1*2/4   = 0.25
    n=1: x=2, y=0.5, e=0.5, w = 0.25 + 0.5*0.5*2/4 = 0.375
    """
    e, w = nlms(np.array([1.0, 1.0]), np.array([2.0, 2.0]), M=1, mu=0.5, eps=0.0)
    np.testing.assert_allclose(e, [1.0, 0.5])
    np.testing.assert_allclose(w, [0.375])


def test_equals_lms_when_reference_energy_is_one():
    """With ||x||^2 = 1 at every step the normalisation has no effect."""
    d, r = np.array([1.0, 1.0]), np.array([1.0, 1.0])
    e_n, w_n = nlms(d, r, M=1, mu=0.5, eps=0.0)
    e_l, w_l = lms(d, r, M=1, mu=0.5)
    np.testing.assert_allclose(e_n, e_l)
    np.testing.assert_allclose(w_n, w_l)


def test_zero_reference_is_safe():
    d = np.array([0.3, -1.2, 0.7, 2.0])
    e, w = nlms(d, np.zeros(4), M=3, mu=0.5)
    np.testing.assert_allclose(e, d)
    np.testing.assert_allclose(w, np.zeros(3))


def test_inputs_not_mutated_and_output_shape():
    _, d, r = make_ecg(seed=0, seconds=2)
    d_copy, r_copy = d.copy(), r.copy()
    e, w = nlms(d, r, M=4, mu=0.1)
    assert np.array_equal(d, d_copy) and np.array_equal(r, r_copy)
    assert e.shape == d.shape and w.shape == (4,)
    assert np.all(np.isfinite(e))


def test_stable_at_large_reference_scale():
    """At scale 10 a fixed-step LMS with mu=0.05 diverges; NLMS stays
    finite and improves SNR by a large margin."""
    clean, d, r = make_ecg(seed=0, scale=10.0)
    e, _ = nlms(d, r, M=3, mu=0.2)
    assert np.all(np.isfinite(e))
    assert snr_db(e, clean, warmup=250) > snr_db(d, clean, warmup=250) + 25


def test_rejects_invalid_step_size():
    with pytest.raises(ValueError):
        nlms(np.ones(3), np.ones(3), M=1, mu=2.5)