"""LMS reference-noise canceller (baseline).

Implements the least-mean-squares adaptive filter from Thakor and Zhu
(1991), following the notation of the EEP55C36 Track B guide.
"""
import numpy as np


def lms(d, r, M, mu):
    """Cancel reference-correlated interference with an LMS filter.

    Parameters
    ----------
    d : ndarray, shape (N,)
        Measured signal d_n = s_n + v_n.
    r : ndarray, shape (N,)
        Reference signal correlated with the interference v_n.
    M : int
        Filter length (number of taps), M >= 1.
    mu : float
        Step size, mu > 0.

    Returns
    -------
    e : ndarray, shape (N,)
        Residual e_n = d_n - w_n^T x_n, the cleaned ECG estimate.
    w : ndarray, shape (M,)
        Final filter coefficients.
    """
    d = np.asarray(d, dtype=float)
    r = np.asarray(r, dtype=float)
    if d.shape != r.shape or d.ndim != 1:
        raise ValueError("d and r must be 1-D arrays of equal length")

    w = np.zeros(M)          # filter coefficients, start at zero
    e = np.empty(len(d))     # output: cleaned signal

    for n in range(len(d)):
        # x_n = [r_n, r_{n-1}, ..., r_{n-M+1}], zero before the recording
        x = np.array([r[n - j] if n >= j else 0.0 for j in range(M)])

        e[n] = d[n] - w @ x  # predict interference, subtract it
        w = w + mu * e[n] * x  # LMS update (after computing e[n])

    return e, w