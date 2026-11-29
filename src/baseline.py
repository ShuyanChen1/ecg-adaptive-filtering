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

    w = np.zeros(M)
    e = np.empty(len(d))
    for n in range(len(d)):
        x = np.zeros(M)
        for j in range(M):
            if n - j >= 0:
                x[j] = r[n - j]
        e[n] = d[n] - w @ x
        w = w + mu * e[n] * x
    return e, w