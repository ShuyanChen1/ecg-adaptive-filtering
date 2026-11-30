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

    
    # Coefficients start at zero, so the first
    # outputs equal the input. They are reset for every recording.
    w = np.zeros(M)
    e = np.empty(len(d))
    # one prediction and one update per sample.
    for n in range(len(d)):
        # Reference vector x_n = [r_n, r_{n-1}, ..., r_{n-M+1}]^T.
        # Samples before the recording starts (n - j < 0) are taken as 0.
        x = np.zeros(M)
        for j in range(M):
            if n - j >= 0:
                x[j] = r[n - j]
            # w @ x predicts the interference from the reference; subtracting
            # it leaves the cleaned ECG estimate e_n = d_n - w^T x_n.
            # Uses w_n BEFORE the update below.
        e[n] = d[n] - w @ x
        # LMS update: stochastic-gradient step on J(w), using the
        # single sample e_n x_n in place of the expectation E[e_n x_n].
        w = w + mu * e[n] * x
    return e, w