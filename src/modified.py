"""Normalised LMS (NLMS) reference-noise canceller (modification).

Identical to the LMS baseline except for one step: the coefficient update
is divided by the energy of the current reference vector, eps + x_n^T x_n.
NLMS is a standard extension of LMS (Nagumo and Noda, 1967; see also
Haykin, Adaptive Filter Theory).
"""
import numpy as np


def nlms(d, r, M, mu, eps=1e-8):
    """Cancel reference-correlated interference with a normalised LMS filter.

    Parameters
    ----------
    d : ndarray, shape (N,)
        Measured signal d_n = s_n + v_n.
    r : ndarray, shape (N,)
        Reference signal correlated with the interference v_n.
    M : int
        Filter length (number of taps), M >= 1.
    mu : float
        Normalised step size, 0 < mu < 2.
    eps : float
        Small non-negative regulariser preventing division by zero
        when the reference vector is (nearly) zero.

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
    if not 0 < mu < 2:
        raise ValueError("NLMS step size mu must satisfy 0 < mu < 2")
    if eps < 0:
        raise ValueError("eps must be non-negative")

    w = np.zeros(M)
    e = np.empty(len(d))

    for n in range(len(d)):
        x = np.array([r[n - j] if n >= j else 0.0 for j in range(M)])

        e[n] = d[n] - w @ x
        # CHANGE vs baseline: step size divided by reference energy
        w = w + mu / (eps + x @ x) * e[n] * x

    return e, w