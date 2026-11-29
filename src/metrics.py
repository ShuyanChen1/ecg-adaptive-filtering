"""Evaluation metrics for ECG noise cancellation.

All metrics compare an estimate with the clean synthetic ECG and ignore
the first `warmup` samples, during which the adaptive filter is still
converging. Definitions follow the EEP55C36 Track B guide.
"""
import numpy as np


def _evaluated_errors(estimate, clean, warmup):
    estimate = np.asarray(estimate, dtype=float)
    clean = np.asarray(clean, dtype=float)
    if estimate.shape != clean.shape or estimate.ndim != 1:
        raise ValueError("estimate and clean must be 1-D arrays of equal length")
    if not 0 <= warmup < len(clean):
        raise ValueError("warmup must be in [0, len(clean))")
    return estimate[warmup:] - clean[warmup:], clean[warmup:]


def mse(estimate, clean, warmup=0):
    """Mean squared error after the warm-up period (smaller is better).

    Parameters
    ----------
    estimate, clean : ndarray, shape (N,)
        Estimated signal (e.g. LMS output e) and ground-truth clean ECG.
    warmup : int
        Number of initial samples excluded from evaluation.
    """
    error, _ = _evaluated_errors(estimate, clean, warmup)
    return float(np.mean(error ** 2))


def snr_db(estimate, clean, warmup=0):
    """Signal-to-noise ratio in dB after the warm-up (larger is better).

    SNR = 10 log10( sum s_n^2 / sum (s_hat_n - s_n)^2 ).
    Returns +inf when the error is exactly zero.
    """
    error, clean_part = _evaluated_errors(estimate, clean, warmup)
    error_energy = np.sum(error ** 2)
    if error_energy == 0:
        return float("inf")
    return float(10 * np.log10(np.sum(clean_part ** 2) / error_energy))