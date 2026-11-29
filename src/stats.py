"""Paired statistics for comparing two methods on the same test cases."""
import numpy as np
from scipy import stats


def paired_summary(a, b, confidence=0.95):
    """Summarise the paired differences b - a.

    Each pair is one independent test recording, so the differences are
    treated as independent samples (samples *within* a recording are not).

    Parameters
    ----------
    a, b : array_like, shape (K,)
        Metric values of the reference method (a) and the compared
        method (b) on the same K cases. Non-finite pairs are dropped and
        counted.
    confidence : float
        Confidence level of the two-sided t interval.

    Returns
    -------
    dict with keys n, n_dropped, mean, std, ci_low, ci_high, wins.
    ``wins`` counts cases where b > a.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    keep = np.isfinite(a) & np.isfinite(b)
    diff = b[keep] - a[keep]
    n = int(diff.size)
    out = {"n": n, "n_dropped": int(a.size - n),
           "mean": np.nan, "std": np.nan,
           "ci_low": np.nan, "ci_high": np.nan,
           "wins": int(np.sum(diff > 0))}
    if n == 0:
        return out
    out["mean"] = float(diff.mean())
    if n == 1:
        return out
    std = float(diff.std(ddof=1))
    half = stats.t.ppf(0.5 + confidence / 2, df=n - 1) * std / np.sqrt(n)
    out.update(std=std, ci_low=out["mean"] - half, ci_high=out["mean"] + half)
    return out
