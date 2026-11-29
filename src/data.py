"""Synthetic ECG-like signals for reference-noise cancellation.

The generator follows the EEP55C36 Track B mathematical guide (course
material). It is a simplified pulse model, not a physiological simulator.
Two optional stress options are added: a pathway that changes during the
recording, and leakage of the clean ECG into the reference.
"""
import numpy as np

PATHWAY = np.array([0.35, -0.15, 0.08])
CHANGED_PATHWAY = np.array([-0.30, 0.20, 0.10])


def make_ecg(seed, seconds=12, fs=250, scale=1.0,
             change_at=None, leakage=0.0):
    """Generate one synthetic recording.

    Parameters
    ----------
    seed : int
        Seed for numpy's default_rng; the same seed gives identical output.
    seconds : float
        Recording length in seconds.
    fs : int
        Sample rate in Hz.
    scale : float
        Amplitude of the interference source (and therefore of the reference).
    change_at : float or None
        If given, the interference pathway switches from PATHWAY to
        CHANGED_PATHWAY at this time in seconds (stress case).
    leakage : float
        Fraction of the clean ECG added to the returned reference,
        r <- r + leakage * s (violates the uncorrelated assumption).

    Returns
    -------
    clean : ndarray, shape (N,)
        Ground-truth ECG s_n, with N = int(seconds * fs). Never given to
        the filters; used only for evaluation.
    measured : ndarray, shape (N,)
        d_n = s_n + interference + small sensor noise.
    reference : ndarray, shape (N,)
        r_n: 50 Hz sinusoid plus noise (plus leakage * s_n if requested).
        The interference is the leak-free source convolved with the pathway.

    With the default options the output is identical to the course-guide
    generator for the same seed.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds*fs)) / fs
    clean = np.zeros_like(t)
    interval = rng.uniform(0.75, 1.05)

    pulses = [(0.12, -0.18, 0.035),
              (-0.15, -0.035, 0.012),
              (1.0, 0.0, 0.016),
              (-0.25, 0.035, 0.014),
              (0.30, 0.24, 0.065)]

    for beat in np.arange(0.6, seconds-0.4, interval):
        for amplitude, offset, width in pulses:
            clean += amplitude * np.exp(
                -0.5*((t-beat-offset)/width)**2)

    phase = rng.uniform(0, 2*np.pi)
    source = scale * (
        np.sin(2*np.pi*50*t+phase)
        + 0.2*rng.normal(size=len(t)))

    interference = np.convolve(
        source, PATHWAY, mode="full")[:len(t)]
    if change_at is not None:
        changed = np.convolve(
            source, CHANGED_PATHWAY, mode="full")[:len(t)]
        switch = t >= change_at
        interference[switch] = changed[switch]

    measured = clean + interference
    measured += 0.02*rng.normal(size=len(t))
    reference = source + leakage * clean
    return clean, measured, reference