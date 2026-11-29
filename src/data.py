import numpy as np

def make_ecg(seed, seconds=12, fs=250, scale=1.0):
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
        Amplitude of the reference (and therefore of the interference).

    Returns
    -------
    clean : ndarray, shape (N,)
        Ground-truth ECG s_n, with N = int(seconds * fs). Never given to
        the filters; used only for evaluation.
    measured : ndarray, shape (N,)
        d_n = s_n + interference + small sensor noise.
    reference : ndarray, shape (N,)
        r_n, 50 Hz sinusoid plus noise; the interference is r convolved
        with an unknown 3-tap pathway.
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
    reference = scale * (
        np.sin(2*np.pi*50*t+phase)
        + 0.2*rng.normal(size=len(t)))

    pathway = np.array([0.35, -0.15, 0.08])
    interference = np.convolve(
        reference, pathway, mode="full")[:len(t)]
    measured = clean + interference
    measured += 0.02*rng.normal(size=len(t))
    return clean, measured, reference
