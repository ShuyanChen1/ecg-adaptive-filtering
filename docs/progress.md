# Progress log

## 2026-11-16
- Created repository and `feature/ecg-data` branch.

## 2026-11-29
- Selected Track B: adaptive ECG noise cancellation (Thakor & Zhu, 1991).
- Baseline: LMS reference-noise canceller. Planned change: normalised
  LMS (NLMS), step size divided by reference-vector energy.
- Hypothesis: NLMS is insensitive to reference scale, so one validated
  setting should work across scales where fixed-step LMS may be slow
  or diverge.
- Added synthetic data generator (from course guide) with pytest checks.
- Tested on Windows, Python 3.14.10.

### Baseline
- Implemented LMS baseline (`src/baseline.py`) following the course guide
  notation; prediction and residual are computed before the weight update.
- Verification (`tests/test_baseline.py`):
  - hand-computed 1-tap and 2-tap examples (checks tap order and
    zero-padding before the recording);
  - zero reference leaves the input unchanged;
  - inputs are not mutated; output shape and finiteness;
  - on development seed 0 with M=3, mu=0.05, weights converge close to the
    true pathway [0.35, -0.15, 0.08] and SNR rises from about -0.3 dB to
    about 16.5 dB.
- Added MSE and SNR metrics (`src/metrics.py`) with a warm-up period.
  Warm-up fixed in advance at 1 s (250 samples) for all methods.
- Next: add stress cases (changing pathway, reference leakage) to the
  data generator, then implement NLMS.
  
### Stress cases
- Added stress options to the data generator: pathway change at a given
  time, and reference leakage r <- r + leakage * s. Default outputs are
  unchanged. Found that comparing r1 - r0 with 0.2 * s needs an absolute
  tolerance: tiny ECG values (~1e-33) vanish when added to r (~0.5).

### Modification: NLMS
- Exact change: the LMS update w <- w + mu e_n x_n becomes
  w <- w + mu / (eps + x_n^T x_n) e_n x_n (one line in `src/modified.py`).
  Everything else (initialisation, prediction-before-update, zero padding)
  is identical to the baseline.
- Attribution: standard NLMS (Nagumo and Noda, 1967; Haykin, Adaptive
  Filter Theory). Not a novel method.
- Hypothesis: LMS effective step size scales with reference power, so one
  fixed mu cannot be both stable at large scale and fast at small scale.
  NLMS removes this dependence, so one validated mu should work across
  reference scales.
- Predicted to help: large or unknown reference scale (LMS diverges or
  must use a very small mu).
- Predicted to hurt: weak interference, where the input is already clean
  and the extra adaptation noise of a larger normalised step can make the
  output worse than the input; also slightly more computation per sample.
- Development check (seed 0, M=3, single mu per method): at scale 10 LMS
  with mu=0.05 diverges, NLMS with mu=0.2 stays stable (about 12 dB).
  At scale 0.1 NLMS (about 14 dB) is below the unfiltered input
  (about 17 dB). Final conclusions will come from independent test seeds.
- Next: experiment runner, validation-based tuning, configs.