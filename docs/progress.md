# Progress log

## 2026-11-16
- Created repository and `feature/ecg-data` branch.

## 2026-11-29
- Baseline: LMS reference-noise canceller. Planned change: normalised
  LMS (NLMS), step size divided by reference-vector energy.
- Hypothesis: NLMS is insensitive to reference scale, so one validated
  setting should work across scales where fixed-step LMS may be slow
  or diverge.
- Added synthetic data generator (from course guide) with pytest checks.
- Tested on Windows, Python 3.14.10.
- Next: implement LMS baseline with hand-computed tests.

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