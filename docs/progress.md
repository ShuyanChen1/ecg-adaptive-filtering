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