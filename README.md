# Adaptive ECG noise cancellation: LMS vs NLMS

EEP55C36 Computational Methods and Algorithms — Final project, Track B.

This project removes 50 Hz reference-correlated interference from synthetic
ECG-like signals with an adaptive FIR filter. The **baseline** is the
least-mean-squares (LMS) noise canceller described by Thakor and Zhu (1991).
The **change** is normalised LMS (NLMS): the coefficient update is divided by
the energy of the current reference vector, so the effective step size no
longer depends on the reference amplitude. Both methods are tuned on
validation recordings and compared on independent test recordings.

**Main result.** With one tuned setting per method, NLMS gives higher output
SNR than LMS at reference scales 1 and 10 and after an abrupt pathway change,
but is about 2.6 dB worse at scale 0.1, where the input is already clean.
Switching off only the normalisation makes all 20 test recordings at scale 10
diverge. See [Results](#results).

![Mean SNR by condition and paired NLMS - LMS difference](results/fig2_snr_comparison.png)

## Contents

- [Repository map](#repository-map)
- [Tested environment](#tested-environment)
- [Installation](#installation)
- [Checks, quick example and full reproduction](#checks-quick-example-and-full-reproduction)
- [Experimental design](#experimental-design)
- [Results](#results)
- [Limitations](#limitations)
- [References](#references)
- [Assistance declaration](#assistance-declaration)

## Repository map

| Path | Content |
|---|---|
| [`src/baseline.py`](src/baseline.py) | LMS baseline `lms(d, r, M, mu)` |
| [`src/modified.py`](src/modified.py) | NLMS modification `nlms(d, r, M, mu, eps)`; the changed line is marked `CHANGE` |
| [`src/data.py`](src/data.py) | Synthetic ECG generator (course guide) with stress options |
| [`src/metrics.py`](src/metrics.py) | MSE and SNR after a warm-up period |
| [`src/stats.py`](src/stats.py) | Paired differences with 95% t confidence intervals |
| [`run_experiments.py`](run_experiments.py) | Tuning, test evaluation, ablation, timing; writes CSV/JSON/NPZ |
| [`plot_results.py`](plot_results.py) | Draws the three figures from saved outputs only |
| [`configs/`](configs) | `smoke.json` (installation check) and `final.json` (submitted results) |
| [`tests/`](tests) | pytest checks, including hand-computed examples |
| [`results/`](results) | Submitted result tables, figures and run metadata |
| [`docs/progress.md`](docs/progress.md) | Development log: decisions, hypothesis, problems found |

There is no optional interface.

## Tested environment

- Windows 11 (10.0.26300), PowerShell
- Python 3.14.10
- Exact package versions in [`requirements.txt`](requirements.txt)
  (main ones: numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0)
- CPU: AMD Ryzen 5 7500F
  no GPU needed

Other operating systems with Python 3.14 should work; only the
virtual-environment activation command differs (see below).

## Installation

```powershell
git clone https://github.com/ShuyanChen1/ecg-adaptive-filtering.git
cd ecg-adaptive-filtering
git checkout v1.0-submission
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.

## Checks, quick example and full reproduction

All commands are run from the repository root with the environment active.
Output directories are created automatically. Times are for the tested machine.

| Step | Command | Time | What you should see |
|---|---|---|---|
| Checks | `python -m pytest` | ~1 s | `27 passed` |
| Smoke run | `python run_experiments.py --config configs/smoke.json` | ~2 s | both methods tuned and compared on 3 test seeds; files in `results/smoke/` |
| Full run | `python run_experiments.py --config configs/final.json` | ~20 s | selected `lms: M=3, mu=0.002` and `nlms: M=3, mu=0.2`; summary table below |
| Figures | `python plot_results.py --results results` | ~3 s | `Wrote 3 figures to results/` |

The smoke run is only an installation check, not a scientific result.

The full run writes to `results/`:

| File | Content |
|---|---|
| `tuning.csv` | Every validation setting: method, M, mu, mean validation SNR, number diverged |
| `results.csv` | One row per test case: condition, seed, method, M, mu, SNR (dB), MSE, diverged |
| `summary.csv` | Paired differences per condition: n, mean, std, 95% CI, wins |
| `timing.csv` | Repeated runtimes per method after one warm-up run |
| `traces.npz` | Example waveforms and tracking errors used by the figures |
| `metadata.json` | Config, selected settings, git commit, Python/package versions, platform |
| `fig*.png` | The three figures (drawn by `plot_results.py`) |

The script prints a warning if code or configs have uncommitted changes, so
that every saved result can be tied to the commit in `metadata.json`.
Re-running gives identical SNR/MSE values (all randomness comes from fixed
seeds); only the runtimes vary slightly.

## Experimental design

**Data.** `make_ecg` (from the course guide) builds a pulse-based ECG-like
signal `s`, a 50 Hz reference `r` with noise, and a measurement
`d = s + (r convolved with an unknown 3-tap pathway) + sensor noise`,
12 s at 250 Hz (3000 samples). The clean signal is used only for metrics.

**Seeds.** Development seeds 0–19 (used while writing code and tests),
validation seeds 100–109 (tuning only), test seeds 1000–1019 (final results
only). The three sets never overlap.

**Conditions.** Reference scale 0.1, 1 and 10 (interference amplitude), plus
two stress cases at scale 1: the pathway switches to a different filter at
6 s, and reference leakage `r <- r + 0.2 s`.

**Tuning.** For each method separately, a grid over filter length
M ∈ {2, 3, 5, 8} and six step sizes (LMS 0.001–0.05, NLMS 0.01–0.5) is
evaluated on all validation recordings at all three scales. The single setting
with the best mean validation SNR is kept; a setting that diverges on any
validation case is excluded. One setting per method models the realistic case
where the reference amplitude is not known in advance.

**Metric.** Primary metric: output SNR in dB,
`10 log10( sum s^2 / sum (e - s)^2 )`, computed after a warm-up of 1 s
(250 samples) fixed in advance. MSE is also saved.

**Statistics.** For each condition the per-recording difference
NLMS − LMS is computed on the same 20 test recordings, and a two-sided 95%
t interval is reported. Recordings, not samples, are the independent units.

**Ablation.** NLMS's selected M and mu are run with the normalisation
switched off (i.e. plain LMS with those settings).

**Timing.** One warm-up run, then 7 timed runs per method on one 3000-sample
recording; there is no separate setup phase.

## Results

Mean output SNR in dB over 20 test recordings
(produced by `run_experiments.py`, see `results/results.csv`):

| Condition | Input | LMS | NLMS | Ablation | NLMS − LMS, mean [95% CI] |
|---|---|---|---|---|---|
| scale 0.1 | 17.2 | 17.3 | 14.8 | 19.6 | −2.56 [−2.74, −2.39] |
| scale 1 | 0.2 | 9.0 | 14.7 | 11.6 | +5.75 [+5.58, +5.92] |
| scale 10 | −19.7 | 11.4 | 12.9 | diverged (20/20) | +1.53 [+1.24, +1.82] |
| pathway change | −2.0 | 2.1 | 12.6 | 10.7 | +10.51 [+10.36, +10.66] |
| leakage | 0.2 | 9.2 | 12.4 | 9.7 | +3.21 [+2.84, +3.58] |

Median runtime per 3000-sample recording: LMS 7.2 ms, NLMS 14.6 ms
(see `results/timing.csv`).

| Figure | Shows |
|---|---|
| ![Example waveforms](results/fig1_example_waveforms.png) | Fig. 1 — 3 s of test seed 1000 at scale 1: input, LMS output and NLMS output against the clean ECG |
| ![SNR comparison](results/fig2_snr_comparison.png) | Fig. 2 — mean SNR per condition and paired NLMS − LMS difference with 95% CI |
| ![Pathway change](results/fig3_pathway_change.png) | Fig. 3 — mean squared error over time when the pathway changes at 6 s |

## Limitations

- Signals are synthetic and simplified; no clinical or real-ECG claim is made.
- Only one interference model (50 Hz with a 3-tap pathway) is tested.
- NLMS makes the output worse than the unfiltered input when interference
  is weak (scale 0.1).
- Reference leakage violates the method's core assumption: NLMS loses
  2.3 dB relative to the leak-free case (part of the ECG is treated as
  interference), while slow-adapting LMS is almost unaffected.
  Normalisation does not fix this.
- Runtime is measured with pure-Python loops on one machine; absolute times
  are not representative of optimised implementations.

## References

- N. V. Thakor and Y.-S. Zhu, "Applications of adaptive filtering to ECG
  analysis: noise cancellation and arrhythmia detection," *IEEE Trans.
  Biomed. Eng.*, 38(8), 785–794, 1991. DOI: 10.1109/10.83591
- J. Nagumo and A. Noda, "A learning method for system identification,"
  *IEEE Trans. Autom. Control*, 12(3), 282–287, 1967 (normalised LMS).
- S. Haykin, *Adaptive Filter Theory*, Pearson (LMS and NLMS background).
- EEP55C36 Track B mathematical guide: data generator, notation and metric
  definitions.

## Assistance declaration


I used an AI assistant Claude during this project. It explained the course guide and the LMS/NLMS methods, helped plan the work and Git workflow, proposed the experimental design (tuning protocol, ablation and stress cases), and drafted supporting code: the stress-case options in the data generator, the metrics and statistics modules, the experiment runner, the plotting script, the unit tests, and drafts of this README and the progress log. Early versions of the LMS and NLMS update loops were also drafted with its help.

I set up the repository and environment, and wrote the first version of the data generator from the course guide. I then re-implemented the core LMS and NLMS update loops myself from the equations and verified them against the existing tests, including the hand-computed examples. I reviewed the supporting code, made all commits, and ran every test and experiment on my own machine; the results in results/ come from those runs.

I have read all AI-drafted code, understand the role of each part, and can explain it's detail.

No other external code, datasets or collaborators were used beyond the references listed above.