"""Run the LMS vs NLMS comparison defined in a JSON config.

Usage:
    python run_experiments.py --config configs/smoke.json
    python run_experiments.py --config configs/final.json

Pipeline:
    1. Tune (M, mu) for each method on validation seeds only, choosing the
       single setting with the best mean SNR over all reference scales
       (a setting that diverges on any validation case is never chosen).
    2. Evaluate the tuned methods on independent test seeds at each scale,
       plus stress cases (pathway change, reference leakage) and an
       ablation (NLMS settings with the normalisation switched off).
    3. Time each method with a warm-up run and repeated timed runs.
    4. Save CSV tables, example traces and run metadata to the config's
       output directory. Figures are drawn from these files by
       plot_results.py.

The clean ECG is used only to compute metrics, never by the filters or
for choosing settings on test data.
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from src.baseline import lms
from src.data import make_ecg
from src.metrics import mse, snr_db
from src.modified import nlms
from src.stats import paired_summary


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_methods(cfg):
    """Map method names to functions f(d, r, M, mu) -> (e, w)."""
    eps = cfg["nlms_eps"]
    return {
        "lms": lms,
        "nlms": lambda d, r, M, mu: nlms(d, r, M, mu, eps=eps),
    }


def run_filter(func, d, r, M, mu):
    """Run one filter; overflow from divergence is allowed, not raised."""
    with np.errstate(all="ignore"):
        e, _ = func(d, r, M, mu)
    return e


def score(e, clean, warmup):
    """Return (snr_db, mse, diverged) for one output signal.

    An output counts as diverged if it, or its error energy, is not finite
    (a very large but finite LMS output can still overflow when squared).
    """
    with np.errstate(all="ignore"):
        if not np.all(np.isfinite(e)):
            return np.nan, np.nan, True
        s, m = snr_db(e, clean, warmup), mse(e, clean, warmup)
    if not (np.isfinite(s) and np.isfinite(m)):
        return np.nan, np.nan, True
    return s, m, False


def recording(cfg, seed, scale, **stress):
    return make_ecg(seed, seconds=cfg["seconds"], fs=cfg["fs"],
                    scale=scale, **stress)


def tune(cfg, methods, warmup):
    """Grid search on validation seeds. Returns (selected, rows)."""
    grids = {"lms": cfg["lms_mu"], "nlms": cfg["nlms_mu"]}
    data = [(scale, seed, recording(cfg, seed, scale))
            for scale in cfg["scales"] for seed in cfg["validation_seeds"]]
    rows, selected = [], {}
    for name, func in methods.items():
        best = None
        for M in cfg["filter_lengths"]:
            for mu in grids[name]:
                snrs, diverged = [], 0
                for _, _, (clean, d, r) in data:
                    s, _, div = score(run_filter(func, d, r, M, mu), clean, warmup)
                    snrs.append(s)
                    diverged += div
                mean = float(np.mean(snrs)) if diverged == 0 else -np.inf
                rows.append({"method": name, "M": M, "mu": mu,
                             "mean_val_snr_db": mean, "n_diverged": diverged})
                if best is None or mean > best[0]:
                    best = (mean, M, mu)
        selected[name] = {"M": best[1], "mu": best[2],
                          "mean_val_snr_db": best[0]}
    return selected, rows


def evaluate(cfg, methods, selected, warmup):
    """Test-set evaluation. Returns one row per (condition, case, method)."""
    conditions = [(f"scale={s:g}", s, {}) for s in cfg["scales"]]
    st = cfg["stress"]
    conditions += [
        ("pathway_change", st["scale"], {"change_at": st["change_at"]}),
        ("leakage", st["scale"], {"leakage": st["leakage"]}),
    ]
    nl = selected["nlms"]
    runs = {  # name -> (function, M, mu)
        "lms": (methods["lms"], selected["lms"]["M"], selected["lms"]["mu"]),
        "nlms": (methods["nlms"], nl["M"], nl["mu"]),
        # Ablation: NLMS settings, normalisation switched off.
        "ablation_no_norm": (lms, nl["M"], nl["mu"]),
    }
    rows = []
    for condition, scale, stress in conditions:
        for seed in cfg["test_seeds"]:
            clean, d, r = recording(cfg, seed, scale, **stress)
            rows.append({"condition": condition, "case": seed,
                         "method": "input", "M": "", "mu": "",
                         "snr_db": snr_db(d, clean, warmup),
                         "mse": mse(d, clean, warmup), "diverged": False})
            for name, (func, M, mu) in runs.items():
                s, m, div = score(run_filter(func, d, r, M, mu), clean, warmup)
                rows.append({"condition": condition, "case": seed,
                             "method": name, "M": M, "mu": mu,
                             "snr_db": s, "mse": m, "diverged": div})
    return rows


def save_traces(cfg, methods, selected, out):
    """Save signals needed for the waveform and tracking figures.

    * example: one test recording at the stress scale (no stress option).
    * tracking: per-sample squared error averaged over all test seeds for
      the pathway-change case, showing how fast each method re-adapts.
    """
    st = cfg["stress"]
    runs = {name: (func, selected[name]["M"], selected[name]["mu"])
            for name, func in methods.items()}
    seed = cfg["test_seeds"][0]
    clean, d, r = recording(cfg, seed, st["scale"])
    traces = {"fs": cfg["fs"], "example_seed": seed,
              "example_scale": st["scale"], "change_at": st["change_at"],
              "example_clean": clean, "example_measured": d}
    for name, (func, M, mu) in runs.items():
        traces[f"example_{name}"] = run_filter(func, d, r, M, mu)
    for name, (func, M, mu) in runs.items():
        sq = np.zeros(int(cfg["seconds"] * cfg["fs"]))
        for s in cfg["test_seeds"]:
            clean, d, r = recording(cfg, s, st["scale"],
                                    change_at=st["change_at"])
            sq += (run_filter(func, d, r, M, mu) - clean) ** 2
        traces[f"tracking_{name}"] = sq / len(cfg["test_seeds"])
    np.savez_compressed(out / "traces.npz", **traces)


def summarise(rows):
    """Paired comparisons per condition (b minus a, in dB)."""
    pairs = [("lms", "nlms"), ("input", "lms"), ("input", "nlms"),
             ("nlms", "ablation_no_norm")]
    out = []
    for condition in dict.fromkeys(r["condition"] for r in rows):
        by_method = {}
        for r in rows:
            if r["condition"] == condition:
                by_method.setdefault(r["method"], []).append(r["snr_db"])
        for a, b in pairs:
            s = paired_summary(by_method[a], by_method[b])
            out.append({"condition": condition, "comparison": f"{b} - {a}",
                        **s})
    return out


def time_methods(cfg, methods, selected):
    """Warm-up once, then time repeated runs on one fixed recording."""
    t = cfg["timing"]
    clean, d, r = recording(cfg, t["seed"], t["scale"])
    rows = []
    for name, func in methods.items():
        M, mu = selected[name]["M"], selected[name]["mu"]
        run_filter(func, d, r, M, mu)  # warm-up, not timed
        for rep in range(t["repeats"]):
            start = time.perf_counter()
            run_filter(func, d, r, M, mu)
            rows.append({"method": name, "repeat": rep, "M": M,
                         "n_samples": len(d),
                         "seconds": time.perf_counter() - start})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git_commit():
    """Current commit hash and whether tracked code/config files differ."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain",
                                "--untracked-files=no", "--",
                                "src", "configs", "run_experiments.py"],
                               capture_output=True, text=True,
                               check=True).stdout.strip() != ""
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="path to JSON config")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    warmup = int(round(cfg["warmup_seconds"] * cfg["fs"]))
    methods = make_methods(cfg)
    sha, dirty = git_commit()
    if dirty:
        print("WARNING: code or configs have uncommitted changes; "
              "these results cannot be tied to a commit.")
    start = time.perf_counter()

    print(f"[1/4] Tuning on {len(cfg['validation_seeds'])} validation seeds ...")
    selected, tuning_rows = tune(cfg, methods, warmup)
    for name, s in selected.items():
        print(f"      {name}: M={s['M']}, mu={s['mu']}, "
              f"mean validation SNR={s['mean_val_snr_db']:.2f} dB")

    print(f"[2/4] Evaluating on {len(cfg['test_seeds'])} test seeds ...")
    result_rows = evaluate(cfg, methods, selected, warmup)
    summary_rows = summarise(result_rows)

    print("[3/4] Timing and saving example traces ...")
    timing_rows = time_methods(cfg, methods, selected)
    save_traces(cfg, methods, selected, out)

    print(f"[4/4] Writing results to {out}/")
    write_csv(out / "tuning.csv", tuning_rows)
    write_csv(out / "results.csv", result_rows)
    write_csv(out / "summary.csv", summary_rows)
    write_csv(out / "timing.csv", timing_rows)
    meta = {"config_file": args.config, "config": cfg, "selected": selected,
            "git_commit": sha, "git_dirty": dirty,
            "python": sys.version, "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(),
            "processor": platform.processor(),
            "total_seconds": time.perf_counter() - start}
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\nNLMS - LMS output SNR (dB), mean [95% CI], NLMS wins / n:")
    for s in summary_rows:
        if s["comparison"] == "nlms - lms":
            print(f"  {s['condition']:<15} {s['mean']:+6.2f} "
                  f"[{s['ci_low']:+6.2f}, {s['ci_high']:+6.2f}]  "
                  f"{s['wins']}/{s['n']}"
                  + (f"  ({s['n_dropped']} dropped)" if s["n_dropped"] else ""))
    print(f"\nDone in {meta['total_seconds']:.1f} s.")


if __name__ == "__main__":
    main()
