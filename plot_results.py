"""Draw the report figures from saved experiment outputs.

Usage:
    python plot_results.py --results results

Reads results.csv, summary.csv and traces.npz written by run_experiments.py
and writes three PNG figures into the same directory. No experiment is
re-run here, so the figures always match the saved numbers.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import numpy as np

# Fixed colour per method (colour-blind-checked categorical order);
# the unfiltered input is a neutral grey reference.
STYLE = {
    "input": {"color": "#9c9c9c", "marker": "s", "label": "Unfiltered input"},
    "lms": {"color": "#257de0", "marker": "o", "label": "LMS (baseline)"},
    "nlms": {"color": "#f47230", "marker": "D", "label": "NLMS (modified)"},
    "ablation_no_norm": {"color": "#00b894", "marker": "^",
                         "label": "Ablation: NLMS settings, no normalisation"},
}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 200,
})


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def as_float(value):
    try:
        return float(value)
    except ValueError:
        return np.nan


def fig_example(traces, out):
    """Figure 1: one representative test recording."""
    fs = int(traces["fs"])
    t = np.arange(len(traces["example_clean"])) / fs
    window = (t >= 4.0) & (t < 7.0)
    panels = [("example_measured", "Measured d (input)", "input"),
              ("example_lms", "LMS output e", "lms"),
              ("example_nlms", "NLMS output e", "nlms")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 5), sharex=True,
                             sharey=True)
    for ax, (key, title, method) in zip(axes, panels):
        ax.plot(t[window], traces["example_clean"][window], color=TEXT,
                linewidth=1.0, label="Clean ECG (truth)")
        ax.plot(t[window], traces[key][window], color=STYLE[method]["color"],
                linewidth=1.0, alpha=0.9, label=title)
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-0.6, 1.7)  # headroom so the legend clears the trace
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Test seed {int(traces['example_seed'])}, reference scale "
                 f"{float(traces['example_scale']):g}: 3 s excerpt",
                 color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "fig1_example_waveforms.png")
    plt.close(fig)


def fig_comparison(results, summary, out):
    """Figure 2: mean SNR per condition, and paired NLMS - LMS difference."""
    conditions = list(dict.fromkeys(r["condition"] for r in results))
    methods = ["input", "lms", "nlms", "ablation_no_norm"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(conditions))
    offsets = np.linspace(-0.27, 0.27, len(methods))
    for off, m in zip(offsets, methods):
        means, n_div = [], []
        for c in conditions:
            vals = np.array([as_float(r["snr_db"]) for r in results
                             if r["condition"] == c and r["method"] == m])
            n_div.append(int(np.sum(~np.isfinite(vals))))
            means.append(np.nanmean(vals) if np.any(np.isfinite(vals))
                         else np.nan)
        st = STYLE[m]
        ax1.plot(x + off, means, linestyle="none", marker=st["marker"],
                 markersize=7, color=st["color"], markeredgecolor="white",
                 markeredgewidth=1.0, label=st["label"])
        for xi, mean, nd in zip(x + off, means, n_div):
            if nd:  # mark diverged cases explicitly, never silently drop
                ax1.annotate(f"{nd}/{len(vals)}\ndiverged", (xi, 0),
                             ha="center", va="bottom", fontsize=7,
                             color=MUTED)
    ax1.set_xticks(x, [c.replace("_", " ") for c in conditions],
                   rotation=20)
    ax1.set_ylabel("Mean output SNR after warm-up (dB)")
    ax1.set_title("SNR by condition (20 test recordings each)", color=TEXT)
    handles, labels = ax1.get_legend_handles_labels()

    rows = [s for s in summary if s["comparison"] == "nlms - lms"]
    mean = np.array([as_float(s["mean"]) for s in rows])
    lo = np.array([as_float(s["ci_low"]) for s in rows])
    hi = np.array([as_float(s["ci_high"]) for s in rows])
    y = np.arange(len(rows))[::-1]
    ax2.axvline(0, color=MUTED, linewidth=1.0)
    ax2.errorbar(mean, y, xerr=[mean - lo, hi - mean], fmt="D",
                 color=STYLE["nlms"]["color"], ecolor=TEXT, elinewidth=1.2,
                 capsize=3, markersize=6, markeredgecolor="white")
    for yi, m_, h in zip(y, mean, hi):
        ax2.annotate(f"{m_:+.1f}", (h, yi), xytext=(4, 0),
                     textcoords="offset points", va="center", fontsize=8,
                     color=TEXT)
    ax2.set_yticks(y, [s["condition"].replace("_", " ") for s in rows])
    ax2.set_xlabel("NLMS - LMS SNR (dB), mean and 95% CI")
    ax2.set_title("Paired difference", color=TEXT)
    ax2.grid(axis="y", visible=False)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig2_snr_comparison.png")
    plt.close(fig)


def fig_tracking(traces, out):
    """Figure 3: re-adaptation after an abrupt pathway change."""
    fs = int(traces["fs"])
    n = len(traces["tracking_lms"])
    t = np.arange(n) / fs
    # Trailing 0.2 s moving average: each point uses only past samples, so
    # the error cannot appear to rise before the change. Edges are trimmed.
    k = int(0.2 * fs)
    kernel = np.ones(k) / k
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for m in ["lms", "nlms"]:
        smooth = np.convolve(traces[f"tracking_{m}"], kernel, mode="valid")
        ax.semilogy(t[k - 1:], smooth, color=STYLE[m]["color"], linewidth=2,
                    label=STYLE[m]["label"])
    ax.axvline(float(traces["change_at"]), color=MUTED, linestyle="--",
               linewidth=1)
    ax.annotate("pathway\nchanges", (float(traces["change_at"]), 0.04),
                xycoords=("data", "axes fraction"), xytext=(-4, 0),
                textcoords="offset points", ha="right", color=MUTED,
                fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Squared error (log scale)")
    ax.set_title("Stress case: mean squared error over 20 test recordings",
                 color=TEXT)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig3_pathway_change.png")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results",
                        help="directory written by run_experiments.py")
    args = parser.parse_args(argv)
    out = Path(args.results)
    results = read_csv(out / "results.csv")
    summary = read_csv(out / "summary.csv")
    traces = np.load(out / "traces.npz")
    fig_example(traces, out)
    fig_comparison(results, summary, out)
    fig_tracking(traces, out)
    print(f"Wrote 3 figures to {out}/")


if __name__ == "__main__":
    main()
