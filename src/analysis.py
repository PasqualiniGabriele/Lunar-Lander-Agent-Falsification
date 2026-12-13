"""
Analysis of the falsification results, one plot at a time.

usage:  python -m src.analysis
reads:  experiments/ppo_s<seed>[_ft<k>]/<optimizer>/<SPEC>.csv
writes: plots/analysis/*.png
"""
import re

import matplotlib.pyplot as plt
import pandas as pd

from src.config import EXPERIMENTS_DIR, PLOTS_DIR

import numpy as np
from matplotlib.patches import Ellipse

from src.config import AGENTS, SEARCH_RANGES
from src.finetune import fit_distributions, lineage

OUT_DIR = PLOTS_DIR / "analysis"

# blue, purple, green: validated to stay distinguishable for colour-blind readers too
SEED_COLORS = {1: "#1b64be", 2: "#b07be8", 3: "#008a17"}
SEED_MARKERS = {1: ".", 2: ".", 3: "."}
TEXT_COLOR = "#333333"
OPT_COLORS = {"dual_annealing": "#1b64be", "uniform_random": "#f47230"}
GRID_COLOR = "#e5e5e5"
CEX_COLOR = "#1b64be"   # counterexamples
FIT_COLOR = "#f47230"   # fitted Gaussian

# ----------------------------------------------------------------------------- data

def load_results() -> pd.DataFrame:
    """Every simulation of every agent in experiments/, with its training seed and version."""
    frames = []
    for path in EXPERIMENTS_DIR.glob("*/*/*.csv"):
        m = re.fullmatch(r"ppo_s(\d+)(?:_ft(\d+))?", path.parent.parent.name)
        if not m:
            continue
        df = pd.read_csv(path)
        df["train_seed"] = int(m[1])
        df["version"] = int(m[2] or 0)          # 0 = base, 1 = ft1, 2 = ft2, ...
        df["agent"] = path.parent.parent.name
        df["optimizer"] = path.parent.name
        df["specification"] = path.stem
        frames.append(df)
    if not frames:
        raise SystemExit(f"No results found in {EXPERIMENTS_DIR}")

    df = pd.concat(frames, ignore_index=True)
    df["violated"] = df["robustness"] < 0
    return df


def version_label(version: int) -> str:
    return "base" if version == 0 else f"ft{version}"


# ----------------------------------------------------------------------------- style

def style_axes(ax) -> None:
    ax.grid(axis="y", color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR)


def save_plot(name: str) -> None:
    path = OUT_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------------- plots

def plot_counterexamples_per_version(df: pd.DataFrame) -> None:
    """Total number of counterexamples found for each model version, one line per training seed."""
    counts = df.groupby(["train_seed", "version"])["violated"].sum().unstack("train_seed")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for seed in counts.columns:
        line = counts[seed].dropna()
        ax.plot(line.index, line.values, color=SEED_COLORS.get(seed, "gray"), lw=2,
                marker=SEED_MARKERS.get(seed, "o"), ms=7, label=f"seed {seed}")
        ax.annotate(f"seed {seed}", (line.index[-1], line.values[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXT_COLOR)

    ax.set_xticks(counts.index, [version_label(v) for v in counts.index])
    ax.set_xlabel("model version", color=TEXT_COLOR)
    ax.set_ylabel("counterexamples found (total)", color=TEXT_COLOR)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    style_axes(ax)
    save_plot("1_counterexamples_per_version")

def plot_counterexamples_per_spec(df: pd.DataFrame) -> None:
    """For each specification: one stacked bar per model version, one segment per training seed."""
    counts = df.groupby(["specification", "version", "train_seed"])["violated"].sum()
    specs = sorted(df["specification"].unique())
    versions = sorted(df["version"].unique())
    seeds = sorted(df["train_seed"].unique())

    group_width = len(versions) + 1            # one empty slot between specifications
    fig, ax = plt.subplots(figsize=(1.3 * len(specs) * len(versions) / 2 + 2, 4.5))

    bar_x, bar_labels = [], []
    for i, spec in enumerate(specs):
        for j, version in enumerate(versions):
            x = i * group_width + j
            bottom = 0
            for seed in seeds:
                value = counts.get((spec, version, seed), 0)
                ax.bar(x, value, bottom=bottom, width=0.85, color=SEED_COLORS.get(seed, "gray"),
                       edgecolor="white", linewidth=1.5,
                       label=f"seed {seed}" if i == 0 and j == 0 else None)
                bottom += value
            bar_x.append(x)
            bar_labels.append(version_label(version))

        # specification name under its group of bars
        center = i * group_width + (len(versions) - 1) / 2
        ax.text(center, -0.13, spec, transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=TEXT_COLOR, fontsize=9)

    ax.set_xticks(bar_x, bar_labels, fontsize=8)
    ax.set_ylabel("counterexamples found (total)", color=TEXT_COLOR)
    ax.legend(frameon=False, title="training seed")
    style_axes(ax)
    plt.subplots_adjust(bottom=0.25)
    save_plot("2_counterexamples_per_spec")

def draw_ellipse(ax, mean, cov, n_std, **kwargs) -> None:
    """n_std-sigma ellipse of a 2D Gaussian."""
    values, vectors = np.linalg.eigh(cov)                 # ascending eigenvalues
    angle = np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1]))
    width, height = 2 * n_std * np.sqrt(values[-1]), 2 * n_std * np.sqrt(values[0])
    ax.add_patch(Ellipse(mean, width, height, angle=angle, fill=False, **kwargs))


def plot_gaussian_fit(agent: str) -> None:
    """Corner plot per specification: random-sampling counterexamples vs the distribution used
    for fine-tuning (Gaussian: 1σ/2σ ellipses; KDE: density curve, the points are the kernels)."""
    names = list(SEARCH_RANGES)
    n = len(names)
    distributions = fit_distributions(agent)              # same distributions as finetune.py

    for spec, (centers, cov, count) in distributions.items():
        gaussian = len(centers) == 1
        points = centers
        if gaussian:   # reload the counterexamples that produced the Gaussian
            paths = [p for a in lineage(agent)
                     for p in (EXPERIMENTS_DIR / a).glob(f"uniform_random/{spec}.csv")]
            df = pd.concat(pd.read_csv(p) for p in paths)
            points = df.loc[df["robustness"] < 0, names].drop_duplicates().to_numpy()

        fig, axes = plt.subplots(n, n, figsize=(2.2 * n, 2.2 * n))
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                    continue
                lo_j, hi_j = SEARCH_RANGES[names[j]]

                if i == j:   # histogram + 1D density of the fitted distribution
                    ax.hist(points[:, i], bins=20, range=(lo_j, hi_j), density=True,
                            color=CEX_COLOR, alpha=0.6, edgecolor="white")
                    xs = np.linspace(lo_j, hi_j, 300)
                    sd = np.sqrt(cov[i, i])
                    density = np.mean([np.exp(-0.5 * ((xs - c[i]) / sd) ** 2) for c in centers], axis=0)
                    ax.plot(xs, density / (sd * np.sqrt(2 * np.pi)), color=FIT_COLOR, lw=2)
                    ax.set_yticks([])
                else:        # scatter (+ 1σ / 2σ ellipses for the Gaussian)
                    lo_i, hi_i = SEARCH_RANGES[names[i]]
                    ax.scatter(points[:, j], points[:, i], s=6, alpha=0.4, color=CEX_COLOR, lw=0)
                    if gaussian:
                        sub_cov = cov[np.ix_([j, i], [j, i])]
                        draw_ellipse(ax, centers[0][[j, i]], sub_cov, 1, color=FIT_COLOR, lw=1.5)
                        draw_ellipse(ax, centers[0][[j, i]], sub_cov, 2, color=FIT_COLOR, lw=1.5, ls="--")
                    ax.set_ylim(lo_i, hi_i)

                ax.set_xlim(lo_j, hi_j)
                ax.tick_params(labelsize=7, colors=TEXT_COLOR)
                if i == n - 1:
                    ax.set_xlabel(names[j], fontsize=8, color=TEXT_COLOR)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(names[i], fontsize=8, color=TEXT_COLOR)
                elif j > 0:
                    ax.set_yticklabels([])

        kind = "Gaussian (solid 1σ, dashed 2σ)" if gaussian else "KDE"
        fig.suptitle(f"{agent} | {spec}: {count} random counterexamples vs fitted {kind}",
                     color=TEXT_COLOR)
        save_plot(f"3_gaussian/{agent}/{spec}")


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    df = load_results()
    plot_counterexamples_per_version(df)
    plot_counterexamples_per_spec(df)
    for agent in AGENTS:
        plot_gaussian_fit(agent)
    print(f"plots saved to {OUT_DIR}")