"""
Analysis of the falsification results.

usage:  python -m src.analysis
reads:  experiments/ppo_s<seed>[_ft<k>]/<optimizer>/<SPEC>.csv
writes: plots/*.png
"""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EXPERIMENTS_DIR, PLOTS_DIR, SEARCH_RANGES
from src.simulation import FailureCategory

OUT_DIR = PLOTS_DIR / "analysis"

# blue, purple, green: validated to stay distinguishable for colour-blind readers too
SEED_COLORS = {1: "#1b64be", 2: "#b07be8", 3: "#008a17"}
BAD = "red"
GOOD = "green"
SEED_MARKERS = {1: ".", 2: ".", 3: "."}
TEXT_COLOR = "#333333"

# one colour per final state (validated to stay distinguishable for colour-blind readers too)
CAT_COLORS = {
    FailureCategory.LANDED_IN: "#008a17",
    FailureCategory.LANDED_OUT: "#b07be8",
    FailureCategory.CRASH: "#ec4647",
    FailureCategory.DRIFT_AWAY: "#f2a600",
    FailureCategory.HOVERING: "#1b64be",
}
OPT_COLORS = {"dual_annealing": "#1b64be", "uniform_random": "#f47230"}
GRID_COLOR = "#e5e5e5"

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
        df["version"] = int(m[2] or 0)  # 0 = base, 1 = ft1, 2 = ft2, ...
        df["agent"] = path.parent.parent.name
        df["optimizer"] = path.parent.name
        df["specification"] = path.stem
        frames.append(df)
    if not frames:
        raise SystemExit(f"No results found in {EXPERIMENTS_DIR}")

    df = pd.concat(frames, ignore_index=True)
    df["violated"] = df["robustness"] < 0
    return df


# ----------------------------------------------------------------------------- labels


def version_label(version: int) -> str:
    return "base" if version == 0 else "finetuned" if version == 1 else f"finetuned {version}"


def agent_label(agent: str) -> str:
    """ppo_s1 -> 'agent 1 - base', ppo_s1_ft1 -> 'agent 1 - finetuned'."""
    m = re.fullmatch(r"ppo_s(\d+)(?:_ft(\d+))?", agent)
    return f"agent {m[1]} - {version_label(int(m[2] or 0))}" if m else agent


def spec_label(spec: str) -> str:
    """0_LANDING_TIME -> '0\\nLANDING TIME'."""
    number, _, name = spec.partition("_")
    return f"{number}\n{name.replace('_', ' ')}"


def opt_label(opt: str) -> str:
    return opt.replace("_", " ")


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
    """Total number of counterexamples found for each model version, one line per agent."""
    counts = df.groupby(["train_seed", "version"])["violated"].sum().unstack("train_seed")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for seed in counts.columns:
        line = counts[seed].dropna()
        ax.plot(line.index, line.values, color=SEED_COLORS.get(seed, "gray"), lw=2,
                marker=SEED_MARKERS.get(seed, "o"), ms=7, label=f"agent {seed}")
        change = 100 * (line.values[-1] - line.values[0]) / line.values[0] if line.values[0] else 0
        ax.annotate(f"{change:+.0f}%", (line.index[-1], line.values[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=BAD if change>0 else GOOD)

    ax.set_xticks(counts.index, [version_label(v) for v in counts.index])
    ax.set_xlabel("model version", color=TEXT_COLOR)
    ax.set_ylabel("counterexamples found (total)", color=TEXT_COLOR)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.suptitle("Change in failures found after finetuning", color=TEXT_COLOR,
                 fontsize=15, fontweight="bold")
    save_plot("0_counterexamples_per_version")

def plot_counterexamples_change(df: pd.DataFrame) -> None:
    """Change in counterexamples (finetuned - base) per specification, one bar per agent.
    Below zero = fine-tuning removed counterexamples."""
    counts = df.groupby(["specification", "train_seed", "version"])["violated"].sum()
    specs = sorted(df["specification"].unique())
    seeds = sorted(df["train_seed"].unique())
    group_width = len(seeds) + 1

    fig, ax = plt.subplots(figsize=(1.1 * len(specs) + 2, 4.5))
    for i, spec in enumerate(specs):
        for j, seed in enumerate(seeds):
            x = i * group_width + j
            base = counts.get((spec, seed, 0), 0)
            finetuned = counts.get((spec, seed, 1), 0)
            diff = finetuned - base
            ax.bar(x, diff, width=0.85, color=SEED_COLORS.get(seed, "gray"),
                   edgecolor="white", linewidth=1.5, label=f"agent {seed}" if i == 0 else None)
            if diff != 0:
                pct = f"{100 * diff / base:+.0f}%" if base else ""
                ax.text(x, diff, pct, ha="center", va="bottom" if diff > 0 else "top",
                            fontsize=7, color=BAD if diff > 0 else GOOD)
        center = i * group_width + (len(seeds) - 1) / 2
        ax.text(center, -0.04, spec_label(spec), transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=TEXT_COLOR, fontsize=9)

    ax.axhline(0, color=TEXT_COLOR, lw=1)
    ax.set_xticks([])
    ax.set_ylabel("counterexamples: finetuned − base", color=TEXT_COLOR)
    ax.legend(frameon=False)
    style_axes(ax)
    plt.subplots_adjust(bottom=0.2)
    fig.suptitle("Effect of fine-tuning on counterexamples found", color=TEXT_COLOR,
                 fontsize=15, fontweight="bold")
    save_plot("1_counterexamples_change")



def plot_optimizer_comparison(df: pd.DataFrame) -> None:
    """Base models only: % of attempts (optimizer seed x run, all base agents) that found
    at least one counterexample, one bar per optimizer for each specification.
    Each bar is split by agent; the total height is unchanged."""
    base = df[df["version"] == 0]
    attempts = base.groupby(["specification", "optimizer", "train_seed", "seed", "run"])["violated"].any()
    found = attempts.groupby(["specification", "optimizer", "train_seed"]).sum()
    totals = attempts.groupby(["specification", "optimizer"]).count()

    specs = sorted(base["specification"].unique())
    opts = list(OPT_COLORS)
    short = {"dual_annealing": "DA", "uniform_random": "RS"}
    seeds = sorted(base["train_seed"].unique())
    group_width = len(opts) + 1

    fig, ax = plt.subplots(figsize=(1.1 * len(specs) + 2, 4.5))
    bar_x, bar_labels = [], []
    for i, spec in enumerate(specs):
        for j, opt in enumerate(opts):
            x = i * group_width + j
            n_total = totals.get((spec, opt), 0)
            bottom = 0.0
            for seed in seeds:
                pct = 100 * found.get((spec, opt, seed), 0) / n_total if n_total else 0
                ax.bar(x, pct, bottom=bottom, width=0.85, color=SEED_COLORS.get(seed, "gray"),
                       edgecolor="white", linewidth=1.5,
                       label=f"agent {seed}" if i == 0 and j == 0 else None)
                bottom += pct
            n_found = sum(found.get((spec, opt, s), 0) for s in seeds)
            ax.text(x, bottom + 1.5, f"{int(n_found)}/{int(n_total)}", ha="center", va="bottom",
                    fontsize=7, color=TEXT_COLOR)
            bar_x.append(x)
            bar_labels.append(short.get(opt, opt))

        center = i * group_width + (len(opts) - 1) / 2
        ax.text(center, -0.10, spec_label(spec), transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=TEXT_COLOR, fontsize=9)

    ax.set_xticks(bar_x, bar_labels, fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("attempts with a counterexample (%)", color=TEXT_COLOR)
    ax.set_title("DA = dual annealing, RS = random sampling", color=TEXT_COLOR, fontsize=10)
    fig.suptitle("Base models: specifications falsificated by each optimizer", color=TEXT_COLOR,
                 fontsize=15, fontweight="bold")
    ax.legend(frameon=False)
    style_axes(ax)
    plt.subplots_adjust(bottom=0.25)
    save_plot("2_optimizer_comparison_base")


def plot_final_states(df: pd.DataFrame) -> None:
    """Pie chart of the final states, one per agent (random sampling only, unique conditions)."""
    params = list(SEARCH_RANGES)
    rnd = df[df["optimizer"] == "uniform_random"].drop_duplicates(subset=["agent", *params])
    agents = sorted(rnd["agent"].unique())

    cols = min(len(agents), 2)
    rows = int(np.ceil(len(agents) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)

    for ax, agent in zip(axes.flat, agents):
        counts = rnd.loc[rnd["agent"] == agent, "category"].value_counts()
        counts = counts.reindex([c for c in FailureCategory if c in counts.index])  # fixed order
        ax.pie(counts.values, colors=[CAT_COLORS.get(c, "gray") for c in counts.index],
               autopct=lambda pct: f"{pct:.0f}%" if pct >= 3 else "", pctdistance=0.75,
               startangle=90, counterclock=False,
               wedgeprops=dict(edgecolor="white", linewidth=2), textprops=dict(fontsize=8))
        ax.set_title(agent_label(agent), fontsize=9, color=TEXT_COLOR)
    for ax in list(axes.flat)[len(agents):]:
        ax.axis("off")

    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLORS[c]) for c in FailureCategory]
    fig.legend(handles, [c.value.replace("_", " ") for c in FailureCategory], loc="lower center",
               ncol=len(FailureCategory), frameon=False)
    fig.suptitle("Final states over random environmental conditions", color=TEXT_COLOR,
                 fontsize=15, fontweight="bold")
    plt.subplots_adjust(bottom=0.12)
    save_plot("3_final_states")


def plot_convergence(df: pd.DataFrame) -> None:
    """Min robustness found so far vs iterations, dual annealing vs random sampling, one panel per spec."""
    d = df.sort_values("iteration").copy()
    d["best_so_far"] = d.groupby(["specification", "agent", "optimizer", "seed", "run"])["robustness"].cummin()
    specs = sorted(d["specification"].unique())

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, squeeze=False)
    for ax, spec in zip(axes.flat, specs):
        for opt, g in d[d["specification"] == spec].groupby("optimizer"):
            g.groupby("iteration")["best_so_far"].mean().plot(
                ax=ax, color=OPT_COLORS[opt], lw=2, label=opt_label(opt))
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_title(spec_label(spec), fontsize=10, color=TEXT_COLOR)
        ax.set_xlabel("iterations", color=TEXT_COLOR)
        ax.set_ylabel("min robustness", color=TEXT_COLOR)
        style_axes(ax)
    for ax in list(axes.flat)[len(specs):]:
        ax.axis("off")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Optimizer convergence comparison for each specification", color=TEXT_COLOR,
                 fontsize=15, fontweight="bold")
    save_plot("4_convergence")


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    df = load_results()
    plot_counterexamples_per_version(df)
    plot_counterexamples_change(df)
    plot_optimizer_comparison(df)
    plot_final_states(df)
    plot_convergence(df)
