"""
Analysis of the falsification results.

usage: python -m src.analysis
for every agent in AGENTS (config):
reads:  experiments/<agent>/seed_*/<optimizer>/<SPEC>.csv
writes: experiments/<agent>/summary.csv, plots/<agent>/*.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import AGENTS, EXPERIMENTS_DIR, PLOTS_DIR

# folders of the agent being analysed (set in __main__)
experiments_dir = EXPERIMENTS_DIR
plots_dir = PLOTS_DIR


OPT_COLORS = {"dual_annealing": "tab:blue", "uniform_random": "tab:orange"}
CAT_COLORS = {"crash": "tab:red", "drift_away": "tab:purple",
              "hovering": "tab:olive", "landed": "lightgray"}
ATTEMPT = ["specification", "optimizer", "seed", "run"]   # one falsification attempt


def load_all() -> tuple[pd.DataFrame, list[str]]:
    """All simulations from all CSVs, plus the list of environmental parameters."""
    frames = []
    for path in sorted(experiments_dir.glob("seed_*/*/*.csv")):
        df = pd.read_csv(path)
        df["optimizer"] = path.parent.name
        df["specification"] = path.stem
        df["seed"] = path.parent.parent.name.removeprefix("seed_")
        frames.append(df)
    if not frames:
        raise SystemExit(f"No results found in {experiments_dir}")

    df = pd.concat(frames, ignore_index=True)
    cols = list(df.columns)
    params = cols[cols.index("iteration") + 1: cols.index("robustness")]
    df["violated"] = df["robustness"] < 0
    return df, params


def save_summary(df: pd.DataFrame, params: list[str]) -> None:
    """One row per (optimizer, specification, seed) -> experiments/summary.csv"""
    rows = []
    for (opt, spec, seed), g in df.groupby(["optimizer", "specification", "seed"]):
        cex = g[g["violated"]]
        worst = g.loc[g["robustness"].idxmin()]
        rows.append({
            "optimizer": opt,
            "specification": spec,
            "seed": seed,
            "sims_to_first_counterexample": int(cex["iteration"].min()) + 1 if len(cex) else None,
            "min_robustness": round(worst["robustness"], 3),
            **{p: round(worst[p], 3) for p in params},
            "failure_category": worst["category"],
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(experiments_dir / "summary.csv", index=False)


def save_plot(name: str) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{name}.png", dpi=150)
    plt.close()



def plot_falsification_rate(df: pd.DataFrame) -> None:
    """Fraction of attempts that falsified each specification, per optimizer."""
    rate = (df.groupby(ATTEMPT)["violated"].any()
            .groupby(["specification", "optimizer"]).mean().unstack())
    rate.plot.bar(color=OPT_COLORS, ylim=(0, 1), ylabel="falsified attempts (fraction)")
    save_plot("1_falsification_rate")


def plot_sims_to_first_counterexample(df: pd.DataFrame) -> None:
    """Mean number of simulations needed to find the first counterexample."""
    first = df[df["violated"]].groupby(ATTEMPT)["iteration"].min() + 1
    first.groupby(["specification", "optimizer"]).mean().unstack().plot.bar(
        color=OPT_COLORS, ylabel="simulations to first counterexample")
    save_plot("2_sims_to_first_counterexample")


def plot_convergence(df: pd.DataFrame) -> None:
    """Best robustness found so far vs number of simulations."""
    df = df.sort_values([*ATTEMPT, "iteration"]).copy()
    df["best_so_far"] = df.groupby(ATTEMPT)["robustness"].cummin()

    specs = sorted(df["specification"].unique())
    fig, axes = plt.subplots(len(specs), 1, figsize=(7, 2.2 * len(specs)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, spec in zip(axes, specs):
        for opt, g in df[df["specification"] == spec].groupby("optimizer"):
            g.groupby("iteration")["best_so_far"].mean().plot(
                ax=ax, color=OPT_COLORS.get(opt), label=opt)
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_title(spec, fontsize=9)
        ax.set_ylabel("best robustness")
    axes[0].legend()
    axes[-1].set_xlabel("simulations")
    save_plot("3_convergence")


def plot_counterexample_conditions(df: pd.DataFrame, params: list[str]) -> None:
    """Mean ± std of each parameter among counterexamples (0 = range min, 1 = range max)."""
    norm = (df[params] - df[params].min()) / (df[params].max() - df[params].min())
    cex = norm[df["violated"]].assign(specification=df.loc[df["violated"], "specification"])
    stats = cex.groupby("specification")
    stats.mean().plot.bar(yerr=stats.std(), capsize=2, ylim=(0, 1.2),
                          ylabel="position in search range")
    save_plot("4_counterexample_conditions")


def plot_correlation(df: pd.DataFrame, params: list[str]) -> None:
    """Spearman correlation between each parameter and robustness, per specification."""
    corr = df.groupby("specification").apply(
        lambda g: g[params].corrwith(g["robustness"], method="spearman")
        if g["robustness"].nunique() > 1 else pd.Series(np.nan, index=params))

    fig, ax = plt.subplots(figsize=(1.2 * len(params) + 2, 0.5 * len(corr) + 1.5))
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(params)), params, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="correlation with robustness")
    save_plot("5_correlation")


def plot_outcome_categories(df: pd.DataFrame) -> None:
    """Outcome categories among counterexamples, per optimizer ('landed' = no physical failure)."""
    cats = (df[df["violated"]].groupby(["optimizer", "specification"])["category"]
            .value_counts(normalize=True).unstack(fill_value=0))

    fig, axes = plt.subplots(1, len(OPT_COLORS), figsize=(11, 4), sharey=True)
    for ax, opt in zip(axes, OPT_COLORS):
        if opt in cats.index.get_level_values("optimizer"):
            cats.loc[opt].plot.bar(stacked=True, ax=ax, legend=False,
                                   color=[CAT_COLORS.get(c, "black") for c in cats.columns])
        ax.set_title(opt)
    axes[0].set_ylabel("share of counterexamples")
    axes[-1].legend(title="category")
    save_plot("6_outcome_categories")


if __name__ == "__main__":
    for agent_name in AGENTS:
        experiments_dir = EXPERIMENTS_DIR / agent_name
        plots_dir = PLOTS_DIR / agent_name
        df, params = load_all()

        save_summary(df, params)

        plot_falsification_rate(df)
        plot_sims_to_first_counterexample(df)
        plot_convergence(df)
        plot_counterexample_conditions(df, params)
        plot_correlation(df, params)
        plot_outcome_categories(df)

        print(f"{agent_name}: summary in {experiments_dir}, plots in {plots_dir}")