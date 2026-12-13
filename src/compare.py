"""
Compare each agent in AGENTS (config) with all its fine-tuned versions found in experiments/.
e.g. AGENT_IDS = (2,) -> ppo_s2, ppo_s2_ft1, ppo_s2_ft2, ...

usage: python -m src.compare
writes: experiments/comparison_<agent>.csv, plots/<agent>/comparison_*.png
"""
import re

import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3.common.evaluation import evaluate_policy

from src.agent import load_ppo
from src.config import AGENTS, EXPERIMENTS_DIR, PLOTS_DIR, SEARCH_RANGES
from src.environment import LunarLanderEnvironment

CAT_COLORS = {"crash": "tab:red", "drift_away": "tab:purple",
              "hovering": "tab:olive", "landed": "lightgray"}


def family(base: str) -> list[str]:
    """base agent + all its fine-tuned versions with results in experiments/, in order."""
    names = [p.name for p in EXPERIMENTS_DIR.iterdir()
             if p.is_dir() and re.fullmatch(rf"{base}(_ft\d+)?", p.name)]
    return sorted(names, key=lambda n: int(n.rsplit("_ft", 1)[1]) if "_ft" in n else 0)


def load(agent: str) -> pd.DataFrame:
    """All simulations of one agent."""
    frames = []
    for path in (EXPERIMENTS_DIR / agent).glob("*/*.csv"):
        df = pd.read_csv(path)
        df["optimizer"] = path.parent.name
        df["specification"] = path.stem
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["violated"] = df["robustness"] < 0
    return df


def nominal_reward(agent: str) -> tuple[float, float]:
    env = LunarLanderEnvironment(continuous=True, render_mode=None, initial_force=(0.0, 0.0))
    return evaluate_policy(load_ppo(agent).model, env, n_eval_episodes=20)


def save_plot(base: str, name: str) -> None:
    out = PLOTS_DIR / f"{base}_ft"
    out.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out / f"comparison_{name}.png", dpi=150)
    plt.close()


def compare(base: str) -> None:
    agents = family(base)
    print(f"\n### {base}: {agents}")
    data = {a: load(a) for a in agents}

    # --- per specification: failure density (random) and min robustness (all)
    rows = []
    for agent, df in data.items():
        rnd = df[df["optimizer"] == "uniform_random"]
        for spec, g in df.groupby("specification"):
            rows.append({
                "agent": agent,
                "specification": spec,
                "failure_density": rnd.loc[rnd["specification"] == spec, "violated"].mean(),
                "min_robustness": g["robustness"].min(),
            })
    table = pd.DataFrame(rows)
    table.to_csv(EXPERIMENTS_DIR / f"comparison_{base}.csv", index=False)
    print(table.round(3).to_string(index=False))

    table.pivot(index="specification", columns="agent", values="failure_density")[agents].plot.bar(
        ylim=(0, 1), ylabel="violating random simulations (fraction)")
    save_plot(base, "failure_density")

    table.pivot(index="specification", columns="agent", values="min_robustness")[agents].plot.bar(
        ylabel="min robustness")
    plt.axhline(0, color="gray", lw=0.8)
    save_plot(base, "min_robustness")

    # --- physical outcomes over the random conditions (same conditions for every spec -> drop duplicates)
    outcomes = {}
    for agent, df in data.items():
        rnd = df[df["optimizer"] == "uniform_random"].drop_duplicates(subset=list(SEARCH_RANGES))
        outcomes[agent] = rnd["category"].value_counts(normalize=True)
    outcomes = pd.DataFrame(outcomes).T.fillna(0).loc[agents]
    print("\n", outcomes.round(3))
    outcomes.plot.bar(stacked=True, color=[CAT_COLORS.get(c, "black") for c in outcomes.columns],
                      ylabel="share of random simulations")
    save_plot(base, "outcomes")

    # --- nominal reward
    rewards = pd.DataFrame({a: nominal_reward(a) for a in agents}, index=["mean", "std"]).T
    print("\n", rewards.round(1))
    rewards["mean"].plot.bar(yerr=rewards["std"], capsize=4, ylabel="nominal reward")
    plt.axhline(200, color="gray", ls="--", lw=0.8)
    save_plot(base, "reward")


if __name__ == "__main__":
    for base in AGENTS:
        if "_ft" not in base:      # fine-tuned ids are picked up automatically
            compare(base)