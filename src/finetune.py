"""
Fine-tuning of trained agents on the conditions found by the falsifier.

usage: python -m src.finetune
fine-tunes every agent in AGENTS (config) and saves it as agents/<agent>_ft1/
"""
import json

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.agent import PPOAgent
from src.config import (AGENTS, AGENTS_DIR, EXPERIMENTS_DIR, FINETUNE_TIMESTEPS, KDE_BANDWIDTH,
                        KDE_THRESHOLD, P_ADVERSARIAL, SEARCH_RANGES, SEED)
from src.environment import AdversarialEnv

import re

def lineage(agent: str) -> list[str]:
    """The agent and all its ancestors: ppo_s2_ft2 -> [ppo_s2, ppo_s2_ft1, ppo_s2_ft2]."""
    m = re.fullmatch(r"(.*?)(?:_ft(\d+))?", agent)
    base, k = m[1], int(m[2] or 0)
    return [base] + [f"{base}_ft{i}" for i in range(1, k + 1)]

def next_name(parent: str) -> str:
    """ppo_s2 -> ppo_s2_ft1, ppo_s2_ft1 -> ppo_s2_ft2, ..."""
    m = re.fullmatch(r"(.*)_ft(\d+)", parent)
    return f"{m[1]}_ft{int(m[2]) + 1}" if m else f"{parent}_ft1"

def fit_distributions(agent: str) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Per specification, (centers, covariance, n_counterexamples) fitted on the random-sampling
    counterexamples of the agent and its ancestors: a Gaussian (1 center) if there are at least
    KDE_THRESHOLD of them, otherwise a KDE (1 center per counterexample)."""
    names = list(SEARCH_RANGES)
    paths = [p for a in lineage(agent) for p in (EXPERIMENTS_DIR / a).glob("uniform_random/*.csv")]
    if not paths:
        print(f"{agent}: no random-sampling results, fine-tuning on nominal conditions only")
        return {}
    df = pd.concat(pd.read_csv(p).assign(spec=p.stem) for p in paths)
    cex = df[df["robustness"] < 0]

    widths = np.array([hi - lo for lo, hi in SEARCH_RANGES.values()])
    eps = np.diag((0.01 * widths) ** 2)                    # keeps the Gaussian covariance non-singular
    kde_cov = np.diag((KDE_BANDWIDTH * widths) ** 2)

    distributions = {}
    for spec, g in cex.groupby("spec"):
        x = g[names].drop_duplicates().to_numpy()
        if len(x) >= KDE_THRESHOLD:
            distributions[spec] = (x.mean(axis=0, keepdims=True), np.cov(x, rowvar=False) + eps, len(x))
            kind = "gaussian"
        else:
            distributions[spec] = (x, kde_cov, len(x))
            kind = "KDE"
        print(f"{spec}: {len(x)} random counterexamples -> {kind}")
    return distributions


def finetune_ppo(parent: str, name: str, timesteps=FINETUNE_TIMESTEPS,
                 p_adversarial=P_ADVERSARIAL, train_seed=SEED, n_envs=16) -> PPOAgent:
    """Continue training agents/<parent> on nominal + falsifying conditions."""
    distributions = fit_distributions(parent)
    env = make_vec_env(AdversarialEnv, n_envs=n_envs, seed=train_seed,
                       env_kwargs=dict(distributions=list(distributions.values()),
                                       ranges=SEARCH_RANGES, p_adversarial=p_adversarial,
                                       render_mode=None, seed=train_seed))
    model = PPO.load(AGENTS_DIR / parent / "model", env=env, device="cpu")
    model.set_random_seed(train_seed)
    model.learn(total_timesteps=timesteps, progress_bar=True, reset_num_timesteps=False)

    save_path = AGENTS_DIR / name / "model"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    env.close()

    info = {"algo": "PPO", "parent": parent, "train_seed": train_seed, "timesteps": timesteps,
            "p_adversarial": p_adversarial,
            "counterexamples_per_spec": {s: d[2] for s, d in distributions.items()}}
    (save_path.parent / "info.json").write_text(json.dumps(info, indent=2))
    return PPOAgent(save_path)


if __name__ == "__main__":
    for parent in AGENTS:
        finetune_ppo(parent=parent, name=f"{next_name(parent)}")
