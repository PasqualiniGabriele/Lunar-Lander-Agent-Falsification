"""Mean reward of every agent in AGENTS (config) in nominal conditions."""
from stable_baselines3.common.evaluation import evaluate_policy

from src.agent import load_ppo
from src.config import AGENTS
from src.environment import LunarLanderEnvironment

if __name__ == "__main__":
    env = LunarLanderEnvironment(continuous=True, render_mode=None, initial_force=(0.0, 0.0))
    for name in AGENTS:
        mean, std = evaluate_policy(load_ppo(name).model, env, n_eval_episodes=20)
        print(f"{name}: reward {mean:.1f} ± {std:.1f}")
