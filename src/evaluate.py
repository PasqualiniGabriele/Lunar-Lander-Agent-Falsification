from stable_baselines3.common.evaluation import evaluate_policy

from src.agent import PPOAgent
from src.config import AGENT
from src.environment import LunarLanderEnvironment

if __name__ == "__main__":
    env = LunarLanderEnvironment(continuous=True, render_mode=None, initial_force=(0.0, 0.0))
    mean, std = evaluate_policy(PPOAgent().model, env, n_eval_episodes=20)
    print(f"{AGENT}: reward {mean:.1f} ± {std:.1f}")
