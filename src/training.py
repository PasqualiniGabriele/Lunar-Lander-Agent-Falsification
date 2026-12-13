import json

import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from src.agent import DQNAgent, PPOAgent
from src.config import AGENTS_DIR, DQN_PATH, TRAIN_SEEDS
from src.environment import LunarLanderEnvironment


def train_dqn(save_path=DQN_PATH, timesteps=500_000, seed=TRAIN_SEEDS[0]) -> DQNAgent:
    env = gym.make("LunarLander-v3", continuous=False)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0)
    model.learn(total_timesteps=timesteps, progress_bar=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    env.close()
    return DQNAgent(save_path)


def train_ppo(name: str, timesteps=1_000_000, train_seed=TRAIN_SEEDS[0],
              continuous=True, n_envs=16, initial_force=(0.0, 0.0)) -> PPOAgent:
    """Train a PPO agent and save it in agents/<name>/ (model.zip + info.json)."""
    save_path = AGENTS_DIR / name / "model"
    env = make_vec_env(LunarLanderEnvironment, n_envs=n_envs, seed=train_seed,
                       env_kwargs=dict(continuous=continuous, render_mode=None, initial_force=initial_force))
    # Iperparametri di RL Zoo per LunarLander
    model = PPO(
        "MlpPolicy", env,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        seed=train_seed,
        verbose=0,
        device="cpu"
    )
    model.learn(total_timesteps=timesteps, progress_bar=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    env.close()

    info = {"algo": "PPO", "train_seed": train_seed, "timesteps": timesteps,
            "n_envs": n_envs, "continuous": continuous,
            "initial_force": list(initial_force) if initial_force is not None else None}
    (save_path.parent / "info.json").write_text(json.dumps(info, indent=2))
    return PPOAgent(save_path)


if __name__ == "__main__":
    for seed in TRAIN_SEEDS:
        train_ppo(name=f"ppo_s{seed}", train_seed=seed)