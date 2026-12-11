import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from src.agent import DQNAgent, PPOAgent
from src.config import DQN_PATH, PPO_PATH, SEED
from src.environment import LunarLanderEnvironment


def train_dqn(save_path=DQN_PATH, timesteps=500_000, seed=SEED) -> DQNAgent:
    env = gym.make("LunarLander-v3", continuous=False)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0)
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(save_path)
    env.close()
    return DQNAgent(save_path)


def train_ppo(save_path=PPO_PATH, timesteps=1_000_000, seed=SEED,
              continuous=True, n_envs=16) -> PPOAgent:
    env = make_vec_env(LunarLanderEnvironment, n_envs=n_envs, seed=seed, env_kwargs=dict(continuous=continuous, initial_force=(0.0,0.0)))
    # Iperparametri di RL Zoo per LunarLander
    model = PPO(
        "MlpPolicy", env,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        seed=seed,
        verbose=0,
        device="cpu"
    )
    model.learn(total_timesteps=timesteps, progress_bar=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    env.close()
    return PPOAgent(save_path)


if __name__ == "__main__":
    import sys
    algo = sys.argv[1] if len(sys.argv) > 1 else "dqn"
    if algo == "ppo":
        train_ppo()
    else:
        train_dqn()
