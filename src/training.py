import gymnasium as gym
from stable_baselines3 import DQN
from src.agent import DQNAgent
from src.config import DQN_PATH

def train_dqn(save_path=DQN_PATH, timesteps=500_000, seed=42) -> DQNAgent:
    env = gym.make("LunarLander-v3", continuous=False)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0)
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(save_path)
    env.close()
    return DQNAgent(save_path)

if __name__ == "__main__":
    train_dqn()