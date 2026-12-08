import gymnasium as gym
from src.config import SEED

class LunarLanderEnvironment:

    def __init__(self, seed=SEED, continuous=True, max_steps=1000, render_mode="human", gravity=-10.0, enable_wind=False, wind_power=0.0, turbulence_power=0.0):
        self.seed = seed
        self.continuous = continuous

        self.env = gym.make(
            "LunarLander-v3",
            continuous=continuous,
            gravity=gravity,
            enable_wind=enable_wind,
            wind_power=wind_power,
            turbulence_power=turbulence_power,
            render_mode=render_mode,
            max_episode_steps=max_steps
        )

        self.env.action_space.seed(seed)

    def reset(self):
        return self.env.reset(seed=self.seed)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space