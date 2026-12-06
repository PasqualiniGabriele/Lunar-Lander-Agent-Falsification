import gymnasium as gym


class LunarLanderEnvironment:

    def __init__(self, seed=42, continuous=True, render_mode="human"):
        self.seed = seed
        self.continuous = continuous

        self.env = gym.make(
            "LunarLander-v3",
            continuous=continuous,
            gravity=-10.0,
            enable_wind=False,
            wind_power=0.0,
            turbulence_power=0.0,
            render_mode=render_mode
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