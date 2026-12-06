import gymnasium as gym


class LunarLanderEnvironment:

    def __init__(self, seed=42):
        self.seed = seed

        self.env = gym.make(
            "LunarLander-v3",
            continuous=True,
            gravity=-10.0,
            enable_wind=False,
            wind_power=0.0,
            turbulence_power=0.0,
            render_mode="human"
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