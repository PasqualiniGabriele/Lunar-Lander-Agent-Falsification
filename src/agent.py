class RandomAgent:

    def __init__(self, action_space, seed=42):
        self.action_space = action_space
        self.action_space.seed(seed)

    def operate(self, observation):
        return self.action_space.sample()