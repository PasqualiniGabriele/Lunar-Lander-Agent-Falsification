from abc import ABC, abstractmethod
import numpy as np

class Agent(ABC):
    @abstractmethod
    def operate(self, observation) -> np.ndarray:
        ...

class RandomAgent(Agent):

    def __init__(self, action_space, seed=42):
        self.action_space = action_space
        self.action_space.seed(seed)

    def operate(self, observation) -> np.ndarray:
        return self.action_space.sample()
