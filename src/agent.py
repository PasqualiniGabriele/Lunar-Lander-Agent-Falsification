from abc import ABC, abstractmethod
import numpy as np
import pygame

class Agent(ABC):
    @abstractmethod
    def operate(self, observation) -> np.ndarray:
        raise NotImplementedError

class RandomAgent(Agent):

    def __init__(self, action_space, seed=42):
        self.action_space = action_space
        self.action_space.seed(seed)

    def operate(self, observation) -> np.ndarray:
        return self.action_space.sample()

class HumanAgent(Agent):
    def operate(self, observation):

        pygame.event.pump()
        keys = pygame.key.get_pressed()

        # Main engine
        main_engine = 1.0 if keys[pygame.K_w] else 0.0

        # Side engine
        side_engine = 0.0

        if keys[pygame.K_a]:
            side_engine = -1.0
        elif keys[pygame.K_d]:
            side_engine = 1.0

        return np.array(
            [main_engine, side_engine],
            dtype=np.float32
        )

