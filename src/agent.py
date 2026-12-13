from abc import ABC, abstractmethod
import numpy as np
import pygame
from gymnasium import spaces
from stable_baselines3 import DQN, PPO
from src.config import AGENTS_DIR, DQN_PATH, SEED

class Agent(ABC):
    @abstractmethod
    def operate(self, observation) -> np.ndarray:
        ...

class RandomAgent(Agent):

    def __init__(self, action_space, seed=SEED):
        self.action_space = action_space
        self.action_space.seed(seed)

    def operate(self, observation) -> np.ndarray:
        return self.action_space.sample()


class DQNAgent(Agent):
    def __init__(self, model_path=DQN_PATH, env=None):
        self.model = DQN.load(model_path, env=env, device="cpu")

    def operate(self, observation) -> np.ndarray:
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)  # DQN: azione discreta 0-3


class PPOAgent(Agent):
    def __init__(self, model_path, env=None):
        self.model = PPO.load(model_path, env=env, device="cpu")

    def operate(self, observation) -> np.ndarray:
        action, _ = self.model.predict(observation, deterministic=True)
        # PPO funziona sia in discreto (0-3) sia in continuo (vettore di 2 float)
        if isinstance(self.model.action_space, spaces.Discrete):
            return int(action)
        return action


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


def load_ppo(name: str) -> PPOAgent:
    """Load agents/<name>/model.zip"""
    return PPOAgent(AGENTS_DIR / name / "model")
