from dataclasses import dataclass

import numpy as np

from src.agent import Agent
from src.config import SEED
from src.environment import LunarLanderEnvironment
from src.config import MAX_STEPS

# LunarLander gira a 50 FPS -> ogni step dura 1/50 s
DT = 1.0 / 50.0

# Nomi delle 8 componenti dell'osservazione, nell'ordine di Gymnasium
STATE_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]


@dataclass
class Trace:
    """Traccia di una simulazione: un valore per ogni istante di tempo."""
    times: np.ndarray        # shape (T,)
    states: np.ndarray       # shape (T, 8)  osservazioni
    actions: np.ndarray      # shape (T-1, 2) azioni applicate tra un istante e il successivo
    rewards: np.ndarray      # shape (T-1,)
    terminated: bool
    truncated: bool

    @property
    def total_reward(self) -> float:
        return float(self.rewards.sum())

    def signals(self) -> dict[str, np.ndarray]:
        """Segnali per nome (x, y, vx, ...), comodi per scrivere le formule STL."""
        return {name: self.states[:, i] for i, name in enumerate(STATE_NAMES)}


def simulate(
    agent: Agent,
    wind_power: float = 0.0,
    gravity: float = -10.0,
    turbulence_power: float = 0.0,
    seed: int = SEED,
    max_steps: int = MAX_STEPS,
    render_mode: str | None = None,
) -> Trace:
    """
    Black box: dati i parametri ambientali e un agente (es. PPOAgent),
    esegue un episodio di LunarLander continuo e restituisce la traccia.

    Vincoli di Gymnasium: -12 < gravity < 0, wind_power consigliato in [0, 20],
    turbulence_power consigliato in [0, 2].
    """
    env = LunarLanderEnvironment(
        seed=seed,
        continuous=True,
        max_steps=max_steps,
        render_mode=render_mode,
        gravity=gravity,
        enable_wind=(wind_power > 0 or turbulence_power > 0),
        wind_power=wind_power,
        turbulence_power=turbulence_power,
    )

    obs, _ = env.reset()
    states, actions, rewards = [obs], [], []
    terminated = truncated = False

    while not truncated:
        action = agent.operate(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        states.append(obs)
        actions.append(action)
        rewards.append(reward)

    env.close()

    states = np.asarray(states, dtype=np.float64)
    return Trace(
        times=np.arange(len(states)) * DT,
        states=states,
        actions=np.asarray(actions, dtype=np.float64),
        rewards=np.asarray(rewards, dtype=np.float64),
        terminated=terminated,
        truncated=truncated,
    )


if __name__ == "__main__":
    from src.agent import PPOAgent

    wind_power, gravity, turbulence_power = 16.537981137633324, -10.298225977341584, 0.012760728597640991

    trace = simulate(agent=PPOAgent(), render_mode="human", wind_power=wind_power, gravity=gravity, turbulence_power=turbulence_power)
    