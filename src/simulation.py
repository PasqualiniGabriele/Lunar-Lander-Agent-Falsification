from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from src.agent import Agent
from src.config import SEED, MAX_STEPS
from src.environment import LunarLanderEnvironment

# LunarLander gira a 50 FPS -> ogni step dura 1/50 s
DT = 1.0 / 50.0

# Nomi delle 8 componenti dell'osservazione, nell'ordine di Gymnasium
STATE_NAMES = [
    "x",
    "y",
    "vx",
    "vy",
    "ax",
    "ay",
    "angle",
    "angular_velocity",
    "left_leg",
    "right_leg",
    "t"
]

# Failure categories (as defined in the assignment)
class FailureCategory(StrEnum):
    """How an episode ended. StrEnum: each member is also its string value (used in the CSVs)."""
    LANDED_IN = "landed between flags"    # no physical failure
    LANDED_OUT = "landed out of flags"
    CRASH = "crash"                       # lander body touched the ground
    DRIFT_AWAY = "drift_away"             # left the screen
    HOVERING = "hovering"                 # time limit reached without landing


# short names, used by classify_outcome
LANDED_IN, LANDED_OUT = FailureCategory.LANDED_IN, FailureCategory.LANDED_OUT
CRASH, DRIFT_AWAY, HOVERING = FailureCategory.CRASH, FailureCategory.DRIFT_AWAY, FailureCategory.HOVERING
FAILURE_CATEGORIES = list(FailureCategory)


@dataclass
class Trace:
    """Traccia di una simulazione: un valore per ogni istante di tempo."""

    times: np.ndarray  # shape (T,)
    states: np.ndarray  # shape (T, 8)  osservazioni
    actions: (
        np.ndarray
    )  # shape (T-1, 2) azioni applicate tra un istante e il successivo
    rewards: np.ndarray  # shape (T-1,)
    terminated: bool
    truncated: bool

    @property
    def total_reward(self) -> float:
        return float(self.rewards.sum())

    def signals(self) -> dict[str, np.ndarray]:
        """Segnali per nome (x, y, vx, ...), comodi per scrivere le formule STL."""
        return {name: self.states[:, i] for i, name in enumerate(STATE_NAMES)}

    def classify_outcome(self) -> str:
        """Classify how an episode ended into one of FAILURE_CATEGORIES."""
        x_final = self.states[-1, 0]
        last_reward = self.rewards[-1] if len(self.rewards) else 0.0

        # check terminated first: landing on the very last step sets both flags
        if self.terminated:
            if abs(x_final) >= 1.0:
                return DRIFT_AWAY  # out of the screen
            if np.isclose(last_reward, -100.0):
                return CRASH  # lander body touched the ground
            if abs(x_final) > 0.2:
                return LANDED_OUT  # landed outside the flags
            return LANDED_IN

        return HOVERING


def with_true_leg_contacts(env, obs) -> np.ndarray:
    """Replace the leg-contact flags with the actual Box2D contacts.

    The environment's flags are unreliable: when a leg slides from one terrain
    tile to the next, the 'end contact' event of the old tile resets the flag
    to 0 even though the leg is still touching the new tile.
    """
    obs = np.array(obs, dtype=np.float64)
    for i, leg in enumerate(env.unwrapped.legs):
        obs[6 + i] = float(any(edge.contact.touching for edge in leg.contacts))
    return obs


OBS_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]
_font = None


def draw_state(state: np.ndarray, t: float) -> None:
    """Write the current state on the top-left corner of the pygame window (render_mode='human')."""
    global _font
    import pygame

    screen = pygame.display.get_surface()
    if screen is None:
        return
    if _font is None:
        pygame.font.init()
        _font = pygame.font.SysFont("monospace", 13)

    lines = [f"t                {t:6.2f} s"]
    lines += [f"{name:<16} {value:7.3f}" for name, value in zip(OBS_NAMES, state)]
    for i, line in enumerate(lines):
        screen.blit(_font.render(line, True, (255, 255, 255), (0, 0, 0)), (5, 5 + 15 * i))
    pygame.display.flip()


def simulate(
    agent: Agent,
    wind_power: float = 0.0,
    gravity: float = -10.0,
    turbulence_power: float = 0.0,
    initial_fx: float | None = None,
    initial_fy: float | None = None,
    seed: int = SEED,
    max_steps: int = MAX_STEPS,
    render_mode: str | None = None,
    frames: list | None = None,   
) -> Trace:
    if initial_fx is None and initial_fy is None:
        initial_force = None  # spinta casuale originale
    else:
        initial_force = (initial_fx or 0.0, initial_fy or 0.0)

    env = LunarLanderEnvironment(
        seed=seed,
        continuous=True,
        max_steps=max_steps,
        render_mode=render_mode,
        gravity=gravity,
        enable_wind=(wind_power > 0 or turbulence_power > 0),
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        initial_force=initial_force,
    )

    obs, _ = env.reset()
    if frames is not None:
        frames.append(env.render())
    states, actions, rewards = [with_true_leg_contacts(env, obs)], [], []
    terminated = truncated = False

    while not truncated and not terminated:
        action = agent.operate(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        states.append(with_true_leg_contacts(env, obs))
        if frames is not None:
            frames.append(env.render())
        if render_mode == "human":
            draw_state(states[-1], (len(states) - 1) * DT)
        actions.append(action)
        rewards.append(reward)

    env.close()

    states = np.asarray(states, dtype=np.float64)
    acc = np.gradient(states[:, 2:4], DT, axis=0)  # d(vx)/dt, d(vy)/dt
    states = np.hstack([states[:, :4], acc, states[:, 4:]])
    times = np.arange(len(states)) * DT
    states = np.column_stack([states, times])

    return Trace(
        times=times,
        states=states,
        actions=np.asarray(actions, dtype=np.float64),
        rewards=np.asarray(rewards, dtype=np.float64),
        terminated=terminated,
        truncated=truncated,
    )


if __name__ == "__main__":
    from src.agent import load_ppo
    from src.config import AGENTS

    trace = simulate(
        wind_power=0,
        gravity=-10.0,
        turbulence_power=0,
        agent=load_ppo(AGENTS[0]),
        render_mode="human",
        initial_fx=0,
        initial_fy=0,
    )
