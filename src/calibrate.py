"""Worst values of the specification signals in nominal conditions -> suggested thresholds."""
import numpy as np

from src.agent import load_ppo
from src.config import AGENTS
from src.simulation import STATE_NAMES, simulate

NOMINAL = dict(wind_power=0.0, gravity=-10.0, turbulence_power=0.0, initial_fx=0.0, initial_fy=0.0)
ENV_SEEDS = range(1, 21)     # 20 different terrains / episodes per agent
MARGIN = 1.5
c = {name: i for i, name in enumerate(STATE_NAMES)}


def worst_values(s: np.ndarray) -> dict[str, float]:
    """Worst value of each signal that appears in a specification threshold."""
    y, t = s[:, c["y"]], s[:, c["t"]]
    near, very_near, flying = y < 0.2, y < 0.1, (y > 0.1) & (t > 1)
    pick = lambda values, mask: float(values[mask].max()) if mask.any() else 0.0
    return {
        "|vy| when y<0.2   (VELOCITY_LAND)": pick(np.abs(s[:, c["vy"]]), near),
        "|angle| when y<0.2 (LANDING_FLAT)": pick(np.abs(s[:, c["angle"]]), near),
        "ay when y<0.1     (SOFT_LANDING)": pick(s[:, c["ay"]], very_near),
        "|ax| in flight    (MAX_ACC)": pick(np.abs(s[:, c["ax"]]), flying),
        "|ay| in flight    (MAX_ACC)": pick(np.abs(s[:, c["ay"]]), flying),
        "|angle|           (MAX_TILT)": float(np.abs(s[:, c["angle"]]).max()),
        "duration [s]      (LANDING_TIME)": float(t[-1]),
    }


if __name__ == "__main__":
    rows = [worst_values(simulate(agent=load_ppo(a), seed=seed, **NOMINAL).states)
            for a in AGENTS for seed in ENV_SEEDS]
    print(f"{len(rows)} nominal episodes ({AGENTS})\n")
    print(f"{'signal':<38}{'worst':>9}{'suggested':>12}")
    for key in rows[0]:
        worst = max(r[key] for r in rows)
        print(f"{key:<38}{worst:9.3f}{worst * MARGIN:12.3f}")