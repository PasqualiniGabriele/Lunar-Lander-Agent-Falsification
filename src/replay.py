"""
Replay of one simulation of a falsification result (settings in the REPLAY section of config).

usage: python -m src.replay
"""
import csv

import staliro.specifications.rtamt as st_rtamt
from staliro import Trace as StaliroTrace

from src.agent import load_ppo
from src.config import (EXPERIMENTS_DIR, REPLAY_AGENT_ID, REPLAY_ITERATION, REPLAY_OPTIMIZER,
                        REPLAY_PILOT_ID, REPLAY_SEED, REPLAY_SPEC, SEARCH_RANGES,
                        SPECIFICATIONS, ppo_name)
from src.falsification import COLUMN_MAP, format_params
from src.simulation import simulate


def find_simulation(agent_name: str, seed, optimizer_name: str, spec_name: str,
                    iteration: tuple[int, int] | None = None) -> dict:
    """Row of the CSV: the worst simulation (of one seed, or of all seeds if seed is None),
    or the given (run, iteration) of that seed."""
    path = EXPERIMENTS_DIR / agent_name / optimizer_name / f"{spec_name}.csv"
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if seed is None or int(r["seed"]) == seed]
    if iteration is None:
        return min(rows, key=lambda r: float(r["robustness"]))
    run, it = iteration
    return next(r for r in rows if int(r["run"]) == run and int(r["iteration"]) == it)


def replay(row: dict, spec_name: str, pilot_name: str) -> None:
    """Re-run the simulation of `row` with agent `pilot_name`, print a report, then show it."""
    params = {k: float(row[k]) for k in SEARCH_RANGES}
    agent = load_ppo(pilot_name)

    sim = simulate(agent=agent, **params)
    trace = StaliroTrace(times=sim.times.tolist(), states=sim.states.tolist())
    robustness = st_rtamt.parse_dense(SPECIFICATIONS[spec_name], COLUMN_MAP).evaluate(trace).value

    legs = sim.states[:, [COLUMN_MAP["left_leg"], COLUMN_MAP["right_leg"]]] > 0.5
    y, vx, vy = (sim.states[-1, COLUMN_MAP[k]] for k in ("y", "vx", "vy"))

    print(f"\tseed {row['seed']} | run {row['run']} | iteration {row['iteration']}")
    print(f"\tspecification       = {SPECIFICATIONS[spec_name]}")
    print(f"\trobustness (csv)    = {float(row['robustness']):.3f}")
    print(f"\trobustness (replay) = {robustness:.3f}   (flown by {pilot_name})")
    print(f"\tparameters = \n{format_params(params)}")
    print(f"\tcategory  = {sim.classify_outcome()}")
    print(f"\tduration  = {sim.times[-1]:.2f} s  (terminated={sim.terminated}, truncated={sim.truncated})")
    print(f"\tlegs down (steps): left={legs[:, 0].sum()}, right={legs[:, 1].sum()}, "
          f"both={(legs[:, 0] & legs[:, 1]).sum()}")
    print(f"\tfinal state: y={y:.3f}, vx={vx:.3f}, vy={vy:.3f}")

    simulate(agent=agent, render_mode="human", **params)


if __name__ == "__main__":
    agent_name = ppo_name(REPLAY_AGENT_ID)
    pilot_name = ppo_name(REPLAY_PILOT_ID) if REPLAY_PILOT_ID is not None else agent_name
    spec_name = list(SPECIFICATIONS)[REPLAY_SPEC]

    row = find_simulation(agent_name, REPLAY_SEED, REPLAY_OPTIMIZER, spec_name, REPLAY_ITERATION)
    print(f"\n=== REPLAY {agent_name} | {spec_name} | {REPLAY_OPTIMIZER} ===")
    replay(row, spec_name, pilot_name)
