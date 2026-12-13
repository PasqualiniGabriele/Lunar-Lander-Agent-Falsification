import csv
import sys

import numpy as np
import staliro.specifications.rtamt as st_rtamt
from staliro import Trace as StaliroTrace

from src.agent import PPOAgent
from src.config import (PROJECT_ROOT, AGENTS_DIR, EXPERIMENTS_DIR, REPLAY_SEED, REPLAY_OPTIMIZER,
                        REPLAY_SPECIFICATION, REPLAY_AGENT, REPLAY_RUN, REPLAY_ITERATION)
from src.falsification import COLUMN_MAP, format_params, SEARCH_RANGES, SPECIFICATIONS
from src.simulation import simulate


if __name__ == "__main__":
    if REPLAY_RUN is not None and REPLAY_ITERATION is not None:
        replay_simulation(REPLAY_AGENT, REPLAY_SEED, REPLAY_OPTIMIZER,
                          list(SPECIFICATIONS)[REPLAY_SPECIFICATION], REPLAY_RUN, REPLAY_ITERATION)
        raise SystemExit
    # usage: python -m src.replay <seed> <optimizer> <spec>
    # e.g.:  python -m src.replay 1 dual_annealing LANDING_TIME
    seed, optimizer_name = REPLAY_SEED, REPLAY_OPTIMIZER
    spec_name = list(SPECIFICATIONS)[REPLAY_SPECIFICATION]

    with open(
        EXPERIMENTS_DIR / f"seed_{seed}" / optimizer_name / f"{spec_name}.csv"
    ) as f:
        rows = list(csv.DictReader(f))

    worst = min(rows, key=lambda r: float(r["robustness"]))
    worst_params = {k: float(worst[k]) for k in SEARCH_RANGES}
    n_same = sum(
        np.isclose(float(r["robustness"]), float(worst["robustness"])) for r in rows
    )

    # re-run the same simulation (no window) to inspect the trace
    agent = PPOAgent()
    sim = simulate(agent=agent, **worst_params)
    trace = StaliroTrace(times=sim.times.tolist(), states=sim.states.tolist())
    robustness = (
        st_rtamt.parse_dense(SPECIFICATIONS[spec_name], COLUMN_MAP)
        .evaluate(trace)
        .value
    )

    legs = sim.states[:, 8:10]
    left, right = legs[:, 0] > 0.5, legs[:, 1] > 0.5
    y, vx, vy = sim.states[-1, 1], sim.states[-1, 2], sim.states[-1, 3]

    print(f"\n=== REPLAY {spec_name} | {optimizer_name} | seed {seed} ===")
    print(
        f"\trobustezza (csv)     = {float(worst['robustness']):.3f}  "
        f"({n_same}/{len(rows)} simulazioni con lo stesso valore)"
    )
    print(f"\trobustezza (replay)  = {robustness:.3f}")
    print(f"\tparametri = \n{format_params(worst_params)}")
    print(f"\tcategoria = {sim.classify_outcome()}")
    print(
        f"\tdurata    = {sim.times[-1]:.2f} s  "
        f"(terminated={sim.terminated}, truncated={sim.truncated}, ultima reward={sim.rewards[-1]:.0f})"
    )
    print(
        f"\tgambe a terra (step): sinistra={left.sum()}, destra={right.sum()}, entrambe={(left & right).sum()}"
    )
    print(f"\tstato finale: y={y:.3f}, vx={vx:.3f}, vy={vy:.3f}")

    # then watch it
    simulate(agent=agent, render_mode="human", **worst_params)
