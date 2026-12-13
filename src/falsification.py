import csv
from pathlib import Path

import numpy as np
import staliro.optimizers as optimizers
import staliro.specifications.rtamt as rtamt
from staliro.models import Result as ModelResult
from staliro import BlackboxInputs, TestOptions, blackbox, staliro

from src.agent import load_ppo
from src.config import *
from src.simulation import DT, STATE_NAMES, simulate

agent = None   # set in __main__ for each agent in AGENTS

time_range = (0.0, MAX_STEPS * DT)
COLUMN_MAP = {name: i for i, name in enumerate(STATE_NAMES)}


@blackbox(step_size=DT)
def lunar_lander_model(inputs: BlackboxInputs) -> ModelResult[list[float], dict]:
    sim = simulate(
        agent=agent,
        wind_power=inputs.static["wind_power"],
        gravity=inputs.static["gravity"],
        turbulence_power=inputs.static["turbulence_power"],
        initial_fx=inputs.static["initial_fx"],
        initial_fy=inputs.static["initial_fy"],
    )
    # CHANGED: return the trace + the failure category
    return ModelResult(
        times=sim.times.tolist(),
        states=sim.states.tolist(),
        extra={"category": sim.classify_outcome(), "time": max(sim.times)},
    )


def falsify(
    spec_name: str,
    optimizer_name: str = "dual_annealing",
    runs: int = 5,
    iterations: int = 300,
    seed: int = SEED,
):
    specification = rtamt.parse_dense(SPECIFICATIONS[spec_name], COLUMN_MAP)

    if optimizer_name == "dual_annealing":
        optimizer = optimizers.DualAnnealing()
    else:
        optimizer = optimizers.UniformRandom()

    # noinspection PyTypeChecker
    options = TestOptions(
        runs=runs,
        iterations=iterations,
        tspan=time_range,
        static_inputs=SEARCH_RANGES,
        seed=seed,
    )
    return staliro(lunar_lander_model, specification, optimizer, options)


def save_results(results, spec_name: str, optimizer_name: str, seed: int, agent_name: str) -> Path:
    out_dir = EXPERIMENTS_DIR / agent_name / f"seed_{seed}" / optimizer_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec_name}.csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["run", "iteration", *SEARCH_RANGES.keys(), "robustness", "category", "time"]
        )
        for r, run in enumerate(results):
            for i, ev in enumerate(run.evaluations):
                values = [ev.inputs.static[k] for k in SEARCH_RANGES]
                writer.writerow(
                    [
                        r,
                        i,
                        *values,
                        ev.cost,
                        ev.extra.model["category"],
                        ev.extra.model["time"],
                    ]
                )
    return path


def format_params(static) -> str:
    """Rounded values + position within the search range (0% = min, 100% = max)."""
    lines = []
    for k, (low, high) in SEARCH_RANGES.items():
        v = float(static[k])
        pct = 100 * (v - low) / (high - low)
        lines.append(f"\t\t{k:<17} = {v:8.2f} in ({low}, {high})")
    return "\n".join(lines)


def summarize(results, spec_name: str, optimizer_name: str):
    print(f"\n=== {spec_name} | {optimizer_name} ===")
    for r, run in enumerate(results):
        worst = min(run.evaluations, key=lambda e: e.cost)
        first_cex = next((i for i, e in enumerate(run.evaluations) if e.cost < 0), None)
        print(
            f"\trun {r}: min robustness = {worst.cost:.3f} \n"
            f"\tfirst counterexample at iteration {first_cex} \n"
            f"\tparameters = \n{format_params(worst.inputs.static)}\n"
            f"\tcategory = {worst.extra.model['category']}\n"
            f"\ttime = {worst.extra.model['time']}"
        )


if __name__ == "__main__":
    names = list(SPECIFICATIONS)
    for agent_name in AGENTS:
        agent = load_ppo(agent_name)   # replaces the global agent
        for seed in OPTIMIZER_SEEDS:
            for spec_name in (names[i] for i in TEST_SPECS):
                for optimizer_name in OPTIMIZERS:
                    results = falsify(spec_name, optimizer_name, runs=RUNS,
                                      iterations=ITERATIONS, seed=seed)
                    summarize(results, spec_name, optimizer_name)
                    save_results(results, spec_name, optimizer_name, seed, agent_name)
