import csv
from pathlib import Path

import numpy as np
import staliro.optimizers as optimizers
import staliro.specifications.rtamt as rtamt
from staliro.models import Result as ModelResult
from staliro import BlackboxInputs, TestOptions, blackbox, staliro

from src.agent import PPOAgent
from src.config import (MAX_STEPS, PROJECT_ROOT, SEED, SEEDS, RUNS, ITERATIONS,
                        OPTIMIZERS, SPECIFICATIONS, TEST_SPECS, AGENTS, AGENTS_DIR)
from src.simulation import DT, STATE_NAMES, simulate

agent = PPOAgent()

params = {
    "wind_power": (0, 10.0),
    "gravity": (-11.9, -5.0),
    "turbulence_power": (0.0, 2.0),
    "initial_fx": (-300, 300),
    "initial_fy": (-300, 300),
}

time_range = (0.0, MAX_STEPS * DT)
COLUMN_MAP = {name: i for i, name in enumerate(STATE_NAMES)}


stl_specifications = SPECIFICATIONS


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
    specification = rtamt.parse_dense(stl_specifications[spec_name], COLUMN_MAP)

    if optimizer_name == "dual_annealing":
        optimizer = optimizers.DualAnnealing()
    else:
        optimizer = optimizers.UniformRandom()

    # noinspection PyTypeChecker
    options = TestOptions(
        runs=runs,
        iterations=iterations,
        tspan=time_range,
        static_inputs=params,
        seed=seed,
    )
    return staliro(lunar_lander_model, specification, optimizer, options)


def save_results(results, spec_name: str, optimizer_name: str, seed: int, agent_name: str) -> Path:
    out_dir = PROJECT_ROOT / "experiments" / agent_name / f"seed_{seed}" / optimizer_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec_name}.csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["run", "iteration", *params.keys(), "robustness", "category", "time"]
        )
        for r, run in enumerate(results):
            for i, ev in enumerate(run.evaluations):
                values = [ev.inputs.static[k] for k in params]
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
    for k, (low, high) in params.items():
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
    names = list(stl_specifications)
    for agent_name in AGENTS:
        agent = PPOAgent(AGENTS_DIR / agent_name / "model")   # replaces the global agent
        for seed in SEEDS:
            for spec_name in (names[i] for i in TEST_SPECS):
                for optimizer_name in OPTIMIZERS:
                    results = falsify(spec_name, optimizer_name, runs=RUNS,
                                      iterations=ITERATIONS, seed=seed)
                    summarize(results, spec_name, optimizer_name)
                    save_results(results, spec_name, optimizer_name, seed, agent_name)
