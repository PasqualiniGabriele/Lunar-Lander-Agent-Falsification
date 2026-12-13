import csv
from pathlib import Path

import numpy as np
import staliro.optimizers as optimizers
import staliro.specifications.rtamt as rtamt
from staliro.models import Result as ModelResult
from staliro import BlackboxInputs, TestOptions, blackbox, staliro

from tqdm import tqdm

from src.agent import load_ppo
from src.config import *
from src.simulation import DT, STATE_NAMES, simulate

agent = None   # agent under test (set by falsify_agent)
_pbar = None   # progress bar, advanced at every simulation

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
    if _pbar is not None:
        _pbar.update(1)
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


def save_results(results_by_seed: dict, spec_name: str, optimizer_name: str, agent_name: str) -> Path:
    """experiments/<agent>/<optimizer>/<spec>.csv, one row per simulation of every seed."""
    out_dir = EXPERIMENTS_DIR / agent_name / optimizer_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec_name}.csv"

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["seed", "run", "iteration", *SEARCH_RANGES.keys(), "robustness", "category", "time"]
        )
        for seed, results in results_by_seed.items():
            for r, run in enumerate(results):
                for i, ev in enumerate(run.evaluations):
                    values = [ev.inputs.static[k] for k in SEARCH_RANGES]
                    writer.writerow([seed, r, i, *values, ev.cost,
                                     ev.extra.model["category"], ev.extra.model["time"]])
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


def falsify_agent(agent_name: str) -> None:
    """Falsify one agent on every optimizer x specification x seed, with a progress bar."""
    global agent, _pbar
    agent = load_ppo(agent_name)
    names = [list(SPECIFICATIONS)[i] for i in TEST_SPECS]
    total = len(OPTIMIZERS) * len(names) * len(OPTIMIZER_SEEDS) * RUNS * ITERATIONS
    _pbar = tqdm(total=total, desc=agent_name, unit="sim")

    for optimizer_name in OPTIMIZERS:
        for spec_name in names:
            results_by_seed = {}
            for seed in OPTIMIZER_SEEDS:
                _pbar.set_postfix_str(f"{optimizer_name} | {spec_name} | seed {seed}")
                results_by_seed[seed] = falsify(spec_name, optimizer_name, runs=RUNS,
                                                iterations=ITERATIONS, seed=seed)
            save_results(results_by_seed, spec_name, optimizer_name, agent_name)

            # one short line per (optimizer, spec), printed above the bar
            evals = [e for res in results_by_seed.values() for run in res for e in run.evaluations]
            n_falsified = sum(any(e.cost < 0 for run in res for e in run.evaluations)
                              for res in results_by_seed.values())
            tqdm.write(f"{agent_name} | {optimizer_name:<14} | {spec_name:<16} "
                       f"falsified in {n_falsified}/{len(results_by_seed)} seeds, "
                       f"min robustness {min(e.cost for e in evals):.3f}")
    _pbar.close()
    _pbar = None


if __name__ == "__main__":
    for agent_name in AGENTS:
        falsify_agent(agent_name)
