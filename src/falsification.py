import csv
from pathlib import Path

import numpy as np
import staliro.optimizers as optimizers
import staliro.specifications.rtamt as rtamt
from staliro.models import Result as ModelResult
from staliro import BlackboxInputs, TestOptions, blackbox, staliro

from src.agent import PPOAgent
from src.config import MAX_STEPS, PROJECT_ROOT, SEED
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


stl_specifications = {
    "LANDING_TIME": "eventually[0:10] always[0:2] ((left_leg > 0.5) and (right_leg > 0.5))",
    "LANDING_TIME2": "eventually[0:10] always ((abs(x) < 0.2) and (abs(y) < 0.2))",
    "MAX_TILT": "always (abs(angle) < 0.52)",
    "STABLE_TILT": "always ((abs(angle) > 0.2) -> eventually[0:2] (abs(angle) < 0.2))",
    "LANDING_FLAT": "always ((y<0.2) -> (abs(angle) < 0.26))",
    "VELOCITY_LAND": "always ((y < 0.2) -> (abs(vy) < 0.5))",
    "LANDING_PLACE": "eventually always (((left_leg > 0.5) and (right_leg > 0.5)) -> (abs(x) < 0.2))",
    "MAX_ACC": "eventually[0:1] always ((y>0.1) -> (abs(ax) < 5) and (abs(ay) < 15))",
    "SOFT_LANDING": "always ((y<0.1) -> (ay < 10))",
}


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


def save_results(results, spec_name: str, optimizer_name: str, seed: int) -> Path:
    out_dir = PROJECT_ROOT / "experiments" / f"seed_{seed}" / optimizer_name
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
    for seed in (42,):
        for spec_name in stl_specifications:
            #if spec_name == "MAX_ACC" or spec_name == "SOFT_LANDING":
                for optimizer_name in ("dual_annealing", "uniform_random"):
                    results = falsify(
                        spec_name, optimizer_name, runs=1, iterations=20
                    )  # prova veloce
                    summarize(results, spec_name, optimizer_name)
                    path = save_results(results, spec_name, optimizer_name, seed)
