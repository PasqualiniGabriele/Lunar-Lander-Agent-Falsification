import pandas as pd

from src.config import PROJECT_ROOT

# load all CSVs: experiments/seed_*/<optimizer>/<SPEC>.csv
frames = []
for path in (PROJECT_ROOT / "experiments").glob("seed_*/*/*.csv"):
    df = pd.read_csv(path)
    df["seed"] = path.parent.parent.name
    df["optimizer"] = path.parent.name
    df["spec"] = path.stem
    frames.append(df)
df = pd.concat(frames)
df["violated"] = df["robustness"] < 0

rows = []
for (spec, optimizer), g in df.groupby(["spec", "optimizer"]):
    cex = g[g["violated"]]
    # first counterexample for each seed (iteration is 0-based, so +1 = number of simulations)
    first = cex.groupby("seed")["iteration"].min() + 1
    worst = g.loc[g["robustness"].idxmin()]
    rows.append({
        "spec": spec,
        "optimizer": optimizer,
        "violated_in_seeds": f"{first.size}/{g['seed'].nunique()}",
        "mean_sims_to_first_fail": round(first.mean(), 1) if len(first) else None,
        "failure_types": dict(cex["category"].value_counts()),
        "worst_robustness": round(worst["robustness"], 3),
        "worst_params": {k: round(worst[k], 2) for k in
                         ["wind_power", "gravity", "turbulence_power", "initial_fx", "initial_fy"]},
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(PROJECT_ROOT / "experiments" / "summary.csv", index=False)