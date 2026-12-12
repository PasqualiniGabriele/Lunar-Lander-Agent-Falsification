import pandas as pd

from src.config import PROJECT_ROOT

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

rows = []



if __name__ == "__main__":
    for path in sorted(EXPERIMENTS_DIR.glob("seed_*/*/*.csv")):
        df = pd.read_csv(path)
        cols = list(df.columns)
        params = cols[cols.index("iteration") + 1: cols.index("robustness")]

        for run, g in df.groupby("run"):
            cex = g[g["robustness"] < 0]
            worst = g.loc[g["robustness"].idxmin()]
            rows.append({
                "optimizer": path.parent.name,
                "specification": path.stem,
                "seed": path.parent.parent.name.removeprefix("seed_"),
                "run": run,
                "sims_to_first_counterexample": int(cex["iteration"].min()) + 1 if len(cex) else None,
                "min_robustness": round(worst["robustness"], 3),
                **{p: round(worst[p], 3) for p in params},
                "failure_category": worst["category"],
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(EXPERIMENTS_DIR / "summary.csv", index=False)