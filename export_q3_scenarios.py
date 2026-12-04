"""Export the Q3 draws for the base sample-size study and wider uncertainty experiment."""
from pathlib import Path

import pandas as pd

import main as experiment
from src.data_loader import load_community


def export():
    community = load_community("base", day="d1")
    root = Path("results/base/d1")
    for folder, bounds, count, seed in [
        # Base range [0.8, 1.2] from preference_uncertainty_params.json
        ("Q3", None, 2, 1),
        ("Q3", None, 3, 1),
        ("Q3", None, 5, 1),
        ("Q3", None, 10, 1),
        ("Q3", None, 100, 100),

        # Wider range [0.6, 1.4] for the uncertainty sensitivity study
        ("Q3_theta0.6-1.4", (0.6, 1.4), 5, 1),
        ("Q3_theta0.6-1.4", (0.6, 1.4), 100, 100),
    ]:
        experiment.Q3_THETA_RANGE = bounds
        draws = experiment.draw_scenarios(community, n=count, seed=seed)
        frame = pd.DataFrame([{"scenario": s["id"], **s["theta"]["profile"]} for s in draws])
        path = root / folder / f"q3_scenarios_seed{seed}_N{count}_theta.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(path)


if __name__ == "__main__":
    export()
