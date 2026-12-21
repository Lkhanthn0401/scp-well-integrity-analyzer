"""
Monte Carlo accuracy test on 300 randomised wells (100 per source) that were NOT
used while setting the classification rules (rules were set on seeds 0-39).
Randomised: tubing and formation pressure, build-up and leak time constants,
thermal coefficient, temperature swing, valve size, bleed timing, gauge noise.
"""
import os

import numpy as np
import pandas as pd

from .data_generator import KINDS, generate, random_scenario
from .diagnostics import diagnose

TEST_SEEDS = range(1000, 1100)

if __name__ == "__main__":
    rows = []
    for kind in KINDS:
        for s in TEST_SEEDS:
            df = generate(random_scenario(kind, s))
            d = diagnose(df)
            d2 = diagnose(df.drop(columns="bleed_valve_open"))        # bleed-down found from pressure alone
            rows.append({"true": kind, "seed": s, "predicted": d.kind, "confidence": d.confidence,
                         "predicted_no_valve_log": d2.kind})
    r = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    r.to_csv("results/monte_carlo_predictions.csv", index=False)
    cm = pd.crosstab(r.true, r.predicted)
    cm.to_csv("results/confusion_matrix.csv")
    acc = (r.true == r.predicted).mean()
    acc2 = (r.true == r.predicted_no_valve_log).mean()
    print(cm); print(f"accuracy {acc:.3f}; without valve log {acc2:.3f}")
    print(pd.crosstab(r.true, r.predicted_no_valve_log))
    print(r.groupby(r.true == r.predicted).confidence.describe())
