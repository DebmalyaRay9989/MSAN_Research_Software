"""Reconcile aggregate tables without access to individual observations."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "evidence"
COUNTS = ["n", "correct", "above", "baseline_correct", "baseline_above"]
KEY = ["model", "radius"]
FOLD = ["model", "seed", "fold", "radius"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(stage):
    folder = ROOT / stage
    folds = pd.read_csv(folder / "Crossfit.csv")
    totals = pd.read_csv(folder / "Tradeoffs.csv")
    estimates = pd.read_csv(folder / "Customer_bootstrap.csv")
    require(len(folds) == 2400 and len(totals) == 96 and len(estimates) == 16, stage)
    expected = pd.MultiIndex.from_product([
        ["full_network_control", "historical_msan", "multi_radius_v2", "single_radius_v2"],
        [11, 23, 37, 47, 59], range(5), [.025, .05, .1, .2], range(6)
    ], names=FOLD + ["severity"])
    pd.testing.assert_index_equal(folds.set_index(FOLD + ["severity"]).index.sort_values(), expected)
    for prefix in ("", "baseline_"):
        correct = folds[prefix + "correct"]
        above = folds[prefix + "above"]
        require(((above >= 0) & (above <= correct) & (correct <= folds.n)).all(), stage)
    pooled = folds.loc[folds.severity == 0].set_index(FOLD)[COUNTS].sort_index()
    parts = folds.loc[folds.severity != 0].groupby(FOLD)[COUNTS].sum()
    pd.testing.assert_frame_equal(pooled, parts)
    keys = KEY + ["severity"]
    pd.testing.assert_frame_equal(folds.groupby(keys)[COUNTS].sum(),
                                  totals.set_index(keys)[COUNTS].sort_index())
    table = totals.loc[totals.severity == 0].merge(estimates, on=KEY, validate="one_to_one")
    require(len(table) == 16 and (table.n == 7500).all(), stage)
    for column, metric in [("above", "gain"), ("correct", "accuracy_gain")]:
        delta = (table[column] - table["baseline_" + column]) / table.n
        np.testing.assert_allclose(delta, table[metric], atol=1e-12, rtol=0)
    focus = table.loc[table.model == "multi_radius_v2"]
    rare = totals.loc[(totals.model == "multi_radius_v2") & (totals.severity == 2)]
    require((rare.n == 365).all() and (rare.baseline_correct == 118).all()
            and rare.correct.nunique() == 1, stage)
    return (round(100 * focus.gain.mean(), 3), round(100 * focus.accuracy_gain.mean(), 3),
            int(rare.correct.iloc[0]))


if __name__ == "__main__":
    for stage, reference in {"6F.5": (1.100, .187, 88), "6F.6": (.237, .093, 111),
                             "6F.6B": (.057, .027, 118)}.items():
        result = audit(stage)
        require(result == reference, (stage, result))
        print(f"{stage}  margin {result[0]:+.3f} pp  accuracy {result[1]:+.3f} pp  "
              f"severity 2 {result[2]}/365")
