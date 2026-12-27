"""Independent checks for prior stages and the six-policy HAPO selection log."""
import numpy as np
import pandas as pd

from audit_results import ROOT, COUNTS, FOLD, KEY, require


def read(stage, table):
    return pd.read_csv(ROOT / stage / (table + ".csv"), float_precision="round_trip")


def history():
    part = read("6F.3", "Radius_partition")
    require(len(part) == 480, "partition size")
    categories = ["clean_error", "capacity_limited", "placement_limited",
                  "above_radius", "outer_near_boundary"]
    require((part[categories].sum(axis=1) == part.records).all(), "partition")
    totals = read("6F.3", "Totals").set_index(["severity", "radius"]).sort_index()
    for pooled in (False, True):
        rows = part[(part.seed == 0) == pooled]
        sums = rows.groupby(["severity", "radius"])[list(totals)].sum()
        pd.testing.assert_frame_equal(sums, totals)
    pairs = read("6F.3", "Paired_components")
    np.testing.assert_allclose(pairs.delta, pairs[["width_term", "placement_term",
                               "sensitivity_term"]].sum(axis=1), atol=1e-12, rtol=0)
    idx = ["model", "seed", "severity", "radius"]
    mid = part[(part.seed != 0) & part.severity.between(2, 4)].set_index(idx).sort_index()
    oracle = read("6F.4", "Oracle").set_index(idx).sort_index()
    pd.testing.assert_index_equal(mid.index, oracle.index)
    require(len(mid) == 240 and mid.index.is_unique, "oracle coverage")
    expected = np.column_stack((mid.records - mid.clean_error, mid.above_radius,
                                mid.placement_limited, mid.capacity_limited))
    np.testing.assert_array_equal(oracle[["correct", "above", "placement", "capacity"]], expected)
    folds = read("6F.4", "Crossfit")
    keys = KEY + ["penalty"]
    require(len(folds) == 1600 and not folds.duplicated(FOLD + ["penalty"]).any(), "folds")
    trade = read("6F.4", "Tradeoffs").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(folds.groupby(keys)[COUNTS].sum(), trade)
    boot = read("6F.4", "Customer_bootstrap").set_index(keys).sort_index()
    pd.testing.assert_index_equal(boot.index, trade.index)
    np.testing.assert_allclose(boot.gain, (trade.above - trade.baseline_above) / trade.n,
                               atol=1e-12, rtol=0)
    reference = folds[folds.penalty == 0].set_index(FOLD).sort_index()
    columns = ["n", "baseline_correct", "baseline_above"]
    for stage in ("6F.5", "6F.6", "6F.6B"):
        rows = read(stage, "Crossfit")
        pooled = rows[rows.severity == 0].set_index(FOLD).sort_index()
        pd.testing.assert_frame_equal(reference[columns], pooled[columns])


def decisions(frame, folds):
    keys = ["model", "seed", "fold"]
    features = ["inner_accuracy_delta", "inner_micro", "inner_macro", "inner_worst_severity",
                "inner_worst_radius", "inner_ordinal_improvement", "inner_min_class_accuracy"]
    require(len(frame) == 600 and not frame.isna().any().any(), "selection coverage")
    counts = {}
    grouped = frame.groupby(keys)
    require(set(grouped.groups) == set(folds.groupby(keys).groups), "decision keys")
    observed = folds.groupby(keys)
    for key, group in grouped:
        group = group.sort_values("mode")
        require(group["mode"].tolist() == list(range(6)), key)
        values = group[features].to_numpy()
        accuracy, micro, macro, worst, radius, ordinal, rare = values.T
        feasible = (accuracy >= -.0025-1e-12) & (rare >= -.01-1e-12) & (ordinal >= -1e-12)
        scores = .55*micro + .25*macro + .1*worst + .1*radius + .05*ordinal
        np.testing.assert_allclose(scores, group.inner_score, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(feasible, group.feasible)
        eligible = feasible & (scores > 0)
        frontier = eligible.copy()
        for i in np.flatnonzero(eligible):
            diff = values[eligible] - values[i]
            frontier[i] = not ((diff >= -1e-12).all(axis=1) & (diff > 1e-12).any(axis=1)).any()
        np.testing.assert_array_equal(frontier, group.pareto)
        chosen = np.zeros(6, dtype=bool)
        if frontier.any():
            chosen[np.argmax(np.where(frontier, scores, -np.inf))] = True
        np.testing.assert_array_equal(chosen, group.chosen)
        offsets = group[["offset0", "offset1", "offset2", "offset3"]].to_numpy()
        require((offsets == offsets[0]).all(), key)
        fallback = not offsets.any()
        require((group.fallback == fallback).all(), key)
        reason = group.reason.iloc[0]
        require((group.reason == reason).all(), key)
        if not chosen.any():
            require(reason == "no_feasible_positive_inner_candidate" and fallback, key)
        else:
            require(reason == "selected" or (reason == "refit_constraint_failure" and fallback), key)
        if fallback:
            block = observed.get_group(key)
            for field in ("above", "correct"):
                require((block[field] == block["baseline_" + field]).all(), key)
        counts[reason] = counts.get(reason, 0) + 1
    return counts


if __name__ == "__main__":
    history()
    print("6F.3 partitions, 6F.4 oracle and shared baseline counts verified")
    print(decisions(read("6F.6B", "Selections"), read("6F.6B", "Crossfit")))
