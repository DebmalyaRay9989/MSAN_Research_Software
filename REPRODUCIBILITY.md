# Reproducing the aggregate results

The original Windows runs used Anaconda Python 3.13.11, NumPy 2.3.5 and pandas 2.2.3. Follow the commands in the [README](README.md) to verify the snapshot offline after installing dependencies. The source directories contain different historical modules with shared names. The verifier runs each test suite in a separate process.

## Counting rules

For threshold logits $L_{ij}$, offsets $t_j$ and gradient norm $G_i$, let $Q_{ij}=L_{ij}+t_j$. The predicted class is one plus the number of strictly positive adjusted logits. A zero stays on the lower side. The signed normalized margin is

$$
M_i=\frac{\min_j[(2\mathbf{1}_{y_i>j}-1)Q_{ij}]}{G_i}.
$$

For each radius, count observations that are correct and satisfy $M_i>r$. Divide by all observations in the group. Average the four percentage-point changes with equal weights at 0.025, 0.050, 0.100 and 0.200. Clean accuracy is the same at each radius.

- Severity 0 is the pooled row. Adding it to levels 1–5 doubles the count.
- Each model contributes 1,500 observations for each of five seeds. Those 7,500 rows represent repeated evaluations of the same cohort. The 365 Severity 2 rows correspond to 73 observations evaluated five times.
- In 6F.6B each of the 100 outer decisions has six policy rows. Count fallback once per model, seed and fold. A chosen policy can still fail its refit check.
- The customer bootstrap resamples customers across seeds conditional on fitted folds. The aggregate audit verifies the point estimates only. Reconstructing intervals, held-out ordinal MAE and individual threshold changes requires private records.

## Full replay boundary

Authorized researchers need the historical input tree referenced by the stage drivers, including private geometry, precision replay arrays, witness files and review manifests. Keep these in a separate directory. Pass that directory to the stage driver as its first argument. It will create new output there. The 6F.3 driver lives under evidence, and later drivers live under src.

## Provenance

The initial commit is `ecc950649ecb2602fb2f4f27bf0d14c34a8e5af5`. To inspect the original manifest use `git show ecc9506:SHA256SUMS.txt`. The documentation update refreshes the root README digest only. All stage manifests and ZIP bytes remain unchanged.

## GH-07 · Historical consistency and selection audit

Run these commands at the repository root after the basic verification.

```shell
python audit_history.py
python -m unittest -v test_audit_history
```

The audit separately totals pooled and individual-seed partitions for 6F.3, checks the paired decomposition, matches all 240 oracle rows to 6F.3, and recomputes the 6F.4 trade-offs and bootstrap point estimates. It compares each later stage with the zero-penalty arm's frozen baseline counts by model, seed, fold and radius. Matching counts cannot prove customer identity or fold isolation.

For HAPO the audit reads the seven recorded inner metrics for each policy. It recomputes feasibility, scores, dominance among feasible positive candidates, and the highest-scoring policy. It checks the final offsets and reported fallback against held-out counts. The three negative controls change a frontier flag, a fallback count and a policy identifier in memory.

| Recorded outcome | Outer decisions |
|---|---:|
| No feasible positive candidate | 81 |
| Selected candidate rejected at refit | 1 |
| Applied nonzero offsets | 18 |

The 19 inner selections led to 18 adjustments. For all 82 fallbacks, correct and above-radius counts match the baseline in every logged severity and radius. The audit checks the consistency of recorded refit outcomes. Verifying why a refit failed requires the underlying private data.
