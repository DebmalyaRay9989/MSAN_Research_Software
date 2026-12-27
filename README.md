# M-SAN · Ordinal threshold experiments

**Debmalya Ray — IIIT Bangalore**

How much can changing four ordinal thresholds improve the margins of a frozen five-level classifier? This repository contains the analysis code and aggregate evidence for stages 6F.3 through 6F.6B. Training data, model weights and individual predictions remain outside this snapshot.

For the installable Python API and synthetic CLI demo, see the [private package guide](package/README.md).

## Verify the snapshot

Use Python 3.13 in a clean environment. From the repository root run

```shell
python -m pip install -r requirements.txt
python verify.py
python audit_results.py
```

The first check verifies file hashes and runs 12 synthetic tests. The second reconstructs the table below and checks fold totals and reported point estimates across four model families. Both work without private data.

## What changed for Multi-radius V2?

Each row compares an optimizer with the same frozen baseline. Changes are in percentage points (pp). The last column shows correct predictions among 365 Severity 2 observations pooled across seeds. The baseline had 118 correct.

| Stage | Mean above-radius change | Clean accuracy change | Severity 2 correct |
|---|---:|---:|---:|
| [6F.5 adaptive](evidence/6F.5/Tradeoffs.csv) | +1.100 pp | +0.187 pp | 88 |
| [6F.6 ACPO](evidence/6F.6/Tradeoffs.csv) | +0.237 pp | +0.093 pp | 111 |
| [6F.6B HAPO](evidence/6F.6B/Tradeoffs.csv) | +0.057 pp | +0.027 pp | 118 |

The largest mean gain coincided with 30 fewer correct Severity 2 predictions. HAPO preserved the baseline count and produced a smaller overall gain. These comparisons reuse a historical cohort. They cannot establish independent generalization or a formal robustness guarantee.

## Experiment design

```mermaid
flowchart TD
    A["Frozen logits and gradient norms"] --> B["Group observations by customer"]
    B --> C["Outer training customers"]
    B --> D["Held-out customers"]
    C --> E["Compare policies on inner folds"]
    E --> F{"Eligible policy?"}
    F -->|Yes| G["Refit thresholds and check constraints"]
    F -->|No| H["Keep baseline"]
    G -->|Pass| I["Evaluate on outer fold"]
    G -->|Fail| H
    H --> I
    D --> I
    I --> J["Aggregate by severity, radius and seed"]
```

The diagram shows HAPO selection. Start with [6F.3 geometry](evidence/6F.3/Methods.txt) and the [6F.4 common-shift experiment](src/6F.4/README.md) for the earlier diagnostics. The [source](src/) and [nine original archives](archives/) preserve the stage-specific implementations.

[Reproducibility](REPRODUCIBILITY.md) · [Citation](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Governance](GOVERNANCE.md) · [Security](SECURITY.md) · [Conduct](CODE_OF_CONDUCT.md) · [Changes](CHANGELOG.md)
