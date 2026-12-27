# M-SAN research preview · 0.1.0.dev0

This private package evaluates frozen five-level ordinal predictions and fits candidate threshold offsets. It contains the numerical routines from stage 6F.6B at commit `344c64b3e5ddbf37ea432e2d9289a8711f89cf3b`. Training, customer-level data, checkpoints and historical replay drivers are excluded. No redistribution license is assigned.

## Install and run

From this directory in a clean Python 3.12 or 3.13 environment run

```shell
python -m pip install .
python -m unittest -v test_package
msan-research demo
```

The demo uses five synthetic observations. Expected counts are five correct and 4, 3, 2, 1 above the respective radii.

## Evaluate held-out predictions

```python
from msan_research import evaluate

correct, above = evaluate([[0.5, -0.5, -1.5, -2.5]], [2], [5.0])
assert correct.tolist() == [True]
assert above.tolist() == [[True, True, False, False]]
```

Supply a nonempty N by 4 array of finite strictly descending logits, N integer labels in 1–5 and N gradient norms greater than 1e-12. Optional `offsets` are four additive logit adjustments. Adjusted logits must stay strictly descending. A zero counts toward the lower category. The N by 4 boolean result uses a strict margin comparison at radii 0.025, 0.050, 0.100 and 0.200. Local linear margins cannot certify global robustness.

## Fit a single policy

```python
from msan_research import fit_candidate, evaluate

def evaluate_split(train, held_out):
    offsets = fit_candidate(*train, mode=5)
    return evaluate(*held_out, offsets=offsets)
```

Each tuple contains logits, labels and norms. Keep customers disjoint across partitions. Modes 0–1 use adaptive search, 2–4 use ACPO, and 5 refines a hybrid candidate. The function returns four offsets. It does not perform nested policy selection or guarantee held-out performance. Use inner validation for selection and reserve the outer fold for evaluation.

## Build locally

Install `build` and run `python -m build` here. From the repository root, `python tools/check_package.py build` checks the two distributions against the source tree and writes their SHA256 manifest. Run `python tools/check_package.py test` to check that manifest and test each distribution in its own temporary environment. Dependency installation needs a package index.
