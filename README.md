# M-SAN research • Ordinal threshold experiments

Debmalya Ray — IIIT Bangalore

This snapshot documents exploratory threshold experiments on frozen predictions. The above-radius measure uses local normalized margins. Customer-grouped cross-fitting reuses historical observations. These experiments do not establish robustness certification or fresh holdout performance.

| Stage | Question |
|---|---|
| 6F.3 | How much vulnerability comes from interval capacity and placement? |
| 6F.4 | What can a common threshold shift recover? |
| 6F.5 | What changes with independent ordered offsets? |
| 6F.6 | How do paired moves and severity constraints affect gains? |
| 6F.6B | Which of six policies survive Pareto screening and refit checks? |

## Contents

- `archives/` preserves all nine original ZIPs and their byte-level fingerprints in the root manifest.
- `evidence/` contains extracted aggregate review tables, stage reports and checksums. The 6F.3 source is in its evidence directory.
- `src/` contains the four extracted development packages. Run each stage from its own directory to isolate the historical modules.

## Verification

Use Python with NumPy and pandas. The reported Windows environment used Python 3.13.11, NumPy 2.3.5 and pandas 2.2.3. From the repository root run `python verify.py` to verify the snapshot and run 12 synthetic tests. The manifest describes the initial snapshot. Intentional edits will change fingerprints.

Full replay requires separately held historical inputs. Keep customer-level records, private manifests, replay arrays and checkpoints outside this repository. The original drivers refer to local paths and private archive names. Review these references, publication permissions and the manuscript review policy before making this snapshot public. No redistribution license is assigned here.
