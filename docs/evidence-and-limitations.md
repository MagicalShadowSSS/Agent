# Evaluation evidence and known limits

## Frozen development-panel results

The archived FBDB15K panel contains 1,000 previously used development sources. Gold appears in the fixed Top-10 for 833 sources. The archived comparison reports:

| Policy | Correct / 1,000 |
| --- | ---: |
| Direct choice | 763 |
| Full two-read policy | 823 |
| Full first read only | 814 |
| Five random seeds, mean | 813.8 |
| Full legal-template pool with the same EVSI selector | 824 |

After the first read, the second read corrected 12 answers and harmed 3, for a net gain of 9. The Full dynamic question pool did not outperform the fixed full-template pool on this panel. The M/N model and terminal receipt calibration are trained or fitted components. The Predictor should not be described as the only trained part of the Agent.

These are archived development-panel results. The development sources were repeatedly used, 27 versions were compared during development, and the confidence intervals were not corrected for that model-selection process. The strict exposure audit found no eligible independent test sample. Do not present 823/1,000 as an independent test score or claim independent generalization.

## Recorded execution versus adjudicated outcomes

The archived evaluation distinguishes three source groups:

- 698 sources had a unique terminal answer across legal paths and possible model votes.
- 232 sources had a unique answer under each named strategy.
- 70 sources had recorded path executions, including audit samples.

The archive also records exact trace verification counts by policy. A calculated outcome or a saved trace replay does not imply that a live Planner and Choice call was made for every source. The release's `qgea.replay` compares stored calls and recomputes intervening decisions, but it cannot establish complete online inference coverage.

## What is not implemented in this release

- A full raw-data-to-frozen-v69 Top-10 construction path. The retained candidate entry point also refers to an optional `build_raw_literal_kernel.py` helper that is not included, so that optional literal-kernel mode is outside this release.
- The exact live Planner and Choice VLM backend, prompts and decoding settings.
- The training/fitting commands and all fold weights.
- The protected datasets, source-record database, image features, frozen evaluation bundle and model checkpoints.
- A fresh independent test or a new reproduction of the archived accuracy result.

Use the package to inspect the actual policy structure and callable contracts. Reproduction requires recovering the external, access-controlled inputs and implementing or restoring the matching model-call adapter. No placeholder runner is included.
