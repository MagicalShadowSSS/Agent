# Source and release mapping

This release is a readable extraction, not a byte-for-byte mirror of the research tree. Paths below identify the closest implementation or evidence source in the original workspace. The independent `QGEA` directory is the only directory changed for this release.

| Released file or area | Research source / role |
| --- | --- |
| `qgea/protocol.py` | Frozen policy protocol, operation legality, public-state rendering and `margin_exit` logic under `ORIGINAL/output/sequential_evsi_priority_bench_20261118/expanded_development/prospective_receipt_planner/expanded_498/lgea_expansion_v1/expanded_source_dev_v2/fb_evidence_v3/fbdb_paired_training_v1/frozen_823_evaluation/` |
| `qgea/predictor.py` | Frozen evaluation Predictor, state-feature and M/N/EVSI implementation in the `frozen_823_evaluation` import chain; semantic model definition also follows `$TRAIN/semantic_head.py` |
| `qgea/reader.py` | Frozen `live_joint` reveal path, source-record store, neighbor evidence and named relation construction; this extraction reads prepared Reader rows rather than the online source retrieval service |
| `qgea/readout.py` | Frozen calibrated-state and terminal feedback logic, with fit outputs from `$ASSETS/paired_receipt_readout` and the associated lexical, neighbor, date and document evidence tables |
| `qgea/assets.py` | Frozen evaluation setup and fold asset loading, consolidated behind one root-path object |
| `qgea/agent.py` | Two-read control flow aligned with frozen `evaluation_loop.py`, `build_loop.py`, policy helpers and calibrated terminal selection |
| `qgea/replay.py` | New package-level adapter for recorded Planner/Choice responses and stored native trajectories. This is decision replay, not fresh VLM inference. |
| `candidate/e2e_raw_single_loop.py` and retained helpers | Raw-data candidate-generation route and its imports, based on the earlier candidate source tree. It is not the frozen v69 candidate builder. |
| `configs/replay.example.json` | New, directly consumed replay CLI example. It contains placeholders and no credentials or protected data. |

Key research references, outside this public release tree:

- `$FROZEN/ablation_report.md`, `protocol.md`, `paper_training_analysis.md`, `verification.json` and `paired_evaluation.json` define the evidence scope and archived outcomes.
- `$FROZEN/evaluation_loop.py`, `build_loop.py`, `score.py` and `evaluate.py` are the evaluation call-chain references.
- `$TRAIN/semantic_head.py`, `fit_semantic.py`, `training_report.md` and `training_release.json` describe Predictor training. Only the relevant model definition is represented in this release.
- `$ASSETS/paired_receipt_readout` and `$ASSETS/live_joint/models` hold fold-specific readout parameters and operation settings, and are not committed.
- `$DEV/planner_policy_v2/planner_io.py` is an interface reference for the Planner. The VLM backend and exact prompts are not fully included here.

The original experiment code and paper files remain untouched. The prior copied `agent/` tree contained multiple historical SGMEA agent variations. It was removed because those files were not a reliable account of the frozen 823 QGEA main path. Candidate ablation/control scripts unrelated to the retained raw candidate dependency closure were also removed from this independent copy. The old `configs/candidate_protocol.json` was not loaded by any script and described an older run profile, so it was removed. Candidate options are documented as explicit CLI flags, while replay paths use the directly consumed JSON example.
