# QGEA V38 | Single-round multimodal entity alignment

This branch contains the run7 research code. Start with [method.py](agent_mmea/v38_run7/method.py) for the learned question values and score updates, and [data_run7.py](agent_mmea/v38_run7/data_run7.py) for the construction of supervision. The model weights, checkpoints, datasets, split files, feature caches and inference records are external.

## Pipeline

| Stage | Entry point | Role |
| --- | --- | --- |
| Retrieval | [e2e_raw_compact_qwen.py](candidate/e2e_raw_compact_qwen.py) | Build candidates from names, attributes, image features and graph support |
| Inputs | [prepare_agent_source.py](candidate/prepare_agent_source.py) | Join saved rankings to the original entity records and image indices |
| Collection | [run_partition_model_pilot.py](collection/run_partition_model_pilot.py) | Generate modality-specific questions, forecast observations and store independent Reader receipts |
| Choice replay | [v38_replay_branch_choices.py](agent_mmea/v38_replay_branch_choices.py) | Reuse the same preview for an initial vote and each single-receipt branch |
| Training | [auto_fit.py](agent_mmea/v38_run7/auto_fit.py) and [run.py](agent_mmea/v38_run7/run.py) | Fit the Predictor and Score Adjustment model, select a checkpoint and evaluate ablations |
| Ranking | [evaluation/mrr](evaluation/mrr) | Recover full-library ranks and calculate MRR and MRR@10 |
| Policy comparisons | [evaluation/policy](evaluation/policy) | Compare selectors on shared questions and compare fixed templates with dynamic questions |

## Question count

For `--policy-mode sequential_evsi`, set `--questions-per-modality N` during preparation. N must be a positive integer and defaults to 3, allowing up to nine proposals across the three modalities in one round. The ordinary mode accepts up to N useful, executable questions. With `--strict-question-quota`, a modality must return exactly N executable questions or abstain. Training masks unused slots in the pool of 3 x N proposals. The query budget is separate. Use `--budget 1` for a single selection round.

The historical run7 protocol explicitly set this cap to 1. This default applies to new collection runs and does not alter the archived run7 setup or results.

Run7 allows one query per entity. Collection evaluates available branches independently to obtain training observations. The frozen Choice vote is compared with the official alignment label to construct correct-versus-incorrect pairs within a state. The Reader supplies observation supervision. Training freezes the base distribution after the first stage and learns the question residual and score adjustment together. At inference the trained selector uses the preview and question features. The selected branch supplies the vote change and evidence for reranking the ten candidates.

## Local checks

Use a Python environment with the dependencies in [requirements.txt](requirements.txt). The historical training environment used Python 3.9 and PyTorch 2.5.1. Full inference requires a Transformers build supporting Qwen3-VL. The following checks use fixtures and require no model downloads.

```bash
python -m unittest discover -s collection -q
python -m unittest discover -s agent_mmea/v38_run7 -q
python agent_mmea/v38_run7/run.py --help
```

## External inputs and execution order

Run commands from the repository root. Use absolute paths in local manifests. Set `QGEA_ASSETS` to a local directory containing `models/`, `data/mmkg/`, `data/mmkb/` and `dataset/DBP15K/` as applicable. Retrieval uses Qwen3-Embedding-8B, LaBSE and cached CLIP features. The prepared source pack supplies the path to Qwen3-VL-8B-Instruct in `runtime_model.json`. The input builder also requires historical entity catalogs, cohort manifests and preview resources. The [prompts](prompts) directory contains the final run7 system prompts.

The following commands describe the archive layout for training and evaluation. They require the original seed-42 split, the prepared source pack, frozen run7 receipts and replayed Choice records. Archive checks include file digests, source paths and run-specific counts. An arbitrary dataset will require its own manifest and checks. Use a new output directory for each invocation.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
R=output/MMEA_V38_20261222_run7
B=output/MMEA_V38_run7_branch_choice_20261224
T=agent_mmea/v38_run7
# Example for a single worker on an existing collection
python agent_mmea/v38_replay_branch_choices.py --run "$R" --out "$B" --workers 1 --worker-id 0
python "$T/run.py" audit --out output/coverage_check
python "$T/auto_fit.py" --out output/MMEA_V38_run7_fit_20261224_2251
```

The split is expected at `output/MMEA_V38_20261222/split_seed42_fixed.json`. The training driver checks for 4,982 completed cases, 18 excluded failures and 11,363 branches. Five configurations train from scratch. The original run selected the balanced configuration at epoch 8. The evaluation code shares the selected questions and weights across the vote-only, observation-only and full updates.

For MRR, run `recover.py` with the dataset names, then `parallel_rerank.py` and `check_summary.py` under `evaluation/mrr/` from the repository root. Recovery needs the original retrieval code snapshot and feature cache. Gold targets outside the ten candidates retain their retrieval ranks. For policy analysis use `evaluation/policy/` in the order `replay.py`, `prepare.py`, `templates.py`, then `llm.py` and `fixed.py` for each shard 0 through 3 with one visible GPU per worker. Finish with `verify.py`, `export.py complete --require-all` and `paired_audit.py complete verified --full`. The audit retains the ten random seeds and identifies cases where the two question sources offer the same modalities.

## Scope

The original validation split participated in checkpoint selection. The two Freebase benchmarks used alignment-dependent image mappings, and all five datasets shared the fitted model. These are development comparisons under that input protocol. The run covers a single round. Fixed questions use frozen templates with slots filled from visible source hints. Their availability can differ from dynamically generated questions.

The release adapts local paths, supports both collection snapshot layouts and uses a synthetic missing-replay fixture. It also removes a misplaced fallback from the legacy partition routine and distinguishes stop reasons outside all-branch collection. The run7 training objective and scoring code are unchanged. Full execution still requires the original external artifacts.
