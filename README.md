# QGEA 823 Agent Framework

This repository is a readable code release of the two-read QGEA agent and its raw-data four-view candidate-generation research pipeline. The package in `qgea/` is the primary 823 agent implementation. It is designed to consume prepared inputs and model assets, with Planner and Choice calls supplied by an adapter.

This release does not claim one-command reproduction of the 823 result. It does not include the private evaluation bundle, model weights, image features, the complete online VLM backend, or the training entry points. `qgea.replay` replays recorded Planner and Choice responses while recalculating intermediate decisions. It does not perform fresh online VLM inference.

## Pipeline at a glance

```mermaid
flowchart LR
    A[Raw entity records and image features] --> B[Name, attribute, relation, image views]
    B --> C[Candidate fusion and graph support]
    C --> D[Fixed Top-10 slate and finite Preview]
    D --> E[Direct initial choice]
    E --> F[Planner proposes operations or STOP]
    F --> G[Semantic M/N predictor and pairwise EVSI]
    G --> H[Reader returns a cited Receipt]
    H --> I[Choice and calibrated evidence readout]
    I --> J{Stop or plan second read}
    J -->|second read| F
    J -->|stop| K[Final URI within Top-10]
```

Candidate generation and the frozen 823 Agent use different prepared inputs. The included candidate scripts document and implement a raw-data retrieval route. They do not regenerate the exact frozen v69 Top-10 slate used by the 823 evaluation.

## Repository layout

| Path | Purpose |
| --- | --- |
| `qgea/protocol.py` | Seven operations, legal-action rules, public Planner state, decision and stopping helpers |
| `qgea/predictor.py` | Observation likelihoods under match/non-match hypotheses and pairwise EVSI |
| `qgea/reader.py` | Requested-operation Receipt assembly from prepared evidence, records and relation triples |
| `qgea/readout.py` | Intermediate/final calibrated evidence and learned Receipt readout |
| `qgea/assets.py` | Loader for prepared 823 inputs and fold-specific checkpoints |
| `qgea/agent.py` | Main two-read loop with injected Planner, Choice and Reader interfaces |
| `qgea/replay.py` | Recorded-call replay and decision-trace comparison |
| `candidate/` | Raw four-view candidate-generation entry point and its required helper modules |
| `configs/replay.example.json` | Example configuration consumed by the replay CLI |
| `configs/candidate_paths.example.env` | Shell environment example for raw candidate generation |
| `docs/` | Architecture, asset requirements, source mapping and evidence boundaries |
| `HANDOFF_STATUS.md` | Concise continuation state for future sessions |

The old `agent/` SGMEA snapshots and unrelated candidate-control scripts were removed from this independent copy. The original experiment project and paper directory were left unchanged.

## What the Agent does

The Agent keeps every choice inside the fixed Top-10 candidate slate. It runs at most two evidence reads. Each read follows this sequence:

1. Planner receives the public candidate Preview, structured Receipt history, executed operations and remaining budget. It proposes `CONTINUE` with operation names or returns `STOP`.
2. The legal operation set is filtered by availability, operation prerequisites and duplicate use. The Full policy intersects that set with the three default operations (`attribute`, `incident_roles`, and `source_photo`) plus Planner proposals.
3. The M/N predictor estimates Support, Conflict and Unknown likelihoods for a match and a non-match. EVSI scores candidate operations against the current leader's strongest rival. EVSI, rather than Planner, selects the read to execute.
4. Reader returns candidate-level observations, measurements, citations and any prepared images. Choice receives cumulative Receipt history and acquired images.
5. The readout combines the updated scores, Choice vote, Receipt measurements and fitted calibration features. The first Receipt can also trigger the calibrated margin stop before a second read.

The seven operation names are `attribute`, `incident_roles`, `neighbor_roles`, `source_photo`, `next_source_photo`, `outgoing`, and `incoming`. `next_source_photo` is available only after `source_photo`. An operation cannot be repeated. `Unjudgeable` marks unusable evidence and is excluded from the Support/Conflict/Unknown likelihood update.

See [`docs/architecture.md`](docs/architecture.md) for the state flow and callable schemas.

## Local setup and checks

The replay path uses Python, NumPy and PyTorch. The candidate-generation path also uses SciPy and Sentence Transformers. Install versions compatible with the local model environment. Exact historical package versions were not confirmed for this release, so dependency versions are intentionally not pinned.

Run lightweight checks without loading datasets, checkpoints or VLMs:

```bash
python scripts/check_repo.py
python -m unittest discover -s tests -v
python -m qgea.replay --help
```

The replay example contains placeholder paths. Edit it to point to the prepared asset root, source-record SQLite database, raw relation triples and frozen evaluation directory, then run:

```bash
python -m qgea.replay --config configs/replay.example.json
```

Set `limit` to a small positive number for a quick recorded-path check. Omitting it replays every source with recorded executed paths. Replay loads the fold-specific Predictor and Receipt-readout checkpoints and reads local evidence. It does not call a Planner or Choice model.

## Candidate-generation entry point

`candidate/e2e_raw_single_loop.py` reads the raw entity releases and local per-entity image feature pickle. The generation path creates four views, fuses them, applies correspondence/graph support and writes rankings. Gold labels are only read by the separate evaluation stage. This is a candidate code path, not a frozen 823 evaluation command.

The CLI defaults and run settings are in the script. A small explicit invocation is:

```bash
source configs/candidate_paths.example.env
python candidate/e2e_raw_single_loop.py \
  --root outputs/candidate-example \
  --stage generate \
  --datasets FBDB15K \
  --update residual \
  --steps 2 \
  --readout compatibility \
  --scope ordinary \
  --attribute-mode typed \
  --calendar-kernel overlap \
  --fusion geometric \
  --correspondence balanced \
  --support-statistic degree_cosine \
  --support-norm rowmax \
  --support-k 20
```

This command can consume substantial disk, memory and GPU resources. The lightweight checks above do not run it. The example environment file uses placeholders and must be edited first. Dataset layouts and model inputs are described in [`docs/assets-and-setup.md`](docs/assets-and-setup.md).

## Result and evidence scope

The frozen report records 823 correct answers out of 1,000 on previously used FBDB15K development sources, with Gold in the fixed Top-10 for 833 sources. Direct choice scored 763. The five-seed random comparison averaged 813.8, while the full legal-template pool with EVSI scored 824. The second read changed 12 wrong answers to right and 3 right answers to wrong. The dynamic question-pool result therefore does not establish a positive gain over the full legal-template pool.

This is not an independent test result. The frozen report also distinguishes source-level path certificates from actual recorded calls. Those numbers describe prior archived experiments and are not a fresh validation performed by this repository cleanup. More detail and limitations are in [`docs/evidence-and-limitations.md`](docs/evidence-and-limitations.md).
