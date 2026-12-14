# QGEA 823 architecture and interfaces

## Decision flow

The online policy is a bounded two-read loop over a fixed Top-10 candidate slate. Gold labels are used for offline fitting and scoring, and are not passed to Planner, Predictor, Reader, Choice or terminal selection.

### State at each read

At the first read, the state contains the public Preview, initial candidate scores, an empty Receipt history, no executed operations and a budget of two. After a read, the next state contains the selected operation, its candidate-level Receipt, the Choice response, updated scores and one fewer read. The second Planner call receives this new Receipt view and the remaining legal operations.

Planner, Predictor and Choice have intentionally different views:

- Planner receives names, attributes, relations and preview-image availability for the candidate slate, plus structured prior Receipts, the current choice and remaining budget.
- Predictor receives compact numeric state features, operation history, observation labels, bilateral-evidence flags, current score margins and 87 semantic features.
- Choice receives the original context, cumulative Receipts and acquired images.

### Planner and question pool

The Planner returns `STOP` or `CONTINUE` with operation names. The adapter must normalize any model-specific operation IDs into these names before returning the response to `qgea.agent.run`.

```python
{"action": "CONTINUE", "question_ids": ["attribute", "outgoing"]}
{"action": "STOP", "question_ids": []}
```

The Full policy constructs its pool from legal operations intersected with `attribute`, `incident_roles`, `source_photo` and Planner proposals. The Planner proposes an eligible pool; it does not select the final operation. `qgea.agent.select` uses EVSI for Full. The static-pool and fixed-order arms are comparison policies.

Operation indices are stable and follow `protocol.NAMES`:

| Index | Operation | Constraint |
| ---: | --- | --- |
| 0 | `attribute` | May be used once |
| 1 | `incident_roles` | May be used once |
| 2 | `neighbor_roles` | May be used once |
| 3 | `source_photo` | May be used once |
| 4 | `next_source_photo` | Legal only immediately after operation 3 |
| 5 | `outgoing` | May be used once |
| 6 | `incoming` | May be used once |

### Predictor and EVSI

`SemanticHead` returns probabilities with axes `(batch, operation, candidate, hypothesis, observation)`. Hypothesis order is `(N, M)` for non-match/match. Observation order is `(Support, Conflict, Unknown)`. `Unjudgeable` is represented in Reader labels but is not a fourth likelihood category.

For the current leader and each rival, `gains` enumerates the nine paired outcomes and estimates the increase in optimal binary decision value. Rival contributions are weighted by the score-derived rival distribution. This uses a conditional-independence approximation. The first-read pairwise prior is 0.5. On the second read, the first Receipt updates the prior only when both sides have usable evidence, and the state focuses on the strongest rival. Operations at or below `MIN_GAIN = 1e-7` are not selected.

### Reader, Choice and terminal readout

Reader materializes a requested prepared evidence channel into a Receipt with per-candidate observations, measurements, citations and optional image payloads. The implementation consumes precomputed Receipt files, a read-only SQLite source-record store, relation triples and supporting evidence tables. It is not a free-form online search service.

Choice returns a URI. The Agent rejects a URI outside the fixed Top-10 slate. The selected evidence measurement is centered and combined with the Choice vote. `feedback_scores` adds the learned Receipt readout and auxiliary lexical-neighbor, neighbor-context, date and document evidence. This updated result defines the next state and final decision.

Before a second Planner call, `stable_margin` checks the first Receipt only when the answer remains the Direct candidate. The frozen threshold is `4.452734096836643`. Other stopping paths include Planner `STOP`, no legal pool, near-zero EVSI and the two-read budget.

## Callable contract

The core loop accepts injected objects. No live model adapter is bundled.

```python
trace = run(assets, case, calls, reader, arm="full")
```

Expected interfaces are:

```python
calls.planner(public_state: dict, images: list) -> {
    "action": "CONTINUE" | "STOP",
    "question_ids": list[str],  # operation names, normalized by adapter
}

calls.choice(context: dict, receipts: list[dict], images: list) -> {
    "output": {"uri": str}
}

reader.reveal(row: dict, operation_index: int) -> {
    "receipt": dict,
    "labels": list[int],       # per candidate, protocol.LABELS indices
    "measurement": list[float],
    "bilateral": list[bool],
    "images": list,
}
```

The live backend must preserve the serialized model prompts and decoding behavior used by the experiment. Those prompts and the production backend have not been extracted here. Do not treat this interface example as a complete online runner.

## Training versus inference

The trained components are fold-specific M/N observation models and Receipt readout/calibration parameters. The semantic Predictor combines state features with frozen LaBSE-derived 87-dimensional semantic features using a shared lightweight network and a residual layer. This is not end-to-end VLM fine-tuning. The training workspace contains the fitting scripts and records, but they are not included in this release bundle.

At inference time, `Assets.heads(fold)` loads the saved Predictor and Receipt-readout weights. Gold labels must remain outside runtime inputs. The exact training formulation and caveats are summarized in `docs/evidence-and-limitations.md` and the source mapping.
