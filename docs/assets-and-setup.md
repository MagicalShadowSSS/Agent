# Assets, models and local setup

## QGEA replay inputs

`qgea.replay` expects local files already produced by the frozen evaluation workflow. A representative layout is:

```text
ASSETS/
  live_joint/FBDB15K_sources.json
  live_joint/public/<case>.json
  live_joint/reader/<case>/<operation-index>.json
  live_joint/models/FBDB15K_<fold>.json
  semantic_predictor/FBDB15K.npz
  FBDB15K_bank.json
  raw_direct/<case>.json
  lexical_neighbors/FBDB15K_measurements.json
  neighbor_context/FBDB15K_measurements.json
  encyclopedia_records/FBDB15K_measurements.json
  definition_reader_native_order/FBDB15K_measurements.json
  documented_profile_native_order/FBDB15K_measurements.json
  combined_neighbors/FBDB15K_replay.json
  encyclopedia_records/fusion/FBDB15K_results.json
  document_readout/FBDB15K_replay.json
  sequential_votes/FBDB15K_results.json
  fbdb_paired_training_v1/weights/semantic/<fold>.pt
  paired_receipt_readout/FBDB15K_<fold>.pt
```

The precise fields and fold files are validated as they are loaded by `qgea/assets.py`, `qgea/reader.py` and `qgea/readout.py`. The handoff files in the original research workspace are not copied here because they include restricted evaluation data, model weights and caches.

Additional replay inputs are:

- `records`: read-only SQLite database with a `record(uri, data)` table. For the archived FBDB15K run this is the paired-training source store's `FBDB15K.sqlite`.
- `triples`: raw FB15K relation triples used for named relation evidence.
- `evaluation`: frozen evaluation directory containing `paired_evaluation.json` and `native/runs/<case>/<arm>.json` recorded traces.

The paths are configurable through `--assets`, `--records`, `--triples` and `--evaluation`, or the JSON example at `configs/replay.example.json`. The example is tracked by Git and is read by the replay CLI. Paths inside the JSON file are resolved relative to that file when they are not absolute.

## External models and derived assets

The server inventory used these local model families:

- Qwen3-VL-8B-Instruct for Planner and Choice in the frozen experiment.
- LaBSE for frozen text-semantic representations used by the semantic Predictor.
- Qwen3-Embedding-8B in the separate raw candidate-generation pipeline.
- Local image feature pickles are candidate-generation inputs. This released route reads feature vectors and does not download or run an image encoder.

The core package currently loads the saved fold-specific Predictor and readout weights. It does not load a live VLM itself. Model paths, features, datasets and checkpoints are intentionally absent from Git.

## Candidate data layout

The candidate scripts use `SGMEA_MMKGB_ROOT` for the local raw release. The expected families include `DBP15K/{zh_en,ja_en,fr_en}`, `FBDB15K/norm`, `FBYG15K/norm`, and the `pkls/` image-feature directory. The text models are local paths selected with `SGMEA_EMBEDDING_MODEL` and `SGMEA_TEXT_MODEL`. An editable shell example is in `configs/candidate_paths.example.env`.

The raw candidate generator has separate `generate` and `evaluate` stages. Only `evaluate` reads alignment labels. Generation can require broad entity catalogs, image feature pickles, local model checkpoints, substantial storage and a GPU. Do not use it as a lightweight smoke test.

## Dependency note

The top-level requirements list covers direct dependencies used by the released package and retained candidate path. Historical versions could not be verified. Install a PyTorch build compatible with the host and then validate imports before running any data job. No dependency download is needed for the static checks in this repository if those dependencies are already available.
