# Handoff status

- Project: multimodal entity alignment Agent, QGEA 823 release packaging.
- Independent release directory: this repository. Original experiment and paper directories were left unchanged.
- Branch: `qgea-823`. Starting HEAD before this cleanup: `115cb64c89ea18931f6e204be69e8db05a415be8`.
- Main code: `qgea/` contains the extracted two-read policy, Predictor/EVSI, Reader, calibrated readout, asset loader and recorded-call replay.
- Documentation: README, architecture, asset/setup, source mapping, evidence limits and this continuation note.
- Replay config: `configs/replay.example.json`, read by `python -m qgea.replay --config ...`.
- Removed from this copy: historical `agent/` variants, unrelated candidate controls, old MAG-EA bridge, stale candidate protocol snapshot and legacy requirements file. Source project remains unchanged.
- Not included: private 823 assets, weights, data, exact VLM backend/prompts, training runner, complete frozen-v69 candidate generator or independent test.
- Validation completed: repository syntax/compile check, two protocol tests, all `qgea` module imports, replay CLI help and candidate CLI help. Used `hashkg` Python 3.10.20 with NumPy 2.2.6, PyTorch 2.6.0+cu124 and SciPy 1.15.3. `sentence-transformers` was absent there, so candidate generation was not run. No training or full evaluation was run.
- Key evidence: `docs/evidence-and-limitations.md`. The 823/1,000 result is from the reused FBDB15K development panel, not an independent test.
- Next action: review final Git diff, commit on this branch and push the branch to `origin` without changing `main` or force-pushing.
