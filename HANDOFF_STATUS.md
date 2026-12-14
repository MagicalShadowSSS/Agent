# Handoff status

- Project: multimodal entity alignment Agent, QGEA 823 release packaging.
- Independent release repository: this directory. Original experiment and paper directories were left unchanged.
- Branch: `qgea-823`. Package commit: `c6bb4ab54628b1bc311a50b2e572819cd9b5e580`, pushed to `origin/qgea-823`. This status note is a follow-on documentation update. Use `git log -1` for current HEAD.
- Main code: `qgea/` contains the extracted two-read policy, Predictor/EVSI, Reader, calibrated readout, asset loader and recorded-call replay.
- Documentation: README, architecture, assets/setup, source mapping, evidence limits and this continuation note.
- Replay config: `configs/replay.example.json`, consumed by `python -m qgea.replay --config ...`.
- Removed from this copy: historical `agent/` variants, unrelated candidate controls, old MAG-EA bridge, stale candidate protocol snapshot and legacy requirements file. Source project remains unchanged.
- Not included: private 823 assets, weights, data, exact VLM backend/prompts, training runner, complete frozen-v69 candidate generator or independent test.
- Validation completed: repository syntax/compile check, three protocol/config tests, all QGEA module imports, replay CLI help and candidate CLI help. Used `hashkg` Python 3.10.20 with NumPy 2.2.6, PyTorch 2.6.0+cu124 and SciPy 1.15.3. `sentence-transformers` was absent there, so candidate generation was not run. No training or full evaluation was run.
- Evidence boundary: 823/1,000 is from the reused FBDB15K development panel, not an independent test. See `docs/evidence-and-limitations.md`.
- Remaining follow-up, if requested: restore or implement the matching online Planner/Choice adapter and training entry points using the original project sources and authorized external assets. This is outside the current code-packaging delivery.
