import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qgea.protocol import legal, stable_margin
from qgea.replay import configured_paths


class ProtocolTests(unittest.TestCase):
    def test_operation_legality_and_photo_prerequisite(self):
        row = {"present": [True] * 7}
        self.assertEqual(legal(row, -1), [0, 1, 2, 3, 5, 6])
        self.assertEqual(legal(row, 3), [0, 1, 2, 4, 5, 6])

    def test_stable_margin_requires_direct_answer(self):
        row = {"direct": 0, "rank": [f"u{i}" for i in range(10)],
               "z": np.array([5.0] + [0.0] * 9)}
        receipt = {"observations": {
            chr(ord("A") + i): {"evidence": {"observed_contrast": 0.0}}
            for i in range(10)
        }}
        self.assertEqual(stable_margin(row, receipt, "u0"), 5.0)
        self.assertIsNone(stable_margin(row, receipt, "u1"))

    def test_replay_config_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "configs" / "replay.json"
            config_path.parent.mkdir()
            config_path.write_text(json.dumps({
                "assets": "../assets", "records": "records.sqlite",
                "triples": "triples.txt", "evaluation": "../evaluation", "limit": 1,
            }))
            parser = argparse.ArgumentParser()
            args = argparse.Namespace(config=config_path, assets=None, records=None,
                                      triples=None, evaluation=None, limit=None)
            paths, limit = configured_paths(parser, args)
            self.assertEqual(paths["assets"], (config_path.parent / "../assets").resolve())
            self.assertEqual(paths["records"], (config_path.parent / "records.sqlite").resolve())
            self.assertEqual(limit, 1)


if __name__ == "__main__":
    unittest.main()
