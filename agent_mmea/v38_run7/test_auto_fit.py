"""Test the last missing replay case without modifying actual run7 data."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import auto_fit as queue


class QueueTest(TestCase):
    def test_last_case(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(out=root, smoke=0, replay=root)
            tasks = [dict(dataset="a", key=str(i), cohort="a") for i in range(5000)]
            manifest = (
                tasks,
                {
                    "a": {
                        "train": ["0", "1"],
                        "validation": {str(i) for i in range(2, 5000)},
                    }
                },
                root,
            )
            missing = root / "runs/a/0/initial.json"

            def case(t, args, source, labels, counts):
                i = int(t["key"])
                if not i and not missing.exists():
                    return "pending", ["initial.json"]
                if i >= 4982:
                    return "failed", None
                counts["cases"] += 1
                counts["branches"] += 2 + int(i < 1399)
                return "ready", ({"x": i}, {"id": i})

            def publish(_):
                self.assertFalse((root / "audit.json").exists())
                missing.parent.mkdir(parents=True)
                missing.touch()

            with (
                patch.object(queue.ds, "manifest", return_value=manifest),
                patch.object(queue.ds, "read", return_value={}),
                patch.object(queue.ds, "load_case", side_effect=case),
                patch.object(queue.time, "sleep", side_effect=publish) as wait,
                patch.object(queue, "log"),
            ):
                data, report = queue.collect(args)
                wait.assert_called_once()
                self.assertEqual(data["train"][0]["x"].tolist(), [0, 1])
                self.assertEqual(len(report["failed"]), 18)
                self.assertFalse(report["pending"])
                self.assertEqual(len(data["validation"][1]), 4980)

    def test_initial_changes(self):
        rows = [
            dict(gold=g, predictions=dict(initial=i, full=f))
            for g, i, f in [
                ("B", "A", "B"),
                ("C", "C", "D"),
                (None, "C", "B"),
                ("E", "F", "E"),
            ]
        ]
        self.assertEqual(
            queue.changes(rows, "initial"), dict(corrected=2, regressed=1, net=1)
        )
