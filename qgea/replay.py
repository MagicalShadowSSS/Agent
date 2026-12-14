"""Replay recorded model responses while recomputing all intervening decisions."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .agent import run
from .assets import Assets
from .protocol import ARMS, read
from .reader import Reader


def compare(actual, expected, path="trace"):
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key, value in expected.items():
            compare(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(actual) == len(expected):
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float) and isinstance(actual, (float, int)):
        if not np.isclose(actual, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"{path}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"{path}: {str(actual)[:140]} vs {str(expected)[:140]}")


class RecordedCalls:
    def __init__(self, trace):
        self.steps = trace["steps"]

    def planner(self, public, images):
        step = self.steps[len(public["history"])]
        compare(public, step["state"], "Planner input")
        return step["planner"]

    def choice(self, context, history, images):
        step = self.steps[len(history) - 1]
        compare(history, [s["reader"] for s in self.steps[:len(history)]], "Choice receipts")
        compare(images, [im for s in self.steps[:len(history)] for im in s["images"]], "Choice images")
        return step["raw_choice"]


def add_paths(parser):
    for name in ("assets", "records", "triples", "evaluation"):
        parser.add_argument("--" + name, type=Path)


def configured_paths(parser, args):
    config = {}
    config_path = args.config.expanduser().resolve() if args.config else None
    if config_path:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read config {config_path}: {exc}")
        if not isinstance(config, dict):
            parser.error("config must be a JSON object")
        allowed = {"assets", "records", "triples", "evaluation", "limit"}
        unknown = set(config) - allowed
        if unknown:
            parser.error(f"unknown config keys: {', '.join(sorted(unknown))}")

    paths = {}
    for name in ("assets", "records", "triples", "evaluation"):
        value = getattr(args, name)
        if value is not None:
            paths[name] = value.expanduser()
            continue
        value = config.get(name)
        if not value:
            parser.error(f"--{name} or {name!r} in --config is required")
        value = Path(value).expanduser()
        if not value.is_absolute() and config_path:
            value = config_path.parent / value
        paths[name] = value.resolve()

    limit = args.limit if args.limit is not None else config.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        parser.error("limit must be a positive integer")
    return paths, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON paths config, overridable by CLI flags")
    add_paths(parser)
    parser.add_argument("--limit", type=int, help="maximum number of recorded sources to replay")
    args = parser.parse_args()
    paths, limit = configured_paths(parser, args)

    torch.set_num_threads(1)
    assets = Assets(paths["assets"])
    reader = Reader(assets, paths["records"], paths["triples"])
    root = paths["evaluation"] / "native" / "runs"
    manifest = read(paths["evaluation"] / "paired_evaluation.json")
    executed = [r for r in manifest["rows"] if r["kind"] == "executed_path"]
    if not executed:
        parser.error("the evaluation manifest has no recorded executed paths")
    counts = Counter()
    try:
        for record in executed[:limit]:
            case = record["case"]
            for arm in ARMS:
                expected = read(root / case / (arm + ".json"))
                try:
                    trace = run(assets, case, RecordedCalls(expected), reader, arm)
                    compare(trace, expected)
                    compare(trace["uri"], record["uris"][arm], "panel URI")
                    if arm == "full":
                        first = next((s["after"] for s in trace["steps"] if "reader" in s), trace["direct"])
                        compare(first, record["uris"]["first"], "one-round URI")
                except Exception as exc:
                    raise RuntimeError(f"{case}/{arm}: {exc}") from exc
                counts[arm] += sum("reader" in step for step in trace["steps"])
    finally:
        reader.db.close()
    print(json.dumps(dict(sources=len(executed[:limit]), arms=len(ARMS), reads=counts)))


if __name__ == "__main__":
    main()
