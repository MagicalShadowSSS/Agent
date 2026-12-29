"""Wait for the exact run7 choices, then fit and validate from scratch."""

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
import data_run7 as ds
import run

# Declared before the full replay is available. One shared model per setting.
TRIALS = {
    "default": {},
    "light_vote": dict(vote_weight=0.20, bound=0.50),
    "balanced": dict(vote_weight=0.35, bound=0.75, temperature=0.025),
    "strong_vote": dict(vote_weight=0.75, bound=0.75),
    "regularized": dict(vote_weight=0.50, bound=0.50, penalty=0.10, lambda_kl=0.15),
}
PARTS = ("train", "validation")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def log(event, **values):
    print(
        json.dumps(
            dict(
                time=datetime.now().astimezone().isoformat(timespec="seconds"),
                event=event,
                **values,
            )
        ),
        flush=True,
    )


def collect(args):
    # Replay publishes choices by atomic rename. Cache only complete, audited cases.
    tasks, sets, source = ds.manifest(args)
    labels = {k: ds.read(source / "labels" / (k + ".json")) for k in sets}
    counts = {k: Counter() for k in PARTS}
    failed, by_split = [], {k: [] for k in PARTS}
    records = {k: {} for k in PARTS}
    pending = {}
    for i, t in enumerate(tasks):
        if args.smoke and t["index"] >= args.smoke:
            continue
        split = sets[t["dataset"]]
        part = next(k for k in PARTS if t["key"] in split[k])
        pending[i] = (part, [])
    total = len(pending)
    last = 0
    while pending:
        for i, (part, paths) in list(pending.items()):
            if any(not p.is_file() for p in paths):
                continue
            t = tasks[i]
            try:
                status, value = ds.load_case(t, args, source, labels, counts[part])
            except Exception as exc:
                raise ValueError(ds.key(t)) from exc
            if status == "pending":
                folder = args.replay / "runs" / t["cohort"] / t["key"]
                pending[i] = part, [folder / p for p in value]
                continue
            del pending[i]
            if status == "failed":
                failed.append(ds.key(t))
                by_split[part].append(ds.key(t))
            else:
                records[part][i] = value
            if not paths and (total - len(pending)) % 500 == 0:
                log("audit_progress", checked=total - len(pending))
        if not pending or time.monotonic() - last > 55 or not last:
            log(
                "waiting" if pending else "ready",
                ready=sum(map(len, records.values())),
                failed=len(failed),
                pending=len(pending),
                pending_per_worker=dict(Counter(i % 4 for i in pending)),
                branches=sum(c["branches"] for c in counts.values()),
            )
            last = time.monotonic()
        if pending:
            ds.check(not args.smoke, "Incomplete diagnostic subset")
            time.sleep(10)
    report = dict(counts=counts, failed=failed, failed_by_split=by_split, pending={})
    ds.save(args.out / "audit.json", report)
    if not args.smoke:
        ds.check(
            len(failed) == 18
            and sum(c["cases"] for c in counts.values()) == 4982
            and sum(c["branches"] for c in counts.values()) == 11363,
            "Unexpected run7 coverage",
        )
    result = {}
    for part, entries in records.items():
        data, meta = zip(*(entries[i] for i in sorted(entries)))
        result[part] = (
            {field: torch.tensor([r[field] for r in data]) for field in data[0]},
            list(meta),
        )
    return result, report


def changes(rows, ref):
    fixed = broken = 0
    for r in rows:
        p = r["predictions"]
        before, after = p[ref] == r["gold"], p["full"] == r["gold"]
        fixed += after and not before
        broken += before and not after
    return dict(corrected=fixed, regressed=broken, net=fixed - broken)


def fit(args, data, report, name, params):
    folder = args.out / name
    folder.mkdir()
    options = dict(run.DEFAULTS, **params)
    a = argparse.Namespace(
        **vars(args),
        **options,
        lr=0.003,
        base_epochs=2 if args.smoke else 15,
        epochs=3 if args.smoke else 40,
    )
    a.out = folder
    a.checkpoint = folder / "best.pt"
    ds.save(folder / "config.json", json.loads(json.dumps(vars(a), default=str)))
    torch.manual_seed(42)
    log("train", trial=name, settings=options)
    model = run.train(a, data)
    metrics, rows = run.evaluate(model, data["validation"])
    reloaded = run.restore(a)
    ds.check(
        (metrics, rows) == run.evaluate(reloaded, data["validation"]), "Reload mismatch"
    )
    ds.save(
        folder / "validation.json",
        dict(
            diagnostic=bool(args.smoke),
            split="validation",
            checkpoint_config=model.cfg,
            failed=report["failed_by_split"]["validation"],
            metrics=metrics,
            rows=rows,
        ),
    )
    best = ds.read(folder / "history.json")["best"]
    ds.check(
        best["validation"] == metrics["pooled"]["full"], "Checkpoint metric mismatch"
    )
    summary = dict(
        trial=name,
        checkpoint=str(a.checkpoint),
        sha256=sha(a.checkpoint),
        epoch=best["epoch"],
        metrics=metrics["pooled"],
        versus={
            k: changes(rows, k) for k in ("initial", "preview_choice", "retrieval")
        },
    )
    ds.save(folder / "summary.json", summary)
    log("validated", **summary)
    return summary


def pipeline(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    log("start", pid=os.getpid(), out=str(args.out), diagnostic=bool(args.smoke))
    code = args.out / "source"
    code.mkdir()
    sources = {}
    for p in Path(__file__).parent.glob("*.py"):
        with (code / p.name).open("xb") as f:
            f.write(p.read_bytes())
        sources[p.name] = sha(code / p.name)
    ds.save(
        args.out / "protocol.json",
        dict(
            command=sys.argv,
            python=sys.executable,
            torch=torch.__version__,
            cwd=os.getcwd(),
            seed=42,
            trials=TRIALS,
            diagnostic=bool(args.smoke),
            code=sources,
            split=str(ds.SPLIT),
            split_sha256=ds.SPLIT_SHA,
            root=str(args.root),
            replay=str(args.replay),
        ),
    )
    data, report = collect(args)
    log("audit_passed", counts=report["counts"])
    trials = []
    for name, params in TRIALS.items():
        try:
            trials.append(fit(args, data, report, name, params))
        except Exception:
            log("trial_error", trial=name, error=traceback.format_exc())
    ds.check(trials, "No successful trials")
    winner = max(trials, key=lambda t: run.selection_key(t["metrics"]["full"]))
    ds.save(
        args.out / "selection.json",
        dict(
            diagnostic=bool(args.smoke),
            winner=winner,
            trials=trials,
            failed_trials=sorted(set(TRIALS) - {r["trial"] for r in trials}),
        ),
    )
    log("selected", **winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", type=int, default=0)
    parser.set_defaults(
        root=ds.ROOT, replay=ds.REPLAY, source=None, split_manifest=ds.SPLIT
    )
    args = parser.parse_args()
    ds.check(args.smoke >= 0, "Invalid smoke size")
    args.out = args.out.resolve()
    if not args.smoke:
        lock = (ds.BASE / ".v38_run7_auto_fit.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        pipeline(args)
    except Exception:
        log("fatal", error=traceback.format_exc())
        raise
