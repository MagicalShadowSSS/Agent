"""Audited CPU training / offline evaluation for the one-round run7 experiment."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from data_run7 import H, ROOT, REPLAY, SPLIT, SPLIT_SHA, check, load, save
from method import Model

DEFAULTS = dict(
    vote_weight=0.5,
    bound=1.0,
    threshold=0.005,
    temperature=0.05,
    match_weight=5.0,
    lambda_obs=1.0,
    lambda_align=1.0,
    lambda_kl=0.05,
    penalty=0.01,
)


def metrics(pred, ask, gold):
    return dict(
        n=len(gold),
        hits1=(pred == gold).double().mean().item(),
        avg_rounds=ask.double().mean().item(),
        hits10=(gold >= 0).double().mean().item(),
    )


def selection_key(m):
    return (m["hits1"], -m["avg_rounds"], m["hits10"])


@torch.no_grad()
def evaluate(model, pair):
    model.eval()
    b, meta = pair
    pred, idx, ask, val = model.predict({k: v for k, v in b.items() if k != "gold"})
    ds = [r["case"].split("/")[0] for r in meta]
    results = {}
    for name in ["pooled"] + sorted(set(ds)):
        mask = torch.tensor([name == "pooled" or d == name for d in ds])
        results[name] = {}
        for arm, p in pred.items():
            queries = (
                ask
                if arm not in ("initial", "retrieval", "preview_choice")
                else torch.zeros_like(ask)
            )
            results[name][arm] = metrics(p[mask], queries[mask], b["gold"][mask])
    rows = []
    for i, row in enumerate(meta):
        ids = row["questions"]
        rows.append(
            dict(
                case=row["case"],
                gold=row["gold"],
                chosen=ids[idx[i]] if ask[i] else None,
                values=dict(zip(ids, val[i].tolist())),
                predictions={arm: H[p[i]] for arm, p in pred.items()},
            )
        )
    return results, rows


def train(args, data):
    tr, meta = data["train"]
    va, _ = data["validation"]
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    pairs = []
    for r in meta:
        for q, v in zip(r["questions"], r["votes"]):
            if v == r["gold"]:
                for bad, w in zip(r["questions"], r["votes"]):
                    if w != r["gold"]:
                        pairs.append(dict(case=r["case"], positive=q, negative=bad))
    check(pairs, "Training split has no preference pairs")
    save(args.out / "train_pairs.json", pairs)
    save(args.out / "train_choices.json", meta)
    model = Model(cfg)
    optimizer = torch.optim.Adam(model.base.parameters(), lr=args.lr)
    history = []
    # One full batch per epoch keeps the state-wise preference weighting exact.
    for epoch in range(1, args.base_epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = model.base_objective(tr)
        check(torch.isfinite(loss), "Nonfinite base loss")
        loss.backward()
        optimizer.step()
        history.append(dict(stage="base", epoch=epoch, obs=loss.item()))
    model.base.requires_grad_(False)
    model.base.zero_grad(set_to_none=True)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.base.eval()
        optimizer.zero_grad(set_to_none=True)
        costs = model.objective(tr)
        check(torch.isfinite(costs["total"]), "Nonfinite joint loss")
        costs["total"].backward()
        optimizer.step()
        model.eval()
        pred, _, ask, _ = model.predict({k: v for k, v in va.items() if k != "gold"})
        score = metrics(pred["full"], ask, va["gold"])
        row = dict(
            stage="joint",
            epoch=epoch,
            validation=score,
            **{k: v.item() for k, v in costs.items()},
        )
        print(json.dumps(row), flush=True)
        history.append(row)
        if best is None or selection_key(score) > selection_key(best["validation"]):
            best = row
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with (args.out / "best.pt").open("xb") as f:
        torch.save(
            dict(
                weights=weights,
                best=best,
                config=cfg,
                split=SPLIT_SHA,
                smoke=args.smoke,
                root=str(args.root),
                replay=str(args.replay),
                version="v38-run7-single-round-1",
            ),
            f,
        )
    save(args.out / "history.json", dict(best=best, epochs=history))
    model.load_state_dict(weights)
    return model


def restore(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    check(
        state["version"] == "v38-run7-single-round-1"
        and state["split"] == SPLIT_SHA
        and state["smoke"] == args.smoke
        and state["root"] == str(args.root)
        and state["replay"] == str(args.replay),
        "Checkpoint / input protocol mismatch",
    )
    model = Model(state["config"])
    model.load_state_dict(state["weights"])
    return model


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "train", "eval"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path)
    p.add_argument("--replay", type=Path, default=REPLAY)
    p.add_argument("--split-manifest", type=Path, default=SPLIT)
    p.add_argument("--out", type=Path, required=True, help="New directory only")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--part", choices=["validation", "comparison_100"], default="validation"
    )
    p.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="Only first N indices per dataset, diagnostic only",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--base-epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=0.003)
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    args = p.parse_args()
    check(
        args.epochs > 0
        and args.base_epochs > 0
        and args.temperature > 0
        and args.lr > 0
        and args.match_weight > 1
        and args.smoke >= 0
        and all(getattr(args, k) >= 0 for k in DEFAULTS),
        "Invalid training parameters",
    )
    check(
        (args.action == "eval") == bool(args.checkpoint),
        "Only eval requires --checkpoint",
    )
    check(
        args.part == "validation" or (args.action == "eval" and not args.smoke),
        "comparison_100 requires a frozen full training checkpoint",
    )
    args.root = args.root.resolve()
    args.replay = args.replay.resolve()
    return args


def main():
    args = parse()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    save(
        args.out / "config.json",
        dict(
            command=sys.argv,
            python=sys.executable,
            torch=torch.__version__,
            args={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            seed=42,
            split_sha256=SPLIT_SHA,
            code=sources,
            diagnostic=bool(args.smoke),
        ),
    )
    parts = [args.part] if args.action == "eval" else ["train", "validation"]
    data, report = load(args, parts)
    save(args.out / "audit.json", report)
    print(
        json.dumps(
            dict(
                counts=report["counts"],
                failed=len(report["failed"]),
                pending=len(report["pending"]),
            )
        ),
        flush=True,
    )
    if args.action == "audit":
        return
    check(
        not report["pending"],
        "Incomplete replay. See audit.json. No training or evaluation performed.",
    )
    check(all(k in data for k in parts), "Empty split")
    if not args.smoke and args.action == "train":
        counts = report["counts"].values()
        check(
            len(report["failed"]) == 18
            and sum(c["cases"] for c in counts) == 4982
            and sum(c["branches"] for c in counts) == 11363,
            "run7 coverage changed, see audit.json",
        )
    model = train(args, data) if args.action == "train" else restore(args)
    results, rows = evaluate(model, data[args.part])
    save(
        args.out / (args.part + ".json"),
        dict(
            diagnostic=bool(args.smoke),
            split=args.part,
            checkpoint_config=model.cfg,
            failed=report["failed_by_split"][args.part],
            metrics=results,
            rows=rows,
        ),
    )
    print(json.dumps(results["pooled"]))


if __name__ == "__main__":
    main()
