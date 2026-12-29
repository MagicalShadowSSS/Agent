"""Single-round V38 manifest, feature extraction and audited replay join."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[2] / "output"
ROOT = BASE / "MMEA_V38_20261222_run7"
REPLAY = BASE / "MMEA_V38_run7_branch_choice_20261224"
SPLIT = BASE / "MMEA_V38_20261222/split_seed42_fixed.json"
SPLIT_SHA = "02cab9f21a8e5da7c76a55cdcf9145f0597a7a81a86f56af167cd2d2d4b6e49c"
H = "ABCDEFGHIJ"
MODES = ("attribute", "relation", "visual")
OBS = ("Support", "Conflict", "Unknown")
WIDTH = 256


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def key(t):
    return t["dataset"] + "/" + t["key"]


def manifest(args):
    check(
        hashlib.sha256(args.split_manifest.read_bytes()).hexdigest() == SPLIT_SHA,
        "Expected original fixed seed42 split",
    )
    sets = read(args.split_manifest)["datasets"]
    tasks = read(args.root / "tasks.json")
    index = {key(t): t for t in tasks}
    check(len(tasks) == len(index) == 5000, "Incomplete task list")
    for ds, s in sets.items():
        tr, va, co = [s[k] for k in ("train", "validation", "comparison_100")]
        check(
            len(set(tr)) == 700
            and len(set(va)) == 300
            and len(set(co)) == 100
            and set(co) <= set(va)
            and not set(tr) & set(va)
            and set(tr + va) == {t["key"] for t in tasks if t["dataset"] == ds},
            ds,
        )
    cfg = read(args.root / "protocol.json")
    # Archived run7 used one proposal per modality. New collectors record the cap.
    args.questions_per_modality = cfg.get("questions_per_modality", 1)
    check(type(args.questions_per_modality) is int and args.questions_per_modality > 0,
          "Invalid questions_per_modality in protocol")
    check(
        cfg["budget"] == 1 and cfg["collect_all_proposals"] and not cfg["training"],
        "Expected one-round run7",
    )
    source = Path(cfg["source"])
    if args.source:
        check(args.source.resolve() == source.resolve(), "Source mismatch")
    return tasks, sets, source


def check_coverage(args, report):
    cases = sum(c["cases"] for c in report["counts"].values())
    branches = sum(c["branches"] for c in report["counts"].values())
    failed = len(report["failed"])
    limit = getattr(args, "questions_per_modality", 1)
    if limit == 1:
        check((failed, cases, branches) == (18, 4982, 11363), "Unexpected run7 coverage")
    else:
        check(cases + failed == 5000 and 0 < branches <= cases * len(MODES) * limit,
              "Unexpected multi-question coverage")


def choice(path, t, uris, role, source):
    x = read(path)
    check(
        x["task"] == t
        and x["role"] == role
        and x["labels_in_inference"] is False
        and x["source_decision"] == str(source)
        and x["choice"] in tuple(H)
        and uris[H.index(x["choice"])] == x["uri"],
        f"Choice mismatch {path}",
    )
    return H.index(x["choice"])


def tokens(s):
    return re.findall(r"[^\W_]+", s.casefold())


def question_features(question, query, modality):
    # Signed lexical unigram/bigram features of the actual question and query.
    features = [0.0] * WIDTH
    for prefix, text in (
        ("text", question),
        ("query", json.dumps(query, sort_keys=True, ensure_ascii=False)),
    ):
        words = tokens(text)
        for w in words + [a + " " + b for a, b in zip(words, words[1:])]:
            d = hashlib.blake2b(
                (prefix + w).encode("utf8", "replace"), digest_size=4
            ).digest()
            features[d[0]] += 1 if d[1] & 1 else -1
    norm = math.sqrt(sum(x * x for x in features)) or 1
    return [x / norm for x in features] + [float(modality == m) for m in MODES]


def preview_features(text, uris):
    # Only the frozen preview block is read. No receipt, posterior or labels.
    rows = {h: [set(), set(), set(), set()] for h in (*H, "SRC")}
    owners = {}
    for h, field, val in re.findall(
        r"^\[(SRC|[A-J])\.(record|name|attribute|relation|image)[^\]]*\] (.*)$",
        text,
        re.M,
    ):
        if field == "record":
            owners[h] = json.loads(val)["uri"]
        else:
            j = ("name", "attribute", "relation", "image").index(field)
            rows[h][j].update((set(tokens(val)) - {"text"} if j < 3 else {"image"}))
    check([owners[h] for h in H] == uris and "SRC" in owners, "Preview ordering")

    def pair(a, b):
        return [
            min(1, len(a) / 20),
            min(1, len(b) / 20),
            len(a & b) / max(1, len(a | b)),
            float(bool(a)),
            float(bool(b)),
        ]

    return [sum((pair(a, b) for a, b in zip(rows["SRC"], rows[h])), []) for h in H]


def numeric_literal(records):
    # Restrict to unambiguous single typed literals. A signature may be free text.
    if len(records) != 1:
        return None
    row = records[0]
    match = re.fullmatch(
        r'"([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)"\^\^<([^>]+)>',
        str(row.get("value", "")).strip(),
    )
    if not match or not row.get("predicate"):
        return None
    value = float(match[1])
    if math.isfinite(value):
        return (row["predicate"].casefold(), match[2]), value


def measurement(branch, h):
    item = branch["reader_output"]["candidate_observations"][h]
    direct = item.get("measurement")
    if type(direct) in (int, float) and math.isfinite(direct):
        return direct
    if branch["modality"] != "attribute":
        return None
    refs = branch["cited_records"]
    a = numeric_literal(refs.get("SRC", []))
    b = numeric_literal(refs.get(h, []))
    if a and b and a[0] == b[0]:
        # Explicit run7 convention: relative closeness of same-property / same-unit scalars.
        return 1 - abs(a[1] - b[1]) / max(abs(a[1]) + abs(b[1]), 1e-12)
    return None


def receipt(b, roles, stats):
    out = b.get("reader_output") or {}
    obs = [-1] * 10
    measures = [0.0] * 10
    measured = [False] * 10
    stats["branches"] += 1
    stats["missing_forecast"] += int(not b.get("prediction"))
    if not out.get("valid"):
        stats["invalid_reader"] += 1
    elif not out.get("source_available"):
        stats["source_unavailable"] += 1
    else:
        check(
            out["question_id"] == b["question_id"]
            and set(out["candidate_observations"]) == set(H)
            and "sequential_reader_" + b["modality"] in roles,
            "Reader trace mismatch",
        )
        invalid = set(out.get("invalid_handles", []))

        def supported(h, row):
            ids = {
                r["id"]
                for r in b["cited_records"].get(h, [])
                if r["id"].startswith(h + ".")
            }
            return bool(row.get("signature") and ids.intersection(row["evidence_refs"]))

        src = out["source_observation"]
        check(
            "SRC" not in invalid
            and src["status"] == "Support"
            and supported("SRC", src),
            "Missing SRC provenance",
        )
        for i, h in enumerate(H):
            row = out["candidate_observations"][h]
            if h in invalid:
                stats["unreadable_candidates"] += 1
                continue
            status = OBS.index(row["status"])
            if status != 2:
                check(supported(h, row), "Missing candidate provenance")
                val = measurement(b, h)
                if val is not None:
                    measured[i], measures[i] = True, val
                    stats["measured_candidates"] += 1
            obs[i] = status
            stats["assessable"] += 1
    return obs, measures, measured


def load_case(t, args, source, labels, stats):
    rel = t["cohort"] + "/" + t["key"]
    folder = args.root / "runs" / rel
    origin = folder / "decision.json"
    target = args.replay / "runs" / rel
    if (folder / "failed.json").exists():
        check(not origin.exists(), f"Conflicting terminals {rel}")
        return "failed", None
    check(origin.exists(), f"Missing run7 terminal {rel}")
    d = read(origin)
    check(d["task"] == t and len(d["rounds"]) <= 1 and not d["labels_loaded"], rel)
    bs = d["branch_receipts"]
    ids = [b["question_id"] for b in bs]
    limit = getattr(args, "questions_per_modality", d.get("questions_per_modality", 1))
    counts = Counter(b["modality"] for b in bs)
    check(
        type(limit) is int and limit > 0 and d.get("questions_per_modality", limit) == limit
        and len(set(ids)) == len(ids)
        and all(m in MODES and n <= limit for m, n in counts.items()),
        f"Repeated question ID or invalid per-modality question count {rel}",
    )
    paths = [target / "initial.json"] + [
        target / "branches" / (hashlib.sha256(q.encode()).hexdigest()[:20] + ".json")
        for q in ids
    ]
    missing = [str(p.relative_to(target)) for p in paths if not p.is_file()]
    if missing:
        return "pending", missing
    inp = read(source / "inputs" / (rel + ".json"))
    uris = [x["uri"] for x in inp["candidates"]]
    base = inp["baseline"]
    check(len(set(uris)) == len(uris) == 10 and base["rank"][:10] == uris, rel)
    scores = [base["scores"][u] for u in uris]
    check(
        all(math.isfinite(x) for x in scores) and scores == base["similarity"][:10], rel
    )
    roles = [x["role"] for x in d["policy_calls"]]
    i = max(i for i, r in enumerate(roles) if r == "planner_choice")
    preview = read(folder / "calls" / f"{i:02d}_planner_choice.user.json")[
        "ENTITY_EVIDENCE"
    ]
    x = preview_features(preview, uris)
    c0 = choice(paths[0], t, uris, "initial_preview_choice", origin)
    qs = []
    votes = []
    obs = []
    measures = []
    measured = []
    for b, p in zip(bs, paths[1:]):
        check(
            b["round_id"] == 1
            and b["modality"] in MODES
            and b["question"].strip()
            and isinstance(b["query"], dict),
            rel,
        )
        qs.append(question_features(b["question"], b["query"], b["modality"]))
        votes.append(choice(p, t, uris, "independent_branch_choice", origin))
        o, m, a = receipt(b, roles, stats)
        obs.append(o)
        measures.append(m)
        measured.append(a)
    gold = labels[t["dataset"]][inp["source"]]
    y = uris.index(gold) if gold in uris else -1
    stats["cases"] += 1
    stats["no_proposal"] += int(not bs)
    stats["gold_in_top10"] += int(y >= 0)
    npos = votes.count(y)
    stats["preference_states"] += int(0 < npos < len(bs))
    stats["pairs"] += npos * (len(bs) - npos)
    pad = len(MODES) * limit - len(bs)
    data = dict(
        preview=x,
        retrieval=scores,
        c0=c0,
        question=qs + [[0.0] * (WIDTH + 3)] * pad,
        pool=[True] * len(bs) + [False] * pad,
        vote=votes + [c0] * pad,
        obs=obs + [[-1] * 10] * pad,
        measure=measures + [[0.0] * 10] * pad,
        measured=measured + [[False] * 10] * pad,
        gold=y,
    )
    # Standalone metadata for reproducible preference pairs and validation predictions.
    meta = dict(
        case=key(t),
        questions=ids,
        modalities=[b["modality"] for b in bs],
        initial=H[c0],
        votes=[H[v] for v in votes],
        gold=H[y] if y >= 0 else None,
    )
    return "ready", (data, meta)


def load(args, parts):
    tasks, sets, source = manifest(args)
    labels = {ds: read(source / "labels" / (ds + ".json")) for ds in sets}
    report = {"failed": [], "pending": {}, "counts": {k: Counter() for k in parts}}
    report["failed_by_split"] = {k: [] for k in parts}
    rows = {k: [] for k in parts}
    for t in tasks:
        spec = sets[t["dataset"]]
        for part in parts:
            if t["key"] not in spec[part]:
                continue
            if args.smoke and t["index"] >= args.smoke:
                continue
            try:
                status, value = load_case(
                    t, args, source, labels, report["counts"][part]
                )
            except Exception as e:
                raise ValueError(f"{key(t)}: {e}") from e
            if status == "failed":
                report["failed"].append(key(t))
                report["failed_by_split"][part].append(key(t))
            elif status == "pending":
                report["pending"][key(t)] = value
            else:
                rows[part].append(value)
    result = {}
    for k, items in rows.items():
        if items:
            data, meta = zip(*items)
            result[k] = (
                {field: torch.tensor([x[field] for x in data]) for field in data[0]},
                list(meta),
            )
    return result, report
