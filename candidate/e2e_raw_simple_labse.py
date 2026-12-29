"""End-to-end raw candidate generation with one direct text/image score.

The generator deliberately reads the raw MMKG release every time.  It does not
read candidate files, old embeddings, alignment pairs, or a task checkpoint.
Alignment pairs are opened only by the optional ``evaluate`` stage, after the
rankings have been persisted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
from os import environ

ASSETS = Path(environ.get("QGEA_ASSETS", "assets")).expanduser().resolve()

import numpy as np

from unified_raw_qwen_candidates import (
    DATASETS, MMKG, TEXT_FIELDS, dataset_dir, label, parse_fact,
    read_map, translated_names,
)

MODEL = (ASSETS / "models/LaBSE")
TOP_K = 20


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_catalog(dataset: str):
    """Return source/target records from ent_ids and raw facts only."""
    root = dataset_dir(dataset)
    source_ids = read_map(root / "ent_ids_1")
    target_ids = read_map(root / "ent_ids_2")
    all_ids = {**source_ids, **target_ids}
    records = {uri: {"uri": uri, "name": "", "attribute": [], "relation": []}
               for uri in set(source_ids.values()) | set(target_ids.values())}
    names = translated_names(dataset)
    for entity_id, uri in all_ids.items():
        if dataset in DATASETS[:3]:
            records[uri]["name"] = names.get(entity_id, "") or label(uri)
        elif uri.startswith("/m/"):
            records[uri]["name"] = ""
        else:
            records[uri]["name"] = label(uri)
    for filename in ("att_triples1", "att_triples2"):
        path = root / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8", errors="ignore") as stream:
            for line in stream:
                fact = parse_fact(line)
                if not fact:
                    continue
                subject, predicate, value = fact
                if subject in records:
                    records[subject]["attribute"].append(f"{label(predicate) or predicate}: {value}")
    for filename in ("triples_1", "triples_2"):
        path = root / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8", errors="ignore") as stream:
            for line in stream:
                fact = parse_fact(line)
                if not fact:
                    continue
                subject, relation, object_id = fact
                subject_uri = all_ids.get(subject, subject)
                object_uri = all_ids.get(object_id, object_id)
                if subject_uri in records:
                    records[subject_uri]["relation"].append(
                        f"{label(relation) or relation}: {label(object_uri) or object_uri}")
    for rec in records.values():
        rec["attribute"].sort()
        rec["relation"].sort()
        rec["text"] = "name: " + rec["name"] + "\nattributes: " + "\n".join(rec["attribute"])
        rec["text"] += "\nrelations: " + "\n".join(rec["relation"])
    sources = [records[uri] for uri in source_ids.values()]
    targets = [records[uri] for uri in target_ids.values()]
    return sources, targets


def image_vectors(dataset: str, sources, targets):
    filename = (f"{dataset}_GA_id_img_feature_dict.pkl" if dataset in DATASETS[:3]
                else f"{dataset}_id_img_feature_dict.pkl")
    with (MMKG / "pkls" / filename).open("rb") as stream:
        features = pickle.load(stream)
    arrays = []
    for side, rows in (("1", sources), ("2", targets)):
        ids = read_map(dataset_dir(dataset) / f"ent_ids_{side}")
        uri_to_id = {uri: int(entity_id) for entity_id, uri in ids.items()}
        vecs = []
        for row in rows:
            value = features.get(uri_to_id[row["uri"]])
            if value is None:
                vecs.append(None)
                continue
            vec = np.asarray(value, dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(vec)
            vecs.append(vec / norm if np.isfinite(vec).all() and norm > 1e-12 else None)
        arrays.append(vecs)
    dim = next((len(v) for v in arrays[0] + arrays[1] if v is not None), 1)
    def stack(values):
        present = np.array([v is not None for v in values], dtype=bool)
        out = np.zeros((len(values), dim), dtype=np.float32)
        for i, value in enumerate(values):
            if value is not None:
                out[i] = value
        return out, present
    return stack(arrays[0]), stack(arrays[1])


def load_text_encoder(device: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL), device=device, local_files_only=True)
    model.eval()
    model.max_seq_length = 512
    return model


def generate_one(dataset: str, root: Path, limit: int, device: str, text_weight: float, image_weight: float):
    start = time.time()
    sources, targets = build_catalog(dataset)
    if limit > 0:
        sources = sources[:limit]
    write_jsonl(root / "catalog" / f"{dataset}_sources.jsonl", sources)
    write_jsonl(root / "catalog" / f"{dataset}_targets.jsonl", targets)
    encoder = load_text_encoder(device)
    source_text = encoder.encode([row["text"] for row in sources], batch_size=32,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)
    target_text = encoder.encode([row["text"] for row in targets], batch_size=32,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).astype(np.float32)
    del encoder
    text_score = source_text @ target_text.T
    (source_img, target_img) = image_vectors(dataset, sources, targets)
    image_score = source_img[0] @ target_img[0].T
    valid_image = source_img[1][:, None] & target_img[1][None, :]
    # Missing image is not treated as zero evidence; text remains the score.
    score = text_weight * text_score + image_weight * np.where(valid_image, image_score, text_score)
    output = []
    for i, source in enumerate(sources):
        order = np.argsort(-score[i], kind="stable")[:TOP_K]
        output.append({"source": source["uri"], "rank": [targets[j]["uri"] for j in order],
                       "scores": [float(score[i, j]) for j in order],
                       "views_present": {"text": True, "image": bool(source_img[1][i])}})
    write_jsonl(root / "rankings" / "all" / f"{dataset}.jsonl", output)
    meta = {"dataset": dataset, "queries": len(sources), "targets": len(targets),
            "text_weight": text_weight, "image_weight": image_weight,
            "device": device, "elapsed_sec": time.time() - start,
            "source_text_sha256": hashlib.sha256("\n".join(x["text"] for x in sources).encode()).hexdigest(),
            "target_text_sha256": hashlib.sha256("\n".join(x["text"] for x in targets).encode()).hexdigest()}
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / f"{dataset}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta), flush=True)


def gold_pairs(dataset: str):
    root = dataset_dir(dataset)
    source_ids, target_ids = read_map(root / "ent_ids_1"), read_map(root / "ent_ids_2")
    with (root / "ill_ent_ids").open(encoding="utf-8", errors="ignore") as stream:
        for line in stream:
            bits = line.split()
            if len(bits) >= 2 and bits[0] in source_ids and bits[1] in target_ids:
                yield source_ids[bits[0]], target_ids[bits[1]]


def evaluate_one(dataset: str, root: Path, labels_root: Path):
    ranks = {r["source"]: r["rank"] for r in read_jsonl(root / "rankings" / "all" / f"{dataset}.jsonl")}
    vals = []
    label_path = labels_root / "labels" / f"{dataset}.jsonl"
    if label_path.exists():
        pairs = ((row["source"], row["gold"]) for row in read_jsonl(label_path))
    else:
        pairs = gold_pairs(dataset)
    for source, target in pairs:
        if source not in ranks:
            continue
        rank = ranks[source]
        vals.append((rank.index(target) + 1) if target in rank else 10**9)
    vals = np.asarray(vals)
    result = {"dataset": dataset, "queries": int(len(vals)),
              "H1": float(np.mean(vals <= 1) * 100), "H10": float(np.mean(vals <= 10) * 100),
              "H20": float(np.mean(vals <= 20) * 100)}
    result["gap_H20_H1"] = result["H20"] - result["H1"]
    (root / "evaluation").mkdir(parents=True, exist_ok=True)
    (root / "evaluation" / f"{dataset}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--stage", choices=("generate", "evaluate"), required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--limit", type=int, default=0,
                        help="0 ranks every raw source entity; positive values are smoke tests only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--labels-root", default="")
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--image-weight", type=float, default=0.5)
    args = parser.parse_args()
    root = Path(args.root)
    if args.stage == "generate":
        for dataset in args.datasets:
            generate_one(dataset, root, args.limit, args.device, args.text_weight, args.image_weight)
    else:
        labels_root = Path(args.labels_root) if args.labels_root else root
        for dataset in args.datasets:
            evaluate_one(dataset, root, labels_root)


if __name__ == "__main__":
    main()
