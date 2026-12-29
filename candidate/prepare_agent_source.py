#!/usr/bin/env python3
"""Build a fresh Agent input pack using the saved Qwen+CLIP Top-10 rankings."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from os import environ

ASSETS = Path(environ.get("QGEA_ASSETS", "assets")).expanduser().resolve()


SGMEA = Path(__file__).resolve().parents[1]
EXPERIMENT = SGMEA / 'output/qwen_clip_h10_agent_1000_each_20261215'
OLD = SGMEA / "output/candidate_degree_cosine_v69_pilot_20261011"
RANKS = SGMEA / "output/candidate_encoder_swap_probe_20261215/qwen_clip_all/rankings/all"
ENTITY_ROOT = SGMEA / "output/rra_rrf_full_test_20260923/retrieval"
FB_IMAGE_MAPS = (ASSETS / "data/mmkg/entity_image_mappings")
SOURCE = EXPERIMENT / "agent_source"
DATASETS = ("zh_en", "ja_en", "fr_en", "FBDB15K", "FBYG15K")
COHORTS = {dataset: f"{dataset}_degreecosine_top10_1000" for dataset in DATASETS}
HANDLES = list("ABCDEFGHIJ")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def norm(uri: str) -> str:
    return str(uri).strip().strip("<>").strip()


def record_fields(record: dict, uri: str) -> dict:
    names = record.get("name", [])
    if isinstance(names, str):
        names = [names] if names else []
    # Freebase MIDs stay opaque, matching the frozen Agent input protocol.
    if uri.startswith("/m/"):
        names = []
    return {
        "uri": uri,
        "name": list(names),
        "attribute": list(record.get("attribute", [])),
        "relation": list(record.get("relation", [])),
    }


def add_cached_images(wanted: set[str], target: dict[str, str], path: Path):
    if not path.is_file():
        return
    try:
        values = read(path)
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(values, dict):
        return
    for uri, image_path in values.items():
        key = norm(uri)
        if key in wanted and key not in target and isinstance(image_path, str) and Path(image_path).is_file():
            target[key] = str(Path(image_path).resolve())


def mapped_fb_images(dataset: str, wanted: set[str]) -> dict[str, str]:
    path = FB_IMAGE_MAPS / dataset / "entity_image_map.jsonl"
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    freebase_paths = {}
    for row in rows:
        if row.get("kg") == "freebase":
            uri = norm(row.get("entity_uri", ""))
            images = [p for p in row.get("images", []) if Path(p).is_file()]
            if uri and images:
                freebase_paths[uri] = str(Path(images[0]).resolve())
    result = {}
    for row in rows:
        uri = norm(row.get("entity_uri", ""))
        if uri not in wanted:
            continue
        images = [p for p in row.get("images", []) if Path(p).is_file()]
        if images:
            result[uri] = str(Path(images[0]).resolve())
        else:
            aligned = norm(row.get("aligned_fb_uri", ""))
            if aligned in freebase_paths:
                result[uri] = freebase_paths[aligned]
    return result


def main():
    SOURCE.mkdir(parents=True, exist_ok=False)
    old_tasks = read(OLD / "tasks.json")
    old_labels = {dataset: read(OLD / "labels" / f"{dataset}.json") for dataset in DATASETS}
    task_rows = {dataset: [task for task in old_tasks if task["dataset"] == dataset]
                 for dataset in DATASETS}
    ranking_rows = {}
    h10 = {}
    records_by_dataset = {}
    images_needed = {}

    for dataset in DATASETS:
        labels = old_labels[dataset]
        ranking_rows[dataset] = {}
        with (RANKS / f"{dataset}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                source = norm(item.get("source", ""))
                if source in labels:
                    ranking_rows[dataset][source] = item

        assert len(task_rows[dataset]) == len(labels) == len(ranking_rows[dataset]) == 1000
        assert [task["key"] for task in task_rows[dataset]] == [f"{i:04d}" for i in range(1000)]

        needed = set()
        correct_at_10 = 0
        for source, item in ranking_rows[dataset].items():
            rank = [norm(uri) for uri in item["rank"]]
            assert len(rank) >= 20 and len(rank) == len(set(rank))
            needed.add(source)
            needed.update(rank[:10])
            correct_at_10 += int(labels[source] in rank[:10])
        h10[dataset] = {"correct": correct_at_10, "total": 1000, "hits10": correct_at_10 / 1000}
        images_needed[dataset] = needed

        catalog = {}
        with (ENTITY_ROOT / dataset / "entities.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                uri = norm(item.get("uri", ""))
                if uri in needed:
                    catalog[uri] = record_fields(item, uri)

        # Preserve the exact frozen input record wherever the previous Top-10
        # already contains a URI. New Qwen+CLIP candidates use the saved raw
        # entity catalog from the same MMKG release.
        for task in task_rows[dataset]:
            old_row = read(OLD / "inputs" / task["cohort"] / f"{task['key']}.json")
            catalog[norm(old_row["source"])] = record_fields(old_row["record"], norm(old_row["source"]))
            for candidate in old_row["candidates"]:
                uri = norm(candidate["uri"])
                if uri in needed:
                    catalog[uri] = record_fields(candidate["record"], uri)
        missing = needed - set(catalog)
        assert not missing, (dataset, len(missing), list(missing)[:3])
        records_by_dataset[dataset] = catalog

    # Reuse already-exported original image files. FB target paths follow the
    # same alignment-derived image map used by the approved Qwen+CLIP run.
    image_indices = {dataset: {} for dataset in DATASETS}
    for dataset in ("FBDB15K", "FBYG15K"):
        image_indices[dataset].update(mapped_fb_images(dataset, images_needed[dataset]))
    for dataset in DATASETS:
        cohort = COHORTS[dataset]
        add_cached_images(images_needed[dataset], image_indices[dataset],
                          OLD / "image_indices" / f"{cohort}.json")
    shutil.copy2(OLD / "tasks.json", SOURCE / "tasks.json")
    for dataset in DATASETS:
        write(SOURCE / "labels" / f"{dataset}.json", old_labels[dataset])
        write(SOURCE / "image_indices" / f"{COHORTS[dataset]}.json", image_indices[dataset])
        catalog = records_by_dataset[dataset]
        for task in task_rows[dataset]:
            case = task["key"]
            old_row = read(OLD / "inputs" / task["cohort"] / f"{case}.json")
            source = norm(old_row["source"])
            ranked = ranking_rows[dataset][source]
            top20 = [norm(uri) for uri in ranked["rank"][:20]]
            scores = [float(score) for score in ranked["scores"][:20]]
            candidates = [{"uri": uri, "record": catalog[uri]} for uri in top20[:10]]
            input_row = {
                "source": source,
                "record": catalog[source],
                "candidates": candidates,
                "baseline": {
                    "rank": top20,
                    "scores": {uri: score for uri, score in zip(top20, scores)},
                    "similarity": scores,
                    "distance": [-score for score in scores],
                },
            }
            write(SOURCE / "inputs" / task["cohort"] / f"{case}.json", input_row)
            priors = {
                uri: {
                    "initial_rank": rank,
                    "view_ranks": {view: float(rank) for view in ("name", "attribute", "relation", "image")},
                }
                for rank, uri in enumerate(top20, start=1)
            }
            write(SOURCE / "priors" / task["cohort"] / f"{case}.json", priors)
            handles = ["SRC"] + HANDLES
            preview = {
                "random": {
                    handle: {"name": [], "attributes": [], "relations": [], "images": []}
                    for handle in handles
                },
                "images": [],
            }
            write(SOURCE / "previews" / task["cohort"] / f"{case}.json", preview)

    for filename in ("runtime_model.json", "runtime_model_audit.json"):
        path = OLD / filename
        if path.exists():
            shutil.copy2(path, SOURCE / filename)
    shutil.copytree(OLD / "prompts", SOURCE / "prompts")
    write(EXPERIMENT / "candidate_h10.json", h10)
    write(EXPERIMENT / "preparation_summary.json", {
        "source": str(SOURCE),
        "tasks": sum(len(items) for items in task_rows.values()),
        "datasets": h10,
        "image_cache_files_scanned": len(DATASETS),
        "available_images": {dataset: len(image_indices[dataset]) for dataset in DATASETS},
        "agent": "frozen sequential_evsi policy snapshot; only the input Top-10 and its matching priors/previews are rebuilt",
        "fb_image_mapping": "alignment-derived entity-image mapping retained as previously authorized",
    })
    print(json.dumps(read(EXPERIMENT / "preparation_summary.json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
