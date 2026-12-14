"""The seven deployed operations, public Planner state and stopping rules."""
import json
import math
import string

import numpy as np

HANDLES = "ABCDEFGHIJ"
NAMES = ("attribute", "incident_roles", "neighbor_roles", "source_photo",
         "next_source_photo", "outgoing", "incoming")
LABELS = ("Support", "Conflict", "Unknown", "Unjudgeable")
ARMS = ("full", "static_pool", "fixed", *(f"random{i}" for i in range(5)))
THRESHOLD = 4.452734096836643
MIN_GAIN = 1e-7


def read(path):
    return json.loads(path.read_bytes())


def centered(values):
    values = np.asarray(values, dtype=float)
    return np.nan_to_num(values - (np.nanmean(values) if np.isfinite(values).any() else 0))


def decision(row, shift):
    initial = row["direct"]
    scores = row["z"] + shift
    if row["locked"] or scores[initial] == scores.max():
        return initial
    return int(np.argmax(scores))


def legal(row, previous):
    return [q for q, present in enumerate(row["present"])
            if present and q != previous and (q != 4 or previous == 3)]


def public_state(row, context, history, executed, choice, available):
    owners = {}
    for key, uri in zip(["SRC", *HANDLES], [row["source"], *row["rank"]]):
        page = context["preview"]["random"][key]
        owners[key] = dict(uri=uri, names=page["name"],
                           attributes=[a["text"] for a in page["attributes"]],
                           relations=[r["text"] for r in page["relations"]],
                           preview_image=bool(page["images"]))
    operations = sorted(NAMES[q] for q in available)
    return dict(entities=owners, current_choice=HANDLES[row["rank"].index(choice)],
                history=[observation_view(receipt) for receipt in history],
                executed_questions=list(executed), remaining_budget=2-len(executed),
                reader_operations=dict(zip(string.ascii_lowercase, operations)),
                planning_instruction="Propose distinct executable questions that can resolve the current ambiguity. Use the acquired observations and references to choose new questions or stop.")


def observation_view(receipt):
    cited = receipt["raw_reader_output"]["cited_records"]
    owners = {h: [o["observation"], o["evidence"], o["references"]]
              for h, o in receipt["observations"].items()}
    return dict(question=receipt["question"], modality=receipt["modality"], owners=owners,
                visual_narrative=cited.get("observations", {}).get("visible_facts", ""))


def stable_margin(row, receipt, answer):
    direct = row["direct"]
    if row["rank"][direct] != answer:
        return None
    observations = receipt["observations"]
    values = [observations[h]["evidence"].get("observed_contrast") for h in HANDLES]
    finite = [x for x in values if x is not None and math.isfinite(x)]
    mean = sum(finite) / len(finite) if finite else 0.0
    evidence = [z + (x - mean if x is not None and math.isfinite(x) else 0.)
                for z, x in zip(row["z"], values)]

    def margin(scores):
        return float(scores[direct] - max(v for i, v in enumerate(scores) if i != direct))

    return min(margin(row["z"]), margin(evidence))
