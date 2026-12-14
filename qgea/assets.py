"""Read prepared 823 inputs and checkpoints independently of the training workspace."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .predictor import SemanticHead
from .protocol import read
from .readout import Readout

DOCUMENT_DIRS = ("definition_reader_native_order", "documented_profile_native_order")
TRAINING = "fbdb_paired_training_v1"


class Assets:
    def __init__(self, root, dataset="FBDB15K"):
        self.root = Path(root)
        self.dataset = dataset
        self.live = self.root / "live_joint"
        panel = read(self.live / f"{dataset}_sources.json")
        self.panel = {r["case"]: r for r in panel}
        if len(self.panel) != len(panel) or len({r["source"] for r in panel}) != len(panel):
            raise ValueError("Duplicate case or source")
        with np.load(self.root / "semantic_predictor" / f"{dataset}.npz", allow_pickle=False) as z:
            self.semantic = dict(zip(z["keys"], z["values"]))
        bank = read(self.root / f"{dataset}_bank.json")["rows"]
        self.order = {k: r["rank"] for k, r in bank.items()}

        def measurements(directory):
            return read(self.root / directory / f"{dataset}_measurements.json")["rows"]

        def fits(directory, suffix):
            return read(self.root / directory / f"{dataset}_{suffix}.json")["fits"]

        self.links = measurements("lexical_neighbors")
        self.context = measurements("neighbor_context")
        self.dates = measurements("encyclopedia_records")
        self.documents = [measurements(d) for d in DOCUMENT_DIRS]
        self.link_weights = fits("combined_neighbors", "replay")
        self.date_weights = fits("encyclopedia_records/fusion", "results")
        self.doc_weights = fits("document_readout", "replay")
        self.vote_weights = fits("sequential_votes", "results")

    def inputs(self, case):
        src = self.panel[case]
        row = read(self.live / "public" / (case + ".json"))
        initial = read(self.root / "raw_direct" / (case + ".json"))
        context = initial["context"]
        rank = row["rank"]
        if (row["case"] != case or row["dataset"] != self.dataset or
                not row["source"] == src["source"] == context["source"] or
                not set(rank) == set(src["top10"]) == set(self.order[case]) or
                len(set(rank)) != 10 or len(rank) != 10 or rank != context["rank"] or
                initial["vote"] not in rank or context["payload"]["RECEIPTS"]):
            raise ValueError(f"Inconsistent public input for {case}")
        if {"gold", "label", "measurements"} & row.keys():
            raise ValueError("Offline fields in public state")
        for key in ("public", "visible_state", "present", "roles", "z"):
            row[key] = np.asarray(row[key])
        semantic = self.semantic[case][[self.order[case].index(u) for u in rank]]
        fit = read(self.live / "models" / f"{self.dataset}_{row['fold']}.json")
        return row, context, initial["vote"], semantic, fit

    @lru_cache(maxsize=40)
    def heads(self, fold):
        checkpoint = self.root / TRAINING / "weights" / "semantic" / f"{fold}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        predictor = SemanticHead(state["base.head.0.weight"].shape[1] + 87)
        predictor.load_state_dict(state)
        checkpoint = self.root / "paired_receipt_readout" / f"{self.dataset}_{fold}.pt"
        params = torch.load(checkpoint, map_location="cpu", weights_only=True)["parameters"]
        readout = Readout(params["head.0.weight"].shape[1])
        readout.load_state_dict(params)
        return predictor.eval(), readout.eval()
