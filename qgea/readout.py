"""Fold-specific feedback shared by the intermediate and final decisions."""
import numpy as np
import torch
from torch import nn

from .protocol import HANDLES, LABELS, NAMES, centered


class Readout(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(dim, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, features, context):
        paired = self.head(torch.cat((features, context), dim=-1)).squeeze(-1)
        empty = self.head(torch.cat((torch.zeros_like(features), context), dim=-1)).squeeze(-1)
        return 4 * torch.tanh((paired - empty) / 4)


def disagreement(steps, initial, rank):
    first, last = steps
    i, j = (rank.index(step["raw_choice"]["output"]["uri"]) for step in steps)

    def margin(step):
        measurements = contrasts(step["reader"])
        return np.clip(measurements[i] - measurements[j], -10., 10.) / 4

    operations = np.eye(len(NAMES))
    context = np.r_[1., float(rank[i] == initial), margin(first), margin(last),
                    operations[NAMES.index(first["chosen"])], operations[NAMES.index(last["chosen"])]]
    return (np.eye(len(rank))[i] - np.eye(len(rank))[j])[:, None] * context


def contrasts(receipt):
    return centered([receipt["observations"][h]["evidence"]["observed_contrast"] for h in HANDLES])


def prefix_features(scores, steps, vote):
    rivals = np.argmax(np.where(np.eye(10, dtype=bool), -np.inf, scores[None, :]), axis=1)
    context = np.clip(scores - scores[rivals], -12, 12)[:, None] / 4
    receipts = np.zeros((10, len(NAMES), 6))
    for step in steps:
        q = NAMES.index(step["chosen"])
        obs = [step["reader"]["observations"][h] for h in HANDLES]
        receipts[:, q, :4] = np.eye(4)[[LABELS.index(o["observation"]) for o in obs]]
        receipts[:, q, 4] = np.clip(contrasts(step["reader"]), -12, 12) / 4
        receipts[:, q, 5] = [float(o["usable"]) for o in obs]
    features = np.column_stack([receipts.reshape(10, -1), receipts[rivals].reshape(10, -1),
                                vote, vote[rivals]])
    return torch.as_tensor(features, dtype=torch.float32), torch.as_tensor(context, dtype=torch.float32)


def link_evidence(groups, path):
    scores = np.zeros(10)
    relevant = [groups[q]["citations"] for q in path if q in groups]
    for i in range(10):
        observed = {}
        for citations in relevant:
            for citation in citations[i]:
                word = citation["endpoint"]
                observed[word] = max(observed.get(word, 0.), citation["weight"])
        scores[i] = sum(observed.values())
    return scores - scores.mean()


def context_evidence(groups, path):
    selected = [op for op in path if op in groups]
    if "incident_roles" in selected:
        selected = ["incident_roles"]
    return sum((10. * np.array(groups[op]["scores"]) for op in selected), np.zeros(10))


def document_features(row, path, tables):
    features = np.zeros((10, 8))
    for j, op in enumerate(("attribute", "incident_roles")):
        if op not in path or row["case"] not in tables[j]:
            continue
        item = tables[j][row["case"]]
        if row["rank"] != item["rank"] or row["source"] != item["source"]:
            raise ValueError("Document and public candidate orders differ")
        logits = np.array(item["read"]["logits"])
        diff = np.asarray(item["values"])
        margin = np.sort(logits)[-1] - np.sort(logits)[-2]
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        block = np.c_[diff, prob, diff * np.tanh(margin / 3.), prob * (1. - np.exp(-margin))]
        features[:, 4*j:4*j+4] = block - block.mean(axis=0)
    return features


def evidence_shift(row, path, assets):
    case, fold = row["case"], str(row["fold"])
    links = link_evidence(assets.links[case]["groups"], path)
    context = context_evidence(assets.context[case]["groups"], path)
    shift = np.stack([links, context], axis=1) @ assets.link_weights[fold]["weights"]
    if "attribute" in path and case in assets.dates:
        dates = assets.dates[case]
        values = np.array([dates["values"][dates["rank"].index(uri)] for uri in row["rank"]], float)
        values = np.nan_to_num(values)
        shift += assets.date_weights[fold]["weight"] * (values - values.mean())
    return shift + document_features(row, path, assets.documents) @ assets.doc_weights[fold]["weights"]


def feedback_scores(row, steps, initial, vote, base_scores, assets):
    fold = row["fold"]
    head = assets.heads(fold)[1]
    bias = head(*prefix_features(row["z"], steps, vote)).numpy()
    if len(steps) == 2:
        coef = np.asarray(assets.vote_weights[str(fold)]["coefficients"])
        bias = bias.astype(float) + disagreement(steps, initial, row["rank"]) @ coef
    path = tuple(s["chosen"] for s in steps)
    return base_scores + bias + evidence_shift(row, path, assets)
