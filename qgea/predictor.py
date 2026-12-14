"""Observation likelihoods and pairwise expected value of sample information."""

import numpy as np
import torch
from torch import nn

from .protocol import NAMES, centered, decision


class ObservationHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(dim, 48), nn.GELU(), nn.Linear(48, len(NAMES) * 6))

    def forward(self, x):
        batch, candidates = x.shape[:2]
        logits = self.head(x).reshape(batch, candidates, len(NAMES), 2, 3)
        return logits.permute(0, 2, 1, 3, 4).softmax(-1)


class SemanticHead(nn.Module):
    """Output axes: batch, operation, candidate, hypothesis (N, M), observation (S, C, U)."""

    def __init__(self, dim):
        super().__init__()
        self.base = ObservationHead(dim - 87)
        self.delta = nn.Sequential(nn.Linear(87 + 48, 24), nn.GELU(), nn.Linear(24, len(NAMES) * 6))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        base_x = x[:, :, :-87]
        prior = self.base(base_x)
        context = self.base.head[:2](base_x)
        adjustment = self.delta(torch.cat([context, x[:, :, -87:]], dim=-1))
        adjustment = adjustment.reshape(len(x), 10, len(NAMES), 2, 3).permute(0, 2, 1, 3, 4)
        return (prior.clamp_min(1e-8).log() + adjustment.tanh()).softmax(-1)


def state(row, semantic, previous=-1, item=None, offset=None, root_x=None):
    """Build the features visible before a read. The first forecast stays fixed across turns."""
    observed = np.full(10, 4)  # no prior query, distinct from Unjudgeable (3)
    bilateral = np.zeros(10, bool)
    shift = np.zeros(10)
    base = row["z"]
    if previous >= 0:
        observed = np.array(item["labels"])
        bilateral = np.array(item["bilateral"], dtype=bool)
        shift = centered(item["measurement"])
        base = base + offset

    scores = base + shift
    current = decision(dict(row, z=base), shift)
    rival = int(np.argmax(np.where(np.arange(10) == current, -np.inf, scores)))
    visible = row["visible_state"]
    context = np.r_[visible[current], visible[rival], np.clip(scores[current] - scores[rival], -12, 12) / 4]
    action = np.eye(len(NAMES) + 1)[previous + 1]
    features = np.column_stack([
        row["public"], row["roles"], np.broadcast_to(action, (10, len(action))),
        np.eye(5)[observed], np.clip(shift, -8, 8) / 4, np.clip(scores - scores.max(), -12, 0) / 4,
        np.broadcast_to(context, (10, len(context))), np.arange(10) == current,
        np.arange(10) == rival, semantic,
    ]).astype(np.float32)
    competitors = (scores - scores.max()).astype(np.float32)
    if previous >= 0:
        competitors[current] = -np.inf
        focus = competitors.argmax()
        competitors.fill(-np.inf)
        competitors[focus] = 0
    return dict(x=features, root_x=features if previous < 0 else root_x,
                i=current, rival=competitors, previous=max(previous, 0),
                previous_label=np.minimum(observed, 2),
                two_sided_evidence=(observed < 2) & bilateral)


def stack(states):
    return {key: torch.as_tensor(np.stack([s[key] for s in states])) for key in states[0]}


def gains(prob, current, prior, rival):
    """Enumerate the nine joint outcomes of a candidate pair before averaging over rivals."""
    match, other = prob[:, :, :, 1], prob[:, :, :, 0]
    index = torch.arange(len(prob), device=prob.device)
    left = match[index, :, current][:, :, None, :, None] * other[:, :, :, None, :]
    right = other[index, :, current][:, :, None, :, None] * match[:, :, :, None, :]
    p = prior[:, None, :, None, None]
    value = torch.maximum(p * left, (1 - p) * right).sum((-1, -2))
    gain = value - torch.maximum(prior, 1 - prior)[:, None, :]
    rivals = rival.clone()
    rivals[index, current] = -torch.inf
    return (gain.clamp_min(0) * rivals.softmax(-1)[:, None, :]).sum(-1)


def model_value(model, batch):
    prob = model(batch["x"])
    root = model(batch["root_x"])
    index = torch.arange(len(root), device=root.device)
    first = root[index, batch["previous"]]
    labels = batch["previous_label"][:, :, None, None].expand(-1, -1, 2, 1)
    likelihood = first.gather(3, labels).squeeze(3).clamp_min(1e-8)
    log_ratio = (likelihood[:, :, 1].log() - likelihood[:, :, 0].log()) * batch["two_sided_evidence"]
    current = batch["i"]
    prior = (log_ratio[index, current][:, None] - log_ratio).sigmoid()
    return prob, gains(prob, current, prior, batch["rival"])
