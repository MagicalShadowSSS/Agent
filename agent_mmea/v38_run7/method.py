"""V38 single-question model. Candidate axis A-J, hypotheses M,N, outcomes S,C,U."""

import torch
from torch import nn
from torch.nn import functional as F
from data_run7 import WIDTH

K = 10
STATE = 20 + 4


def mlp(size, out):
    return nn.Sequential(nn.Linear(size, 48), nn.SiLU(), nn.Linear(48, out))


def rival(z):
    # Best alternative for each candidate, including ties.
    mask = torch.eye(K, dtype=torch.bool, device=z.device)
    return z[:, None, :].masked_fill(mask, -torch.inf).argmax(-1)


def prequery(preview, retrieval, c0, weight):
    initial = F.one_hot(c0, K).float()
    z = retrieval + weight * initial
    margin = z - z.gather(1, rival(z))
    x = torch.cat((preview, torch.stack((retrieval, z, margin, initial), -1)), dim=-1)
    return x, z


def gains(logp, z):
    """[B,Q,K,2,3] -> [B,Q], initial pi=1/2 for each leader/rival comparison."""
    m, n = logp.exp().unbind(-2)
    i = z.argmax(-1)
    row = torch.arange(len(i), device=z.device)
    mi = m[row, :, i, :][:, :, None, :, None]
    ni = n[row, :, i, :][:, :, None, :, None]
    joint_i = 0.5 * mi * n.unsqueeze(-2)
    joint_j = 0.5 * ni * m.unsqueeze(-2)
    gain = torch.maximum(joint_i, joint_j).sum((-2, -1)) - 0.5
    weights = z.masked_fill(F.one_hot(i, K).bool(), -torch.inf).softmax(-1)
    return (weights[:, None, :] * gain.clamp_min(0)).sum(-1)


def rank_loss(values, pool, vote, gold, temp):
    positive = pool & (vote == gold[:, None])
    negative = pool & ~positive
    pairs = positive[:, :, None] & negative[:, None, :]
    counts = pairs.sum((1, 2))
    cost = F.softplus((values[:, None, :] - values[:, :, None]) / temp)
    per_state = (cost * pairs).sum((1, 2)) / counts.clamp_min(1)
    return per_state.sum() / (counts > 0).sum().clamp_min(1)


def observation_loss(logp, obs, gold, pool, match_weight):
    match = gold[:, None] == torch.arange(K, device=gold.device)
    chosen = torch.where(match[:, None, :, None], logp[..., 0, :], logp[..., 1, :])
    nll = -chosen.gather(-1, obs.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    valid = pool[:, :, None] & (obs >= 0)
    w = valid * (1.0 + (match_weight - 1.0) * match[:, None, :])
    return (nll * w).sum() / w.sum().clamp_min(1)


def centered(values, available):
    v = values.masked_fill(~available, 0)
    mean = v.sum(-1, keepdim=True) / available.sum(-1, keepdim=True).clamp_min(1)
    return (v - mean).masked_fill(~available, 0)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.base = mlp(STATE, 6)
        self.residual = mlp(STATE + WIDTH + 3, 6)
        # Margin and two sets of S,C,U, availability, centered measurement,
        # measurement availability, vote change.
        self.adjuster = mlp(1 + 2 * 7, 1)

    def initial(self, b):
        return prequery(b["preview"], b["retrieval"], b["c0"], self.cfg["vote_weight"])

    def prior(self, x):
        return self.base(x).unflatten(-1, (2, 3)).log_softmax(-1)[:, None]

    def forecast(self, x, q):
        prior = self.prior(x)
        inputs = torch.cat(
            (
                x[:, None].expand(-1, q.size(1), -1, -1),
                q[:, :, None].expand(-1, -1, K, -1),
            ),
            dim=-1,
        )
        delta = self.residual(inputs).unflatten(-1, (2, 3))
        return prior, (prior + delta.tanh()).log_softmax(-1)

    def select(self, x, z, question, pool):
        _, logp = self.forecast(x, question)
        val = gains(logp, z).masked_fill(~pool, -torch.inf)
        best, index = val.max(-1)
        return index, best > self.cfg["threshold"], val

    def update(self, z, c0, vote, obs, measure, measured, with_vote=True):
        # Training may pass Q branches. Inference passes exactly one.
        change = (F.one_hot(vote, K) - F.one_hot(c0, K)[:, None]).float()
        if not with_vote:
            change = torch.zeros_like(change)
        valid = obs >= 0
        avail = measured & valid
        direct = centered(measure, avail)
        labels = F.one_hot(obs.clamp_min(0), 3) * valid.unsqueeze(-1)
        own = torch.cat(
            [
                labels.float(),
                torch.stack((valid.float(), direct, avail.float(), change), -1),
            ],
            -1,
        )
        other = rival(z)
        paired = own.gather(2, other[:, None, :, None].expand_as(own))
        margin = (z - z.gather(1, other))[:, None, :, None].expand_as(own[..., :1])
        features = torch.cat((own, paired), -1)
        actual = self.adjuster(torch.cat((margin, features), -1))
        null = self.adjuster(torch.cat((margin, torch.zeros_like(features)), -1))
        residual = self.cfg["bound"] * (actual - null).tanh().squeeze(-1)
        return self.cfg["vote_weight"] * change, direct, residual

    def base_objective(self, b):
        x, _ = self.initial(b)
        return observation_loss(
            self.prior(x).expand(-1, b["pool"].size(1), -1, -1, -1),
            b["obs"],
            b["gold"],
            b["pool"],
            self.cfg["match_weight"],
        )

    def objective(self, b):
        x, z = self.initial(b)
        prior, logp = self.forecast(x, b["question"])
        pool, gold = b["pool"], b["gold"]
        rank = rank_loss(gains(logp, z), pool, b["vote"], gold, self.cfg["temperature"])
        obs = observation_loss(logp, b["obs"], gold, pool, self.cfg["match_weight"])
        divergences = (prior.exp() * (prior - logp)).sum(-1).mean((-1, -2))
        kl = (divergences * pool).sum() / pool.sum().clamp_min(1)
        v, d, r = self.update(
            z, b["c0"], b["vote"], b["obs"], b["measure"], b["measured"]
        )
        scores = z[:, None] + v + d + r
        target = gold[:, None].expand_as(pool)
        use = pool & (target >= 0)
        nll = (
            -scores.log_softmax(-1)
            .gather(-1, target.clamp_min(0).unsqueeze(-1))
            .squeeze(-1)
        )
        align = (
            (nll + self.cfg["penalty"] * r.square().mean(-1)) * use
        ).sum() / use.sum().clamp_min(1)
        total = (
            rank
            + self.cfg["lambda_obs"] * obs
            + self.cfg["lambda_align"] * align
            + self.cfg["lambda_kl"] * kl
        )
        return dict(total=total, rank=rank, obs=obs, align=align, kl=kl)

    @torch.no_grad()
    def predict(self, b):
        x, z = self.initial(b)
        idx, ask, values = self.select(x, z, b["question"], b["pool"])
        # Only executed branches are read. No gold or other outcomes enter selection.
        pred = {
            k: z.argmax(-1).clone()
            for k in ("full", "vote_only", "obs_only", "direct_only", "learned_only")
        }
        pred["initial"] = z.argmax(-1)
        pred["preview_choice"] = b["c0"]
        pred["retrieval"] = b["retrieval"].argmax(-1)
        if ask.any():
            row = ask.nonzero(as_tuple=True)[0]
            picked = [
                b[k][row, idx[row]][:, None]
                for k in ("vote", "obs", "measure", "measured")
            ]
            u = z[row]
            v, d, r = self.update(u, b["c0"][row], *picked)
            # Remove vote features too when removing the post-query vote path.
            _, _, r0 = self.update(u, b["c0"][row], *picked, with_vote=False)
            for name, delta in dict(
                full=v + d + r,
                vote_only=v,
                obs_only=d + r0,
                direct_only=d,
                learned_only=r0,
            ).items():
                pred[name][row] = (u + delta[:, 0]).argmax(-1)
        return pred, idx, ask, values
