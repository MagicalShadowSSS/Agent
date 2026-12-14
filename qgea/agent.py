"""The two-read QGEA loop used by both online execution and exact replay."""
import random

import numpy as np
import torch

from .predictor import model_value, stack, state
from .protocol import ARMS, MIN_GAIN, NAMES, THRESHOLD, centered, decision, legal, public_state, stable_margin
from .readout import feedback_scores


def question_pool(available, plan, arm):
    proposed = set(plan["question_ids"])
    if plan["action"] != "CONTINUE" or not proposed or not proposed <= {NAMES[q] for q in available}:
        raise ValueError("Invalid Planner action or unknown operation")
    if arm in ("fixed", "static_pool"):
        return available
    return [q for q in available if q in (0, 1, 3) or NAMES[q] in proposed]


def select(arm, pool, gain, fit, source, turn):
    if arm == "fixed":
        fixed = [NAMES.index(name) for name in fit["fixed"]]
        return next((q for q in fixed if q in pool), min(pool))
    if arm.startswith("random"):
        seed = f"fb-controlled-v3/{int(arm[6:])}/{source}/{turn}"
        return random.Random(seed).choice(sorted(pool))
    return max(pool, key=lambda q: gain[q])


@torch.inference_mode()
def run(assets, case, calls, reader, arm="full"):
    if arm not in ARMS:
        raise ValueError(arm)
    row, context, initial, semantic, fit = assets.inputs(case)
    model, _ = assets.heads(row["fold"])
    rank = row["rank"]
    direct = rank[row["direct"]]
    answer, raw = direct, initial
    steps, history, executed, images = [], [], [], []
    previous, item, root_x = -1, None, None
    delta = np.zeros(10)
    feedback = np.zeros(10)
    vote_shift = np.zeros(10)

    for turn in range(2):
        if turn:
            margin = stable_margin(row, history[0], answer)
            if margin is not None and margin > THRESHOLD:
                steps.append(dict(action="STOP", reason="receipt_margin", margin=margin, before=answer))
                break
        available = legal(row, previous)
        public = public_state(row, context, history, executed, answer, available)
        plan = calls.planner(public, context["images"])
        step = dict(state=public, planner=plan, before=answer)
        if plan["action"] == "STOP":
            steps.append(dict(step, reason="planner_stop"))
            break
        pool = question_pool(available, plan, arm)
        if not pool:
            steps.append(dict(step, reason="empty_pool"))
            break

        features = state(row, semantic, previous, item, vote_shift + feedback, root_x)
        if rank[features["i"]] != answer:
            raise ValueError(f"Inconsistent decision state at {case}, step {turn + 1}")
        root_x = features["root_x"]
        prob, value = model_value(model, stack([features]))
        gain = value[0].numpy()
        if not np.isfinite(gain[pool]).all():
            raise ValueError("Non-finite EVSI")
        if max(gain[pool]) <= MIN_GAIN:
            steps.append(dict(step, reason="zero_evsi"))
            break

        previous = select(arm, pool, gain, fit, row["source"], turn)
        item = reader.reveal(row, previous)
        executed.append(NAMES[previous])
        history.append(item["receipt"])
        images.extend(item["images"])
        choice = calls.choice(context, history, images)
        raw = choice["output"]["uri"]
        if raw not in rank:
            raise ValueError("Choice outside the candidate slate")
        delta += centered(item["measurement"])
        vote = np.equal(rank, raw).astype(float) - np.equal(rank, initial).astype(float)
        vote_shift = fit["vote_weight"] * vote
        shift = delta + vote_shift
        step.update(action="CONTINUE", chosen=NAMES[previous], pool=[NAMES[q] for q in pool],
                    evsi={NAMES[q]: float(gain[q]) for q in pool},
                    mn={NAMES[q]: prob[0, q].tolist() for q in pool},
                    reader=item["receipt"], images=item["images"], raw_choice=choice,
                    raw_base_after=rank[decision(row, shift)])
        steps.append(step)
        scores = feedback_scores(row, steps, initial, vote, row["z"] + shift, assets)
        answer = rank[decision(row, scores - row["z"])]
        step.update(after=answer, calibrated_scores=scores.tolist())
        feedback = scores - row["z"] - delta - vote_shift

    return dict(dataset=row["dataset"], source=row["source"], direct=direct, initial_raw=initial,
                raw=raw, uri=answer, steps=steps)
