"""Small, deterministic EVSI and belief-update primitives.

The model-facing code supplies per-candidate M/N categorical likelihoods.  This
module owns the finite factorized approximation used by the sequential policy;
it never calls a model and never reads labels.
"""
from __future__ import annotations

from functools import lru_cache
from math import exp, isfinite, log

import numpy as np


EPSILON = 1e-6


def _normalise(values, epsilon=0.0):
    values = [float(value) for value in values]
    if not values or any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("Probabilities must be finite and nonnegative")
    if sum(values) <= 0:
        raise ValueError("An all-zero vector is not a probability distribution")
    total = sum(values)
    values = [max(value / total, epsilon) for value in values]
    total = sum(values)
    return [value / total for value in values]


def validate_mn(prediction, labels, n_outcomes=3):
    """Return normalized M/N vectors for a single question."""
    if not isinstance(prediction, dict):
        raise ValueError("M/N prediction must be an object")
    if prediction.get("question_id") is None:
        raise ValueError("M/N prediction needs question_id")
    candidates = prediction.get("candidate_predictions")
    if not isinstance(candidates, dict) or set(candidates) != set(labels):
        raise ValueError("M/N prediction must cover every candidate")
    normalized = {}
    for label in labels:
        item = candidates[label]
        if not isinstance(item, dict):
            raise ValueError("Candidate M/N entry must be an object")
        for branch in ("M", "N"):
            values = item.get(branch)
            if (not isinstance(values, list) or len(values) != n_outcomes
                    or any(not isfinite(float(value)) or not 0 <= float(value) <= 1
                           for value in values)
                    or abs(sum(float(value) for value in values) - 1.0) > 1e-6):
                raise ValueError("M/N branch must be a nonnegative categorical vector")
        normalized[label] = {
            "M": _normalise(item["M"], EPSILON),
            "N": _normalise(item["N"], EPSILON),
        }
    return {"question_id": prediction["question_id"],
            "candidate_predictions": normalized}


def _observation_log_likelihood(prediction, labels, observation, observed_labels=None):
    if set(observation) != set(labels):
        raise ValueError("Observation must cover every candidate")
    observed = set(labels if observed_labels is None else observed_labels)
    if not observed <= set(labels):
        raise ValueError("Observed handles must be candidate labels")
    scores = {}
    for true_label in labels:
        value = 0.0
        for label in labels:
            if label not in observed:
                continue
            branch = "M" if label == true_label else "N"
            outcome = int(observation[label])
            if outcome < 0 or outcome >= len(prediction["candidate_predictions"][label][branch]):
                raise ValueError("Observation outcome is outside the categorical alphabet")
            value += log(prediction["candidate_predictions"][label][branch][outcome])
        scores[true_label] = value
    return scores


def observation_likelihood(mn_prediction, labels, observation, epsilon=EPSILON):
    """Factorized likelihood, with smoothing on categories, never on products."""
    prediction = validate_mn(mn_prediction, labels)
    return {label: exp(value) for label, value in
            _observation_log_likelihood(prediction, labels, observation).items()}


@lru_cache(maxsize=8)
def _outcomes(n_candidates, n_outcomes):
    values = np.indices((n_outcomes,) * n_candidates, dtype=np.int8)
    result = values.reshape(n_candidates, -1)
    result.flags.writeable = False
    return result


def evsi(mn_prediction, beliefs, labels, n_outcomes=3, epsilon=EPSILON):
    """Compute model-based EVSI by exact enumeration of the factorized model."""
    prediction = validate_mn(mn_prediction, labels, n_outcomes)
    if set(beliefs) != set(labels):
        raise ValueError("Beliefs must cover every candidate")
    prior = np.asarray(_normalise([beliefs[label] for label in labels]))
    current = max(prior)
    outcomes = _outcomes(len(labels), n_outcomes)
    m = np.asarray([prediction["candidate_predictions"][h]["M"] for h in labels])
    n = np.asarray([prediction["candidate_predictions"][h]["N"] for h in labels])
    log_m = np.log(m)[np.arange(len(labels))[:, None], outcomes]
    log_n = np.log(n)[np.arange(len(labels))[:, None], outcomes]
    # Enumerate all outcomes once and replace the true candidate's N factor by M.
    log_likelihood = log_n.sum(axis=0)[None, :] + log_m - log_n
    likelihood = np.exp(log_likelihood)
    masses = likelihood.sum(axis=1)
    if not np.allclose(masses, 1.0, rtol=1e-10, atol=1e-10):
        raise ValueError("Factorized likelihood does not conserve probability mass")
    future = float(np.max(prior[:, None] * likelihood, axis=0).sum())
    gain = future - float(current)
    if gain < -1e-10 or future > 1 + 1e-10:
        raise ValueError("EVSI is outside its decision-theoretic bounds")
    return {
        "question_id": prediction["question_id"],
        "evsi": max(0.0, gain) if gain > 1e-12 else 0.0,
        "current_best_belief": float(current),
        "future_best_expected_belief": future,
        "likelihood_mass_min": float(masses.min()),
        "likelihood_mass_max": float(masses.max()),
        "model": "factorized_mn",
        "observation_outcomes": n_outcomes ** len(labels),
    }


def select_mn_question(predictions, beliefs, labels, n_outcomes=3):
    """Return highest-EVSI prediction and diagnostics."""
    diagnostics = [evsi(item, beliefs, labels, n_outcomes) for item in predictions]
    best = max(diagnostics, key=lambda item: (item["evsi"], item["question_id"]),
               default=None)
    return {
        "selected_question_id": best["question_id"] if best and best["evsi"] > 0 else None,
        "diagnostics": diagnostics,
        "score_name": "factorized_mn_evsi",
    }


def update_beliefs(mn_prediction, beliefs, labels, observation, epsilon=EPSILON,
                   observed_labels=None):
    """Apply one real observation using the same M/N likelihood model."""
    if set(beliefs) != set(labels):
        raise ValueError("Beliefs must cover every candidate")
    prior = _normalise([beliefs[label] for label in labels])
    prediction = validate_mn(mn_prediction, labels)
    log_likelihood = _observation_log_likelihood(prediction, labels, observation, observed_labels)
    likelihood = {label: exp(value) for label, value in log_likelihood.items()}
    log_scores = [(log(prior[index]) if prior[index] > 0 else float('-inf')) + log_likelihood[label]
                  for index, label in enumerate(labels)]
    pivot = max(log_scores)
    weights = [exp(value - pivot) for value in log_scores]
    total = sum(weights)
    posterior = {label: weights[index] / total for index, label in enumerate(labels)}
    return {
        "beliefs": posterior,
        "likelihoods": likelihood,
        "log_likelihoods": log_likelihood,
        "model": "factorized_mn",
    }

