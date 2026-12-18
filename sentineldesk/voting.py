"""Precedent voting and the reuse tier (the "earlier steps do the work" idea).

Voting: the K most similar past tickets vote on type, queue and priority (closer tickets count
more). Their vote is blended with the classifier: P = (1 - alpha) * P_classifier + alpha * P_votes,
with one alpha per target tuned on val.

Reuse: when the closest past ticket is near-identical, in the same language, and the top 3
all agree with the predicted queue, its answer is reused with no LLM call.
"""
import json

import numpy as np

from sentineldesk.calibration import temper
from sentineldesk.data import ROOT, TARGETS

VOTING_PATH = ROOT / "models" / "voting.json"
K, TAU = 10, 0.02   # neighbours that vote; softness of similarity weighting


def knn_probs(classes, labels, sims, tau=TAU):
    """Similarity-weighted vote over classes. Rows with no usable neighbour labels are NaN."""
    labels = np.asarray(labels, dtype=object)
    sims = np.asarray(sims, dtype=float)
    w = np.exp((sims - sims.max(axis=1, keepdims=True)) / tau)
    votes = np.stack([(w * (labels == c)).sum(axis=1) for c in classes], axis=1)
    total = votes.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, votes / total, np.nan)


def blend(P, P_votes, alpha):
    """Mix classifier and vote; fall back to the classifier where there is no vote."""
    mixed = (1 - alpha) * P + alpha * np.nan_to_num(P_votes)
    return np.where(np.isnan(P_votes).any(axis=1, keepdims=True), P, mixed)


def load_voting():
    if VOTING_PATH.exists():
        return json.loads(VOTING_PATH.read_text())
    return {"k": K, "tau": TAU, "alpha": {t: 0.0 for t in TARGETS}, "reuse_sim": 1.01}


def vote_probs(probs, meta, idx, sims, voting):
    """Batch version: probs from predict_proba, idx/sims from a FAISS search."""
    out = {}
    for t, (classes, P) in probs.items():
        P_votes = knn_probs(classes, meta[t].to_numpy()[idx], sims, voting["tau"])
        out[t] = (classes, temper(blend(P, P_votes, voting["alpha"].get(t, 0.0)),
                                  voting.get("temperature", {}).get(t)))
    return out


def apply_votes(triage, hits, voting):
    """Single-ticket version for the live pipeline. Keeps the classifier's own label for transparency."""
    if not hits:
        return triage
    sims = np.array([[h["score"] for h in hits]])
    out = {}
    for t, v in triage.items():
        classes = np.array(list(v["probs"].keys()), dtype=object)
        P = np.array([list(v["probs"].values())])
        labels = np.array([[h.get(t) for h in hits]], dtype=object)
        Q = temper(blend(P, knn_probs(classes, labels, sims, voting["tau"]), voting["alpha"].get(t, 0.0)),
                   voting.get("temperature", {}).get(t))[0]
        best = int(Q.argmax())
        out[t] = {"label": str(classes[best]), "confidence": float(Q[best]),
                  "probs": {str(c): float(q) for c, q in zip(classes, Q)}, "classifier_label": v["label"]}
    return out


def reuse_ok(top_sim, top_lang, lang, top3_queues, pred_queue, reuse_sim):
    """Works on arrays: near-identical top hit, same language, top 3 agree with the predicted queue."""
    top3 = np.asarray(top3_queues, dtype=object)
    agree = (top3 == np.asarray(pred_queue, dtype=object)[..., None]).all(axis=-1)
    return (np.asarray(top_sim) >= reuse_sim) & (np.asarray(top_lang, dtype=object) == np.asarray(lang, dtype=object)) & agree


def can_reuse(hits, triage, language, voting):
    if len(hits) < 3:
        return False
    return bool(reuse_ok(np.array([hits[0]["score"]]), np.array([hits[0].get("language")], dtype=object),
                         np.array([language], dtype=object),
                         np.array([[h.get("queue") for h in hits[:3]]], dtype=object),
                         np.array([triage["queue"]["label"]], dtype=object), voting["reuse_sim"])[0])
