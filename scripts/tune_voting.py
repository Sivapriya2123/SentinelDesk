"""Tune precedent voting and the reuse tier on val, against the train index (no ticket finds itself)."""
import json

import numpy as np

from scipy.optimize import minimize_scalar

from sentineldesk.calibration import ece, nll, temper
from sentineldesk.data import load_split, ticket_text
from sentineldesk.retrieval import Retriever, embed
from sentineldesk.triage import BaselineTriager
from sentineldesk.voting import K, TAU, VOTING_PATH, blend, knn_probs, reuse_ok

REUSE_PRECISION = 0.90   # reuse only where the closest past ticket had the right queue and type this often
MIN_REUSE_N = 50

val = load_split("val")
probs = BaselineTriager.load().predict_proba(val)
texts = [ticket_text(s, b) for s, b in zip(val["subject"], val["body"])]
r = Retriever("train")
sims, idx = r.index.search(embed(r.model, texts, show_progress=True), K)

report = {"k": K, "tau": TAU, "alpha": {}, "temperature": {}, "val": {}}
voted = {}
for t, (classes, P) in probs.items():
    P_votes = knn_probs(classes, r.meta[t].to_numpy()[idx], sims, TAU)
    y_idx = val[t].map({c: i for i, c in enumerate(classes)})
    known = y_idx.notna().to_numpy()
    y = y_idx[known].astype(int).to_numpy()
    alpha = min(np.round(np.arange(0, 1.001, 0.05), 2),
                key=lambda a: nll(blend(P[known], P_votes[known], a), y))
    Q = blend(P, P_votes, alpha)
    ece_before = round(ece(Q[known], y), 3)
    T = round(float(minimize_scalar(lambda T: nll(temper(Q[known], T), y), bounds=(0.05, 10), method="bounded").x), 3)
    Q = temper(Q, T)   # re-calibrate after voting: blending changes the confidence scale
    report["temperature"][t] = T
    acc = lambda M: round(float((M[known].argmax(1) == y).mean()), 3)
    report["alpha"][t] = float(alpha)
    report["val"][t] = {"classifier_acc": acc(P), "votes_only_acc": acc(np.nan_to_num(P_votes)), "blended_acc": acc(Q),
                        "ece_before": ece_before, "ece_after": round(ece(Q[known], y), 3)}
    voted[t] = (classes, Q)

# Reuse tier: smallest similarity where the closest past ticket is right often enough
q_classes, Pq = voted["queue"]
pred_queue = q_classes[Pq.argmax(1)]
top3_q = r.meta["queue"].to_numpy()[idx[:, :3]]
top_type = r.meta["type"].to_numpy()[idx[:, 0]]
top_lang = r.meta["language"].to_numpy()[idx[:, 0]]
val_type = val["type"].to_numpy()
right = (top3_q[:, 0] == val["queue"].to_numpy()) & ((top_type == val_type) | val["type"].isna().to_numpy())

report["reuse_sim"], report["reuse_curve"] = 1.01, []
for s in np.round(np.arange(0.90, 0.996, 0.005), 3):
    m = reuse_ok(sims[:, 0], top_lang, val["language"].to_numpy(), top3_q, pred_queue, s)
    if m.sum() >= MIN_REUSE_N:
        prec = float(right[m].mean())
        report["reuse_curve"].append({"sim": float(s), "reuse_rate": round(float(m.mean()), 3), "precision": round(prec, 3)})
        if prec >= REUSE_PRECISION and report["reuse_sim"] > 1:
            report["reuse_sim"] = float(s)

print(json.dumps({k: v for k, v in report.items() if k != "reuse_curve"}, indent=2))
print("reuse curve (first rows):", json.dumps(report["reuse_curve"][:8]))
VOTING_PATH.write_text(json.dumps(report, indent=2))
