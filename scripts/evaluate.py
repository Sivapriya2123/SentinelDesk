"""Final evaluation on the untouched test split. The ONLY script allowed to read test labels.

    python scripts/evaluate.py                 # everything, including the pipeline on 30 tickets
    python scripts/evaluate.py --n-latency 0   # skip the pipeline run (no Gemini calls)
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sentineldesk.calibration import ece
from sentineldesk.data import ROOT, TARGETS, load_split, ticket_text
from sentineldesk.escalation import batch_signals, escalation_flags, load_thresholds, split_flags
from sentineldesk.retrieval import Retriever, embed
from sentineldesk.triage import BaselineTriager
from sentineldesk.voting import load_voting, reuse_ok, vote_probs

parser = argparse.ArgumentParser()
parser.add_argument("--index", default="kb", choices=["kb", "train"], help="precedent index used live")
parser.add_argument("--n-latency", type=int, default=30, help="tickets sent through the full pipeline (calls Gemini)")
args = parser.parse_args()

test = load_split("test")
unseen = test["unseen"].to_numpy()
metrics = {"n_test": len(test), "n_unseen_text": int(unseen.sum())}
voting = load_voting()

texts = [ticket_text(s, b) for s, b in zip(test["subject"], test["body"])]
r = Retriever(args.index)
sims, idx = r.index.search(embed(r.model, texts, show_progress=True), voting["k"])

# 1. Triage: classifier alone vs classifier + precedent voting
probs_clf = BaselineTriager.load().predict_proba(test)
probs = vote_probs(probs_clf, r.meta, idx, sims, voting)
pred = {t: classes[P.argmax(1)] for t, (classes, P) in probs.items()}
for t in TARGETS:
    has = test[t].notna().to_numpy()
    y = test[t].to_numpy()
    clf_pred = probs_clf[t][0][probs_clf[t][1].argmax(1)]
    metrics[f"{t}_accuracy_classifier"] = round(accuracy_score(y[has], clf_pred[has]), 3)
    metrics[f"{t}_accuracy"] = round(accuracy_score(y[has], pred[t][has]), 3)
    metrics[f"{t}_accuracy_unseen"] = round(accuracy_score(y[has & unseen], pred[t][has & unseen]), 3)
    metrics[f"{t}_weighted_f1"] = round(f1_score(y[has], pred[t][has], average="weighted"), 3)
    metrics[f"{t}_macro_f1"] = round(f1_score(y[has], pred[t][has], average="macro"), 3)
    classes, P = probs[t]
    y_idx = test[t].map({c: i for i, c in enumerate(classes)})
    known = y_idx.notna().to_numpy()
    metrics[f"{t}_ece"] = round(ece(P[known], y_idx[known].astype(int).to_numpy()), 3)
    metrics[f"{t}_mean_conf"] = round(float(P[known].max(1).mean()), 3)

# 2. Escalation gate, same rule functions as live use
answers = r.meta["answer"].fillna("").to_numpy()[idx[:, :5]]
flags = escalation_flags(batch_signals(probs, texts, sims[:, 0], answers), load_thresholds())
hard, anyf = split_flags(flags)
true_hp = (test["priority"].isin(["high", "critical"]) & (test["type"] == "Incident")).to_numpy()

metrics["n_hp_incidents"] = int(true_hp.sum())
metrics["hp_incident_recall"] = round(float(hard[true_hp].mean()), 3)
metrics["hp_incident_recall_unseen"] = round(float(hard[true_hp & unseen].mean()), 3)
metrics["escalate_rate"] = round(float(hard.mean()), 3)
metrics["human_touch_rate"] = round(float(anyf.mean()), 3)
metrics["auto_draft_rate"] = round(float((~anyf).mean()), 3)
for t in ("type", "priority", "queue"):   # is triage more accurate on the tickets we let through?
    has = test[t].notna().to_numpy()
    ok = pred[t] == test[t].to_numpy()
    metrics[f"auto_draft_{t}_accuracy"] = round(float(ok[has & ~anyf].mean()), 3)
metrics["escalation_by_rule"] = {k: round(float(np.mean(v)), 3) for k, v in flags.items()}

# 3. Reuse tier: auto-drafted tickets answered from a near-identical past ticket, no LLM
top3_q = r.meta["queue"].to_numpy()[idx[:, :3]]
reuse = ~anyf & reuse_ok(sims[:, 0], r.meta["language"].to_numpy()[idx[:, 0]], test["language"].to_numpy(),
                          top3_q, pred["queue"], voting["reuse_sim"])
top_type = r.meta["type"].to_numpy()[idx[:, 0]]
right = (top3_q[:, 0] == test["queue"].to_numpy()) & ((top_type == test["type"].to_numpy()) | test["type"].isna().to_numpy())
metrics["reuse_sim"] = voting["reuse_sim"]
metrics["reuse_rate"] = round(float(reuse.mean()), 3)
metrics["reuse_rate_unseen"] = round(float(reuse[unseen].mean()), 3)
metrics["reuse_precision"] = round(float(right[reuse].mean()), 3) if reuse.any() else None
metrics["reuse_precision_unseen"] = round(float(right[reuse & unseen].mean()), 3) if (reuse & unseen).any() else None

# 4. Full pipeline on a sample: tiers, latency and how often LLM drafts pass the grounding checks
if args.n_latency > 0:
    from sentineldesk.pipeline import Pipeline

    pipe = Pipeline(index_split=args.index)
    sample = test.sample(args.n_latency, random_state=42)
    totals, grounded, llm_drafts, sources, tiers = [], 0, 0, {}, {}
    for s, b in zip(sample["subject"], sample["body"]):
        out = pipe.run(s, b)
        totals.append(out["latency_ms"]["total"])
        tiers[out["tier"]] = tiers.get(out["tier"], 0) + 1
        if out["draft"] is not None:
            src = out["draft"]["source"]
            sources[src] = sources.get(src, 0) + 1
            if src == "llm":   # template and reuse drafts always pass, so count only real LLM drafts
                llm_drafts += 1
                grounded += bool(out["draft"]["grounded"])
        time.sleep(4)  # free tier allows 15 requests per minute, and a retry is a second request
    metrics["latency_ms"] = {"p50": int(np.percentile(totals, 50)), "p95": int(np.percentile(totals, 95))}
    metrics["tiers"] = tiers
    metrics["draft_sources"] = sources
    metrics["llm_draft_grounded_rate"] = round(grounded / llm_drafts, 3) if llm_drafts else None

print(json.dumps(metrics, indent=2))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
