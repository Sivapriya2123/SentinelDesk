"""Final evaluation on the untouched test split. The ONLY script allowed to read test labels.

    python scripts/evaluate.py                 # triage + gate on all test tickets, pipeline latency on 30
    python scripts/evaluate.py --n-latency 0   # skip the pipeline run (no Gemini calls)
"""
import argparse
import json
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from sentineldesk.calibration import ece
from sentineldesk.data import ROOT, TARGETS, load_split, ticket_text
from sentineldesk.escalation import UNSUPPORTED, escalation_flags, load_thresholds
from sentineldesk.retrieval import Retriever, embed
from sentineldesk.triage import BaselineTriager

parser = argparse.ArgumentParser()
parser.add_argument("--index", default="kb", choices=["kb", "train"], help="precedent index used live")
parser.add_argument("--n-latency", type=int, default=30, help="tickets sent through the full pipeline (calls Gemini)")
args = parser.parse_args()

test = load_split("test")
unseen = test["unseen"].to_numpy()
metrics = {"n_test": len(test), "n_unseen_text": int(unseen.sum())}

# 1. Triage: macro F1 on all test tickets and on tickets whose text is not in the KB
probs = BaselineTriager.load().predict_proba(test)
pred = {t: classes[P.argmax(1)] for t, (classes, P) in probs.items()}
for t in TARGETS:
    has = test[t].notna().to_numpy()
    y = test[t].to_numpy()
    metrics[f"{t}_accuracy"] = round(accuracy_score(y[has], pred[t][has]), 3)
    metrics[f"{t}_weighted_f1"] = round(f1_score(y[has], pred[t][has], average="weighted"), 3)
    metrics[f"{t}_macro_f1"] = round(f1_score(y[has], pred[t][has], average="macro"), 3)
    metrics[f"{t}_macro_f1_unseen"] = round(f1_score(y[has & unseen], pred[t][has & unseen], average="macro"), 3)

# Calibration on test: expected calibration error (0 = confidence matches accuracy)
for t, (classes, P) in probs.items():
    idx = test[t].map({c: i for i, c in enumerate(classes)})
    known = idx.notna().to_numpy()
    metrics[f"{t}_ece"] = round(ece(P[known], idx[known].astype(int).to_numpy()), 3)


# 2. Escalation gate, same rule function as live use
def class_prob(target, cls):
    classes, P = probs[target]
    return P[:, list(classes).index(cls)]


risk = class_prob("priority", "high") * class_prob("type", "Incident")
pred_hp = (pred["priority"] == "high") & (pred["type"] == "Incident")
min_conf = np.min([P.max(1) for _, P in probs.values()], axis=0)

texts = [ticket_text(s, b) for s, b in zip(test["subject"], test["body"])]
r = Retriever(args.index)
top_sim = r.index.search(embed(r.model, texts, show_progress=True), 1)[0][:, 0]
unsupported = np.array([bool(UNSUPPORTED.search(t)) for t in texts])

flags = escalation_flags(pred_hp, risk, min_conf, top_sim, unsupported, load_thresholds())
esc = np.logical_or.reduce([np.asarray(v, dtype=bool) for v in flags.values()])
true_hp = ((test["priority"] == "high") & (test["type"] == "Incident")).to_numpy()

metrics["hp_incident_recall"] = round(float(esc[true_hp].mean()), 3)
metrics["hp_incident_recall_unseen"] = round(float(esc[true_hp & unseen].mean()), 3)
metrics["escalation_rate"] = round(float(esc.mean()), 3)
metrics["escalation_rate_unseen"] = round(float(esc[unseen].mean()), 3)
metrics["escalation_by_rule"] = {k: round(float(np.mean(v)), 3) for k, v in flags.items()}

# 3. Full pipeline on a sample: latency and how often drafts pass the grounding checks
if args.n_latency > 0:
    from sentineldesk.pipeline import Pipeline

    pipe = Pipeline(index_split=args.index)
    sample = test.sample(args.n_latency, random_state=42)
    totals, drafts, grounded = [], 0, 0
    for s, b in zip(sample["subject"], sample["body"]):
        out = pipe.run(s, b)
        totals.append(out["latency_ms"]["total"])
        if out["draft"] is not None:
            drafts += 1
            grounded += bool(out["draft"]["grounded"])
        time.sleep(1)  # stay under free-tier rate limits
    metrics["latency_ms"] = {"p50": int(np.percentile(totals, 50)), "p95": int(np.percentile(totals, 95))}
    metrics["drafts_attempted"] = drafts
    metrics["draft_grounded_rate"] = round(grounded / drafts, 3) if drafts else None

print(json.dumps(metrics, indent=2))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
