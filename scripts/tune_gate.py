"""Tune gate thresholds on val: reach the HP-incident recall target with the fewest escalations."""
import json

import numpy as np

from sentineldesk.data import ROOT, load_split, ticket_text
from sentineldesk.escalation import GATE_PATH, UNSUPPORTED, escalation_flags
from sentineldesk.retrieval import Retriever, embed
from sentineldesk.triage import BaselineTriager

TARGET_RECALL = 0.85

val = load_split("val")
probs = BaselineTriager.load().predict_proba(val)


def class_prob(target, cls):
    classes, P = probs[target]
    return P[:, list(classes).index(cls)]


pred = {t: classes[P.argmax(1)] for t, (classes, P) in probs.items()}
risk = class_prob("priority", "high") * class_prob("type", "Incident")
pred_hp = (pred["priority"] == "high") & (pred["type"] == "Incident")
min_conf = np.min([P.max(1) for _, P in probs.values()], axis=0)

texts = [ticket_text(s, b) for s, b in zip(val["subject"], val["body"])]
r = Retriever("train")
top_sim = r.index.search(embed(r.model, texts, show_progress=True), 1)[0][:, 0]
unsupported = np.array([bool(UNSUPPORTED.search(t)) for t in texts])
true_hp = ((val["priority"] == "high") & (val["type"] == "Incident")).to_numpy()

# Set by manual relevance check (scripts/inspect_hits.py): relevant matches score >= 0.90
SIM_THRESHOLD = 0.90
sim_t = SIM_THRESHOLD
#sim_t = float(np.percentile(top_sim, 5))
results = []
for risk_t in np.round(np.arange(0.05, 0.65, 0.05), 2):
    for conf_t in (0.0, 0.2, 0.3, 0.4, 0.5):
        th = {"risk": float(risk_t), "conf": conf_t, "sim": round(sim_t, 4)}
        flags = escalation_flags(pred_hp, risk, min_conf, top_sim, unsupported, th)
        esc = np.logical_or.reduce(list(flags.values()))
        results.append({**th, "hp_recall": round(float(esc[true_hp].mean()), 3),
                        "escalation_rate": round(float(esc.mean()), 3),
                        "by_rule": {k: round(float(np.mean(v)), 3) for k, v in flags.items()}})

ok = [x for x in results if x["hp_recall"] >= TARGET_RECALL]
best = min(ok, key=lambda x: x["escalation_rate"]) if ok else max(results, key=lambda x: x["hp_recall"])
print(json.dumps(best, indent=2))

GATE_PATH.write_text(json.dumps({k: best[k] for k in ("risk", "conf", "sim")}, indent=2))
(ROOT / "reports" / "gate_val.json").write_text(json.dumps(best, indent=2))