"""Tune the gate on val (never test).
1. Confidence thresholds per target, from calibrated confidences: the top of the highest
   confidence band where the classifier is right less often than MAX_ACC.
2. Risk threshold: the fewest human-touched tickets that still hard-escalate
   TARGET_RECALL of true high-priority incidents.
"""
import json

import numpy as np

from sentineldesk.data import ROOT, TARGETS, load_split, ticket_text
from sentineldesk.escalation import GATE_PATH, batch_signals, escalation_flags, split_flags
from sentineldesk.retrieval import Retriever, embed
from sentineldesk.triage import BaselineTriager

TARGET_RECALL = 0.85
SIM_THRESHOLD = 0.90   # set by manual relevance check (scripts/inspect_hits.py)
SIM_HARD = 0.85        # below: hard stop; between SIM_HARD and SIM_THRESHOLD: human review
MAX_ACC = {"type": 0.5, "priority": 0.5, "queue": 0.3}   # wrong queue only misroutes, so a lower bar
BAND, MIN_BAND_N = 0.05, 30

val = load_split("val")
probs = BaselineTriager.load().predict_proba(val)

conf_th = {}
for t in TARGETS:
    classes, P = probs[t]
    has = val[t].notna().to_numpy()
    conf, ok = P.max(1)[has], (classes[P.argmax(1)] == val[t].to_numpy())[has]
    conf_th[t] = 0.0
    for lo in np.arange(0.0, 0.95, BAND):
        m = (conf >= lo) & (conf < lo + BAND)
        if m.sum() >= MIN_BAND_N and ok[m].mean() < MAX_ACC[t]:
            conf_th[t] = round(float(lo + BAND), 2)

texts = [ticket_text(s, b) for s, b in zip(val["subject"], val["body"])]
r = Retriever("train")
scores, idx = r.index.search(embed(r.model, texts, show_progress=True), 5)
answers = r.meta["answer"].fillna("").to_numpy()[idx]
signals = batch_signals(probs, texts, scores[:, 0], answers)
true_hp = ((val["priority"] == "high") & (val["type"] == "Incident")).to_numpy()

results = []
for risk_t in np.round(np.arange(0.05, 0.65, 0.05), 2):
    th = {"risk": float(risk_t), "sim": SIM_THRESHOLD, "sim_hard": SIM_HARD, "conf": conf_th}
    flags = escalation_flags(signals, th)
    hard, anyf = split_flags(flags)
    results.append({**th, "hp_recall": round(float(hard[true_hp].mean()), 3),
                    "escalate_rate": round(float(hard.mean()), 3),
                    "human_touch_rate": round(float(anyf.mean()), 3),
                    "by_rule": {k: round(float(np.mean(v)), 3) for k, v in flags.items()}})

ok = [x for x in results if x["hp_recall"] >= TARGET_RECALL]
best = min(ok, key=lambda x: x["human_touch_rate"]) if ok else max(results, key=lambda x: x["hp_recall"])
print(json.dumps(best, indent=2))

GATE_PATH.write_text(json.dumps({k: best[k] for k in ("risk", "sim", "sim_hard", "conf")}, indent=2))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "gate_val.json").write_text(json.dumps(best, indent=2))
