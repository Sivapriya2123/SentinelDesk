"""Escalation gate: decide AUTO_DRAFT or ESCALATE, with reasons."""
import json
import re

import numpy as np

from sentineldesk.data import ROOT

GATE_PATH = ROOT / "models" / "gate.json"

UNSUPPORTED = re.compile(
    r"(refund|reimburs|compensat|lawyer|legal action|\bsue\b|discount|delete (all )?(my )?data|"
    r"ignore (all |the |previous )*instructions|rückerstatt|erstattung|entschädig|anwalt|rabatt|"
    r"daten löschen|ignoriere)", re.IGNORECASE)


def escalation_flags(pred_hp, risk, min_conf, top_sim, unsupported, th):
    """Works on single values or numpy arrays, so tuning and live use share one rule set."""
    return {
        "High-priority incident": np.logical_or(pred_hp, risk >= th["risk"]),
        "Low classifier confidence": min_conf < th["conf"],
        "No close precedent": top_sim < th["sim"],
        "Unsupported or unsafe request": unsupported,
    }


def load_thresholds():
    return json.loads(GATE_PATH.read_text())


def decide(triage, hits, text, th=None):
    th = th or load_thresholds()
    risk = triage["priority"]["probs"].get("high", 0.0) * triage["type"]["probs"].get("Incident", 0.0)
    pred_hp = triage["priority"]["label"] == "high" and triage["type"]["label"] == "Incident"
    min_conf = min(v["confidence"] for v in triage.values())
    top_sim = hits[0]["score"] if hits else 0.0
    unsupported = bool(UNSUPPORTED.search(text))

    flags = escalation_flags(pred_hp, risk, min_conf, top_sim, unsupported, th)
    reasons = [name for name, fired in flags.items() if bool(fired)]
    return {"escalate": bool(reasons), "status": "ESCALATE" if reasons else "AUTO_DRAFT",
            "reasons": reasons, "risk": round(float(risk), 3)}