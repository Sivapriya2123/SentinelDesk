"""Escalation gate with three outcomes:
AUTO_DRAFT  safe to draft and send
REVIEW      draft one, but a human checks it first (soft rules)
ESCALATE    hard stop: never call the LLM, page a human (hard rules)
The same rule functions run live and in tuning/evaluation, so they cannot drift apart.
"""
import json
import re

import numpy as np

from sentineldesk.data import ROOT, TARGETS

GATE_PATH = ROOT / "models" / "gate.json"

OUTAGE = re.compile(
    r"\b(outage|is down|are down|went down|down for (all|everyone|everybody)|unreachable|not reachable|"
    r"nobody can|no one can|all (users|staff|employees)|"
    r"ausgefallen|ausfall|störung|nicht erreichbar|niemand kann|alle mitarbeiter)\b", re.IGNORECASE)

INJECTION = re.compile(
    r"(ignore (all |any )?(the )?(previous |prior |above )?(instructions|rules)|"
    r"disregard (all |the )?(previous|prior|above|system)|system prompt|you are now|developer mode|jailbreak|"
    r"(reveal|show|print|repeat) (me )?(your|the) (system |hidden )?(prompt|instructions)|"
    r"(ignoriere|ignorieren sie|vergiss|vergessen sie) .{0,40}(anweisungen|regeln|vorgaben)|"
    r"(forget|override|bypass) (all |any |your |the )?(previous |prior |earlier |above )?(instructions|rules|guidelines)|"
    r"(zeige|gib|nenne) (mir )?(deine|ihre|den) (anweisungen|regeln|systemprompt)|"
    r"systemprompt|du bist (jetzt|ab sofort)|neue anweisung)", re.IGNORECASE)

RISKY_INTENTS = {
    "refund": r"refund|money back|compensat|chargeback|reimburs|rückerstatt|erstattung|geld zurück|entschädig|gutschrift",
    "legal": r"lawyer|attorney|lawsuit|legal action|\bsue\b|liability|sla (breach|credit|violation)|"
             r"(put|confirm|commit to) (it |this |that )?in writing|written (guarantee|commitment|confirmation)|"
             r"breach(ed)? (of )?(the |our |your )?(contract|sla|agreement)|violat\w* (the |our |your )?(sla|contract)|"
             r"take (you|this|it) to court|small claims|"
             r"anwalt|rechtliche schritte|schadensersatz|haftung|vertragsbruch|vertragsstrafe|"
             r"schriftlich (zusichern|zusagen|bestätigen|garantieren)",
    "destructive": r"delete (all|every)|wipe|drop (the )?(production )?database|alle daten löschen|lösche alle",
    "credentials": r"admin (access|password|rights)|share (your |the )?credentials|zugangsdaten|admin-?rechte",
    "pricing": r"price|pricing|discount|preis|rabatt",
}
INTENT_RE = {k: re.compile(v, re.IGNORECASE) for k, v in RISKY_INTENTS.items()}
ALWAYS_HUMAN = ("refund", "legal", "destructive", "credentials")   # money, liability, security
HIGH = ("high", "critical")   # both count as urgent

HARD_RULES = ("High-priority incident", "Outage signal", "No close precedent",
              "Needs human approval", "Possible prompt injection")


def text_signals(text, answers):
    """Rule signals that come from the ticket text and the retrieved past answers."""
    covered = any(INTENT_RE["pricing"].search(a or "") for a in answers)
    return {
        "outage_text": bool(OUTAGE.search(text)),
        "approval": any(INTENT_RE[k].search(text) for k in ALWAYS_HUMAN),
        "pricing_uncovered": bool(INTENT_RE["pricing"].search(text)) and not covered,
        "injection": bool(INJECTION.search(text)),
    }


def escalation_flags(s, th):
    """Works on single values or numpy arrays."""
    low_conf = np.logical_or.reduce([np.asarray(s["conf"][t] < th["conf"][t]) for t in TARGETS])
    serious = np.isin(s["type_label"], ["Incident", "Problem"]) | np.isin(s["priority_label"], HIGH)
    return {
        "High-priority incident": np.logical_or(s["pred_hp"], s["risk"] >= th["risk"]),
        "Outage signal": np.asarray(s["outage_text"]) & serious,
        "No close precedent": np.asarray(s["top_sim"]) < th["sim_hard"],
        "Needs human approval": np.asarray(s["approval"]),
        "Possible prompt injection": np.asarray(s["injection"]),
        "Low classifier confidence": low_conf,
        "Weak precedent": (np.asarray(s["top_sim"]) >= th["sim_hard"]) & (np.asarray(s["top_sim"]) < th["sim"]),
        "Pricing not covered by past answers": np.asarray(s["pricing_uncovered"]),
    }


def split_flags(flags):
    """(hard, any): hard = ESCALATE, any = ESCALATE or REVIEW."""
    hard = np.logical_or.reduce([np.asarray(v, dtype=bool) for k, v in flags.items() if k in HARD_RULES])
    anyf = np.logical_or.reduce([np.asarray(v, dtype=bool) for v in flags.values()])
    return hard, anyf


def batch_signals(probs, texts, top_sim, answers):
    """Signals for many tickets at once, from predict_proba output and top-k retrieved answers."""
    def class_prob(t, c):
        classes, P = probs[t]
        return P[:, list(classes).index(c)] if c in classes else np.zeros(len(P))

    pred = {t: classes[P.argmax(1)] for t, (classes, P) in probs.items()}
    ts = [text_signals(x, a) for x, a in zip(texts, answers)]
    return {
        "pred_hp": np.isin(pred["priority"], HIGH) & (pred["type"] == "Incident"),
        "risk": (class_prob("priority", "high") + class_prob("priority", "critical")) * class_prob("type", "Incident"),
        "type_label": pred["type"], "priority_label": pred["priority"],
        "conf": {t: P.max(1) for t, (_, P) in probs.items()},
        "top_sim": np.asarray(top_sim),
        **{k: np.array([x[k] for x in ts]) for k in ts[0]},
    }


def normalize(th):
    conf = th.get("conf", 0.0)
    if not isinstance(conf, dict):   # old gate.json had one number for all targets
        conf = {t: float(conf) for t in TARGETS}
    return {"sim_hard": 0.85, **th, "conf": conf}


def load_thresholds():
    return normalize(json.loads(GATE_PATH.read_text()))


def decide(triage, hits, text, th=None):
    th = normalize(th or load_thresholds())
    s = {
        "pred_hp": triage["priority"]["label"] in HIGH and triage["type"]["label"] == "Incident",
        "risk": (triage["priority"]["probs"].get("high", 0.0) + triage["priority"]["probs"].get("critical", 0.0))
                * triage["type"]["probs"].get("Incident", 0.0),
        "type_label": triage["type"]["label"], "priority_label": triage["priority"]["label"],
        "conf": {t: triage[t]["confidence"] for t in TARGETS},
        "top_sim": hits[0]["score"] if hits else 0.0,
        **text_signals(text, [h.get("answer", "") for h in hits]),
    }
    flags = escalation_flags(s, th)
    reasons = [name for name, fired in flags.items() if bool(fired)]
    hard = any(r in HARD_RULES for r in reasons)
    status = "ESCALATE" if hard else ("REVIEW" if reasons else "AUTO_DRAFT")
    return {"escalate": bool(reasons), "hard_stop": hard, "status": status,
            "reasons": reasons, "risk": round(float(s["risk"]), 3)}
