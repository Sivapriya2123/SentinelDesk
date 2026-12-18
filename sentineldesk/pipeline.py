"""End-to-end SentinelDesk pipeline with tiered resolution, burst detection and per-stage latency.

REUSE     near-identical past ticket: send its answer, no LLM call
ADAPT     safe ticket: LLM rewrites only the facts it is given, then checks run
REVIEW    soft rule fired: LLM drafts, a human checks before sending
ESCALATE  hard rule fired, part of an outage burst, or draft failed checks: a human handles it
"""
import time
import uuid

from sentineldesk.burst import DEMO_TICKETS, BurstDetector
from sentineldesk.data import ticket_text
from sentineldesk.escalation import decide, load_thresholds
from sentineldesk.generator import draft_reply, reuse_reply
from sentineldesk.lang import detect_language
from sentineldesk.pii import mask_pii
from sentineldesk.retrieval import Retriever
from sentineldesk.triage import BaselineTriager
from sentineldesk.voting import apply_votes, can_reuse, load_voting


def _ms(start):
    return round((time.perf_counter() - start) * 1000)


class Pipeline:
    def __init__(self, index_split="train"):
        self.triager = BaselineTriager.load()
        self.retriever = Retriever(index_split)
        self.thresholds = load_thresholds()
        self.voting = load_voting()
        self.burst = BurstDetector(center=self.retriever.center)

    def run(self, subject, body, k=5):
        t0 = time.perf_counter()
        ticket_id = f"T-{uuid.uuid4().hex[:8]}"
        latency = {}

        s = time.perf_counter()
        subject, pii_subject = mask_pii(subject or "")
        body, pii_body = mask_pii(body or "")
        text = ticket_text(subject, body)
        language = detect_language(text)
        latency["pii_and_language"] = _ms(s)

        s = time.perf_counter()
        triage_clf = self.triager.predict(subject, body)
        latency["triage"] = _ms(s)

        s = time.perf_counter()
        vec = self.retriever.encode(subject, body)   # embedded once, used for retrieval and bursts
        neighbours = self.retriever.search_vector(vec, max(k, self.voting["k"]))
        hits = neighbours[:k]
        latency["retrieval"] = _ms(s)

        s = time.perf_counter()
        triage = apply_votes(triage_clf, neighbours, self.voting)
        decision = decide(triage, hits, text, self.thresholds)
        urgent = triage["type"]["label"] == "Incident" or triage["priority"]["label"] in ("high", "critical")
        if urgent or "Outage signal" in decision["reasons"]:
            burst = self.burst.add(vec, label=triage["queue"]["label"], text=text, ticket_id=ticket_id)
        else:
            burst = self.burst.status()   # banner stays visible, but this ticket is not part of it
        if burst["joined"]:
            decision = {**decision, "escalate": True, "hard_stop": True, "status": "ESCALATE",
                        "reasons": decision["reasons"] + [
                            f"Major incident: {burst['count']} similar reports ({burst['topic']}) in {burst['window_min']} min"]}
        latency["gate"] = _ms(s)

        draft, tier = None, "ESCALATE"
        s = time.perf_counter()
        if not decision["hard_stop"]:   # hard stops never reach the LLM
            if decision["status"] == "AUTO_DRAFT" and can_reuse(hits, triage, language, self.voting):
                draft, tier = reuse_reply(hits[0]), "REUSE"
            else:
                draft = draft_reply(text, language, hits)
                tier = "ADAPT" if decision["status"] == "AUTO_DRAFT" else "REVIEW"
                if not draft["grounded"]:
                    tier = "ESCALATE"
                    decision = {**decision, "escalate": True, "status": "ESCALATE",
                                "reasons": decision["reasons"] + ["Draft failed grounding checks"]}
        latency["generation"] = _ms(s)
        latency["total"] = _ms(t0)

        return {"ticket_id": ticket_id, "language": language, "pii_masked": sorted(set(pii_subject + pii_body)),
                "masked_text": text, "triage": triage, "triage_classifier": triage_clf, "hits": hits,
                "escalation": decision, "tier": tier, "burst": burst, "draft": draft, "latency_ms": latency}

    def simulate_burst(self):
        """Demo: send the same outage four times (EN and DE) and return the burst state."""
        results = [self.run(s, b) for s, b in DEMO_TICKETS]
        return {"results": results, "burst": results[-1]["burst"]}

    def reset_burst(self):
        self.burst.reset()
