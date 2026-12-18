"""End-to-end SentinelDesk pipeline with per-stage latency."""
import time

from sentineldesk.data import ticket_text
from sentineldesk.escalation import decide, load_thresholds
from sentineldesk.generator import draft_reply
from sentineldesk.lang import detect_language
from sentineldesk.pii import mask_pii
from sentineldesk.retrieval import Retriever
from sentineldesk.triage import BaselineTriager


def _ms(start):
    return round((time.perf_counter() - start) * 1000)


class Pipeline:
    def __init__(self, index_split="train"):
        self.triager = BaselineTriager.load()
        self.retriever = Retriever(index_split)
        self.thresholds = load_thresholds()

    def run(self, subject, body, k=5):
        t0 = time.perf_counter()
        latency = {}
        subject, pii_subject = mask_pii(subject or "")
        body, pii_body = mask_pii(body or "")
        text = ticket_text(subject, body)
        language = detect_language(text)

        s = time.perf_counter()
        triage = self.triager.predict(subject, body)
        latency["triage"] = _ms(s)

        s = time.perf_counter()
        hits = self.retriever.search(subject, body, k)
        latency["retrieval"] = _ms(s)

        decision = decide(triage, hits, text, self.thresholds)
        draft = None
        s = time.perf_counter()
        if not decision["hard_stop"]:   # hard stops never reach the LLM
            draft = draft_reply(text, language, hits)
            if not draft["grounded"]:
                decision = {**decision, "escalate": True, "status": "ESCALATE",
                            "reasons": decision["reasons"] + ["Draft failed grounding checks"]}
        latency["generation"] = _ms(s)
        latency["total"] = _ms(t0)

        return {"language": language, "pii_masked": sorted(set(pii_subject + pii_body)),
                "masked_text": text, "triage": triage, "hits": hits,
                "escalation": decision, "draft": draft, "latency_ms": latency}