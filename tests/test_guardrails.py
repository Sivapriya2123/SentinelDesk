from sentineldesk import generator
from sentineldesk.lang import detect_language
from sentineldesk.pii import mask_pii

HITS = [{"ticket_id": "TKT-00001", "subject": "Login", "body": "Cannot log in",
         "answer": "Reset your password via the portal."}]


def test_pii_is_masked():
    text, kinds = mask_pii("Mail jane@example.com from 10.0.0.1")
    assert "jane@example.com" not in text and "10.0.0.1" not in text
    assert {"EMAIL", "IP"} <= set(kinds)


def test_language_detection():
    assert detect_language("Ich kann mich nicht anmelden, bitte helfen Sie mir.") == "de"
    assert detect_language("I cannot log in to my account, please help.") == "en"


def test_invented_citation_and_number_fail_grounding(monkeypatch):
    monkeypatch.setattr(generator, "generate_json", lambda *a: {
        "reply": "See [TKT-99999]. We refund 50 dollars.", "cited_ids": ["TKT-99999"], "grounded": True})
    out = generator.draft_reply("Help", "en", HITS)
    assert not out["grounded"] and out["cited_ids"] == []


def test_fallback_when_llm_fails(monkeypatch):
    monkeypatch.setattr(generator, "generate_json", lambda *a: None)
    out = generator.draft_reply("Help", "en", HITS)
    assert out["source"] == "template" and out["cited_ids"] == ["TKT-00001"]