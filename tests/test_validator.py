from sentineldesk import generator
from sentineldesk.validator import check_draft

HITS = [{"ticket_id": "TKT-00001", "subject": "Login", "body": "Cannot log in",
         "answer": "Reset your password via the portal within 24 hours."}]


def test_clean_cited_draft_passes():
    out = check_draft("Please reset your password via the portal [TKT-00001].", [], HITS)
    assert out["grounded"] and out["cited_ids"] == ["TKT-00001"]


def test_placeholder_is_caught_but_citation_is_not():
    out = check_draft("Dear [name], reset it via the portal [TKT-00001].", [], HITS)
    assert not out["grounded"] and any("placeholder" in i.lower() for i in out["issues"])


def test_customers_own_amount_is_allowed():
    ticket = "I was charged 49.99 EUR twice."
    out = check_draft("We see the charge of 49.99 EUR [TKT-00001].", [], HITS, ticket)
    assert out["grounded"]


def test_invented_duration_is_caught_and_known_one_allowed():
    assert not check_draft("We will fix it within 3 days [TKT-00001].", [], HITS)["grounded"]
    assert check_draft("Reset it within 24 hours [TKT-00001].", [], HITS)["grounded"]


def test_unsupported_promise_is_caught():
    out = check_draft("We guarantee this will not happen again [TKT-00001].", [], HITS)
    assert any("Promises" in i for i in out["issues"])


def test_retry_fixes_a_bad_first_draft(monkeypatch):
    drafts = iter([
        {"reply": "Dear [name], see [TKT-00001].", "cited_ids": ["TKT-00001"], "grounded": True},
        {"reply": "Hello, please reset via the portal [TKT-00001].", "cited_ids": ["TKT-00001"], "grounded": True},
    ])
    monkeypatch.setattr(generator, "generate_json", lambda *a: next(drafts))
    out = generator.draft_reply("Help", "en", HITS)
    assert out["grounded"] and out["attempts"] == 2


def test_template_fallback_removes_placeholders(monkeypatch):
    hits = [{**HITS[0], "answer": "Dear [name], please reset via the portal."}]
    monkeypatch.setattr(generator, "generate_json", lambda *a: None)
    out = generator.draft_reply("Help", "en", hits)
    assert out["source"] == "template" and "[name]" not in out["reply"]
