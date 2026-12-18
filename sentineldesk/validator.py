"""Plain-Python checks that a draft only uses facts from the retrieved tickets. No LLM involved."""
import re

ID_RE = re.compile(r"TKT-\d{5}")
# money, percentages and durations: "$20", "20 EUR", "50%", "3 business days", "48 Stunden"
NUM_RE = re.compile(
    r"(?:[$€£]\s?\d+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?\s?(?:%|€|\$|£|eur\b|euros?\b|usd\b|dollars?\b|minutes?\b|hours?\b|business days?\b|"
    r"days?\b|weeks?\b|months?\b|years?\b|minuten\b|stunden\b|werktagen?\b|tagen?\b|wochen\b|monaten?\b|jahren?\b))",
    re.IGNORECASE)
PROMISES = ("guarantee", "refund", "compensat", "free of charge",
            "garanti", "erstatt", "entschädig", "gutschrift", "kostenlos")
# [name], <customer>, {first_name}; citations like [TKT-00001] are allowed
PLACEHOLDER = re.compile(r"\[(?!TKT-\d{5}\])[^\]\n]{1,40}\]|<[^<>\n]{1,40}>|\{\{?[^{}\n]{1,40}\}?\}")


def _norm(s):
    return re.sub(r"\s+", "", s.lower()).replace(",", ".")


def check_draft(reply, cited_ids, hits, ticket_text=""):
    """Return {"grounded", "cited_ids", "issues"}."""
    reply = reply or ""
    issues = []
    hit_ids = {h["ticket_id"] for h in hits}

    # 1. Citations: every ID in the text or the list must be a retrieved ticket
    all_ids = list(dict.fromkeys(list(cited_ids or []) + ID_RE.findall(reply)))
    kept = [i for i in all_ids if i in hit_ids]
    unknown = [i for i in all_ids if i not in hit_ids]
    if unknown:
        issues.append("Cites tickets that were not retrieved: " + ", ".join(unknown))
    if not kept:
        issues.append("No valid citations")

    # 2. Money, percentages, durations must appear in the evidence or the customer's own ticket
    evidence = " ".join(f"{h.get('subject', '')} {h.get('body', '')} {h.get('answer', '')}" for h in hits)
    allowed = _norm(evidence + " " + (ticket_text or ""))
    bad_nums = [n.strip() for n in NUM_RE.findall(reply) if _norm(n) not in allowed]
    if bad_nums:
        issues.append("Numbers not found in evidence: " + ", ".join(bad_nums))

    # 3. Promise words must appear in at least one past answer
    answers = " ".join(h.get("answer", "") or "" for h in hits).lower()
    bad_promises = [w for w in PROMISES if w in reply.lower() and w not in answers]
    if bad_promises:
        issues.append("Promises not made in past answers: " + ", ".join(bad_promises))

    # 4. Template placeholders must never reach a customer
    placeholders = PLACEHOLDER.findall(reply)
    if placeholders:
        issues.append("Contains placeholders: " + ", ".join(dict.fromkeys(placeholders)))

    return {"grounded": not issues, "cited_ids": kept, "issues": issues}
