"""Mask personal data before text leaves the machine. Regex only, so nothing is sent anywhere to detect it."""
import re

PATTERNS = [  # order matters: account before card/phone, IBAN before card, IP before phone
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("ACCOUNT", re.compile(r"\b((?:account|acct|customer|kunden|konto)(?:[ -]?(?:no|nr|number|nummer|id))?\.?[\s:#]*)"
                           r"((?=[A-Z0-9-]*\d)[A-Z0-9-]{5,})\b", re.IGNORECASE), r"\1[ACCOUNT]"),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}\b"), "[IBAN]"),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
    ("PHONE", re.compile(r"\+?\d[\d\s()/-]{7,}\d"), "[PHONE]"),
]


def mask_pii(text):
    kinds = []
    for name, pattern, repl in PATTERNS:
        text, n = pattern.subn(repl, text)
        if n:
            kinds.append(name)
    return text, kinds
