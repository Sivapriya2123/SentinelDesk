"""Mask personal data before text leaves the machine."""
import re

PATTERNS = [  # order matters: IBAN before card, IP before phone
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("PHONE", re.compile(r"\+?\d[\d\s()/-]{7,}\d")),
]


def mask_pii(text):
    kinds = []
    for name, pattern in PATTERNS:
        text, n = pattern.subn(f"[{name}]", text)
        if n:
            kinds.append(name)
    return text, kinds