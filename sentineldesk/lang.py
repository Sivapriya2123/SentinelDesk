"""Detect English or German."""
import re

from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0
GERMAN_HINTS = re.compile(r"\b(und|nicht|ich|bitte|der|die|das|ist|mit|wir)\b|[äöüß]", re.IGNORECASE)


def detect_language(text):
    lang = None
    if len(text.strip()) >= 20:
        try:
            lang = detect(text)
        except Exception:
            lang = None
    if lang in ("en", "de"):
        return lang
    return "de" if GERMAN_HINTS.search(text) else "en" 