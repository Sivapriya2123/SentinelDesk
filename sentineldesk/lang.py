"""Detect English or German, robust to short and mixed text.

langdetect decides for normal-length text. Very short text, text it is unsure about, or text
it assigns to a third language falls back to counting common English and German words.
"""
import re

from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0
WORD = re.compile(r"[a-zäöüß]+")
MIN_WORDS = 5
GERMAN = frozenset("""
und nicht ich wir sie ist sind bitte danke hallo guten tag mein meine kann können kein keine mit für
auf seit noch auch aber oder wenn dass haben wird wurde nach beim zum zur ein eine einen dem den des
vom sehr geehrte grüße grüßen freundlichen leider problem passwort rechnung zugang anmelden fehler
vergessen helfen hilfe uns ihr ihre ihnen gibt heute funktioniert konto bestellung lieferung
""".split())
ENGLISH = frozenset("""
the and please not is are we you can cannot thanks thank hello hi dear regards my our your have has
was were will would could should this that there from into after login password invoice error help
issue problem it to of in on at be an any all account order delivery since working
""".split())


def _by_words(text):
    t = text.lower()
    words = WORD.findall(t)
    de = sum(w in GERMAN for w in words) + 1.5 * len(re.findall(r"[äöüß]", t))
    en = sum(w in ENGLISH for w in words)
    return "de" if de > en else ("en" if en > de else None)


def detect_language(text):
    text = (text or "").strip()
    if not text:
        return "en"
    if len(WORD.findall(text.lower())) < MIN_WORDS:
        return _by_words(text) or "en"
    try:
        probs = {l.lang: l.prob for l in detect_langs(text)}
    except Exception:
        return _by_words(text) or "en"
    de, en = probs.get("de", 0.0), probs.get("en", 0.0)
    if max(de, en) < 0.5 or abs(de - en) < 0.3:   # unsure, third language, or mixed
        return _by_words(text) or ("de" if de > en else "en")
    return "de" if de > en else "en"
