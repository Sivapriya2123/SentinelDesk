"""Outage burst detection: several similar urgent reports in a short window are one major incident.

e5 rates almost any two support tickets as about 0.86 similar, so raw cosine cannot tell
"same outage" from "two different problems". Subtracting the mean ticket embedding first
spreads the scores out, and the threshold applies to that centered cosine.

Once raised, the banner stays up while enough of the incident's tickets are still in the window,
and it is labelled with the queue plus the words the reports share.
"""
import re
import threading
import time
from collections import Counter

import numpy as np

WINDOW_S = 15 * 60   # look back 15 minutes
MIN_COUNT = 3        # this many similar reports (including the new one) = major incident
BURST_SIM = 0.55     # centered cosine; check it with scripts/check_burst.py

STOPWORDS = set("""
the and for with that this from have has are was were not our your you all any can cannot will been
into they them their there what when which while about after again also very just more some since
please help need still now ist und die der das nicht ein eine mit von für auf sind wir ich sie bitte
kein keine seit noch auch aber oder wenn dass haben wird kann können heute
""".split())

# Same outage reported four ways, in English and German, for the demo button
DEMO_TICKETS = [
    ("VPN down for all staff", "Since 09:10 the VPN is down for all staff. Nobody can reach the EMR system."),
    ("VPN outage, EMR unreachable", "Our clinic lost VPN access 10 minutes ago. The EMR system is unreachable for everyone."),
    ("VPN ausgefallen", "Seit heute Morgen ist das VPN für alle Mitarbeiter ausgefallen. Das EMR-System ist nicht erreichbar."),
    ("Keine VPN-Verbindung", "Das VPN ist nicht erreichbar, niemand kann auf das EMR-System zugreifen."),
]


def _topic(texts, labels):
    queue = Counter(l for l in labels if l).most_common(1)
    words = Counter()
    for t in texts:
        words.update({w for w in re.findall(r"[a-zäöüß]{3,}", t.lower()) if w not in STOPWORDS})
    shared = [w.upper() if len(w) <= 4 else w for w, n in words.most_common(3) if n >= 2]
    topic = " / ".join(shared) or "similar failures"
    return f"{topic} ({queue[0][0]})" if queue else topic


class BurstDetector:
    def __init__(self, center=None, window_s=WINDOW_S, min_count=MIN_COUNT, sim=BURST_SIM):
        self.center = None if center is None else np.asarray(center, dtype="float32").ravel()
        self.window_s, self.min_count, self.sim = window_s, min_count, sim
        self._events = []     # (timestamp, ticket_id, centered vector, label, text)
        self._active = None   # current major incident, if any
        self._lock = threading.Lock()   # the API can serve several requests at once

    def _prep(self, vec):
        v = np.asarray(vec, dtype="float32").ravel()
        if self.center is not None and self.center.shape == v.shape:
            v = v - self.center
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _quiet(self, count=0):
        return {"active": False, "joined": False, "count": count, "window_min": self.window_s // 60,
                "topic": "", "members": []}

    def _still_active(self):
        """Keep the banner while enough of the incident's tickets are still in the window."""
        if not self._active:
            return None
        live = {e[1] for e in self._events}
        members = [m for m in self._active["members"] if m in live]
        if len(members) < self.min_count:
            self._active = None
            return None
        self._active = {**self._active, "members": members, "count": len(members)}
        return self._active

    def add(self, vec, label="", text="", ticket_id="", now=None):
        """Record an urgent ticket. joined=True means this ticket is part of a major incident."""
        now = time.time() if now is None else now
        ticket_id = ticket_id or f"t{now}"
        v = self._prep(vec)
        with self._lock:
            self._events = [e for e in self._events if now - e[0] <= self.window_s]
            similar = [e for e in self._events if float(e[2] @ v) >= self.sim]
            self._events.append((now, ticket_id, v, label, text))
            if len(similar) + 1 >= self.min_count:
                cluster = similar + [self._events[-1]]
                self._active = {"active": True, "joined": True, "count": len(cluster),
                                "window_min": self.window_s // 60,
                                "topic": _topic([e[4] for e in cluster], [e[3] for e in cluster]),
                                "members": [e[1] for e in cluster]}
                return dict(self._active)
            active = self._still_active()
            return {**active, "joined": False} if active else self._quiet(len(similar) + 1)

    def status(self, now=None):
        """Banner state for any ticket, without recording it."""
        now = time.time() if now is None else now
        with self._lock:
            self._events = [e for e in self._events if now - e[0] <= self.window_s]
            active = self._still_active()
            return {**active, "joined": False} if active else self._quiet()

    def reset(self):
        with self._lock:
            self._events, self._active = [], None
