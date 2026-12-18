"""Outage burst detection: several similar urgent reports in a short window are one major incident.

e5 rates almost any two support tickets as about 0.86 similar, so raw cosine cannot tell
"same outage" from "two different problems". Subtracting the mean ticket embedding first
spreads the scores out, and the threshold applies to that centered cosine.
"""
import threading
import time
from collections import Counter

import numpy as np

WINDOW_S = 15 * 60   # look back 15 minutes
MIN_COUNT = 3        # this many similar reports (including the new one) = major incident
BURST_SIM = 0.55     # centered cosine; check it with scripts/check_burst.py


class BurstDetector:
    def __init__(self, center=None, window_s=WINDOW_S, min_count=MIN_COUNT, sim=BURST_SIM):
        self.center = None if center is None else np.asarray(center, dtype="float32").ravel()
        self.window_s, self.min_count, self.sim = window_s, min_count, sim
        self._events = []   # (timestamp, centered vector, label)
        self._lock = threading.Lock()   # the API can serve several requests at once

    def _prep(self, vec):
        v = np.asarray(vec, dtype="float32").ravel()
        if self.center is not None and self.center.shape == v.shape:
            v = v - self.center
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def add(self, vec, label="", now=None):
        now = time.time() if now is None else now
        v = self._prep(vec)
        with self._lock:
            self._events = [e for e in self._events if now - e[0] <= self.window_s]
            similar = [lab for _, u, lab in self._events if float(u @ v) >= self.sim]
            self._events.append((now, v, label))
        count = len(similar) + 1
        topic = Counter(similar + [label]).most_common(1)[0][0] if label or similar else ""
        return {"active": count >= self.min_count, "count": count,
                "window_min": self.window_s // 60, "topic": topic}
