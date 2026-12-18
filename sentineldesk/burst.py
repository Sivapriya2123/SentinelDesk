"""Outage burst detection: several similar incident reports in a short window are one major incident."""
import threading
import time

import numpy as np

WINDOW_S = 15 * 60   # look back 15 minutes
MIN_COUNT = 3        # this many similar reports (including the new one) = major incident
BURST_SIM = 0.88     # cosine similarity for "same problem" (embeddings are normalised)


class BurstDetector:
    def __init__(self, window_s=WINDOW_S, min_count=MIN_COUNT, sim=BURST_SIM):
        self.window_s, self.min_count, self.sim = window_s, min_count, sim
        self._events = []   # (timestamp, vector)
        self._lock = threading.Lock()   # the API can serve several requests at once

    def add(self, vec, now=None):
        now = time.time() if now is None else now
        vec = np.asarray(vec, dtype="float32").ravel()
        with self._lock:
            self._events = [(t, v) for t, v in self._events if now - t <= self.window_s]
            similar = sum(1 for _, v in self._events if float(v @ vec) >= self.sim)
            self._events.append((now, vec))
        count = similar + 1
        return {"active": count >= self.min_count, "count": count, "window_min": self.window_s // 60}
