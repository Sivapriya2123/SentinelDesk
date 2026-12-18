"""Temperature scaling: make confidence scores match real accuracy without changing predictions."""
import json

import numpy as np

from sentineldesk.data import ROOT

CALIBRATION_PATH = ROOT / "models" / "calibration.json"


def temper(P, T):
    """Rescale probability rows as softmax(log p / T). T > 1 softens, T < 1 sharpens. Argmax never changes."""
    if not T or T == 1.0:
        return P
    logits = np.log(np.clip(P, 1e-12, 1.0)) / T
    logits -= logits.max(axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=-1, keepdims=True)


def nll(P, y_idx):
    """Average negative log-likelihood of the true class."""
    return float(-np.log(np.clip(P[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)).mean())


def ece(P, y_idx, bins=15):
    """Expected calibration error: average gap between confidence and accuracy. 0 is perfect."""
    conf, correct = P.max(1), P.argmax(1) == y_idx
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def load_temperatures():
    if CALIBRATION_PATH.exists():
        return json.loads(CALIBRATION_PATH.read_text()).get("temperature", {})
    return {}
