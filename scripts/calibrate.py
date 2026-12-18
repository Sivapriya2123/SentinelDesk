"""Fit one temperature per target on val so confidences match accuracy. Predictions stay the same."""
import json

from scipy.optimize import minimize_scalar

from sentineldesk.calibration import CALIBRATION_PATH, ece, nll, temper
from sentineldesk.data import load_split
from sentineldesk.triage import BaselineTriager

val = load_split("val")
probs = BaselineTriager.load().predict_proba(val, calibrated=False)

report = {"temperature": {}, "val": {}}
for t, (classes, P) in probs.items():
    idx = val[t].map({c: i for i, c in enumerate(classes)})
    known = idx.notna().to_numpy()   # skip missing labels and classes the model never saw
    y, Pk = idx[known].astype(int).to_numpy(), P[known]

    T = round(float(minimize_scalar(lambda T: nll(temper(Pk, T), y), bounds=(0.05, 10), method="bounded").x), 3)
    Pc = temper(Pk, T)
    report["temperature"][t] = T
    report["val"][t] = {
        "accuracy": round(float((Pk.argmax(1) == y).mean()), 3),
        "mean_conf_before": round(float(Pk.max(1).mean()), 3),
        "mean_conf_after": round(float(Pc.max(1).mean()), 3),
        "ece_before": round(ece(Pk, y), 3),
        "ece_after": round(ece(Pc, y), 3),
    }

print(json.dumps(report, indent=2))
CALIBRATION_PATH.write_text(json.dumps(report, indent=2))
