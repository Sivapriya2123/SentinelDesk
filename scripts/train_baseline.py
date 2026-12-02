"""Train the baseline on train, evaluate on val, save model and metrics."""
import json
import time

from sklearn.metrics import f1_score

from sentineldesk.data import ROOT, TARGETS, load_split
from sentineldesk.triage import BaselineTriager

train, val = load_split("train"), load_split("val")

start = time.time()
model = BaselineTriager().fit(train)
print(f"Trained in {time.time() - start:.0f}s")

preds = {t: classes[p.argmax(1)] for t, (classes, p) in model.predict_proba(val).items()}

metrics = {}
for t in TARGETS:
    has = val[t].notna().to_numpy()
    metrics[f"{t}_macro_f1"] = round(f1_score(val[t][has], preds[t][has], average="macro"), 3)

core = sorted(set(train.loc[train["type"].notna(), "queue"]))
in_core = val["queue"].isin(core).to_numpy()
metrics["queue_core10_macro_f1"] = round(
    f1_score(val["queue"][in_core], preds["queue"][in_core], labels=core, average="macro"), 3)

true_hp = ((val["priority"] == "high") & (val["type"] == "Incident")).to_numpy()
pred_hp = (preds["priority"] == "high") & (preds["type"] == "Incident")
metrics["hp_incident_recall"] = round(pred_hp[true_hp].mean(), 3)

print(json.dumps(metrics, indent=2))
model.save()
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "baseline_val.json").write_text(json.dumps(metrics, indent=2))