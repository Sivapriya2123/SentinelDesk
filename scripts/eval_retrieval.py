"""Check retrieval quality on val tickets against the train index."""
import json

import numpy as np

from sentineldesk.data import ROOT, load_split, ticket_text
from sentineldesk.retrieval import Retriever, embed

val = load_split("val")
val = val[val["type"].notna()].sample(1000, random_state=42)   # core tickets with answers in index
r = Retriever("train")

vecs = embed(r.model, [ticket_text(s, b) for s, b in zip(val["subject"], val["body"])], show_progress=True)
scores, idx = r.index.search(vecs, 5)
hits = r.meta.iloc[idx.ravel()].reset_index(drop=True)
hit_queue = hits["queue"].to_numpy().reshape(-1, 5)
hit_lang = hits["language"].to_numpy().reshape(-1, 5)
true_q = val["queue"].to_numpy()[:, None]

metrics = {
    "top1_queue_match": round(float((hit_queue[:, 0] == true_q[:, 0]).mean()), 3),
    "top5_any_queue_match": round(float((hit_queue == true_q).any(1).mean()), 3),
    "top1_cross_lingual_share": round(float((hit_lang[:, 0] != val["language"].to_numpy()).mean()), 3),
    "top1_similarity_percentiles": {p: round(float(np.percentile(scores[:, 0], p)), 3) for p in (5, 25, 50, 75, 95)},
}
print(json.dumps(metrics, indent=2))
(ROOT / "reports" / "retrieval_val.json").write_text(json.dumps(metrics, indent=2))