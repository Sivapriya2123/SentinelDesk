"""Check the burst threshold: how often do two random, unrelated incident tickets look "similar"?"""
import faiss
import numpy as np
import pandas as pd

from sentineldesk.burst import BURST_SIM
from sentineldesk.retrieval import INDEX_DIR

index = faiss.read_index(str(INDEX_DIR / "kb_train.faiss"))
meta = pd.read_parquet(INDEX_DIR / "kb_train_meta.parquet")
X = index.reconstruct_n(0, index.ntotal)
C = X - X.mean(axis=0)
C /= np.linalg.norm(C, axis=1, keepdims=True)

inc = np.where(meta["type"].to_numpy() == "Incident")[0]
rng = np.random.default_rng(42)
a, b = rng.choice(inc, 20000), rng.choice(inc, 20000)
a, b = a[a != b], b[a != b]
for name, M, th in (("raw cosine", X, 0.88), ("centered cosine", C, BURST_SIM)):
    s = (M[a] * M[b]).sum(axis=1)
    pct = {p: round(float(np.percentile(s, p)), 3) for p in (50, 90, 99)}
    print(f"{name:16s} percentiles {pct} | random pairs above {th}: {(s >= th).mean():.2%}")
