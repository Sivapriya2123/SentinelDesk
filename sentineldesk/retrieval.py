"""Dense retrieval of past tickets with multilingual-e5 + FAISS."""
import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from sentineldesk.data import ROOT, ticket_text

MODEL_NAME = "intfloat/multilingual-e5-small"
INDEX_DIR = ROOT / "models"
META_COLS = ["ticket_id", "subject", "body", "answer", "language", "type", "queue", "priority"]


def get_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(device=None):
    return SentenceTransformer(MODEL_NAME, device=device or get_device())


def embed(model, texts, batch_size=64, show_progress=False):
    # e5 expects a prefix; "query: " is used on both sides for ticket-to-ticket matching
    texts = ["query: " + t for t in texts]
    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=show_progress)
    return vecs.astype("float32")


def _clean(value):
    """NaN is not valid JSON, so missing labels become None."""
    return None if isinstance(value, float) and np.isnan(value) else value


class Retriever:
    def __init__(self, split="train", device=None):
        self.model = load_model(device)
        index_path, meta_path = INDEX_DIR / f"kb_{split}.faiss", INDEX_DIR / f"kb_{split}_meta.parquet"
        if not (index_path.exists() and meta_path.exists()):
            raise FileNotFoundError(f"{index_path.name} missing: run python scripts/build_index.py --split {split}")
        self.index = faiss.read_index(str(index_path))
        self.meta = pd.read_parquet(meta_path)
        if self.index.ntotal != len(self.meta):
            raise RuntimeError(f"index has {self.index.ntotal} vectors but metadata has {len(self.meta)} rows: rebuild the index")
        self.center = self.index.reconstruct_n(0, self.index.ntotal).mean(axis=0)   # mean ticket embedding

    def encode(self, subject, body):
        return embed(self.model, [ticket_text(subject, body)])

    def search_vector(self, vec, k=5):
        scores, idx = self.index.search(vec, k)
        hits = [{c: _clean(v) for c, v in h.items()} for h in self.meta.iloc[idx[0]].to_dict("records")]
        for hit, score in zip(hits, scores[0]):
            hit["score"] = float(score)
        return hits

    def search(self, subject, body, k=5):
        return self.search_vector(self.encode(subject, body), k)
