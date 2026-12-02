"""Embed answered tickets and build a FAISS index. Use --split kb for the final index."""
import argparse
import time

import faiss

from sentineldesk.data import load_split, ticket_text
from sentineldesk.retrieval import INDEX_DIR, META_COLS, embed, load_model

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="train", choices=["train", "kb"])
args = parser.parse_args()

df = load_split(args.split)
df = df[df["has_answer"]].reset_index(drop=True)
print(f"Indexing {len(df):,} answered tickets from '{args.split}'")

start = time.time()
model = load_model()
vecs = embed(model, [ticket_text(s, b) for s, b in zip(df["subject"], df["body"])], show_progress=True)

index = faiss.IndexFlatIP(vecs.shape[1])   # inner product = cosine (vectors are normalized)
index.add(vecs)

INDEX_DIR.mkdir(exist_ok=True)
faiss.write_index(index, str(INDEX_DIR / f"kb_{args.split}.faiss"))
df[META_COLS].to_parquet(INDEX_DIR / f"kb_{args.split}_meta.parquet", index=False)
print(f"Done in {time.time() - start:.0f}s")