"""Load the support-ticket dataset and build the locked splits."""
from pathlib import Path

import hashlib

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
SEED = 42
TEST_FRAC = 0.2   # holdout test, as in the problem statement
VAL_FRAC = 0.1    # validation, carved from the knowledge base only
TARGETS = ("type", "queue", "priority")
SPLITS = ("kb", "train", "val", "test")


def ticket_text(subject, body) -> str:
    """Combine subject and body into one string; empty subjects are safe."""
    subject = "" if pd.isna(subject) else str(subject).strip()
    body = "" if pd.isna(body) else str(body).strip()
    return f"{subject}\n\n{body}".strip()


def _load_raw() -> pd.DataFrame:
    from datasets import load_dataset
    return load_dataset(DATASET_NAME)["train"].to_pandas()


def build_splits() -> dict[str, pd.DataFrame]:
    """Exact split from the problem statement, plus a duplicate-aware validation set."""
    df = _load_raw()
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df["ticket_id"] = [f"TKT-{i:05d}" for i in range(len(df))]
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    df["source"] = df["version"].fillna(-1).astype(int).astype(str).replace("-1", "none")
    df["has_answer"] = df["answer"].fillna("").str.strip() != ""
    df["text_key"] = df["subject"] + "||" + df["body"]

    split_idx = int(len(df) * (1 - TEST_FRAC))
    kb = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    test["unseen"] = ~test["text_key"].isin(set(kb["text_key"]))

    # Duplicate-aware validation: copies of a ticket stay on one side
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
    train_idx, val_idx = next(gss.split(kb, groups=kb["text_key"]))
    train, val = kb.iloc[train_idx].copy(), kb.iloc[val_idx].copy()
    return {"kb": kb, "train": train, "val": val, "test": test}


def fingerprint(splits) -> str:
    """Short hash of every split's ticket IDs and text, so anyone can confirm they have the same split."""
    h = hashlib.sha256()
    for name in SPLITS:
        part = splits[name]
        h.update(name.encode())
        for tid, s, b in zip(part["ticket_id"], part["subject"], part["body"]):
            h.update(f"{tid}\x1f{s}\x1f{b}\x1e".encode("utf-8"))
    return h.hexdigest()[:16]


def save_splits() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    splits = build_splits()
    for name, part in splits.items():
        part.to_parquet(DATA_DIR / f"{name}.parquet", index=False)
        print(f"{name:>5}: {len(part):,} rows")
    print("fingerprint:", fingerprint(splits))


def load_split(name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise ValueError(f"Unknown split '{name}'. Choose from {SPLITS}.")
    path = DATA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m sentineldesk.data")
    return pd.read_parquet(path)


if __name__ == "__main__":
    save_splits()