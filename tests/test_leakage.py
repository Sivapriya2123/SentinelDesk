"""Only scripts/evaluate.py may read the test split, so tuning can never peek at it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"scripts/evaluate.py"}
FORBIDDEN = ('load_split("test")', "load_split('test')", "test.parquet")


def test_only_evaluate_reads_test_split():
    bad = []
    for folder in ("sentineldesk", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            if rel not in ALLOWED and any(f in path.read_text() for f in FORBIDDEN):
                bad.append(rel)
    assert not bad, f"test split read outside evaluate.py: {bad}"
