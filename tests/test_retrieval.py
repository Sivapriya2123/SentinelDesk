import pandas as pd
import pytest

from sentineldesk.data import ROOT, load_split


@pytest.mark.parametrize("split", ["train", "kb"])
def test_index_has_no_test_or_val_leak(split):
    path = ROOT / "models" / f"kb_{split}_meta.parquet"
    if not path.exists():
        pytest.skip(f"{path.name} not built")
    ids = set(pd.read_parquet(path)["ticket_id"])
    assert ids.isdisjoint(load_split("test")["ticket_id"])
    if split == "train":
        assert ids.isdisjoint(load_split("val")["ticket_id"])