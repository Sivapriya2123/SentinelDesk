import pandas as pd
import pytest

from sentineldesk.data import load_split, ticket_text


@pytest.fixture(scope="module")
def splits():
    return {name: load_split(name) for name in ("kb", "train", "val", "test")}


def test_kb_and_test_do_not_overlap(splits):
    assert set(splits["kb"].ticket_id).isdisjoint(splits["test"].ticket_id)


def test_val_is_inside_kb_and_separate_from_train(splits):
    assert set(splits["val"].ticket_id) <= set(splits["kb"].ticket_id)
    assert set(splits["train"].ticket_id).isdisjoint(splits["val"].ticket_id)
    assert len(splits["train"]) + len(splits["val"]) == len(splits["kb"])


def test_split_sizes_match_spec(splits):
    total = len(splits["kb"]) + len(splits["test"])
    assert len(splits["kb"]) == int(total * 0.8)


def test_ticket_ids_are_unique(splits):
    ids = pd.concat([splits["kb"].ticket_id, splits["test"].ticket_id])
    assert ids.is_unique


def test_test_ids_follow_kb_ids(splits):
    first_test_id = f"TKT-{len(splits['kb']):05d}"
    assert splits["test"].ticket_id.iloc[0] == first_test_id


def test_ticket_text_handles_missing_subject():
    assert ticket_text(None, "hello") == "hello"
    assert ticket_text("", "hello") == "hello"
    assert ticket_text("Login", "Cannot sign in") == "Login\n\nCannot sign in"

def test_no_duplicate_text_across_train_and_val(splits):
    assert set(splits["train"].text_key).isdisjoint(splits["val"].text_key)

def test_fingerprint_is_stable(splits):
    from sentineldesk.data import fingerprint
    assert fingerprint(splits) == fingerprint(splits) and len(fingerprint(splits)) == 16
