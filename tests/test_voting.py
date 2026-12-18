import numpy as np

from sentineldesk.voting import apply_votes, blend, can_reuse, knn_probs

CLASSES = np.array(["A", "B"], dtype=object)


def test_closer_neighbours_count_more():
    P = knn_probs(CLASSES, [["A", "B", "B"]], [[0.99, 0.90, 0.90]], tau=0.02)
    assert P[0, 0] > P[0, 1]


def test_no_labels_falls_back_to_classifier():
    P_clf = np.array([[0.7, 0.3]])
    P_votes = knn_probs(CLASSES, [[None, None]], [[0.95, 0.94]])
    assert np.allclose(blend(P_clf, P_votes, 0.5), P_clf)


def test_alpha_zero_keeps_classifier():
    P_clf = np.array([[0.7, 0.3]])
    assert np.allclose(blend(P_clf, np.array([[0.0, 1.0]]), 0.0), P_clf)


def test_unanimous_neighbours_can_flip_the_label():
    triage = {"queue": {"label": "A", "confidence": 0.55, "probs": {"A": 0.55, "B": 0.45}}}
    hits = [{"score": 0.95, "queue": "B"}] * 3
    out = apply_votes(triage, hits, {"tau": 0.02, "alpha": {"queue": 0.5}})
    assert out["queue"]["label"] == "B" and out["queue"]["classifier_label"] == "A"


def test_reuse_needs_same_language_and_agreeing_neighbours():
    triage = {"queue": {"label": "IT Support"}}
    hits = [{"score": 0.97, "language": "en", "queue": "IT Support"}] * 3
    voting = {"reuse_sim": 0.95}
    assert can_reuse(hits, triage, "en", voting)
    assert not can_reuse(hits, triage, "de", voting)
    mixed = hits[:2] + [{"score": 0.96, "language": "en", "queue": "Billing"}]
    assert not can_reuse(mixed, triage, "en", voting)
