import numpy as np

from sentineldesk.calibration import ece, temper


def test_temper_keeps_predictions_and_sums_to_one():
    P = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    for T in (0.5, 2.0):
        Q = temper(P, T)
        assert (Q.argmax(1) == P.argmax(1)).all()
        assert np.allclose(Q.sum(1), 1.0)


def test_high_temperature_softens_and_low_sharpens():
    P = np.array([[0.6, 0.3, 0.1]])
    assert temper(P, 2.0).max() < 0.6 < temper(P, 0.5).max()


def test_ece_is_zero_when_confidence_matches_accuracy():
    P = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(P, np.array([0, 1])) == 0.0
