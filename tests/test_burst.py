import numpy as np

from sentineldesk.burst import BurstDetector

VPN = np.array([1.0, 0.0])
VPN_AGAIN = np.array([0.99, 0.141])   # cosine about 0.99
PRINTER = np.array([0.0, 1.0])


def test_third_similar_report_raises_a_burst():
    b = BurstDetector()
    assert not b.add(VPN, now=0)["active"]
    assert not b.add(VPN_AGAIN, now=60)["active"]
    out = b.add(VPN, now=120)
    assert out["active"] and out["count"] == 3


def test_different_problems_do_not_add_up():
    b = BurstDetector()
    b.add(VPN, now=0)
    b.add(PRINTER, now=10)
    assert not b.add(PRINTER * -1 + VPN * 0, now=20)["active"]


def test_old_reports_expire():
    b = BurstDetector()
    b.add(VPN, now=0)
    b.add(VPN, now=10)
    assert not b.add(VPN, now=16 * 60)["active"]
