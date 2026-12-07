import pytest

from traffic_rl.metrics import mean, p95, throughput_vph


def test_p95_hand_example():
    # numpy linear: position 0.95 * (5 - 1) = 3.8 -> 40 + 0.8 * (100 - 40) = 88
    assert p95([10, 20, 30, 40, 100]) == pytest.approx(88.0)


def test_p95_empty_is_none_not_zero():
    assert p95([]) is None
    assert mean([]) is None


def test_p95_single_value():
    assert p95([42]) == 42


def test_throughput():
    assert throughput_vph(150, 900) == pytest.approx(600.0)
    with pytest.raises(ValueError):
        throughput_vph(10, 0)
