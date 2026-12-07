from traffic_rl.config import load_config
from traffic_rl.controllers.fixed_time import FixedTimeController

SCHEDULE = load_config('configs/single.yaml')['fixed_time']['schedule']


def test_cycle_length():
    assert FixedTimeController(SCHEDULE).cycle_s == 86


def test_phase_boundaries():
    c = FixedTimeController(SCHEDULE)
    assert c.phase_at(0) == 0
    assert c.phase_at(32) == 0
    assert c.phase_at(33) == 1
    assert c.phase_at(35) == 2
    assert c.phase_at(43) == 4
    assert c.phase_at(85) == 7
    assert c.phase_at(86) == 0  # next cycle


def test_only_depends_on_clock():
    a, b = FixedTimeController(SCHEDULE), FixedTimeController(SCHEDULE)
    assert [a.phase_at(t) for t in range(500)] == [b.phase_at(t) for t in range(500)]
