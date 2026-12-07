"""Integration test: runs real SUMO. Same route + schedule + seed -> identical logs."""
import copy
import shutil

import pandas as pd
import pytest

from traffic_rl.config import load_config
from traffic_rl.controllers.fixed_time import FixedTimeController
from traffic_rl.demand import build_demand
from traffic_rl.runner import run_episode

pytestmark = pytest.mark.skipif(shutil.which('sumo') is None and not __import__('os').environ.get('SUMO_HOME'),
                                reason='SUMO not installed')


@pytest.fixture(scope='module')
def two_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('repro')
    cfg = copy.deepcopy(load_config('configs/single.yaml'))
    cfg['sim']['demand_window_s'] = 200  # short, so the test is fast
    cfg['sim']['recovery_s'] = 60
    route = tmp / 'demand.rou.xml'
    build_demand(cfg, 1000, route)
    outs = []
    for name in ('run1', 'run2'):
        ctrl = FixedTimeController(cfg['fixed_time']['schedule'])
        run_episode(cfg, route, ctrl, tmp / name, sumo_seed=42, demand_seed=1000)
        outs.append(tmp / name)
    return cfg, outs


@pytest.mark.parametrize('name', ['evaluator.csv', 'phases.csv', 'vehicle_waits.csv', 'summary.csv'])
def test_logs_identical(two_runs, name):
    _, (a, b) = two_runs
    assert (a / name).read_bytes() == (b / name).read_bytes()


def test_displayed_phase_follows_schedule(two_runs):
    cfg, (a, _) = two_runs
    ph = pd.read_csv(a / 'phases.csv')
    assert (ph['requested_phase'] == ph['displayed_phase']).all()
    ctrl = FixedTimeController(cfg['fixed_time']['schedule'])
    # phase shown after the step ending at t was requested at t-1
    expected = [ctrl.phase_at(t - 1) for t in ph['t']]
    assert list(ph['displayed_phase']) == expected


def test_no_two_conflicting_greens(two_runs):
    # N-S links are 0-2 and 6-8, E-W links are 3-5 and 9-11
    _, (a, _) = two_runs
    for state in pd.read_csv(a / 'phases.csv')['signal_state']:
        ns = any(state[i] in 'Gg' for i in (0, 1, 2, 6, 7, 8))
        ew = any(state[i] in 'Gg' for i in (3, 4, 5, 9, 10, 11))
        assert not (ns and ew), state


def test_vehicles_are_tracked(two_runs):
    _, (a, _) = two_runs
    v = pd.read_csv(a / 'vehicle_waits.csv')
    assert len(v) > 0
    assert v['approach'].notna().all()
    assert (v['cumulative_stopped_s'] >= 0).all()
