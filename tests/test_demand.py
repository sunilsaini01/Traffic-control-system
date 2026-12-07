from traffic_rl.config import load_config, project_path
from traffic_rl.demand import (add_vehicles, build_demand, generate_arrivals, read_routes,
                               remove_window)

CFG = load_config('configs/single.yaml')
ROUTES = read_routes(project_path(CFG['network']['original_route_file']))
RATES = CFG['demand']['route_rates_vph']


def test_same_seed_same_demand():
    assert generate_arrivals(RATES, 900, 1000) == generate_arrivals(RATES, 900, 1000)


def test_different_seed_different_demand():
    assert generate_arrivals(RATES, 900, 1000) != generate_arrivals(RATES, 900, 1001)


def test_sorted_and_inside_window():
    vs = generate_arrivals(RATES, 900, 7)
    departs = [v.depart for v in vs]
    assert departs == sorted(departs)
    assert all(0 <= d < 900 for d in departs)
    assert len({v.id for v in vs}) == len(vs)


def test_config_routes_exist_in_network_file():
    assert set(RATES) <= set(ROUTES)


def test_case_a_exactly_five_side_cars_in_outage():
    vs = generate_arrivals(RATES, 900, 1000)
    vs = remove_window(vs, ROUTES, 'w_t', 300, 480)
    vs = add_vehicles(vs, [('route_we', t) for t in (320, 350, 380, 410, 440)])
    in_window = [v for v in vs if ROUTES[v.route_id][0] == 'w_t' and 300 <= v.depart < 480]
    assert len(in_window) == 5


def test_case_b_empty_side_road_in_outage():
    vs = remove_window(generate_arrivals(RATES, 900, 1000), ROUTES, 'w_t', 300, 480)
    assert not [v for v in vs if ROUTES[v.route_id][0] == 'w_t' and 300 <= v.depart < 480]


def test_route_file_is_byte_identical(tmp_path):
    a, b = tmp_path / 'a.rou.xml', tmp_path / 'b.rou.xml'
    build_demand(CFG, 1000, a)
    build_demand(CFG, 1000, b)
    assert a.read_bytes() == b.read_bytes()
