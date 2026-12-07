"""Generate reproducible traffic demand (explicit vehicles with fixed departure times).

Every controller must see exactly the same cars, so we write one route file per
demand seed and reuse it for all controllers. No new randomness is added later.
"""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Vehicle:
    id: str
    route_id: str
    depart: int


def read_routes(route_xml: str | Path) -> dict[str, list[str]]:
    """Read route id -> list of edges from an existing SUMO route file."""
    root = ET.parse(route_xml).getroot()
    return {r.get('id'): r.get('edges').split() for r in root.iter('route')}


def generate_arrivals(route_rates_vph: dict[str, float], window_s: int, seed: int) -> list[Vehicle]:
    """Each second, each route gets a car with probability rate/3600 (seeded)."""
    rng = np.random.default_rng(seed)
    vehicles = []
    for route_id in sorted(route_rates_vph):  # sorted -> same order every time
        p = route_rates_vph[route_id] / 3600.0
        if not 0 <= p <= 1:
            raise ValueError(f'rate for {route_id} gives probability {p}')
        times = np.nonzero(rng.random(window_s) < p)[0]
        short = route_id.replace('route_', '')
        vehicles += [Vehicle(f'{short}_{i:04d}', route_id, int(t)) for i, t in enumerate(times)]
    return sort_vehicles(vehicles)


def sort_vehicles(vehicles: list[Vehicle]) -> list[Vehicle]:
    return sorted(vehicles, key=lambda v: (v.depart, v.id))


def remove_window(vehicles, routes: dict[str, list[str]], approach: str, start: int, end: int):
    """Remove random arrivals on one approach in [start, end). Used for the
    controlled cases (empty side road, or exactly N side cars)."""
    return [v for v in vehicles
            if not (routes[v.route_id][0] == approach and start <= v.depart < end)]


def add_vehicles(vehicles, extra: list[tuple[str, int]], prefix: str = 'extra'):
    """Add hand-placed vehicles: list of (route_id, depart)."""
    added = [Vehicle(f'{prefix}_{i:03d}', r, int(t)) for i, (r, t) in enumerate(extra)]
    return sort_vehicles(list(vehicles) + added)


def write_route_file(path: str | Path, routes: dict[str, list[str]], vehicles: list[Vehicle]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    used = sorted({v.route_id for v in vehicles})
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<routes>']
    for rid in used:
        lines.append(f'    <route id="{rid}" edges="{" ".join(routes[rid])}"/>')
    for v in vehicles:
        lines.append(f'    <vehicle id="{v.id}" route="{v.route_id}" depart="{v.depart}" '
                     f'departLane="best" departSpeed="max"/>')
    lines.append('</routes>')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def build_demand(cfg: dict, seed: int, out_path: str | Path, scenario: dict | None = None):
    """Make the route file for one demand seed (+ optional controlled case).

    scenario example (Case A, 5 side cars during the outage):
        {'blank': {'approach': 'w_t', 'start': 300, 'end': 480},
         'extra': [('route_we', 320), ('route_we', 350), ...]}
    """
    from .config import project_path
    routes = read_routes(project_path(cfg['network']['original_route_file']))
    rates = cfg['demand']['route_rates_vph']
    unknown = set(rates) - set(routes)
    if unknown:
        raise ValueError(f'unknown route ids in config: {unknown}')
    vehicles = generate_arrivals(rates, cfg['sim']['demand_window_s'], seed)
    if scenario:
        if 'blank' in scenario:
            b = scenario['blank']
            vehicles = remove_window(vehicles, routes, b['approach'], b['start'], b['end'])
        if 'extra' in scenario:
            vehicles = add_vehicles(vehicles, scenario['extra'])
    write_route_file(out_path, routes, vehicles)
    return vehicles
