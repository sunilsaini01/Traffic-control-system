"""Run one full episode (demand window + recovery) and save all logs."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd

from .config import ROOT, config_hash, project_path
from .demand import file_sha256
from .evaluator import Evaluator
from .metrics import summarize
from .sim import SumoSession


def git_commit() -> str:
    try:
        sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                                      text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT,
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return sha + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def requested_departs(route_file) -> dict[str, int]:
    import xml.etree.ElementTree as ET
    root = ET.parse(route_file).getroot()
    return {v.get('id'): int(float(v.get('depart'))) for v in root.iter('vehicle')}


def run_episode(cfg: dict, route_file, controller, out_dir, sumo_seed: int = 42,
                demand_seed: int | None = None, gui: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net = project_path(cfg['network']['net_file'])
    tls = cfg['network']['tls_id']
    window = int(cfg['sim']['demand_window_s'])
    horizon = window + int(cfg['sim']['recovery_s'])

    started = time.perf_counter()
    controller.reset()
    with SumoSession(net, route_file, seed=sumo_seed, gui=gui,
                     extra_args=['--start', '--quit-on-end'] if gui else None) as sim:
        ev = Evaluator(sim.conn, cfg['approaches'], tls,
                       requested_departs=requested_departs(route_file))
        sumo_version = sim.sumo_version()
        while sim.time < horizon:  # fixed horizon, never stop early
            requested = controller.apply(sim.conn, tls, sim.time)
            t = sim.step()
            ev.record_step(t, requested)
        end_t = sim.time
    runtime = time.perf_counter() - started

    vehicles = ev.vehicle_rows()
    summary = summarize(vehicles, ev.queue_rows, window, end_t)
    summary['teleports'] = ev.teleports

    pd.DataFrame(ev.queue_rows).to_csv(out_dir / 'evaluator.csv', index=False)
    pd.DataFrame(ev.phase_rows).to_csv(out_dir / 'phases.csv', index=False)
    pd.DataFrame(vehicles).to_csv(out_dir / 'vehicle_waits.csv', index=False)
    pd.DataFrame([summary]).to_csv(out_dir / 'summary.csv', index=False)
    manifest = {
        'run_id': out_dir.name,
        'controller': controller.name,
        'demand_seed': demand_seed,
        'sumo_seed': sumo_seed,
        'sumo_version': sumo_version,
        'python_version': platform.python_version(),
        'code_commit': git_commit(),
        'config_hash': config_hash(cfg),
        'route_file': str(Path(route_file).resolve().relative_to(ROOT))
        if Path(route_file).resolve().is_relative_to(ROOT) else str(route_file),
        'route_hash': file_sha256(route_file),
        'demand_window_s': window,
        'recovery_s': horizon - window,
        'wall_clock_s': round(runtime, 2),
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return summary
