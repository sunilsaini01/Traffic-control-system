"""Run a baseline controller on one demand seed and save logs to outputs/<run_id>/.

Example:
    .\\.venv\\Scripts\\python.exe scripts\\run_baseline.py --demand-seed 1000
    .\\.venv\\Scripts\\python.exe scripts\\run_baseline.py --demand-seed 1000 --gui
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.config import load_config, project_path  # noqa: E402
from traffic_rl.controllers.fixed_time import FixedTimeController  # noqa: E402
from traffic_rl.demand import build_demand  # noqa: E402
from traffic_rl.runner import run_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/single.yaml')
    ap.add_argument('--demand-seed', type=int, required=True)
    ap.add_argument('--sumo-seed', type=int, default=42)
    ap.add_argument('--controller', default='fixed_time', choices=['fixed_time'])
    ap.add_argument('--run-id', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--gui', action='store_true', help='watch it in sumo-gui')
    args = ap.parse_args()

    cfg = load_config(args.config)
    route = project_path(f'data/demand/single_seed{args.demand_seed}.rou.xml')
    if not route.exists():
        build_demand(cfg, args.demand_seed, route)

    controller = FixedTimeController(cfg['fixed_time']['schedule'])
    run_id = args.run_id or f'{args.controller}_d{args.demand_seed}_s{args.sumo_seed}'
    out = project_path(f'outputs/{run_id}')
    if out.exists() and not args.overwrite:
        sys.exit(f'{out} already exists, use --overwrite or another --run-id')

    summary = run_episode(cfg, route, controller, out, sumo_seed=args.sumo_seed,
                          demand_seed=args.demand_seed, gui=args.gui)
    print(f'saved logs to {out}')
    for k, v in summary.items():
        print(f'  {k}: {round(v, 2) if isinstance(v, float) else v}')


if __name__ == '__main__':
    main()
