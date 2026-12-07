"""Generate a reproducible route file for one demand seed.

Example:
    .\\.venv\\Scripts\\python.exe scripts\\generate_scenarios.py --seed 1000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from traffic_rl.config import load_config, project_path  # noqa: E402
from traffic_rl.demand import build_demand, file_sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/single.yaml')
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = project_path(f'data/demand/single_seed{args.seed}.rou.xml')
    vehicles = build_demand(cfg, args.seed, out)
    by_approach = {}
    for v in vehicles:
        a = v.route_id.split('_')[1][0]
        by_approach[a] = by_approach.get(a, 0) + 1
    print(f'wrote {out} ({len(vehicles)} vehicles, hash {file_sha256(out)})')
    print('vehicles per incoming approach:', dict(sorted(by_approach.items())))


if __name__ == '__main__':
    main()
