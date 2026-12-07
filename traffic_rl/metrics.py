"""Evaluation metrics. Empty groups give None (shown as N/A), never zero."""
from __future__ import annotations

import numpy as np


def p95(values) -> float | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=float), 0.95, method='linear'))


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def throughput_vph(n_completed: int, window_s: float) -> float:
    if window_s <= 0:
        raise ValueError('window must be positive')
    return 3600.0 * n_completed / window_s


def summarize(vehicle_rows: list[dict], queue_rows: list[dict], window_s: int, end_s: int) -> dict:
    """Week 1 summary over ALL vehicles (the outage cohort comes in Week 2)."""
    side = [v for v in vehicle_rows if v['role'] == 'side']
    main = [v for v in vehicle_rows if v['role'] == 'main']
    side_crossed = [v['cumulative_stopped_s'] for v in side if v['crossing_s'] is not None]
    side_all = [v['cumulative_stopped_s'] for v in side]
    completed_in_window = sum(1 for v in vehicle_rows
                              if v['arrival_s'] is not None and v['arrival_s'] < window_s)
    completed_total = sum(1 for v in vehicle_rows if v['arrival_s'] is not None)
    queues = [r['true_queue'] for r in queue_rows]
    return {
        'side_count': len(side),
        'side_crossed_count': len(side_crossed),
        'side_unfinished_count': len(side) - len(side_crossed),
        'side_p95_crossed_s': p95(side_crossed),
        'side_p95_lower_bound_s': p95(side_all),
        'side_max_wait_s': max(side_all) if side_all else None,
        'main_count': len(main),
        'main_mean_wait_s': mean([v['cumulative_stopped_s'] for v in main]),
        'completed_in_window': completed_in_window,
        'throughput_vph': throughput_vph(completed_in_window, window_s),
        'completed_total': completed_total,
        'unfinished_trips': len(vehicle_rows) - completed_total,
        'mean_queue_per_approach': mean(queues),
        'sim_end_s': end_s,
    }
