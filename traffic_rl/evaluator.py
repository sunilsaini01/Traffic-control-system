"""Private evaluator: sees the TRUE traffic (queues, waits, crossings).

Nothing in here may ever be given to a controller as an observation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import traci
import traci.constants as tc

STOP_SPEED = 0.1  # m/s, below this a vehicle counts as stopped


@dataclass
class VehicleRecord:
    vehicle_id: str
    requested_depart_s: int | None = None
    actual_depart_s: int | None = None
    approach: str | None = None
    role: str | None = None
    approach_entry_s: int | None = None
    crossing_s: int | None = None
    arrival_s: int | None = None
    cumulative_stopped_s: float = 0.0


class Evaluator:
    def __init__(self, conn, approaches: dict[str, str], tls_id: str, step_s: float = 1.0,
                 requested_departs: dict[str, int] | None = None):
        self.conn = conn
        self.approaches = approaches          # edge -> 'main' / 'side'
        self.tls_id = tls_id
        self.step_s = step_s
        self.requested = requested_departs or {}
        self.vehicles: dict[str, VehicleRecord] = {}
        self.queue_rows: list[dict] = []
        self.phase_rows: list[dict] = []
        self.teleports = 0

    def _update_vehicle(self, rec: VehicleRecord, road: str, speed: float, t: int):
        if road in self.approaches:
            if rec.approach is None:
                rec.approach, rec.role, rec.approach_entry_s = road, self.approaches[road], t
            if speed < STOP_SPEED:
                rec.cumulative_stopped_s += self.step_s
        elif rec.approach is not None and rec.crossing_s is None:
            # left the incoming edge -> it crossed the stop line
            rec.crossing_s = t

    def record_step(self, t: int, requested_phase: int | None = None):
        """Call once after every simulationStep()."""
        c = self.conn
        for vid in c.simulation.getDepartedIDList():
            rec = self.vehicles.setdefault(vid, VehicleRecord(vid))
            rec.requested_depart_s = self.requested.get(vid)
            rec.actual_depart_s = t
            c.vehicle.subscribe(vid, [tc.VAR_ROAD_ID, tc.VAR_SPEED])
            self._update_vehicle(rec, c.vehicle.getRoadID(vid), c.vehicle.getSpeed(vid), t)

        for vid, data in c.vehicle.getAllSubscriptionResults().items():
            rec = self.vehicles.get(vid)
            if rec is None or rec.actual_depart_s == t:
                continue  # just departed, already updated above
            self._update_vehicle(rec, data[tc.VAR_ROAD_ID], data[tc.VAR_SPEED], t)

        for vid in c.simulation.getArrivedIDList():
            if vid in self.vehicles:
                self.vehicles[vid].arrival_s = t

        self.teleports += c.simulation.getStartingTeleportNumber()
        try:
            backlog = len(c.simulation.getPendingVehicles())
        except traci.TraCIException:  # pragma: no cover
            backlog = -1

        for edge, role in self.approaches.items():
            self.queue_rows.append({
                't': t, 'approach_id': edge, 'role': role,
                'true_queue': c.edge.getLastStepHaltingNumber(edge),
                'vehicles_on_approach': c.edge.getLastStepVehicleNumber(edge),
                'insertion_backlog': backlog,
            })
        self.phase_rows.append({
            't': t,
            'requested_phase': requested_phase,
            'displayed_phase': c.trafficlight.getPhase(self.tls_id),
            'signal_state': c.trafficlight.getRedYellowGreenState(self.tls_id),
        })

    def vehicle_rows(self) -> list[dict]:
        return [asdict(v) for v in sorted(self.vehicles.values(), key=lambda r: r.vehicle_id)]

