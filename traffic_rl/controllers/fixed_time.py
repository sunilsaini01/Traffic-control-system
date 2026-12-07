"""Fixed-time controller (baseline B0).

Repeats a pre-set phase schedule. It uses ONLY the clock, never detector data.
We set every phase ourselves and give SUMO a huge phase duration so SUMO's
own program can never advance the phase by accident.
"""
from __future__ import annotations

HOLD = 100000.0  # seconds; stops SUMO from auto-advancing


class FixedTimeController:
    name = 'fixed_time'

    def __init__(self, schedule: list[list[int]]):
        if not schedule:
            raise ValueError('empty schedule')
        self.schedule = [(int(p), int(d)) for p, d in schedule]
        if any(d <= 0 for _, d in self.schedule):
            raise ValueError('durations must be positive')
        self.cycle_s = sum(d for _, d in self.schedule)
        self._current = None

    def phase_at(self, t: int) -> int:
        pos = int(t) % self.cycle_s
        for phase, dur in self.schedule:
            if pos < dur:
                return phase
            pos -= dur
        raise AssertionError('unreachable')

    def reset(self):
        self._current = None

    def apply(self, conn, tls_id: str, t: int) -> int:
        """Call BEFORE simulationStep(). Returns the requested phase."""
        desired = self.phase_at(t)
        if desired != self._current:
            conn.trafficlight.setPhase(tls_id, desired)
            conn.trafficlight.setPhaseDuration(tls_id, HOLD)
            self._current = desired
        return desired
