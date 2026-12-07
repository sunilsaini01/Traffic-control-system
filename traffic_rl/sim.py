"""TraCI session: owns SUMO start / step / close and the 1-second clock."""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import traci


def find_sumo_binary(gui: bool = False) -> str:
    name = 'sumo-gui' if gui else 'sumo'
    exe = shutil.which(name)
    if exe is None and os.environ.get('SUMO_HOME'):
        candidate = Path(os.environ['SUMO_HOME']) / 'bin' / f'{name}.exe'
        if candidate.exists():
            exe = str(candidate)
    if exe is None:
        raise RuntimeError(f'{name} not found. Set SUMO_HOME or add SUMO bin to PATH.')
    return exe


class SumoSession:
    """Start SUMO, step it one second at a time and always close it.

    Use as a context manager so SUMO is closed even if the code crashes:

        with SumoSession(net, route, seed=42) as sim:
            while sim.time < 600:
                sim.step()
    """

    def __init__(self, net_file, route_file, seed: int, gui: bool = False,
                 step_length: float = 1.0, extra_args: list[str] | None = None):
        self.net_file = str(net_file)
        self.route_file = str(route_file)
        self.seed = int(seed)
        self.gui = gui
        self.step_length = step_length
        self.extra_args = extra_args or []
        self.label = f'sim_{uuid.uuid4().hex[:8]}'
        self.conn = None

    def start(self):
        cmd = [find_sumo_binary(self.gui),
               '-n', self.net_file, '-r', self.route_file,
               '--seed', str(self.seed),
               '--step-length', str(self.step_length),
               '--no-step-log', 'true',
               *self.extra_args]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)
        return self

    @property
    def time(self) -> int:
        return int(round(self.conn.simulation.getTime()))

    def step(self) -> int:
        self.conn.simulationStep()
        return self.time

    def sumo_version(self) -> str:
        return str(self.conn.getVersion()[1])

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()
        return False
