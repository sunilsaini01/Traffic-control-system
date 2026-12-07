"""Week 1 Day 4: connect to SUMO via TraCI and print real junction/lane/phase IDs."""
from pathlib import Path
import shutil
import traci

ROOT = Path(__file__).resolve().parents[1]
net = ROOT / 'networks/single/single-intersection.net.xml'
route = ROOT / 'networks/single/single-intersection-vhvh.rou.xml'
exe = shutil.which('sumo')
if not exe:
    raise RuntimeError('SUMO is not on PATH')

traci.start([exe, '-n', str(net), '-r', str(route), '--seed', '42',
             '--step-length', '1', '--no-step-log', 'true'])
try:
    tls_ids = traci.trafficlight.getIDList()
    print('Traffic lights:', tls_ids)
    assert tls_ids, 'No traffic light found'
    for tls in tls_ids:
        lanes = sorted(set(traci.trafficlight.getControlledLanes(tls)))
        print('Signal:', tls, 'Controlled lanes:', lanes)
        print('Controlled links:', traci.trafficlight.getControlledLinks(tls))
        for logic in traci.trafficlight.getAllProgramLogics(tls):
            print('Program:', logic.programID, 'type:', logic.type)
            for idx, phase in enumerate(logic.phases):
                print(' ', idx, phase.duration, phase.state)
    for _ in range(120):
        traci.simulationStep()
        t = traci.simulation.getTime()
        if int(t) % 10 == 0:
            print('Time:', t, 'Vehicles:', len(traci.vehicle.getIDList()),
                  'Arrived:', traci.simulation.getArrivedNumber(),
                  'Phase:', traci.trafficlight.getPhase(tls_ids[0]))
finally:
    traci.close()
