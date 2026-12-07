# Capstone Implementation Roadmap — From Scratch with SUMO

**Project:** Fair Traffic Signal Control During Temporary Sensor Outages Using Graph-Based Reinforcement Learning  
**Student:** Sunil Kumar (MSA25001) | M.Sc. AI & ML, IIIT Lucknow  
**Supervisor:** Dr. Saurabh Shukla  
**Status:** Implementation plan; no training or experiments have been completed or claimed in this roadmap.

This is the working guide for building the project on Windows, starting with a single traffic junction and ending with a reproducible two-junction graph reinforcement learning experiment. Tick a checkpoint only after running it successfully. The research design comes from the provided master prompt and proposal; the folder names, initial settings and engineering choices below are recommended starting points, not measured or approved final settings.

---

## 1. What we are building

A busy main road and a quieter side road share a traffic signal. At simulation second 300, the side-road sensor stops sending reports. At second 480, reports resume. Vehicles still move in SUMO throughout the outage.

- **Case A:** The sensor last reported zero vehicles; five vehicles arrive during the outage. A controller relying on cached zero may overlook them.
- **Case B:** The sensor last reported zero vehicles; nobody arrives. An unnecessary green may delay main-road traffic.
- Also test a nonzero last reading, longer outages and recovery.

The proposed controller uses the last reported traffic readings, report freshness, age of the last reading and elapsed red time. A graph neural network (GNN) shares delivered observations between connected intersections. PPO learns signal phase decisions. The model cannot know whether the side road is actually empty during the outage; it must act under uncertainty.

**Research question:** Can the proposed controller reduce extreme side-road waiting during temporary detector silence while preserving traffic throughput, and when does a tuned timer work equally well or better?

**Proposed success criterion:** Side-road P95 waiting time lower than the tuned timer, with at least 95% of the timer's throughput on matched outage scenarios. This is a target to confirm with the supervisor before testing, not a guarantee.

### Build order (do not skip)

```mermaid
flowchart TD
 A[Install SUMO and Python] --> B[Run single intersection]
 B --> C[Read vehicle and signal data with TraCI]
 C --> D[Create reproducible traffic demand]
 D --> E[Build sensor cache and outage tests]
 E --> F[Fixed-time and queue-timer baselines]
 F --> G[Single-junction PPO]
 G --> H[Two connected junctions]
 H --> I[Matched graph PPO and freshness-aware graph PPO]
 I --> J[Held-out evaluation and ablation]
 J --> K[Charts, demo, report and GitHub repository]
```

## 2. Technology stack

| Tool | Role |
|---|---|
| Eclipse SUMO / SUMO-GUI | Simulate vehicles, roads and traffic signals; view the simulation |
| TraCI | Python interface to advance simulation, read traffic and control signals |
| SUMO-RL | Reference implementation and Gymnasium traffic signal environment for initial PPO experiments |
| Python 3.11 | Recommended initial Python version (verify compatibility with installed packages) |
| Gymnasium | Standard reset/step interface between RL and simulator |
| Stable-Baselines3 (SB3) | PPO implementation; avoid writing PPO from scratch before a working baseline |
| PyTorch | Custom lightweight graph neural network and policy components |
| NumPy, pandas, matplotlib | Arrays, CSV logs and final plots |
| pytest, Git | Tests and version control |
| NETEDIT | Build and visually check the two-junction network |

CPU training is acceptable for the first experiment. Use SUMO without GUI during training. Do not start with a city-scale network, GPU setup, dashboard, Docker or deployment. Those are optional after the research experiment works.

## 3. Proposed repository layout

Build this incrementally. Do not create empty implementations for every file on Day 1.

```text
fair-traffic-rl/
├── README.md
├── IMPLEMENTATION_ROADMAP.md
├── requirements.in
├── requirements-lock.txt
├── .gitignore
├── configs/
│   ├── single.yaml
│   ├── two_junctions.yaml
│   └── experiments.yaml
├── networks/
│   ├── single/                   # original XMLs, unchanged
│   └── two/                      # NETEDIT source files + compiled XML
├── data/
│   ├── demand/                   # generated route files and arrivals
│   └── outages/                  # recorded outage schedules
├── traffic_rl/
│   ├── __init__.py
│   ├── sim.py                    # TraCI session, simulation clock
│   ├── demand.py                 # generate matched arrivals
│   ├── sensors.py                # cache + fault injection
│   ├── signals.py                # legal phase changes + red clocks
│   ├── observations.py           # policy-visible features only
│   ├── rewards.py                # training rewards
│   ├── env.py                    # custom Gymnasium environment
│   ├── evaluator.py              # hidden ground truth and vehicle cohorts
│   ├── metrics.py                # P95, throughput, delay
│   ├── controllers/
│   │   ├── fixed_time.py
│   │   └── queue_timer.py
│   └── models/
│       └── graph_encoder.py
├── scripts/
│   ├── smoke_traci.py
│   ├── generate_scenarios.py
│   ├── run_baseline.py
│   ├── train_ppo.py
│   ├── train_graph_ppo.py
│   ├── evaluate.py
│   └── plot_results.py
├── tests/
│   ├── test_sensors.py
│   ├── test_signals.py
│   ├── test_no_leakage.py
│   └── test_metrics.py
├── outputs/                      # logs, checkpoints, run manifests
├── figures/
└── docs/                         # notes, report, demo instructions
```

Keep the downloaded SUMO-RL source separately (outside your project or an ignored vendor directory). Preserve its upstream license and source attribution for copied files. Commit source, configurations, small XMLs and tests; ignore virtual environments, bulky output, model binaries and caches. Keep a separate backup of raw experiment outputs.

## 4. Week 1 — Start SUMO and prove the simulation works

### Day 1: Install and verify tools

1. Install Python 3.11 from https://www.python.org/downloads/ and Git from https://git-scm.com/download/win if not already available.
2. Download a stable Windows 64-bit SUMO installer from https://sumo.dlr.de/docs/Downloads.php. Install it using the normal setup. Open a **new PowerShell** after installation.
3. Run the following commands in PowerShell (not in the Python `>>>` shell):

```powershell
py -0p
py -3.11 --version
git --version
$env:SUMO_HOME
Get-Command sumo, sumo-gui, netedit
sumo --version
```

Expected: Python and Git version numbers, the SUMO installation directory, paths to executables and a SUMO version. If the commands fail, find the actual installation folder in File Explorer. Example only (replace with your real path):

```powershell
$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'
Test-Path "$env:SUMO_HOME\bin\sumo.exe"
$env:Path = "$env:SUMO_HOME\bin;$env:Path"
sumo --version
```

If `Test-Path` is False, correct the folder first. The above changes apply only to the current terminal. For future terminals, set `SUMO_HOME` and add its `bin` directory to the user PATH through Windows Environment Variables if the installer did not do so. Avoid overwriting the entire existing PATH.

### Day 2: Create the project and download real network files

Choose an ordinary writable location. Run in PowerShell:

```powershell
Set-Location $HOME
New-Item -ItemType Directory -Path fair-traffic-rl
Set-Location fair-traffic-rl
git init
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install traci sumolib numpy pandas matplotlib pytest pyyaml
& $python -c "import traci, sumolib, pandas; print('Imports OK')"
New-Item -ItemType Directory -Force -Path networks/single, scripts, outputs, tests, traffic_rl, configs, data/demand, data/outages, figures, docs
```

Use the virtual environment Python directly as above, so PowerShell activation restrictions do not block you. In each new PowerShell session, return to the project root and set `$python` again. Alternatively activate with `.\.venv\Scripts\Activate.ps1` if allowed. If pip's TraCI version is incompatible with installed SUMO, install matching TraCI/sumolib releases or use the SUMO installation's bundled tools as documented; verify with the smoke test.

Download the upstream source outside the project and record its commit:

```powershell
git clone https://github.com/LucasAlegre/sumo-rl.git ../sumo-rl-upstream
git -C ../sumo-rl-upstream rev-parse HEAD
$netdir = '../sumo-rl-upstream/sumo_rl/nets/2way-single-intersection'
Copy-Item "$netdir/single-intersection.net.xml" networks/single/
Copy-Item "$netdir/single-intersection-vhvh.rou.xml" networks/single/
Get-Content networks/single/single-intersection.net.xml -TotalCount 5
Get-Content networks/single/single-intersection-vhvh.rou.xml -TotalCount 5
```

These are XMLs, not CSVs or GitHub HTML pages. Save the upstream commit SHA and copy relevant license notices in `docs/`. The network file stores lanes and signal phases; the route file describes traffic. Keep the originals unchanged.

### Day 3: Open the first traffic simulation

From the project root:

```powershell
sumo-gui -n networks/single/single-intersection.net.xml -r networks/single/single-intersection-vhvh.rou.xml
```

Press the Play/Run button in SUMO-GUI. Zoom into the junction. You should see a crossroad, moving cars and signals changing. Use the delay slider to slow playback. Identify the roads visually; do not assume lane IDs yet.

Then close the GUI and run headless with a fixed seed:

```powershell
sumo -n networks/single/single-intersection.net.xml -r networks/single/single-intersection-vhvh.rou.xml --seed 42 --end 600 --tripinfo-output outputs/starter_tripinfo.xml --tripinfo-output.write-unfinished true
Get-Item outputs/starter_tripinfo.xml
```

Expected: SUMO finishes and writes trip information. This run uses the original signal plan; inspect its type before describing it as fixed-time. The `--end 600` run is just a smoke test and may have unfinished trips. Do not use it as a final result.

### Day 4: Read SUMO with Python (first real code)

Create `scripts/smoke_traci.py` in VS Code or another editor. Run from the project root.

```python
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
             '--step-length', '1'])
try:
    tls_ids = traci.trafficlight.getIDList()
    print('Traffic lights:', tls_ids)
    assert tls_ids, 'No traffic light found'
    for tls in tls_ids:
        lanes = sorted(set(traci.trafficlight.getControlledLanes(tls)))
        print('Signal:', tls, 'Controlled lanes:', lanes)
        print('Controlled links:', traci.trafficlight.getControlledLinks(tls))
        for logic in traci.trafficlight.getAllProgramLogics(tls):
            print('Program:', logic.programID)
            for idx, phase in enumerate(logic.phases):
                print(idx, phase.duration, phase.state)
    for _ in range(120):
        traci.simulationStep()
        t = traci.simulation.getTime()
        if int(t) % 10 == 0:
            print('Time:', t, 'Vehicles:', len(traci.vehicle.getIDList()),
                  'Arrived:', traci.simulation.getArrivedNumber(),
                  'Phase:', traci.trafficlight.getPhase(tls_ids[0]))
finally:
    traci.close()
```

```powershell
& $python scripts/smoke_traci.py
```

Expected: actual junction ID(s), controlled lane IDs, phase indices and vehicle counts. Values will differ by network/version; do not copy invented IDs. Store the output in `docs/network_inventory.txt`. Use controlled links and NETEDIT to map lanes to the main and side approaches and permitted green phases. Deduplicate lanes returned by TraCI.

### Days 5–7: Logging and demand generation

- In `sim.py`, own the TraCI lifecycle (`start`, `simulationStep`, `close`) and 1-second simulation clock; ensure `close()` runs on error.
- In `evaluator.py`, write a true-queue log by lane/approach, actual phase, completed trips, and per-vehicle stopped time. Use lane halting counts for queues, and track vehicle speeds below 0.1 m/s for stopped seconds on the incoming approach.
- Build `demand.py`: read valid route IDs/edges from original XML, generate explicit vehicles with fixed departure times and routes using a seeded generator; sort by departure time; preserve valid vehicle types. Record requested departure, actual departure and any vehicles waiting for insertion. Avoid new randomness inside controller-specific runs.
- Create a traffic manifest for each demand seed and keep the generated XML unchanged across controllers. Use a separate traffic seed from training and outage seeds.
- Suggested first controlled demand: main road busy, side road quieter; adjust arrival rates after seeing capacity. Initial trial rates could be 450 veh/h per main incoming direction and 90 veh/h per side direction; these are engineering starting values, not real Lucknow traffic measurements. Include a deterministic test with five side-road arrivals during the outage and another with zero.
- Use an explicitly fixed legal phase schedule (no actuated timing) for the first baseline. Record its actual phase trace.

**Week 1 gate**

- [ ] GUI opens and cars move.
- [ ] Python connects to SUMO and prints real IDs and phases.
- [ ] Main/side approach mapping and legal phase transitions documented.
- [ ] A headless run finishes and exports CSV/XML.
- [ ] Replaying the same route file, signal schedule and SUMO seed produces matching logs (within stated numerical tolerance).
- [ ] Git commit: `milestone-1-sumo-simulation` (tag or commit message).

## 5. Week 2 — Simulate a detector outage, then implement non-RL baselines

### Step 1: Design the sensor message layer

Do not stop vehicles, delete a lane, change SUMO traffic or set the true queue to zero. A sensor fault means **messages are not delivered**. Start with a healthy report at time zero (or first valid measurement) and deliver reports on the 1-second reporting schedule. Controller decision interval is 5 seconds; use fixed consistent ordering at each boundary.

```mermaid
flowchart LR
 S[SUMO true traffic] --> R[Raw detector sample]
 R --> F[Outage gate]
 F --> C[Delivered sensor cache]
 C --> O[Observation builder]
 O --> P[Controller]
 P --> L[Safe phase manager]
 L --> S
 S --> E[Private evaluator and reward calculator]
 E -. scalar training reward only .-> P
```

Keep evaluator and controller data separate, including messages to adjacent junctions. The training algorithm may receive a scalar true-state reward; the deployed policy never receives hidden queues/waits or future outage schedules.

In `sensors.py`, implement a cache per approach, storing a dictionary of delivered traffic features, last report timestamp and whether the most recent scheduled report arrived. Define half-open outage intervals `[start, end)` in simulation seconds.

Illustrative core logic (expand into a tested class):

```python
from dataclasses import dataclass, field

@dataclass
class SensorCache:
    values: dict = field(default_factory=dict)
    last_report: int | None = None
    fresh: bool = False

    def receive(self, t, sample, deliver):
        self.fresh = bool(deliver)
        if deliver:
            self.values = dict(sample)
            self.last_report = t

    def age(self, t):
        if self.last_report is None:
            raise ValueError('Initialize cache with a valid report first')
        return t - self.last_report
```

The outage gate decides `deliver = not (300 <= t < 480)` for the affected approach in the first test. Pass only copied cache values onward. A frozen sample includes every failed-detector-derived feature (queue, flow, density, vehicle counts if used), not just one field. Update healthy approaches normally. Freshness means the latest scheduled report was received; if later using a slower reporting period, update it only on scheduled reports and define semantics in the config.

| Time (s) | True queue (example) | Delivered queue | Age (s) | Fresh |
|---:|---:|---:|---:|---:|
| 299 | 0 | 0 | 0 | 1 |
| 300 | 0 | 0 | 1 | 0 |
| 350 | 3 | 0 | 51 | 0 |
| 479 | 5 | 0 | 180 | 0 |
| 480 | 5 | 5 | 0 | 1 |

These are synthetic example values, not simulation results. Keep timestamps in seconds and measure age from the actual last successful report.

### Step 2: Build the safe phase manager

In `signals.py`, map each allowable green to the matching legal yellow/all-red transitions from the actual network. Never switch conflicting greens directly. Implement a finite-state machine (green → yellow → clearance if required → green). Use the same minimum green and transition durations for every controller. Starting suggestions: 10 s minimum green, 3 s yellow, 2 s all-red only if the chosen network supports that clearance plan; document and validate phase states first. For the main experiment use one-second internal steps and five-second policy decisions. If a transition is underway, keep it intact; do not restart it on every decision. Log requested and displayed phases. For every approach, red duration is zero when served by green; otherwise count seconds since losing green (initialize consistently). Define whether permissive green `g` counts as service based on mapped movements; use the same definition everywhere.

For fixed time, use a predeclared cycle with the same green phase IDs and transitions; fixed-time decisions must not depend on detector or evaluator data. Use an explicit schedule or static program; avoid accidental automatic phase advances when TraCI is controlling timing. Verify each signal display every step.

### Step 3: Build the timer baseline

In `controllers/queue_timer.py`:

1. Normal: at a legal decision point, select the allowed green serving the largest delivered queue (sum lanes without double counting). Deterministic tie-breaking: retain current green if eligible, otherwise smallest stable phase index.
2. During a known outage (identified by missing scheduled report), if affected approach red time exceeds threshold, request the next eligible green serving it.
3. Apply legal minimum green and transition rules. Threshold is a request condition, not a guaranteed maximum actual red time.
4. Tune threshold on validation scenarios only; suggested candidate limits 30, 45, 60, 90, 120 seconds. Predeclare selection: minimize validation side-road P95 subject to throughput retention >=95% relative to fixed-time if feasible; if not, choose and document a Pareto compromise before final testing. Do not tune on test data.
5. Also run fixed-time as a sanity baseline. A healthy and outage fixed-time run with identical inputs must show identical displayed phase traces and true traffic trajectories.

### Step 4: Tests before RL

| Test | Expected result |
|---|---|
| Healthy zero vs stale zero | Same queue number, different age/freshness |
| Stale nonzero | Last delivered value retained |
| Start/end boundary | No update at 300; update at 480 |
| Empty side road | No phantom vehicles or fabricated waiting |
| Recovery | Fresh report and age reset immediately |
| Hidden queue modified while delivery blocked | Policy observation unchanged, including neighbour copies |
| Fixed-time paired run | Identical phase trace with/without message loss |
| Signal transitions | No conflicting greens; minimum durations respected |
| Timer override | Requests affected green when eligible after limit |

Write unit tests in `tests/`; use pytest from the root:

```powershell
& $python -m pytest -q
```

**Week 2 gate:** All sensor tests pass; paired fixed-time traces match; timer run is reproducible; plot true queue vs delivered queue, shaded outage interval and actual signal phase for both arrival cases. Only then train PPO.

## 6. Week 3 — Train a single-junction PPO agent

### Day 1: Understand and verify the RL tools

Install the learning packages in the same virtual environment. Run from your project root:

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install sumo-rl stable-baselines3 tensorboard
& $python -m pip check
& $python -c "import sumo_rl, gymnasium, stable_baselines3, torch; print('RL imports OK'); print(torch.__version__)"
& $python -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt
```

PyTorch is a dependency of SB3. If a specific wheel is needed, use https://pytorch.org/get-started/locally/ and choose Windows, pip and CPU for the initial experiment. Do not mix incompatible versions; record `sumo --version`, Python version and the tested package lock. Inspect upstream `sumo_rl/environment/observations.py`, `traffic_signal.py` and `env.py` before modifying any behaviour. The upstream DQN example is useful for paths and initialization, but our algorithm is PPO.

First create `scripts/smoke_sumo_rl.py` to confirm the ordinary, healthy environment works (this is not an outage experiment):

```python
from sumo_rl import SumoEnvironment
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

env = SumoEnvironment(
    net_file='networks/single/single-intersection.net.xml',
    route_file='networks/single/single-intersection-vhvh.rou.xml',
    single_agent=True, use_gui=False, num_seconds=600,
    delta_time=5, yellow_time=3, min_green=10,
)
try:
    check_env(env, warn=True)
    model = PPO('MlpPolicy', env, n_steps=128, batch_size=64,
                seed=42, device='cpu', verbose=1)
    model.learn(total_timesteps=256)
    model.save('outputs/smoke_ppo')
finally:
    env.close()
```

```powershell
& $python scripts/smoke_sumo_rl.py
```

Expected: environment check succeeds, PPO prints rollout/training statistics and `outputs/smoke_ppo.zip` exists. A 256-step run is a software test, not a trained research model. If the installed API differs, inspect `inspect.signature(SumoEnvironment)` and the installed docs before editing. SUMO-RL's default observation and reward are not our proposed research observation or reward.

### Days 2–3: Implement the shared experimental Gymnasium environment

Use SUMO-RL as the verified reference and initial learning environment. For matched experiments, implement `traffic_rl/env.py` around your Week 2 shared TraCI simulation, cache and phase manager (or extend SUMO-RL if you can enforce the identical semantics). The roadmap chooses a thin custom Gymnasium adapter because it allows all controllers to use exactly the same timing, logs, outage layer and reward. It still runs actual SUMO, not a fabricated simulator. Do not mix a built-in SUMO-RL default controller with your custom experimental loop without verifying equivalence.

Required interface:

- `reset(seed=None, options=None)` calls `super().reset(seed=seed)`, loads the selected scenario, resets all caches, clocks and per-vehicle wait counters, initializes valid reports and returns `(obs, info)`.
- `step(action)` validates an allowed green-phase index, requests it through the shared phase manager, advances five 1-second steps (or stops at the declared horizon), updates sensor cache/clocks and private evaluator, calculates interval reward, and returns `(obs, reward, terminated, truncated, info)`.
- Use `gymnasium.spaces.Discrete(K)` for one intersection with K legal green choices. Requests during transitions/minimum green are handled consistently by the phase manager (hold until eligible or reject with documented semantics). Log both request and displayed phase.
- Use a fixed-shape `spaces.Box` observation with `np.float32` values. Encode phases as one-hot; normalize queue/age/red features with fixed positive scales determined from training/configuration. Include the same observation shape at reset and step. Avoid clipping away long waits without documenting it.
- Fixed-time and queue-timer controllers use the same internal simulator and evaluator (they do not need to run through SB3).
- Use a fixed demand and recovery horizon for comparisons. Time-limit endings are truncations unless an actual task terminal state is defined. Do not end an evaluation early when all vehicles disappear if future scheduled demand remains.
- Keep hidden evaluator arrays out of the policy's observation and agent-facing `info`; store them separately. Training reward is the only intended true-state feedback. No online learning on held-out evaluation scenarios.

### Days 4–5: RL formulation and reward implementation

The full traffic state is hidden during sensor loss, so the policy operates on a partial observation, not a fully observed Markov state. Define the observation for junction i at time t:

```math
o_{i,t} = [\hat q_{i,t},\; p_{i,t},\; f_{i,t},\; a_{i,t},\; d_{i,t}]
```

- `q_hat`: last successfully delivered queue(s) per incoming approach (and optionally other cached traffic features, consistently across models).
- `p`: currently displayed signal phase (including transition states as appropriate).
- `f`: report-arrival flag for each approach.
- `a`: reading age = current simulation time minus last delivered report timestamp.
- `d`: seconds since that approach last lost green; zero when currently green.

The action is an index of a legal green phase. Safety is enforced by the phase manager, not learned from reward penalties.

Define `delta = 5 s` as policy decision interval and `dt = 1 s` as simulator step. For each internal step, count stopped vehicles on monitored network approaches (unique vehicle IDs across lanes). The primary delay cost is stopped vehicle-seconds:

```math
D_t = \sum_{k\in I_t}\sum_{v\in V_k} \mathbf{1}[u_{v,k}<0.1]\,\Delta t
```

Maintain cumulative stopped seconds `W_v` on the designated side approach (not simply SUMO's consecutive waiting-time field, which can reset). The optional fairness penalty counts **additional** stopped seconds while accumulated side-approach wait exceeds 90 s:

```math
F_t = \sum_{k\in I_t}\sum_{v\in S_k}\mathbf{1}[u_{v,k}<0.1]\,\mathbf{1}[W_{v,k}>90]\,\Delta t
```

```math
r_t = -(D_t+\lambda F_t)
```

`I_t` is the interval's simulator steps; `V_k` is the monitored active-vehicle set; `S_k` is the side-road subset; `u` is speed in m/s. Define threshold crossing consistently at the end of each 1-second increment. Do not repeatedly charge a previously accumulated wait in every interval. For the main observation comparison use the same reward on all learning models; begin with lambda = 0, then choose a nonzero lambda on validation if budget permits. Suggested candidates: 0, 0.5, 1, 2. Compare matched models with/without it separately.

### PPO algorithm (how the agent learns)

1. Actor predicts probabilities of permitted green-phase requests from observation `o`.
2. Critic estimates value `V(o)` (expected future discounted reward).
3. Collect rollouts in SUMO, recording observations, requested actions, reward, termination/truncation and old log probabilities.
4. Compute temporal difference errors and generalized advantage estimation (GAE). Bootstrap appropriately at time-limit truncations, not genuine terminal states.

```math
\delta_t=r_t+\gamma V(o_{t+1})-V(o_t)
```

```math
\hat A_t=\sum_{l\ge0}(\gamma\lambda_{GAE})^l\delta_{t+l}
```

5. PPO compares current action probability with the probability used when collecting rollout:

```math
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{\theta_{old}}(a_t\mid o_t)}
```

```math
L^{CLIP}=\mathbb{E}_t[\min(\rho_t\hat A_t,\;\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)]
```

6. Minimize `-L_clip + c_v * value_loss - c_e * entropy`, save checkpoints and select using validation only. SB3 implements these steps. Here `lambda_GAE` is unrelated to the fairness-penalty weight.

### Days 6–7: Train and validate the local agent

| PPO parameter | Initial trial value |
|---|---:|
| Learning rate | 0.0003 |
| Discount gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip epsilon | 0.2 |
| Rollout length | 512 decisions |
| Batch size | 64 |
| Epochs per update | 10 |
| Actor/critic hidden layers | 64, 64 |
| Entropy coefficient | 0.01 |
| Device | CPU |
| Initial smoke budget | 1,024 decisions |
| Pilot training budget | 50,000 decisions per seed |

These are trial values, not tuned or measured settings. 50,000 decisions at 5 seconds is 250,000 simulated seconds, not wall-clock runtime. Benchmark headless performance before selecting the final budget. Train on a mixture of healthy/outage scenarios; never reuse the final test schedules for tuning. Use a validation callback or separate evaluation script with fixed held-out validation schedules, saved checkpoints, and no exploratory updates during validation. Match the budget for any scientific comparison.

Planned command-line interface (implement the script and arguments first; not runnable yet):

```powershell
& $python scripts/train_ppo.py --config configs/single.yaml --seed 11 --timesteps 50000
& $python scripts/evaluate.py --config configs/experiments.yaml --controller local_ppo --split validation
```

**Week 3 gate:** `check_env` passes for custom environment, reset/step shapes are stable, interval reward is tested on a hand-calculated example, PPO saves/reloads a checkpoint, a deterministic validation episode runs without crashes, and comparisons with fixed-time/timer use identical traffic. Do not claim improvement until measured.

## 7. Week 4 — Connect two junctions and build graph PPO

### Step 1: Build the network

Open `netedit` in PowerShell. Create two connected four-way intersections with a main corridor linking them and separate side-road approaches. Start with matching legal green choices, similar lane counts and straightforward routes. Use actual traffic-light links and signal phases; check turn connections, internal edges and conflicts. Save the editable NETEDIT inputs and `networks/two/two_junctions.net.xml` (or generate with `netconvert` from documented plain XML files). Create explicit route demand including main-corridor and side-road vehicles. Replay the network in SUMO-GUI before coding graph RL.

Do not copy an intersection XML twice by string replacement; that can create invalid links. Document coordinates, junction IDs, controlled lanes, green phases and the graph adjacency. Use the same two-junction network for every main baseline.

```mermaid
flowchart LR
 M1[Main road] --> J1((Junction 1)) --> J2((Junction 2)) --> M2[Main road]
 S1[Side road 1] --> J1
 S2[Side road 2] --> J2
 J1 <-->|Delivered feature messages only| J2
```

### Step 2: Select the main graph implementation

The base paper uses graph-aware multi-agent PPO. For this capstone, implement a **simplified, paper-inspired graph PPO** first using a small PyTorch GNN and centralized SB3 PPO with a joint `MultiDiscrete([K1, K2])` action (one allowed green request per junction). A custom feature extractor handles graph aggregation, then the actor/critic consume embeddings. This is a centralized joint policy, not an exact reproduction of independent PPO agents in the paper. Document this difference explicitly. If your supervisor requires fully decentralized MARL, extend to shared per-node actor plus centralized critic (MAPPO-style) as a separate experiment after the core comparison is stable; do not silently call the first model an exact GAM-PPO reproduction.

Suggested observation tensor `X` has shape `[2, F]` for the two nodes, each with stable ordered per-approach features. A bidirectional adjacency connects the junctions; use normalized neighbour aggregation without self-loops in the neighbour term and a separate self term. Maintain the exact same graph, actor/critic architecture, training budget, rewards and scenario draws for the baseline and proposed variants.

```math
h_i^{(l+1)}=\operatorname{ReLU}\left(W_s h_i^{(l)}+W_n\frac{1}{|\mathcal N(i)|}\sum_{j\in\mathcal N(i)}h_j^{(l)}+b\right)
```

Initial implementation can use `nn.Linear` and fixed adjacency matrix multiplication; PyTorch Geometric is optional. For the two connected nodes, the adjacency is `[[0,1],[1,0]]`. A first PyTorch layer:

```python
import torch
from torch import nn

class GraphLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)
        adjacency = torch.tensor([[0., 1.], [1., 0.]])
        self.register_buffer('adj', adjacency)

    def forward(self, x):
        # x: [batch, 2, in_dim]
        degree = self.adj.sum(-1, keepdim=True).clamp_min(1.)
        neighbor = torch.matmul(self.adj / degree, x)
        return torch.relu(self.self_linear(x) + self.neighbor_linear(neighbor))
```

Extend this to an SB3 `BaseFeaturesExtractor`: reshape the batch to `[B,2,F]`, apply one or two graph layers (e.g. hidden width 32), flatten node embeddings in a fixed order, and return `[B,64]` if using 32 final features per node. Set `features_dim` correctly. Use `PPO('MlpPolicy', ...)` with a custom `features_extractor_class` and the joint `MultiDiscrete` action space. Test shape, finite gradients, neighbour sensitivity, checkpoint reload and legal actions. For fully decentralized execution, a shared node actor must use only its own delivered node/neighbour observations; the centralized variant above is not that design.

### Step 3: Build matched research variants

| ID | Controller | Observation available |
|---|---|---|
| B0 | Fixed-time | Clock and signal schedule only |
| B1 | Queue + tuned red-time timer | Cached queues, report status, red clock |
| B2 | Paper-inspired graph PPO | Cached queues and current phases; no freshness/red clocks |
| A1 | Graph PPO + red clock | B2 plus per-approach red duration |
| P1 | Proposed graph PPO | A1 plus fresh-report flag and age |
| Optional | P1 with fairness reward | Same P1 inputs; added wait-threshold penalty, compared to matched reward variants |

To keep the input dimensions and parameter counts identical across B2/A1/P1, use a common feature layout and replace unavailable feature slots with constant zeros in B2/A1; do not expose an alternative clock or hidden traffic feature. Use the same phase definition, scaling and policy architecture. The current phase can reveal some timing information, but do not additionally supply elapsed phase duration to B2. Do not pass outage start/end, scenario name or future arrival schedules as observation features.

Ablations (controlled comparisons): B2 vs A1 measures the effect of red duration; A1 vs P1 measures the extra benefit of report freshness and age. P1 vs B1 tests whether learning adds value over a tuned practical rule. An optional no-GNN model with matched inputs helps measure graph aggregation itself, but two junctions alone do not establish scalability.

**Week 4 gate:** GUI shows both connected junctions; both agents' phase requests execute legally; graph forward/backward tests pass; outage at J1 cannot leak true detector data into J2; all B2/A1/P1 models train and reload on the same configuration and budget.

## 8. Week 5 — Run fair, reproducible experiments

### 8.1 Scenario design and splits

Generate explicit route XML and an outage JSON/CSV per scenario. Keep scenario manifests independent from model random seeds.

| Traffic scenario | Healthy | 60 s outage | 180 s outage | 300 s outage |
|---|---|---|---|---|
| Empty affected side road during window | Yes | Yes | Yes | Yes |
| Steady side arrivals + busy main | Yes | Yes | Yes | Yes |
| Burst immediately after last valid report | Yes | Yes | Yes | Yes |

Include a dedicated stale-nonzero test and test outage at each junction in the two-junction network (balance location across seeds, or explicitly cross locations if resources allow). Healthy scenarios use the equivalent analysis window even though no reports are lost. Initial plan: start outage at t=300, with a 900 s demand window and 300 s recovery period; revise pilot horizon to ensure reasonable coverage and freeze before test. Include varied onset times in train/validation/test schedules; do not expose planned times to the controller. Outages must end before recovery cutoff. Always retain equal time horizons across matched controllers.

Example independent seed ranges (project conventions, not existing data):

- Training scenarios: traffic/outage seeds 1000–1099; sample multiple scenarios and generate more if needed.
- Validation scenarios: 2000–2019; tune timer, reward and PPO settings here only.
- Final test: 3000–3009 per scenario, plus separate outage schedule identifiers. Keep final schedules held out until configuration frozen.
- Independent training model seeds: 11, 22, 33.

With 12 scenario cells and 10 test schedules each, there are 120 matched test scenarios. B0/B1 require 240 runs total; B2/A1/P1 with 3 separately trained seeds require 1,080 runs total, giving 1,320 core evaluation runs before optional extras. If the laptop cannot handle this budget, prioritize one model seed + three held-out schedules per cell for a pilot (36 scenarios, 180 runs across 5 controllers), label it exploratory, then scale to more seeds if feasible. Record runtime and justify any reduction. Compare each trained seed to the same B0/B1 test run, not repeated copies treated as independent evidence.

### 8.2 Log schema and run manifest

| File | Required fields |
|---|---|
| `manifest.json` | run_id, controller, split, traffic_seed, outage_seed, model_seed, SUMO and Python versions, code commit, config hash, route hash, demand/recovery horizons, model path, wall-clock runtime |
| `outage.csv` | run_id, junction_id, approach_id, start_s, end_s |
| `controller.csv` | run_id, t, junction_id, approach_id, cached_queue, last_report_s, fresh, age_s, red_duration_s, requested_phase, displayed_phase |
| `evaluator.csv` | run_id, t, junction_id, approach_id, true_queue, stopped_vehicle_seconds, crossings, completions, insertion backlog |
| `vehicle_waits.csv` | run_id, vehicle_id, target_approach, approach_entry_s, crossing_s, cumulative_stopped_s, cohort_flag, crossed_flag, still_waiting_flag |
| `summary.csv` | run_id, side_cohort_count, side_completed_count, side_unfinished_count, side_p95_completed_s, side_p95_lower_bound_s, main_mean_wait_s, throughput_vph, mean_queue, completed_trips, unfinished_trips, uninserted_count |

Use one folder per run (`outputs/<run_id>/`). Log at identical resolution, unique IDs and consistent units. Avoid overwriting runs. The observation builder reads only `controller`-side data; evaluation code can read both. Store checkpoints separately from CSV and never train from final test logs.

### 8.3 Evaluation metrics and formulas

**Primary metric: side-road P95 stopped waiting time.** Include vehicles already on the affected approach when the outage starts or entering it during the outage window; deduplicate IDs; count stopped seconds on the affected approach through crossing, including pre-outage stopped time for vehicles already present. Define the same cohort window in the healthy paired run. Track actual entry and crossing from lane transitions (including internal junction lanes), not from trip completion alone. Report cohort size, crossed count and unfinished count. Empty cohort → N/A, not zero.

```math
P95=\operatorname{quantile}_{0.95}(W_1,\ldots,W_n)
```

Use a consistent quantile convention (e.g. NumPy `quantile(..., 0.95, method='linear')`). Unfinished cohort members have lower-bound observed waits, not complete waits. Report both crossed-only P95 and a P95 of all observed waits (a lower bound when unfinished vehicles exist); do not claim a true completed-cohort P95 when some are censored. Give equal recovery time; interpret controller rankings with unfinished counts and report pending vehicles explicitly.

**Main-road mean stopped waiting time:** use a defined cohort of main-road approaches over the same demand period, follow through recovery, report completed count and incomplete waits separately. Where a vehicle uses multiple main approaches, define per-approach visit records to avoid ambiguous double-counting.

```math
\bar W_{main}=\frac{1}{N_{main}}\sum_{v=1}^{N_{main}} W_{v,main}
```

**Throughput:** count completed trips during the fixed demand window, not including the extra recovery period in the denominator or numerator. Also report completions during recovery separately. SUMO `getArrivedNumber()` counts completed trips in the current step, so accumulate it over the defined window.

```math
TP=\frac{3600\,N_{completed}}{T_{demand}}\quad\text{vehicles/hour}
```

**Average queue length:** sum unique stopped vehicles across monitored approaches at each sample; divide by number of approach-time samples for mean queue per approach. If reporting network total queue instead, label it explicitly.

```math
AQL=\frac{1}{K\,M}\sum_{k=1}^{K}\sum_{j=1}^{M}q_{j,k}
```

**Throughput retention relative to timer:**

```math
\mathrm{Retention}(\%)=100\frac{TP_{P1}}{TP_{B1}}
```

If timer throughput is zero, retention is undefined; report actual counts. A 95% retention target is not a 95th-percentile waiting-time target.

**P95 reduction relative to timer:**

```math
\mathrm{Reduction}(\%)=100\frac{P95_{B1}-P95_{P1}}{P95_{B1}}
```

If baseline P95 is zero or undefined, use absolute paired differences where meaningful and mark percentage N/A. Report positive reduction as improvement. Also report side-road maximum wait, main-road mean difference, unfinished/blocked insertion counts and total completed trips. Track teleports/collisions and report them; avoid discarding problematic runs silently.

For each scenario, compute paired differences on identical traffic/outage seed. Summarize mean/median and variability across traffic seeds and independent model seeds (e.g. per-seed means and standard deviation; bootstrap paired traffic seeds if enough observations). Do not treat thousands of correlated simulator steps as independent experiments. If only one model seed is feasible, state this limitation.

### 8.4 Expected result table (fill only after real runs)

| Controller | Side P95 (s) | Main mean wait (s) | Trips/hour | Retention (%) | Side unfinished |
|---|---:|---:|---:|---:|---:|
| Fixed-time | TBD | TBD | TBD | TBD | TBD |
| Queue + timer | TBD | TBD | TBD | reference | TBD |
| Graph PPO | TBD | TBD | TBD | TBD | TBD |
| Graph PPO + red clock | TBD | TBD | TBD | TBD | TBD |
| Proposed Graph PPO | TBD | TBD | TBD | TBD | TBD |

Create per-scenario tables, not just a grand average. Highlight empty-side-road main-road cost, burst arrival protection, nonzero cached queues and recovery. A timer win is a valid research result.

**Week 5 gate:** train/validation/test IDs are disjoint, configurations frozen before final test, every controller is evaluated on matched route/outage schedules, metrics tested, unfinished vehicles handled, raw results saved and no model tuning on test outcomes.

## 9. Week 6 — Visualize, explain and deliver

### Required figures generated from actual CSVs

1. True vs reported side-road queue over time with the outage window shaded and actual green/red phase timeline. Include fresh-zero and stale-zero examples.
2. Side-road P95 by controller and outage duration, with variation across seeds and cohort sizes. Mark empty cells N/A.
3. Throughput (vehicles/hour) by outage duration; optionally a paired plot of retention vs P95 reduction.
4. Main-road waiting cost for the empty side-road case.
5. Training return and validation P95 curves (label reward, training seed and smoothing).
6. Ablation comparison: B2 vs A1 vs P1. Add fairness reward variants only if tested.
7. Final system and graph architecture diagram, explicitly showing private evaluator vs controller.

Use matplotlib, keep units and legends clear, and export PNG plus vector PDF for the report. Do not plot simulated-looking example numbers as measured results. Compare your own matched experiments, not the original paper's results as if they were generated on your network.

### Paper context (not project results)

The uploaded 2025 paper reports the following on its own simulation (Tables I–II). Keep these in the literature review only; our network, reward and fault scenarios differ.

| Published model | Average wait (s) | Average queue (vehicles) | Throughput (veh/h) |
|---|---:|---:|---:|
| GRL-DQN | 220 | 12 | 1020 |
| A3C | 250 | 14 | 970 |
| MARL-DQN | 236.28 | 13 | 980 |
| GAM-PPO | 190 | 9 | 1150 |

Research contribution is the particular reproducible detector-silence experiment, approach-level extreme waiting metric, matched timer and input ablation. Do not claim first-ever sensor-fault or fairness method; related research exists. Explain that a newly arriving vehicle during silence cannot be observed directly. The policy learns risk-aware behaviour, not guaranteed detection.

### Final GitHub and report checklist

- [ ] README with problem, solution, architecture, setup, exact tested run commands and citations.
- [ ] Reproducible network XMLs, explicit demand, outage manifests and seeds.
- [ ] Fixed-time, timer, local PPO and all graph variants implemented.
- [ ] Unit tests plus end-to-end simulation smoke test.
- [ ] Version lock and SUMO version, project git commit and upstream attribution.
- [ ] Raw logs/checkpoints backed up, representative results committed if small.
- [ ] Evaluation tables, actual charts, limitations, and negative or inconclusive findings.
- [ ] Short GUI demo showing both outage cases and recovery.
- [ ] Updated capstone report: replace proposal tense only for work actually completed; include measured results and reproducibility instructions.
- [ ] Viva: explain partial observation, GNN aggregation, PPO, timer baseline, P95 and fairness-throughput trade-off.

Optional after core work: RESCO Cologne3 benchmark (its junctions may have different valid action sets; adjust masks/action dimensions and report retraining). Consider ETH Zurich observations for plausible signal/detector patterns, not as counterfactual control outcomes. Real-world deployment, fresh-but-wrong sensor values, and more complex networks remain future work.

## 10. Common problems and fixes

| Problem | What to check |
|---|---|
| `sumo` not recognized | Correct installation directory, PATH, new PowerShell |
| `SUMO_HOME` missing | Set to SUMO root, not `bin`; verify `tools` exists |
| `ModuleNotFoundError` | Run pip and script with the same `.venv` Python |
| XML parse error | Ensure actual XML was copied, not a GitHub webpage |
| No cars visible | Press Play, check route departure times and SUMO warnings |
| TraCI connection closed | Read SUMO stderr; verify valid route edges, binary, compatible API; use `finally` to close |
| Observation shape error | Match Gymnasium space, dtype and shape on reset and every step |
| PPO learns nothing | Check actions really affect phases, interval reward sign, normalization, and validation behaviour before tuning |
| Graph model seems to know hidden queues | Check raw lane/density data, neighbours, reward/observation features and all direct TraCI calls in policy code |
| Training too slow | Turn off GUI, reduce logging for training, benchmark small runs; lower pilot budget and document it |
| Side P95 looks excellent with many unfinished cars | Report censoring and unfinished counts, not just completed vehicles |

## 11. Source links and implementation references

Project-specific design sources: `Side_Road_Traffic_Control_Master_Prompt.txt`, `Traffic_Signal_Capstone_Idea.pdf`, and the base paper supplied by the student. The enhanced capstone report is the intended research plan, not evidence of implementation. The commands and architecture choices above extend those materials into an engineering roadmap.

### Essential resources

- SUMO download: https://sumo.dlr.de/docs/Downloads.php
- SUMO installation: https://sumo.dlr.de/docs/Installing/index.html
- TraCI Python: https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html
- TraCI traffic lights: https://sumo.dlr.de/docs/TraCI/Change_Traffic_Lights_State.html
- Vehicle data: https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html
- TripInfo output: https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html
- NETEDIT: https://sumo.dlr.de/docs/Netedit/index.html
- SUMO-RL repository: https://github.com/LucasAlegre/sumo-rl
- SUMO-RL documentation: https://lucasalegre.github.io/sumo-rl/
- Starter example: https://github.com/LucasAlegre/sumo-rl/blob/main/experiments/dqn_2way-single-intersection.py
- Observation interface: https://github.com/LucasAlegre/sumo-rl/blob/main/sumo_rl/environment/observations.py
- Network XML: https://github.com/LucasAlegre/sumo-rl/blob/main/sumo_rl/nets/2way-single-intersection/single-intersection.net.xml
- Route XML: https://github.com/LucasAlegre/sumo-rl/blob/main/sumo_rl/nets/2way-single-intersection/single-intersection-vhvh.rou.xml
- Gymnasium: https://gymnasium.farama.org/
- SB3 PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- SB3 custom feature extractor: https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html
- PPO original paper: https://arxiv.org/abs/1707.06347
- Base paper DOI: https://doi.org/10.1109/SSITCON66133.2025.11342010

### Related research and optional benchmarks (from the project brief)

- RESCO: https://github.com/Pi-Star-Lab/RESCO
- ETH Zurich detector dataset: https://doi.org/10.3929/ethz-b-000556642
- MissLight: https://github.com/derekmei233/MissLight
- MissLight paper: https://ijcai.org/proceedings/2023/251
- FairLight: https://github.com/JamesWhiteSnow/FairLight
- Sim2Signal: https://github.com/DaRL-LibSignal/Sim2Signal
- Sensor failure research: https://ieeexplore.ieee.org/abstract/document/8917451
- HALight: https://arxiv.org/abs/2611.16574
- DiffLight: https://github.com/hanyang-chen/DiffLight-release

The official SUMO install and TraCI instructions, SUMO-RL starter paths/example, SB3 PPO and custom extractor documentation were checked for this roadmap. Related-paper links are carried forward from the project brief; verify their bibliographic details before final report citation. Software versions may change. The Windows commands and illustrative Python snippets have not been executed on your laptop. Later CLI examples are proposed interfaces, not existing scripts.

## 12. What to do right now

Complete only Week 1, Days 1–3 first. Do not start coding PPO or a GNN today. Your first milestone is a real running SUMO intersection. When it works, record the output of these commands and a screenshot of the GUI:

```powershell
py -3.11 --version
sumo --version
$env:SUMO_HOME
Get-Command sumo-gui
```

Then run `scripts/smoke_traci.py` from Week 1 Day 4. Use its actual lane/phase output to decide which approach is the main road and which is the side road. Do not invent these IDs. That is the next checkpoint before implementing detector failure.
