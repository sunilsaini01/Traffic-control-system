# Fair Traffic Signal Control During Temporary Sensor Outages

**Using Graph-Based Reinforcement Learning in SUMO**

M.Sc. AI & ML Capstone Project, IIIT Lucknow
Student: Sunil Kumar (MSA25001) | Supervisor: Dr. Saurabh Shukla

> **Status:** Week 1 done (simulation, logging, reproducible demand, fixed-time baseline).
> No sensor outage, RL training or real experiments have been done yet.
> All numbers in this README marked "target" or "paper" are **not** my results.

---

## 1. The idea in simple words

Think of a junction where a **busy main road** meets a **quiet side road**. A traffic signal controls it.
The signal controller decides who gets green by looking at **detectors** (sensors) that count waiting cars.

Now imagine the side-road detector **stops sending messages for 3 minutes** (from second 300 to 480 of the simulation).
The cars still move. Only the messages are lost. The controller still sees the **last reading**, which was zero.

- **Case A:** 5 cars arrive on the side road during the outage. If the controller trusts the old zero, those cars can wait a very long time.
- **Case B:** nobody arrives. If the controller gives the side road a green "just in case", main-road cars wait for no reason.

The controller **cannot know** which case is happening. It has to act under uncertainty.

### My proposal

Give the controller three extra pieces of information:

1. **Fresh flag:** did the latest sensor report arrive?
2. **Reading age:** how many seconds old is the last reading?
3. **Red time:** how long has each road been red?

A **graph neural network (GNN)** shares delivered readings between connected junctions.
**PPO** (a reinforcement learning algorithm) learns which signal phase to choose.

### Research question

> During a temporary side-road detector outage, can a controller that knows the age of its readings reduce
> long side-road waits while keeping main-road traffic moving? And when does a simple tuned timer do just as well or better?

### Target (to agree with supervisor before testing)

Lower **side-road P95 waiting time** than the tuned timer, while keeping **at least 95% of the timer's throughput**.
This is a target, not a result.

---

## 2. What is SUMO?

**SUMO (Simulation of Urban MObility)** is a free, open-source traffic simulator made by the German Aerospace Center (DLR).
It simulates every single car, lane and traffic light, second by second.

| Tool | What it does in this project |
|---|---|
| **SUMO** | Runs the traffic simulation without a window (fast, used for training) |
| **SUMO-GUI** | Same simulation but with a visual window, so I can watch cars move |
| **NETEDIT** | Visual editor to draw road networks (used later for two junctions) |
| **TraCI** | Python interface. Python can step the simulation, read cars/queues and change signals |
| **SUMO-RL** | Python library that wraps SUMO as a reinforcement learning environment |

A SUMO simulation needs two main files:

- **`.net.xml`** – the road network: roads, lanes, junctions and traffic light phases.
- **`.rou.xml`** – the routes: which cars appear, when, and where they go.

### My starter network (from SUMO-RL)

Found by running `scripts/smoke_traci.py` (full output in [docs/network_inventory.txt](docs/network_inventory.txt)):

- One traffic light with ID **`t`**
- Four incoming roads: **`n_t`, `s_t`, `e_t`, `w_t`** (north, south, east, west), 2 lanes each
- 8 signal phases:

| Phase | Duration (s) | State | Meaning |
|---:|---:|---|---|
| 0 | 33 | `GGrrrrGGrrrr` | North–South green |
| 1 | 2 | `yyrrrryyrrrr` | yellow |
| 2 | 6 | `rrGrrrrrGrrr` | North–South turn green |
| 3 | 2 | `rryrrrrryrrr` | yellow |
| 4 | 33 | `rrrGGrrrrGGr` | East–West green |
| 5 | 2 | `rrryyrrrryyr` | yellow |
| 6 | 6 | `rrrrrGrrrrrG` | East–West turn green |
| 7 | 2 | `rrrrryrrrrry` | yellow |

### Main road and side road (decided)

The original SUMO-RL route file sends about **1000 veh/h per N–S approach** but only about **250 veh/h per E–W approach**.
So I chose:

| Role | Approaches (incoming edges) |
|---|---|
| **Main road** | `n_t` (from north), `s_t` (from south) |
| **Side road** | `e_t` (from east), `w_t` (from west) |
| **Detector that will fail (Week 2)** | `w_t` (west side approach) |

This is set in `configs/single.yaml` and can be changed there.

---

## 3. How the system will work

```
SUMO (true traffic)
   -> raw detector reading
   -> outage gate (blocks messages during the outage)
   -> sensor cache (last delivered value + timestamp)
   -> observation builder (only what the controller is allowed to see)
   -> controller (fixed-time / timer / PPO)
   -> safe phase manager (min green, yellow, no conflicting greens)
   -> back to SUMO

A separate private evaluator sees the true queues and waits.
It is used only for metrics and training reward, never as controller input.
```

### Controllers to compare

| ID | Controller | What it can see |
|---|---|---|
| B0 | Fixed-time | Only the clock and fixed schedule |
| B1 | Queue + tuned red-time timer | Cached queues, report status, red clock |
| B2 | Paper-inspired graph PPO | Cached queues and current phase |
| A1 | Graph PPO + red clock | B2 + red time per road |
| P1 | **Proposed** graph PPO | A1 + fresh flag + reading age |

### Metrics

- **Side-road P95 wait** (main metric): 95% of side-road cars waited this long or less
- Main-road mean wait
- Throughput (completed trips per hour)
- Average queue length
- Unfinished / still-waiting vehicles

### Scenarios

Healthy, 1-minute, 3-minute and 5-minute outages × (empty side road, steady side traffic, burst after last report).

---

## 4. Tech stack

| Tool | Version installed |
|---|---|
| Windows 11 | – |
| Eclipse SUMO | 1.29.0 (zip install, no admin needed) |
| Python | 3.11 (virtual env `.venv`) |
| PyTorch | 2.15.0 (CPU) |
| SUMO-RL, Gymnasium, Stable-Baselines3 | see `requirements-lock.txt` |
| numpy, pandas, matplotlib, pytest, pyyaml | see `requirements-lock.txt` |

---

## 5. Project structure

```
Capstone_Project/
├── README.md                  <- this file (updated as work progresses)
├── IMPLEMENTATION_ROADMAP.md  <- full 6-week plan
├── requirements.in            <- packages I asked for
├── requirements-lock.txt      <- exact versions installed
├── configs/                   <- yaml settings for experiments
├── networks/
│   ├── single/                <- starter junction XMLs (unchanged from SUMO-RL)
│   └── two/                   <- two-junction network (Week 4)
├── data/
│   ├── demand/                <- generated route files
│   └── outages/               <- outage schedules
├── traffic_rl/                <- main Python package
│   ├── config.py              <- load yaml settings
│   ├── sim.py                 <- TraCI session and clock
│   ├── runner.py              <- run one episode and save all logs
│   ├── demand.py              <- generate same traffic for all controllers
│   ├── sensors.py             <- sensor cache + outage simulation
│   ├── signals.py             <- safe phase changes
│   ├── observations.py        <- what the controller can see
│   ├── rewards.py             <- reward for RL
│   ├── env.py                 <- Gymnasium environment
│   ├── evaluator.py           <- hidden true traffic data
│   ├── metrics.py             <- P95, throughput etc.
│   ├── controllers/           <- fixed_time.py, queue_timer.py
│   └── models/                <- graph_encoder.py (GNN)
├── scripts/                   <- runnable scripts (smoke test, training, evaluation)
├── tests/                     <- pytest tests
├── outputs/                   <- run logs and checkpoints (not uploaded to GitHub)
├── figures/                   <- final charts
└── docs/                      <- notes, network inventory, licenses
```

---

## 6. Setup (Windows PowerShell)

### 1. Install SUMO
Download the Windows zip from https://sumo.dlr.de/docs/Downloads.php and extract it, then set:

```powershell
[Environment]::SetEnvironmentVariable('SUMO_HOME', "$env:LOCALAPPDATA\Programs\sumo-win64-1.29.0", 'User')
```
Add `%SUMO_HOME%\bin` to your user PATH and **open a new terminal**. Check:

```powershell
sumo --version
```

### 2. Create the Python environment

```powershell
cd c:\projects\Capstone_Project
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -c "import traci, sumo_rl, stable_baselines3, torch; print('OK')"
```

---

## 7. How to open SUMO in the GUI (step by step)

1. **Open a new terminal.** In VS Code: *Terminal → New Terminal* (or open PowerShell from the Start menu).
   A new terminal is needed after installing SUMO so it picks up `SUMO_HOME` and PATH.
2. **Go to the project folder:**
   ```powershell
   cd c:\projects\Capstone_Project
   ```
3. **Check SUMO is found:**
   ```powershell
   sumo-gui --version
   ```
   Expected: `Eclipse SUMO sumo-gui 1.29.0`. If it says *not recognized*, run this once in that terminal:
   ```powershell
   $env:Path = "$env:LOCALAPPDATA\Programs\sumo-win64-1.29.0\bin;$env:Path"
   ```
4. **Launch the simulation:**
   ```powershell
   sumo-gui -n networks/single/single-intersection.net.xml -r networks/single/single-intersection-vhvh.rou.xml --delay 100
   ```
   `-n` = road network, `-r` = routes (cars), `--delay 100` = slow it down so I can watch.
5. **Press Play ▶** (green triangle, or `Ctrl+A`). Cars start moving and signals change.
   Pause = `Ctrl+S`, one step = `Ctrl+D`. Use the **Delay** slider to change speed.
6. **Zoom and move:** mouse wheel to zoom, click and drag to move. Zoom into the junction to see the red/yellow/green bars on each lane.
7. **Show road names:** click the colour-wheel icon (View Settings) → **Streets** tab → tick **Show edge id** → OK.
   Now you see `n_t`, `s_t`, `e_t`, `w_t`.
8. **Inspect anything:** right-click a road or a car → **Show Parameter** (lane ID, speed, waiting time, route).

| Problem | Fix |
|---|---|
| `sumo-gui` not recognized | Open a new terminal, or use the PATH line in step 3 |
| Window opens but no cars | Press ▶ Play; zoom out, cars start at the road ends |
| Cars too fast | Increase the Delay slider |
| File not found | Make sure you are in `c:\projects\Capstone_Project` |

---

## 8. Other commands that work right now

### Run the fixed-time baseline (Week 1)

```powershell
# 1. make the traffic for one demand seed (same cars for every controller)
.\.venv\Scripts\python.exe scripts\generate_scenarios.py --seed 1000

# 2. run the fixed-time controller on it (900 s traffic + 300 s recovery)
.\.venv\Scripts\python.exe scriptsun_baseline.py --demand-seed 1000

# same thing but watch it in sumo-gui
.\.venv\Scripts\python.exe scriptsun_baseline.py --demand-seed 1000 --run-id gui_test --gui
```

Each run saves its own folder `outputs/<run_id>/`:

| File | What is inside |
|---|---|
| `manifest.json` | seeds, SUMO + Python version, git commit, config hash, route hash, runtime |
| `evaluator.csv` | every second, every approach: true queue (stopped cars), cars on approach, insertion backlog |
| `phases.csv` | every second: requested phase, displayed phase, signal state string |
| `vehicle_waits.csv` | every car: approach, entry time, crossing time, arrival time, total stopped seconds |
| `summary.csv` | side P95 wait, main mean wait, throughput, queues, unfinished cars, teleports |

### Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Smoke test

**Connect Python to SUMO and print lanes and phases:**

```powershell
.\.venv\Scripts\python.exe scripts\smoke_traci.py
```

**Headless 10-minute run with trip output:**

```powershell
sumo -n networks/single/single-intersection.net.xml -r networks/single/single-intersection-vhvh.rou.xml --seed 42 --end 600 --tripinfo-output outputs/starter_tripinfo.xml --tripinfo-output.write-unfinished true
```

---

## 9. Progress

### Week 1 – SUMO simulation
- [x] Installed SUMO 1.29.0 and Python 3.11 environment
- [x] Got the real starter network and route XML from SUMO-RL
- [x] Python connects to SUMO with TraCI and prints real IDs and phases
- [x] Headless run finishes and writes trip info
- [x] Choose main road / side road (N–S main, E–W side, `w_t` detector will fail)
- [x] Logging of queues, phases and vehicle waits (`traffic_rl/evaluator.py`)
- [x] Reproducible demand generation, 450 veh/h per main approach, 90 per side (`traffic_rl/demand.py`)
- [x] Fixed-time controller that only uses the clock (`traffic_rl/controllers/fixed_time.py`)
- [x] Same seed gives byte-identical logs (checked by test and by two real runs)
- [x] 21 tests passing (`tests/`)

### Week 1 first baseline run (one seed, sanity check only)

Fixed-time, demand seed 1000, SUMO seed 42, 900 s demand + 300 s recovery, **no outage**.
This is one healthy run to check the pipeline works, **not** an experiment result.

| Metric | Value |
|---|---:|
| Vehicles generated | 283 (240 main, 43 side) |
| Side-road P95 stopped wait | 44.7 s |
| Side-road max stopped wait | 62.0 s |
| Main-road mean stopped wait | 18.6 s |
| Completed trips in demand window | 275 (1100 veh/h) |
| Unfinished trips / teleports | 0 / 0 |
| Mean queue per approach | 1.06 vehicles |
| Wall-clock runtime | about 5 s |

### Week 2 – Sensor outage + baselines
- [ ] Sensor cache and outage gate
- [ ] Safe phase manager
- [ ] Queue + red-time timer controller (fixed-time is done)
- [ ] Outage cohort for side-road P95
- [ ] Unit tests

### Week 3 – Single-junction PPO
### Week 4 – Two junctions + graph PPO
### Week 5 – Experiments on held-out scenarios
### Week 6 – Charts, demo, report

---

## 10. Work log

| Date | What I did |
|---|---|
| 2026-12-07 | Read the roadmap. Created project structure, Python 3.11 venv and installed all packages. |
| 2026-12-07 | SUMO installer got stuck on admin prompt, so installed SUMO 1.29.0 from the zip instead. Set `SUMO_HOME` and PATH. |
| 2026-12-07 | Cloned SUMO-RL, copied the single-intersection network. Wrote `smoke_traci.py`, found traffic light `t` with 4 roads and 8 phases. |
| 2026-12-07 | Pushed the first version to GitHub. Wrote this README with the idea, SUMO background and GUI steps. |
| 2026-12-07 | Chose N–S as main road and E–W as side road (from the route file traffic). Wrote config, SUMO session, demand generator, evaluator, metrics and fixed-time controller. |
| 2026-12-07 | Wrote 21 tests (demand, metrics, fixed-time, reproducibility with real SUMO). All pass. First fixed-time baseline run done; repeated run gives identical logs. |

---

## 11. Base paper (for literature review only)

Shankar et al., *"Smart Traffic Control using Reinforcement Learning in Urban Transport Systems"*, SSITCON 2025.
DOI: https://doi.org/10.1109/SSITCON66133.2025.11342010

The paper uses a GNN + PPO (GAM-PPO). Its published results are on **its own** simulation, not mine:

| Model (paper) | Avg wait (s) | Avg queue | Throughput (veh/h) |
|---|---:|---:|---:|
| GRL-DQN | 220 | 12 | 1020 |
| A3C | 250 | 14 | 970 |
| MARL-DQN | 236.28 | 13 | 980 |
| GAM-PPO | 190 | 9 | 1150 |

My implementation is a **simplified, paper-inspired** version, not an exact reproduction.

---

## 12. References

- SUMO: https://sumo.dlr.de/docs/
- TraCI: https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html
- SUMO-RL: https://github.com/LucasAlegre/sumo-rl (network files used under its license, see `docs/`)
- Stable-Baselines3 PPO: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
- PPO paper: https://arxiv.org/abs/1707.06347
- MissLight (missing observations): https://github.com/derekmei233/MissLight
- FairLight (fairness): https://github.com/JamesWhiteSnow/FairLight
- RESCO benchmark: https://github.com/Pi-Star-Lab/RESCO
