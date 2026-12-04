# Autonomous Racing AI — Project Explanation

---

## 1. Project Overview

### What this project does
This project is a complete, CPU-friendly **Autonomous Racing AI** system built from scratch in Python. It combines a custom 2D racing simulator, a kinematic vehicle physics engine, a standard Gymnasium reinforcement learning (RL) environment, a rule-based baseline driver, a Proximal Policy Optimization (PPO) neural-network driver, a multi-track evaluation suite, and an OpenCV computer-vision perception pipeline.

### Why we are building it
The goal is twofold:
1. **Practical mastery of Autonomous Driving & RL:** Learn how simulator physics, RL environments, Actor-Critic policies, benchmarking, and computer vision fit together in real engineering code—not isolated toy scripts.
2. **CPU-first, reproducible research:** Every component is engineered to run smoothly on an Intel Core i5 laptop with 8 GB RAM and no NVIDIA GPU or CUDA.

### How autonomous racing AI works at a high level
An autonomous driver works as a repeating feedback loop (at 50 steps per second in our simulator):
1. **Sense:** Measure the car's motion (speed, steering, yaw rate) and its relationship to the road (either via track geometry or via an OpenCV camera).
2. **Decide:** A policy (either a rule-based formula or a trained PPO neural network) chooses continuous `[steering, throttle, brake]` commands.
3. **Act:** Vehicle physics updates the car's position, heading, and speed over a tiny fixed timestep (`0.02 s`).
4. **Evaluate:** In training, a reward function scores progress, track alignment, smoothness, and lap completion so PPO improves over thousands of laps.

### What the final system achieves
- Simulates a closed asymmetric racing circuit (`default_circuit`) and a test oval (`oval`) with accurate track-relative coordinates and boundaries.
- Trains a small CPU PPO agent (`60,416` steps in ~82 seconds) that achieves **100% lap completion**, **0.00% off-track**, and a **`17.22 s` lap time** (beating the rule-based baseline's `41.56 s` by ~2.4×) and generalizes immediately to the unseen `oval` (`13.94 s`).
- Detects road boundaries and upcoming curves from `160×120` forward camera images using OpenCV (`1.000` mean confidence, `0.0352` normalized lateral offset MAE) and drives full laps using **only OpenCV vision + onboard telemetry** (`41.96 s`).

### Technologies used and why

| Technology | Role in Project | Why Chosen |
| :--- | :--- | :--- |
| **Python 3.12** | Core language | Clean OOP/dataclasses and full binary wheel support for PyTorch, SB3, Gymnasium, OpenCV, and Pygame. |
| **NumPy** | Vectorized geometry & arrays | Fast CPU math for track projections, observations, and seeding. |
| **Pygame** | 2D visualization & camera rendering | Lightweight 2D rendering, interactive keyboard preview, HUD gauges, and offscreen ego-camera frame capture. |
| **Gymnasium** | Standard RL interface | Provides `Env`, `Box` spaces, seeding, `terminated`/`truncated` semantics, and `check_env()` validation. |
| **PyTorch (CPU)** | Neural network backend | Lightweight CPU-only wheel powers PPO's Actor and Critic MLPs without GPU/CUDA dependencies. |
| **Stable-Baselines3** | PPO algorithm | Reliable, well-tested PPO implementation, `Monitor` logging, and callback hooks. |
| **Pandas & Matplotlib** | Experiment tables & graphs | Clean CSV metric exports and headless PNG plots for training curves and policy comparisons. |
| **OpenCV (`cv2`)** | Visual perception | Fast CPU grayscale, Gaussian blur, Canny edge detection, contours, and ROI masking. |
| **Pytest** | Automated verification | Regression suite of 44 tests verifying math, API contracts, RL learning, perception, and end-to-end demos. |

---

## 2. Complete Project Architecture

Each major component has one clear responsibility and communicates through clean interfaces:

- **Configuration & Logging (`training/config.py`, `configs/default.json`):** Centralizes file paths, random seeds, logging setup, and CPU PPO hyperparameters.
- **Track System (`environment/track.py`):** Defines closed circuit centerlines, smooth boundaries, point-to-track projections (`lateral_offset`, `heading_error`, `progress`), off-track checks, wrap-around lap deltas, and upcoming road lookahead angles.
- **Vehicle Model (`environment/vehicle.py`):** Holds physical car limits (`VehicleParams`), instantaneous state (`VehicleState`), and clamped normalized commands (`ControlInput`).
- **Vehicle Physics (`environment/physics.py`):** Advances `VehicleState` over fixed `0.02 s` steps using the 2D kinematic bicycle model, completely independent of Pygame rendering.
- **Gymnasium Environment (`environment/racing_env.py`):** Wraps Track + Vehicle + Physics into `RacingEnv` with `reset()`, `step(action)`, 9-D normalized observations, shaped rewards, and crash/stall/lap/time-limit logic.
- **Baseline & Hybrid Controllers (`controllers/baseline_controller.py`):**
  - `BaselineController`: Rule-based PD + lookahead driver using the 9-D `RacingEnv` observation.
  - `HybridVisionController`: Rule-based driver using only the 8-D OpenCV + telemetry observation.
- **PPO Agent (`agent/policy.py`, `agent/ppo_agent.py`, `agent/model_manager.py`):** Defines the `[64, 64]` CPU Actor-Critic MLP, builds/loads SB3 `PPO` models, and manages `.zip` checkpoints (`ppo_best.zip`, `ppo_latest.zip`).
- **Training System (`training/train.py`, `training/callbacks.py`):** Runs `Monitor`-wrapped training episodes, logs rollout progress, saves periodic/best checkpoints, and supports `--resume`.
- **Perception System (`perception/image_processor.py`, `perception/road_detector.py`, `perception/visual_observation.py`):** Converts `160×120` forward ego-camera RGB frames into ROI Canny edges, scans near/mid/far bands to estimate road geometry, and separates Ground Truth, Telemetry, and Visual Estimates.
- **Evaluation System (`evaluation/metrics.py`, `evaluation/evaluate.py`, `evaluation/plots.py`):** Evaluates any policy (`RandomPolicy`, `BaselineController`, `PPO`) across clean/jittered starts and multiple tracks without updating weights, exporting CSVs and Matplotlib graphs.
- **Visualization (`visualization/renderer.py`):** Pure presentation layer drawing the circuit, steerable wheels, HUD telemetry, Steering/Throttle/Brake gauges, Picture-in-Picture OpenCV overlay, and headless ego-camera frames.
- **CLI Entry Point (`main.py`):** Connects all modes (`foundation`, `preview`, `baseline`, `train`, `drive`, `evaluate`, `perception`, `demo`).

```mermaid
flowchart TD
    CFG["configs/default.json + training/config.py"] --> MAIN["main.py (CLI Orchestrator)"]
    MAIN --> ENV["environment/racing_env.py (RacingEnv)"]
    ENV --> TRK["environment/track.py (Track Geometry)"]
    ENV --> VEH["environment/vehicle.py (Vehicle State)"]
    ENV --> PHY["environment/physics.py (Bicycle Physics)"]

    ENV -->|9-D Structured Obs| BASE["controllers/baseline_controller.py (BaselineController)"]
    ENV -->|9-D Structured Obs| PPO["agent/ppo_agent.py + training/train.py (PPO)"]
    PPO --> CKPT["agent/model_manager.py (checkpoints/*.zip)"]

    VIS["visualization/renderer.py (PygameRenderer)"] -->|160x120 Ego Camera| PERC["perception/ (OpenCV + HybridObs)"]
    VEH -->|Onboard Telemetry| PERC
    PERC -->|8-D Hybrid Obs| HYB["controllers/baseline_controller.py (HybridVisionController)"]

    EVAL["evaluation/ (metrics.py, evaluate.py, plots.py)"] --> ENV
    EVAL --> BASE
    EVAL --> PPO
    EVAL --> OUT["logs/ (CSV & PNG Plots)"]
```

---

## 3. Development Roadmap

| Phase | Name | Objective | Why Necessary | Expected Outcome | Dependencies | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Project Foundation | Virtual env, config, seeding, logging, CLI entry point, and base tests | Ensures reproducible experiments and clean project conventions | Working setup, `main.py`, and passing foundation tests | None | **Completed** |
| **2** | Racing Simulator & Vehicle Physics | Closed track, kinematic bicycle physics, fixed timestep, and independent Pygame renderer | Provides a fast, stable, understandable racing world on CPU | Car accelerates, brakes, steers, tracks lap progress, and renders cleanly | Phase 1 | **Completed** |
| **3** | Gymnasium Integration | Wrap simulator in `RacingEnv` with spaces, rewards, and termination rules | Standardizes interaction for RL algorithms like PPO | `check_env()`-verified environment with anti-exploit reward shaping | Phase 2 | **Completed** |
| **4** | Baseline Controller | Rule-based driver + shared evaluation metrics | Establishes a reference benchmark before training PPO | Reliable rule-based lap completion and `evaluation/metrics.py` | Phase 3 | **Completed** |
| **5** | PPO Autonomous Driver | CPU PyTorch + SB3 PPO training, callbacks, checkpoints, and resume | Replaces hand-coded rules with learned RL racing behavior | Trained `ppo_best.zip` model completing laps faster than baseline | Phases 1, 3, 4 | **Completed** |
| **6** | Training Improvement & Evaluation | Multi-scenario Random vs. Baseline vs. PPO comparison + Pandas/Matplotlib graphs | Measures generalization to unseen tracks and perturbed starts honestly | CSV tables, training curve, and policy comparison charts | Phases 4, 5 | **Completed** |
| **7** | Computer Vision & Hybrid Perception | OpenCV preprocessing, road detection, and telemetry fusion | Removes dependence on exact simulator track coordinates | Verified `160x120` ego-camera road estimator & 8-D hybrid vector | Phases 2, 3 | **Completed** |
| **8** | Final Integration & Demonstration | End-to-end PPO & Hybrid Vision demos, live gauges + CV inset, final docs | Unifies all subsystems into a reproducible, demonstrable project | Working `--mode demo`, 44 passing tests, complete `README.md` & `EXPLANATION.md` | Phases 1–7 | **Completed** |

---

## 4. Phase-by-Phase Implementation Explanation

---

### Phase 1 — Project Foundation

#### A. What we built
We set up an isolated Python `3.12.10` virtual environment (`.venv`), minimal dependencies (`numpy`, `pytest`), a JSON configuration file (`configs/default.json`), an immutable configuration/seeding/logging module (`training/config.py`), a CLI entry point (`main.py`), `.gitignore`, `README.md`, and 6 foundation unit tests (`tests/test_foundation.py`).

#### B. Why we built it
Reinforcement learning experiments break easily when paths depend on where you launch a script from or when random seeds are unmanaged. Building configuration, directory creation, deterministic seeding, and logging first keeps every later phase reproducible.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `.gitignore` | Exclude generated/local files from Git | Ignores `.venv/`, caches, `.log`/`.csv`, and `.zip`/`.pt` checkpoints | Version control hygiene | N/A | Git ignore rules | Repository-wide | Automatically used by Git |
| `requirements.txt` | Pin Phase 1 packages | Declares `numpy>=1.26.0,<3.0.0` and `pytest>=8.0.0` | Minimal dependency scoping | `pip install -r` | Installed packages in `.venv` | Setup & CI | Run during environment setup |
| `configs/default.json` | Default runtime configuration | Stores `project_name`, `seed: 42`, folder paths, and logging level/filename | Declarative JSON configuration | Edited by user | JSON dict read by `load_config()` | Read by `training/config.py` | Loaded on every CLI run |
| `training/__init__.py` | Package initialization | Marks `training` as a package and exports config/logging helpers | Clean Python package API | Imports from `training.config` | Public symbols in `__all__` | Imported by `main.py` and tests | Loaded when `training` is imported |
| `training/config.py` | Config, seeding, and logging core | Validates JSON, resolves paths against `PROJECT_ROOT`, sets seeds, configures console/file logs | Frozen dataclasses, `pathlib`, `logging`, `np.random.default_rng` | JSON path, optional `seed_override` | `ProjectConfig`, `Generator`, `logging.Logger` | Used by `main.py` and all test/train scripts | Called at startup via `load_config()` |
| `main.py` | Project CLI entry point | Parses `--config` and `--seed`, runs foundation checks, logs Python/NumPy/seed/paths | `argparse` CLI orchestration | CLI args (`--config`, `--seed`) | Exit code `0` and `logs/racing_ai.log` | Calls `training.config` | Run via `python main.py` |
| `tests/test_foundation.py` | Automated Phase 1 tests | Tests config loading, path resolution, validation errors, RNG reproducibility, file logging, and CLI | `pytest` fixtures (`tmp_path`) | Temporary JSON configs & loggers | Pass/fail assertions (6 tests) | Imports `main` and `training.config` | Run via `pytest` |
| `README.md` | Project documentation | Explains roadmap, Phase 1 layout, and Windows PowerShell `.venv` setup | Technical documentation | N/A | Setup/run guide | Root documentation | Read by developer |

#### D. Important technical concepts
- **Root-relative path resolution (`PROJECT_ROOT`):** Anchoring relative paths like `"logs"` to `Path(__file__).resolve().parent.parent` ensures `logs/racing_ai.log` always resolves inside the project folder regardless of your shell's working directory.
- **Two-layer seeding (`set_global_seed`):** Seeds Python's `random` and legacy `np.random` while returning an isolated `np.random.default_rng(seed)` `Generator` so random streams don't collide across components.
- **Handler cleanup in `setup_logging`:** Closing and removing old handlers before adding new ones prevents duplicate log lines and Windows file-lock errors during tests.

#### E. Execution flow
`main.py` parses CLI flags → `run_foundation_check()` calls `load_config()` to parse `configs/default.json` → `setup_logging()` creates `logs/` and `checkpoints/` and attaches console + file handlers → `set_global_seed()` initializes RNGs → `main.py` logs environment info and exits `0`.

#### F. Phase flowchart

```mermaid
flowchart LR
    CLI["main.py (parse_args)"] --> CFG["configs/default.json"]
    CFG --> LOAD["training/config.py (load_config)"]
    LOAD --> LOG["setup_logging (logs/racing_ai.log)"]
    LOAD --> SEED["set_global_seed (NumPy RNG)"]
    LOG --> OUT["Foundation Summary + Exit 0"]
    SEED --> OUT
```

#### G. Testing and verification
- **Commands:** `.\.venv\Scripts\python.exe main.py` and `.\.venv\Scripts\python.exe -m pytest -v`
- **What tests verify:** Default & custom config loading, invalid seed/log-level `ValueError` checks, deterministic NumPy output under identical seeds, directory & log-file creation, and CLI exit code `0`.
- **Actual results:** `main.py` logged environment initialization cleanly and created `logs/racing_ai.log` (`619` bytes); **6 passed in 0.86s** in `tests/test_foundation.py`.
- **Known limitations:** No simulator, physics, or RL implemented yet (by design).

#### H. What I should understand
Configuration, paths, logging, and random seeding must be centralized and deterministic from Day 1 so every future experiment can be reproduced identically.

#### I. Interview preparation
1. **Why use `frozen=True` dataclasses for configuration?**
   They prevent accidental mid-run mutation of hyperparameters or directory paths during training or evaluation.
2. **Why choose Python 3.12 instead of Python 3.15 for an RL project?**
   RL and CV packages (PyTorch, Stable-Baselines3, OpenCV, Pygame) provide prebuilt binary wheels on 3.12, whereas brand-new Python releases often lack compiled wheels.
3. **Why separate `np.random.default_rng(seed)` from global `np.random.seed(seed)`?**
   An explicit `Generator` isolates one module's random numbers (such as a random test policy) from another module's random state.
4. **Why close logging handlers before re-initializing a logger?**
   Repeated calls in test suites otherwise attach duplicate handlers (repeating every message) and keep Windows file handles locked during temporary directory cleanup.
5. **Why resolve relative paths against `PROJECT_ROOT`?**
   So launching scripts from another working directory never creates stray `logs/` or `checkpoints/` folders outside the repo.

---

### Phase 2 — Racing Simulator and Vehicle Physics

#### A. What we built
We built a closed 2D racing circuit (`Track`), a vehicle parameter/state/control model (`Vehicle`), a fixed-timestep kinematic bicycle physics engine (`KinematicBicyclePhysics`, `dt = 0.02 s`), a decoupled 2D Pygame renderer (`PygameRenderer`), an interactive keyboard preview mode (`--mode preview`), and 12 physics/vehicle tests.

#### B. Why we built it
We need a fast, mathematically predictable simulation environment that runs thousands of steps per second on CPU without graphics overhead—meaning physics must never live inside Pygame sprites.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `environment/__init__.py` | Package API | Exports `Track`, `TrackProjection`, `Vehicle`, `VehicleParams`, `VehicleState`, `ControlInput`, `KinematicBicyclePhysics`, `wrap_angle` | Clean package facade | Submodule imports | Public simulator symbols | Imported by `main.py` and tests | Loaded on package import |
| `environment/track.py` | Closed circuit & track projection | Builds Catmull-Rom & oval circuits, boundaries, closest-point projection, off-track checks, wrap-around `progress_delta()`, lookahead headings | Cubic Catmull-Rom splines, vector dot products, angle wrapping | Control points, `(x, y, heading)` | `TrackProjection`, boundaries, `progress_delta` | Used by `physics` tests, `renderer.py`, and Phase 3 `RacingEnv` | Instantiated once per track |
| `environment/vehicle.py` | Vehicle specs & state | Validates `VehicleParams`, stores `VehicleState`, clamps `ControlInput`, resets pose | Dataclasses, input validation & clamping | Physical constants, `[steering, throttle, brake]` | Clamped `ControlInput`, reset `VehicleState` | Used by `physics.py`, `renderer.py`, `main.py` | Updated every simulation step |
| `environment/physics.py` | Vehicle motion integrator | Steps `VehicleState` at fixed `dt = 0.02 s` using kinematic bicycle equations & drag | Kinematic bicycle model, slip angle $\beta$, midpoint integration | `Vehicle`, `ControlInput` | Updated `VehicleState` | Called by `main.py` preview & Phase 3 `RacingEnv` | Called at 50 Hz |
| `visualization/__init__.py` | Visualization exports | Exposes `PygameRenderer` and `RenderConfig` | Package organization | Imports from `renderer.py` | Public renderer symbols | Used by `main.py` and `RacingEnv` | Loaded when rendering |
| `visualization/renderer.py` | Decoupled 2D Pygame display | Maps world meters to screen pixels, pre-renders static asphalt, draws car/wheels & telemetry HUD, supports `headless=True` | World-to-screen transform, surface caching | `Track`, `VehicleState`, `VehicleParams`, `TrackProjection` | Pygame window or RGB `uint8` frame | Reads `environment` state only | Called per rendered frame |
| `requirements.txt` *(modified)* | Add Pygame | Added `pygame>=2.5.0` (only Phase 2 dependency) | Incremental dependency management | `pip install` | `pygame 2.6.1` installed | Used by `visualization/` | Setup step |
| `main.py` *(modified)* | Interactive preview mode | Added `--mode preview` and `--track {circuit,oval}` keyboard loop | Real-time 50 Hz sim loop | Keyboard (`WASD`/Arrows, `R`, `Esc`) | Live Pygame simulator window | Connects `Track`, `Vehicle`, `Physics`, `Renderer` | `python main.py --mode preview` |
| `tests/test_vehicle.py` | Vehicle unit tests | Verifies parameter validation, control clamping, and `reset()` behavior | Boundary & invariant testing | Invalid/valid params & inputs | 3 passing tests | Tests `environment/vehicle.py` | `pytest` |
| `tests/test_physics.py` | Physics, track & render tests | Verifies straight acceleration, braking, drag, zero-speed steering, left/right yaw rate, projection, wrap-around, headless RGB | Kinematic analytical checks | Test controls & poses | 9 passing tests | Tests `physics`, `track`, `renderer` | `pytest` |
| `README.md` *(modified)* | Updated Phase 2 docs | Added Phase 2 layout and `--mode preview` commands | Documentation | N/A | Updated run instructions | Root docs | Read by developer |

#### D. Important technical concepts
- **Kinematic bicycle model:** Collapses left/right wheels into one front steerable wheel and one rear wheel separated by wheelbase $L = 2.6\text{ m}$ ($l_r = 1.3\text{ m}$):
  $$\beta = \arctan\!\left(\frac{l_r}{L}\tan\delta\right), \quad \dot{\psi} = \frac{\bar{v}}{l_r}\sin\beta$$
  Notice that when speed $\bar{v} = 0$, yaw rate $\dot{\psi} = 0$, so a parked car cannot spin in place by turning the wheel.
- **Track-relative coordinates (`TrackProjection`):** Projecting the car onto the closest centerline segment yields signed `lateral_offset` (via left-hand unit normal $\hat{n}$), wrapped `heading_error`, and normalized `progress`.
- **Wrap-around progress (`progress_delta`):** Crossing the start/finish line jumps $s$ from `total_length` back to `0`. `progress_delta()` unwraps that jump so crossing the finish line gives a smooth positive forward distance instead of a huge negative number.

#### E. Execution flow
In `--mode preview`: `main.py` initializes `Track`, `Vehicle` at `track.start_pose()`, `KinematicBicyclePhysics(dt=0.02)`, and `PygameRenderer` → each 50 Hz tick reads keyboard keys into `ControlInput` → `physics.step()` updates `VehicleState` → `track.project_point()` computes offsets and lap progress → `renderer.render()` draws the cached track, rotated car, and HUD.

#### F. Phase flowchart

```mermaid
flowchart LR
    KEYS["Keyboard Input"] --> CMD["ControlInput (steering, throttle, brake)"]
    CMD --> PHY["KinematicBicyclePhysics.step (dt=0.02s)"]
    PHY --> STATE["VehicleState (x, y, heading, speed)"]
    STATE --> PROJ["Track.project_point (offset, progress)"]
    STATE --> REND["PygameRenderer (Read-only Display)"]
    PROJ --> REND
```

#### G. Testing and verification
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **What tests verify:** Parameter validation, clamping, straight acceleration, braking to rest without reversing, coasting drag, zero-speed steering invariance, left/right turning symmetry, exact bicycle yaw rate, track boundaries/off-track detection, start/finish wrap-around, and headless RGB rendering.
- **Actual results:** **18 passed in 1.49s** across `test_foundation.py` (6), `test_vehicle.py` (3), and `test_physics.py` (9).
- **Known limitations:** Models geometric bicycle kinematics rather than tire friction/drifting; zoomed-out top-down view makes speeds look calmer than a chase camera.

#### H. What I should understand
Physics and track math live cleanly inside `environment/` with zero graphics dependencies, while `TrackProjection` translates `(x, y, heading)` into road-relative error signals (`lateral_offset`, `heading_error`, `progress`).

#### I. Interview preparation
1. **Why keep simulation physics separate from Pygame rendering?**
   So RL training can run thousands of headless CPU steps per second without opening windows or allocating graphics overhead.
2. **Why start with a kinematic bicycle model instead of a full dynamic tire model?**
   It captures realistic turning radius, wheelbase geometry, and yaw rate with few parameters and high numerical stability at `dt = 0.02 s`.
3. **Why does a parked car have zero yaw rate in our model?**
   Because $\dot{\psi} = (\bar{v}/l_r)\sin\beta$ scales linearly with speed $\bar{v}$; when $\bar{v}=0$, turning the steering wheel does not spin the chassis.
4. **How do we compute signed `lateral_offset` without ambiguity?**
   By taking the dot product of `(car_pos - closest_centerline_point)` with the segment's left-hand unit normal `(-ty, tx)`.
5. **What bug happens if you compute lap progress delta as `curr_s - prev_s`?**
   Crossing the start/finish line (`s = 540 -> 1`) produces `-539 m` instead of `+1 m`, corrupting lap counters and RL progress rewards.

---

### Phase 3 — Gymnasium Integration

#### A. What we built
We created `RacingEnv(gym.Env)` and `EnvConfig` in `environment/racing_env.py`, defining continuous `[steering, throttle, brake]` actions, a 9-element normalized observation vector, shaped rewards, crash/stall/lap termination, time-limit truncation, and 8 automated tests including Gymnasium's official `check_env()`.

#### B. Why we built it
RL algorithms like Stable-Baselines3 PPO cannot call custom simulator classes directly—they require the standardized Gymnasium `reset()` / `step(action)` contract, declared `observation_space`/`action_space`, and clean separation of `terminated` vs. `truncated`.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `environment/racing_env.py` | Gymnasium RL environment | Implements `EnvConfig`, `RacingEnv.reset()`, `step()`, reward shaping, termination/truncation, `render()`, `close()` | Markov Decision Process interface, observation normalization, reward shaping | Continuous 3-D `action`, optional `seed`/`options` | `(obs, reward, terminated, truncated, info)` | Wraps `Track`, `Vehicle`, `Physics`, optionally `PygameRenderer` | Driven by Baseline, PPO, and Evaluation |
| `environment/__init__.py` *(modified)* | Export `RacingEnv` | Added `EnvConfig` and `RacingEnv` to package exports | Clean API | Imports from `racing_env.py` | Public symbols | Used by `controllers`, `training`, `evaluation` | Imported by downstream phases |
| `requirements.txt` *(modified)* | Add Gymnasium | Added `gymnasium>=0.29.0` | Incremental dependencies | `pip install` | `gymnasium 1.4.0` installed | Required by `racing_env.py` | Setup step |
| `tests/test_environment.py` | Gymnasium contract & reward tests | Tests `check_env()`, shapes/dtypes, progress reward, off-track/crash, stall, truncation, lap bonus, `rgb_array` | Automated env validation | Sampled/scripted actions | 8 passing tests | Tests `RacingEnv` | `pytest` |
| `README.md` & `EXPLANATION.md` *(modified)* | Document Phase 3 | Documented observation fields, reward logic, and test results | Documentation | N/A | Updated docs | Root docs | Read by developer |

#### D. Important technical concepts
- **9-D normalized observation vector:** Scales every feature roughly to `[-1, 1]` (`lateral_offset_norm`, `heading_error_norm`, `speed_norm`, `steer_norm`, `yaw_rate_norm`, `progress`, plus 3 lookahead road curvature errors at `10 m`, `25 m`, `50 m`) so neural networks train stably.
- **Anti-exploit reward shaping:**
  - Positive `progress` reward (`+1.0 * delta_s`) is gated by `is_on_track`—cutting grass off-track earns zero positive progress.
  - Small per-step time cost (`-0.05`) + stall termination (`-5.0`) prevent the car from parking or creeping slowly forever.
  - Separating grass runoff (`-1.0`/step between `6 m` and `8 m`) from hard barrier crash (`-15.0` beyond `8 m`) lets us measure off-track rate and crash rate separately.
- **`terminated` vs. `truncated`:** `terminated=True` means the episode physically ended (crash, stall, lap completed). `truncated=True` means the `2500`-step time limit ran out—telling PPO to bootstrap remaining future value rather than treating a timeout like a crash.

#### E. Execution flow
`env = RacingEnv()` builds `Track`, `Vehicle`, `Physics`, and `Box` spaces → `reset(seed=...)` seeds `self.np_random`, places car at `track.start_pose()`, and returns `(obs, info)` → each `step(action)` clips `[steering, throttle, brake]`, steps `Physics`, projects onto `Track`, updates lap/stall counters, computes shaped reward and `terminated`/`truncated`, and returns `(obs, reward, terminated, truncated, info)`.

#### F. Phase flowchart

```mermaid
flowchart LR
    ACT["Agent Action (steer, throttle, brake)"] --> STEP["RacingEnv.step"]
    STEP --> PHY["Physics + Track Projection"]
    PHY --> REW["Shaped Reward + Done Flags"]
    PHY --> OBS["9-D Normalized Observation"]
    REW --> OUT["(obs, reward, terminated, truncated, info)"]
    OBS --> OUT
```

#### G. Testing and verification
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v -W default`
- **What tests verify:** `gymnasium.utils.env_checker.check_env()`, `float32` `(9,)`/`(3,)` spaces, positive progress reward, grass runoff vs. barrier crash, stall termination, time truncation, full-lap completion bonus (`+50.0`), and `rgb_array` rendering.
- **Actual results:** **26 passed in 1.39s** with zero warnings from `check_env()`.
- **Known limitations:** Rewards assume single-lap or multi-lap forward racing on non-branching closed circuits.

#### H. What I should understand
`RacingEnv` translates raw physics into a bounded, normalized RL interface where rewards encourage fast, smooth, on-track laps while closing off slow-creeping and corner-cutting exploits.

#### I. Interview preparation
1. **Why normalize all observations to `[-1, 1]` or `[0, 1]`?**
   Unscaled features (like speed `35.0` vs. heading error `0.05`) cause uneven gradients in MLP neural networks; normalization makes training stable.
2. **Why distinguish `terminated` from `truncated` in Gymnasium?**
   A crash (`terminated=True`) has zero future value, whereas hitting a step limit (`truncated=True`) should still bootstrap the Critic's value estimate at the cutoff state.
3. **Why clamp positive `delta_s` progress reward when `is_on_track` is `False`?**
   Otherwise an agent could cut across grass inside corners to rack up `delta_s` faster than driving on the road.
4. **Why include 3 lookahead road angles (`10 m`, `25 m`, `50 m`) in the observation?**
   At `35 m/s`, the car needs `50 m` advance notice of sharp corners so it can brake *before* reaching the turn.
5. **What does `gymnasium.utils.env_checker.check_env()` validate?**
   It verifies space bounds, `float32` dtypes, seed determinism on `reset()`, valid return tuple signatures, and zero API violations.

---

### Phase 4 — Baseline Controller

#### A. What we built
We built a deterministic rule-based autonomous driver (`BaselineController` in `controllers/baseline_controller.py`), a shared rollout and metrics module (`evaluation/metrics.py`), a `--mode baseline` CLI evaluator in `main.py`, and 4 baseline unit tests (`tests/test_baseline.py`).

#### B. Why we built it
Before training PPO, we need an honest non-ML reference benchmark using the exact same observation vector and evaluation metrics—otherwise we wouldn't know if PPO truly learned strong racing behavior.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `controllers/__init__.py` | Package API | Exports `BaselineConfig` and `BaselineController` | Package facade | Imports from `baseline_controller.py` | Public symbols | Imported by `main.py`, `evaluation`, tests | On import |
| `controllers/baseline_controller.py` | Rule-based driver | Implements PD + lookahead steering and corner-severity speed control via `act()` and SB3-compatible `predict()` | Proportional-Derivative control, lookahead steering | 9-D `RacingEnv` `obs` | `(action, None)` with `[steer, throttle, brake]` | Uses same obs as PPO; called by `evaluate_policy()` | Every `step` in baseline runs |
| `evaluation/__init__.py` | Evaluation package API | Exports `EpisodeMetrics`, `EvaluationSummary`, `run_episode`, `summarize_episodes`, `evaluate_policy` | Package facade | Imports from `metrics.py` | Public symbols | Used by `main.py`, `training/callbacks.py`, tests | On import |
| `evaluation/metrics.py` | Shared benchmark metrics | Runs independent rollouts via `PolicyProtocol`, computes lap time, avg/max speed, completion/crash/off-track rates, reward, and steer smoothness | `Protocol` duck-typing, deterministic evaluation | `RacingEnv`, any `policy.predict()`, seeds | `EpisodeMetrics`, `EvaluationSummary` | Reused identically by Baseline & PPO | Called in evaluation & callbacks |
| `main.py` *(modified)* | Baseline CLI mode | Added `--mode baseline`, `--episodes`, `--render` via `run_baseline_eval()` | CLI dispatch | CLI flags | Logged benchmark summary (or live Pygame) | Connects `RacingEnv`, `BaselineController`, `evaluate_policy` | `python main.py --mode baseline` |
| `tests/test_baseline.py` | Baseline & metrics tests | Verifies steering signs, corner braking, 100% lap completion on `circuit` and `oval` with jitter, and input validation | Closed-loop integration tests | Synthetic obs & `RacingEnv` | 4 passing tests | Tests `controllers` & `evaluation.metrics` | `pytest` |
| `README.md` & `EXPLANATION.md` *(modified)* | Document Phase 4 | Recorded baseline architecture, functions, and measured benchmark numbers | Documentation | N/A | Updated docs | Root docs | Read by developer |

#### D. Important technical concepts
- **PD + lookahead steering law:** Combines centerline offset (`-k_lateral * o_0`), heading alignment (`-k_heading * o_1`), and upcoming road bend (`+k_near * o_6 + k_mid * o_7`) to turn into corners smoothly.
- **Corner-aware target speed:** Estimates corner sharpness from `max(|o_6|, 0.85|o_7|, 0.70|o_8|, |o_1|)` and lowers target speed on bends so the car brakes before tight corners and accelerates on straights.
- **`PolicyProtocol` (`predict(obs, deterministic=True)`):** Giving `BaselineController` the exact same `.predict()` signature as Stable-Baselines3 `PPO` lets `evaluate_policy()` benchmark rule-based and neural drivers identically.

#### E. Execution flow
`main.py --mode baseline` initializes `RacingEnv` and `BaselineController` → `evaluate_policy()` runs `run_episode()` across consecutive seeds with start jitter (`1.5 m` lateral, `0.1 rad` heading) → `run_episode()` collects speeds, off-track steps, steering deltas `|steer_t - steer_{t-1}|`, and rewards → `summarize_episodes()` aggregates and logs metrics.

#### F. Phase flowchart

```mermaid
flowchart LR
    ENV["RacingEnv (9-D Obs)"] --> CTRL["BaselineController.predict"]
    CTRL -->|"[steer, throttle, brake]"| ENV
    ENV --> MET["evaluation/metrics.py (run_episode)"]
    MET --> SUM["EvaluationSummary (Lap Time, Speed, Smoothness)"]
```

#### G. Testing and verification
- **Commands:** `.\.venv\Scripts\python.exe -m pytest -v` and `.\.venv\Scripts\python.exe main.py --mode baseline --track circuit --episodes 3` (and `--track oval`)
- **Actual results:** **30 passed in 2.16s**. Over 3 jittered episodes:
  - `default_circuit`: `100%` completion, `0%` crash, `0.00%` off-track, `41.57 s` mean lap time (`41.56 s` best), `12.58 m/s` avg speed, `19.57 m/s` max speed, `465.34` reward, `0.0070` steer smoothness.
  - `oval`: `100%` completion, `0%` crash, `0.00%` off-track, `33.59 s` mean lap time (`33.58 s` best), `12.12 m/s` avg speed, `20.86 m/s` max speed, `369.54` reward, `0.0072` steer smoothness.
- **Known limitations:** Cruises conservatively (`~12.6 m/s` avg) and hugs the centerline rather than optimizing apex racing lines.

#### H. What I should understand
A fair baseline uses the same observation vector and metrics as PPO, giving us concrete numbers (`41.57 s` on `circuit`) that RL must beat to prove real value.

#### I. Interview preparation
1. **Why give `BaselineController` only the 9-D `obs` instead of raw track waypoints?**
   For a fair comparison: both the rule-based baseline and PPO must solve the driving problem from the exact same sensor input.
2. **Why does `BaselineController.predict()` return `(action, None)`?**
   To match Stable-Baselines3's `(action, recurrent_state)` API so one evaluation function works for both controllers and RL models.
3. **How do we measure control smoothness quantitatively?**
   Using `mean_abs_steer_delta` (average `|steer_t - steer_{t-1}|` across steps); smaller values mean smoother steering.
4. **Why test the baseline with `lateral_jitter` and `heading_jitter` at reset?**
   To verify the controller can recover from imperfect starting alignments rather than only working from `(0, 0, 0)`.
5. **Why does the baseline car look calm/slow in Pygame `--render`?**
   Two reasons: conservative speed limits (`~12.6 m/s` average) plus the zoomed-out top-down camera (`~4.37 px/m` at 1× real time).

---

### Phase 5 — PPO Autonomous Driver

#### A. What we built
We integrated CPU-only PyTorch (`2.15.0+cpu`) and Stable-Baselines3 (`2.9.2`), created the `agent/` package (`policy.py`, `ppo_agent.py`, `model_manager.py`), built `training/callbacks.py` and `training/train.py`, extended `training/config.py` and `configs/default.json` with `PPOConfig`, added `--mode train` and `--mode drive` to `main.py`, wrote 4 PPO unit tests (`tests/test_agent.py`), and trained our PPO model for `60,416` steps on CPU.

#### B. Why we built it
Hand-written controllers struggle to balance braking points, corner entry speeds, and racing lines simultaneously. PPO lets an Actor-Critic neural network learn faster, higher-reward driving policies directly from simulator interaction.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `agent/__init__.py` | Package API | Exports `ModelManager`, `PolicySpec`, `build_policy_kwargs`, `create_ppo_agent`, `load_ppo_agent` | Package facade | Submodule imports | Public agent symbols | Imported by `training/train.py`, `main.py`, tests | On import |
| `agent/policy.py` | Network architecture config | Defines `PolicySpec` (`[64, 64]`, `tanh`, `cpu`) and `build_policy_kwargs()` for separate `pi` and `vf` MLPs | Actor-Critic MLP architecture | `PolicySpec` | SB3 `policy_kwargs` dict | Called by `ppo_agent.py` | At model creation |
| `agent/ppo_agent.py` | SB3 PPO builder & loader | Instantiates `PPO("MlpPolicy", ...)` on CPU (`create_ppo_agent`) and loads `.zip` checkpoints (`load_ppo_agent`) | PPO Actor-Critic, CPU-only PyTorch | `env`, `PPOConfig`, `PolicySpec`, `checkpoint_path` | `PPO` model instance | Used by `training/train.py`, `main.py`, tests | At train/drive/eval start |
| `agent/model_manager.py` | Checkpoint lifecycle manager | Saves `ppo_latest.zip`, `ppo_best.zip`, periodic snapshots; lists and resolves `"best"` / `"latest"` / paths | Model persistence & recovery | `checkpoints_dir`, `PPO` model | Resolved `Path` & `.zip` files | Used by `callbacks.py`, `train.py`, `main.py` | During & after training |
| `training/callbacks.py` | Training monitor & best-model saver | Logs rolling episode rewards, saves periodic `ppo_step_*.zip`, runs `evaluate_policy()`, saves `ppo_best.zip` | SB3 `BaseCallback`, deterministic periodic eval | `eval_env`, `ModelManager`, frequencies | `EvalRecord` history, saved best checkpoint | Invoked by `model.learn()` in `train.py` | Every env step during training |
| `training/train.py` | End-to-end training script | Wraps `RacingEnv` in `Monitor`, trains/resumes PPO (`reset_num_timesteps=False`), saves final model, returns `TrainResult` | Rollout buffer, GAE, clipped updates, resume | `ProjectConfig`, `track_name`, `total_timesteps`, `resume_from` | `TrainResult`, `logs/ppo_circuit_monitor.csv`, `.zip` files | Connects `RacingEnv`, `agent/`, `callbacks.py`, `metrics.py` | `python main.py --mode train` |
| `training/config.py` & `__init__.py` *(modified)* | Add `PPOConfig` | Added `PPOConfig` dataclass and JSON parsing (`"ppo"`) with backwards-compatible defaults | Hyperparameter configuration | JSON `"ppo"` block | `ProjectConfig.ppo` | Read by `ppo_agent.py` and `train.py` | On `load_config()` |
| `configs/default.json` *(modified)* | Store CPU PPO defaults | Added `"ppo"` section (`total_timesteps=60000`, `n_steps=1024`, `batch_size=64`, `net_arch=[64, 64]`) | Reproducible defaults | Edited by user | JSON config | Loaded by `training/config.py` | On startup |
| `requirements.txt` *(modified)* | Add CPU PyTorch & SB3 | Added `torch>=2.2.0` (CPU wheel) and `stable-baselines3>=2.3.0` | CPU-only dependency sizing | `pip install` | `torch 2.15.0+cpu`, `sb3 2.9.2` | Required by `agent/` & `training/` | Setup step |
| `main.py` *(modified)* | Add `train` & `drive` modes | Added `--mode train`, `--mode drive`, `--timesteps`, `--resume`, `--checkpoint` | CLI workflow | CLI flags | Training run or live PPO driving | Calls `train_ppo()`, `load_ppo_agent()`, `evaluate_policy()` | `main.py --mode train/drive` |
| `tests/test_agent.py` | PPO & checkpoint tests | Tests CPU MLP kwargs, weight updates during learning, save/load/resume timestep accumulation, and `train_ppo()` | Weight mutation & roundtrip checks | Temp dirs & short `RacingEnv` | 4 passing tests | Tests `agent/` & `training/train.py` | `pytest` |

#### D. Important technical concepts
- **Actor-Critic (`pi` and `vf`):** Both networks receive the same 9-D `obs`. The Actor outputs mean `[steering, throttle, brake]` plus exploration standard deviations; the Critic outputs scalar state value $V(s)$.
- **Rollout buffer & GAE:** Every `1024` steps, PPO computes Generalized Advantage Estimation ($\gamma=0.99$, $\lambda=0.95$) measuring whether actions performed better or worse than $V(s)$ expected.
- **Clipped surrogate update (`clip_range = 0.2`):** Updates run across `10` epochs of size-`64` minibatches while clipping policy probability ratios so one outlier episode cannot destabilize driving.
- **CPU-only PyTorch wheel:** Installing from PyTorch's CPU wheel index (`~126 MB`) instead of the default CUDA bundle (`2+ GB`) keeps memory and disk usage lean on an 8 GB RAM laptop.

#### E. Execution flow
`main.py --mode train` calls `train_ppo()` → `make_monitored_env()` wraps `RacingEnv` in `Monitor` (writing `logs/ppo_circuit_monitor.csv`) → `create_ppo_agent()` builds CPU `PPO` (or `load_ppo_agent()` when `--resume` is set) → `model.learn()` collects `1024`-step rollouts and updates Actor/Critic → `RacingTrainingCallback` evaluates every `5,000` steps and saves `ppo_best.zip` → final `ppo_latest.zip` is saved and evaluated.

#### F. Phase flowchart

```mermaid
flowchart LR
    ENV["Monitor(RacingEnv) (9-D Obs)"] --> PPO["CPU PPO (Actor pi + Critic vf)"]
    PPO -->|"[steer, throttle, brake]"| ENV
    PPO --> CB["RacingTrainingCallback"]
    CB -->|"Every 5k steps"| EVAL["evaluate_policy (eval_env)"]
    EVAL -->|"New best reward"| BEST["checkpoints/ppo_best.zip"]
    PPO -->|"End / Resume"| LATEST["checkpoints/ppo_latest.zip"]
```

#### G. Testing and verification
- **Commands:** `.\.venv\Scripts\python.exe -m pytest -v`, `.\.venv\Scripts\python.exe main.py --mode train --track circuit --timesteps 60000`, and `.\.venv\Scripts\python.exe main.py --mode drive --track circuit --checkpoint best --episodes 3`
- **Actual results:** **34 passed in 10.84s**. During 60,416-step CPU training (~82 s wall time):
  - Steps `5k–15k`: `eval_rew = -12.5` (stalled while exploring)
  - Step `20k`: `eval_rew = 302.5`, `avg_speed = 9.23 m/s`, `0.0%` off-track
  - Step `25k`: `100%` lap completion, `34.34 s` lap time (`477.3` reward)
  - Step `35k` (`ppo_best.zip`): `100%` completion, `17.22 s` lap time, `29.86 m/s` avg speed, `35.00 m/s` max speed, `527.19` reward, `0.00%` off-track, `0.0280` steer smoothness.
- **Known limitations:** Steering is slightly less smooth (`0.0280`) than the baseline (`0.0070`) due to aggressive high-speed corner corrections.

#### H. What I should understand
PPO learns continuous racing control by collecting rollouts, comparing actual outcomes to the Critic's baseline prediction (Advantage), and making bounded (clipped) Actor updates that preserve stability.

#### I. Interview preparation
1. **How does PPO produce continuous `[steering, throttle, brake]` actions?**
   The Actor MLP outputs the mean of a diagonal Gaussian distribution, plus learned log-standard-deviations for exploration during training; deterministic evaluation uses the mean directly.
2. **What role does the Critic play if only the Actor drives at test time?**
   The Critic estimates state value $V(s)$ to compute low-variance GAE advantages during training, telling the Actor which actions beat expectations.
3. **Why does PPO clip its objective (`clip_range = 0.2`)?**
   Clipping prevents huge policy ratio updates in a single batch, avoiding catastrophic forgetting of steering control.
4. **Why wrap `RacingEnv` in `Monitor` during training?**
   `Monitor` records complete episode rewards and lengths to CSV and populates `infos[i]["episode"]` for callbacks without polluting `RacingEnv` itself.
5. **What happens if you resume training with `reset_num_timesteps=True` vs. `False`?**
   `False` preserves cumulative step counts and logs continuously from the saved checkpoint; `True` restarts the counter at `0`.

---

### Phase 6 — Training Improvement and Evaluation

#### A. What we built
We implemented `RandomPolicy`, `EvaluationScenario`, `default_scenarios()`, and `compare_policies()` (`evaluation/evaluate.py`), Matplotlib plotting (`evaluation/plots.py`), `--mode evaluate` in `main.py`, and 3 evaluation tests (`tests/test_evaluation.py`).

#### B. Why we built it
Watching one good lap isn't scientific proof. We needed an apples-to-apples benchmark comparing Random, Baseline, and PPO under identical seeds, start perturbations, and an unseen track (`oval`) without modifying model weights.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `evaluation/evaluate.py` | Multi-policy benchmark runner | Defines `RandomPolicy`, `EvaluationScenario`, `default_scenarios()`, `compare_policies()` | Controlled A/B testing, Pandas tables | Dict of `PolicyProtocol`s, scenarios, seeds | `pd.DataFrame`, `EvaluationSummary` dict, CSV file | Calls `evaluate_policy()` on `RacingEnv` | Called by `main.py --mode evaluate` |
| `evaluation/plots.py` | Performance visualization | Plots SB3 Monitor training curve (`plot_training_curve`) and 6-panel policy comparison (`plot_policy_comparison`) | Headless Matplotlib (`Agg`), rolling averages | Monitor CSV, comparison `DataFrame` | `logs/training_curve.png`, `logs/policy_comparison.png` | Reads outputs from `train.py` and `evaluate.py` | Called by `main.py --mode evaluate` |
| `evaluation/__init__.py` *(modified)* | Export Phase 6 API | Added `RandomPolicy`, `EvaluationScenario`, `compare_policies`, `default_scenarios`, and plot functions | Package facade | Imports from `evaluate.py`, `plots.py` | Public evaluation API | Imported by `main.py` & tests | On import |
| `requirements.txt` *(modified)* | Add Pandas & Matplotlib | Added `pandas>=2.1.0` and `matplotlib>=3.8.0` | Incremental dependencies | `pip install` | `pandas 3.1.2`, `matplotlib 3.11.2` | Used by `evaluate.py` & `plots.py` | Setup step |
| `main.py` *(modified)* | Add `evaluate` mode | Added `--mode evaluate` calling `run_full_evaluation()` | Reproducible reporting | `--checkpoint`, `--episodes` | CSV + PNG plots + logged table | Connects `RandomPolicy`, `BaselineController`, `PPO`, `plots.py` | `python main.py --mode evaluate` |
| `tests/test_evaluation.py` | Evaluation & plot tests | Verifies seeded `RandomPolicy`, multi-scenario CSV export, and PNG plot generation | Headless plotting & DataFrame checks | Temp paths & synthetic monitor CSV | 3 passing tests | Tests `evaluation/evaluate.py` & `plots.py` | `pytest` |

#### D. Important technical concepts
- **Generalization across unseen tracks:** Because `RacingEnv` gives track-relative observations (`lateral_offset`, `heading_error`, lookahead curvature) rather than global `(x, y)` coordinates, a model trained only on `default_circuit` can drive an unseen `oval` zero-shot.
- **No-update deterministic evaluation:** `compare_policies()` runs `deterministic=True` on fixed seeds `base_seed + i` with zero weight updates so comparisons are reproducible.

#### E. Execution flow
`main.py --mode evaluate --episodes 5` loads `RandomPolicy`, `BaselineController`, and `checkpoints/ppo_best.zip` → `compare_policies()` evaluates all 3 across `circuit_clean`, `circuit_jitter`, `oval_clean`, and `oval_jitter` → exports `logs/evaluation_results.csv` → `plot_policy_comparison()` and `plot_training_curve()` write PNG charts to `logs/`.

#### F. Phase flowchart

```mermaid
flowchart LR
    POL["Policies (Random, Baseline, PPO)"] --> CMP["compare_policies (4 Scenarios)"]
    SCEN["Scenarios (clean + jitter on circuit + oval)"] --> CMP
    CMP --> CSV["logs/evaluation_results.csv (Pandas)"]
    CSV --> PLT["plot_policy_comparison (logs/policy_comparison.png)"]
    MON["logs/ppo_circuit_monitor.csv"] --> TRN["plot_training_curve (logs/training_curve.png)"]
```

#### G. Testing and verification
- **Commands:** `.\.venv\Scripts\python.exe -m pytest -v` and `.\.venv\Scripts\python.exe main.py --mode evaluate --episodes 5`
- **Actual results:** **37 passed in 19.19s**. Observed benchmark highlights:
  - `circuit_clean`: Random `0%` (stalled, `-29.66`), Baseline `100%` (`41.56 s`, `12.58 m/s`, `465.75` reward), **PPO `100%` (`17.22 s`, `29.86 m/s`, `527.19` reward, `0.0%` off-track)**.
  - `circuit_jitter` (5 eps): Baseline `41.564 s`, **PPO `17.228 s` (`17.18 s` best)**.
  - `oval_clean` *(unseen)*: Baseline `33.58 s`, **PPO `13.94 s` (`28.66 m/s`, `0.0%` off-track)**.
  - `oval_jitter` *(unseen, 5 eps)*: Baseline `33.588 s`, **PPO `13.972 s` (`13.90 s` best)**.
- **Known limitations:** Evaluation focuses on single-car lap metrics without adversarial weather/grip changes.

#### H. What I should understand
True RL progress is verified only by comparing against Random and Rule-Based baselines across perturbed starting conditions and unseen tracks—never by guessing.

#### I. Interview preparation
1. **Why did PPO succeed immediately on the unseen `oval` track?**
   Its 9-D observations are track-relative (`lateral_offset`, `heading_error`, lookahead curvature) instead of world `(x, y)` coordinates, making the policy geometry-invariant.
2. **Why compare PPO against both a Random policy and a Rule-Based baseline?**
   Random proves the agent actually learned; Baseline proves RL adds value over hand-written engineering (`17.22 s` vs. `41.56 s`).
3. **Why use Matplotlib's `Agg` backend in `evaluation/plots.py`?**
   `Agg` renders PNGs purely in memory on CPU without opening GUI windows, keeping automated pipelines and tests non-blocking.
4. **Why separate `clean` and `jitter` evaluation scenarios?**
   Jittered starts test recovery from initial lateral and heading errors rather than memorizing a single trajectory from `(0, 0, 0)`.

---

### Phase 7 — Computer Vision and Hybrid Perception

#### A. What we built
We added `opencv-python` (`5.1.0.95`), implemented a headless car-mounted forward camera in `visualization/renderer.py` (`render_ego_camera()`), created `perception/` (`image_processor.py`, `road_detector.py`, `visual_observation.py`), added `--mode perception` to `main.py`, and wrote 3 perception tests (`tests/test_perception.py`).

#### B. Why we built it
Real autonomous cars do not receive exact ground-truth centerline offsets from a simulator map—they must estimate road position and upcoming curves from camera images and combine them with onboard telemetry.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `perception/__init__.py` | Package API | Exports `ImageProcessor`, `RoadDetector`, `HybridObservationBuilder`, `GroundTruthState`, `TelemetryReading`, `VisualEstimate` | Package facade | Submodule imports | Public perception API | Imported by `main.py`, tests | On import |
| `perception/image_processor.py` | OpenCV preprocessing | Resizes frames to `160×120`, converts RGB→Gray, blurs (`5×5`), runs Canny edges, applies corridor ROI mask | Color space conversion, Gaussian blur, Canny edge detection, ROI masking | Raw RGB `(H, W, 3)` image | `ProcessedFrame` (`grayscale`, `edges`, `roi_edges`) | Feeds `RoadDetector` | Every perception step |
| `perception/road_detector.py` | Road boundary & geometry detector | Clusters edge peaks in near/mid/far ROI scan bands, extracts contours, estimates offset/heading/curvature/confidence | Contour extraction, scanline clustering, pinhole geometry intuition | `ProcessedFrame` | `RoadDetectionResult` | Feeds `HybridObservationBuilder` | Every perception step |
| `perception/visual_observation.py` | Hybrid fusion & source separation | Explicitly separates `GroundTruthState`, `TelemetryReading`, and `VisualEstimate`; fuses telemetry + vision into 8-D vector | Sensor fusion, clean architecture separation | `rgb_image`, `VehicleState`, `VehicleParams`, optional `GroundTruthState` | `HybridObservation` (`vector` shape `(8,)`) | Called by `main.py` & Phase 8 `HybridVisionController` | Every hybrid step |
| `visualization/renderer.py` *(modified)* | Add ego-camera feed | Added `render_ego_camera()` rendering `160×120` heading-aligned forward view without HUD/dashes | Car-centric coordinate transform | `VehicleState` | RGB `uint8` array `(120, 160, 3)` | Feeds `ImageProcessor` in `perception` & `demo` | Called per frame |
| `requirements.txt` *(modified)* | Add OpenCV | Added `opencv-python>=4.9.0` | Incremental dependencies | `pip install` | `opencv-python 5.1.0.95` | Used by `perception/` | Setup step |
| `main.py` *(modified)* | Add `perception` mode | Added `--mode perception` checking OpenCV offset MAE vs. ground truth and saving `logs/perception_debug.png` | Perception verification | `--track` | Logged MAE/confidence & debug montage PNG | Connects `PygameRenderer`, `HybridObservationBuilder`, `GroundTruthState` | `python main.py --mode perception` |
| `tests/test_perception.py` | Perception & hybrid tests | Tests ROI zeroing, centered/shifted/angled/curved camera frames, source separation (`ground_truth=None`), and 100-step MAE | Synthetic & rendered image validation | Synthetic & ego-camera frames | 3 passing tests | Tests `perception/` & `render_ego_camera()` | `pytest` |

#### D. Important technical concepts
- **Preprocessing pipeline:** `RGB → Grayscale → GaussianBlur(5×5) → Canny(60, 160) → bitwise_and(ROI_mask)`. Blurring reduces single-pixel aliasing noise, and the ROI mask discards irrelevant pixels outside the forward corridor.
- **Scan-band clustering & geometry:** Scanning `near` (`0.78 H`), `mid` (`0.52 H`), and `far` (`0.28 H`) rows finds left/right road edges. When the car drifts left (`+lateral_offset`), the road center shifts right in the camera image (`near_x > width / 2`), preserving exact sign consistency.
- **Three-layer separation:**
  1. `GroundTruthState` (simulator truth, for rewards/verification only)
  2. `TelemetryReading` (onboard `speed`, `steer`, `yaw_rate`)
  3. `VisualEstimate` (OpenCV pixel inferences)

#### E. Execution flow
`main.py --mode perception` drives 300 steps on `default_circuit` → each step `render_ego_camera()` renders `160×120` forward RGB → `ImageProcessor.process()` produces `roi_edges` → `RoadDetector.detect()` estimates road center and curves → `HybridObservationBuilder.build()` constructs the 8-D vector and logs visual MAE against `GroundTruthState`, saving `logs/perception_debug.png`.

#### F. Phase flowchart

```mermaid
flowchart LR
    CAM["render_ego_camera (160x120 RGB)"] --> PROC["ImageProcessor (Gray -> Blur -> Canny -> ROI)"]
    PROC --> DET["RoadDetector (Near/Mid/Far Scans + Contours)"]
    DET --> VIS["VisualEstimate (5-D)"]
    VEH["VehicleState (Onboard Sensors)"] --> TEL["TelemetryReading (3-D)"]
    VIS --> HYB["HybridObservationBuilder (8-D Hybrid Vector)"]
    TEL --> HYB
```

#### G. Testing and verification
- **Commands:** `.\.venv\Scripts\python.exe -m pytest -v` and `.\.venv\Scripts\python.exe main.py --mode perception --track circuit`
- **Actual results:** **40 passed in 10.90s**. Across 300 jittered frames on `default_circuit`: `mean_confidence = 1.000`, `lateral_offset_norm_MAE = 0.0352` (~`0.21 m` average error), and `logs/perception_debug.png` generated cleanly.
- **Known limitations:** Relies on clean flat lighting and distinct road boundary edges; shadows or severe glare are not yet simulated.

#### H. What I should understand
Lightweight classical OpenCV techniques (grayscale, blur, Canny edges, ROI scanlines) accurately extract road offset and curvature on CPU in `<1 ms` per frame—without needing a heavy GPU CNN.

#### I. Interview preparation
1. **Why apply Gaussian blur before Canny edge detection?**
   To suppress high-frequency pixel noise/aliasing so Canny detects true road boundaries rather than noisy texture speckles.
2. **What is an ROI mask and why use it?**
   A Region of Interest mask zeros out pixels outside the drivable road corridor ahead, reducing false edge detections and speeding up processing.
3. **Why keep `GroundTruthState`, `TelemetryReading`, and `VisualEstimate` in separate classes?**
   To guarantee vision-based controllers cannot accidentally cheat by reading exact simulator coordinates.
4. **Why did we avoid training a deep CNN on raw pixels on an i5 + 8 GB RAM CPU laptop?**
   Extracting compact numerical road geometry with OpenCV runs orders of magnitude faster on CPU and generalizes cleanly without overfitting to pixel textures.

---

### Phase 8 — Final Integration and Demonstration

#### A. What we built
We added `HybridVisionController` (`controllers/baseline_controller.py`), upgraded `PygameRenderer` with live Steering/Throttle/Brake gauges and a Picture-in-Picture OpenCV inset (`visualization/renderer.py`), added `--mode demo --driver {ppo,hybrid}` to `main.py`, wrote 4 end-to-end integration tests (`tests/test_integration.py`), and finalized `README.md` and `EXPLANATION.md`.

#### B. Why we built it
Individual modules only prove their worth when integrated end to end: loading saved RL checkpoints, running closed-loop vision+telemetry driving without ground truth, displaying live control and perception telemetry, and documenting reproducible results and limitations.

#### C. Files created or modified

| File | Purpose | Responsibility | Main Concepts | Inputs | Outputs | Connections | Execution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `controllers/baseline_controller.py` & `__init__.py` *(modified)* | Add closed-loop vision driver | Added `HybridVisionController` consuming strictly the 8-D `HybridObservation` (`Telemetry` + `VisualEstimate`) | Vision-based PD + curvature speed control | 8-D `hybrid.vector` | `(action, None)` | Uses `HybridObservationBuilder`; called by `run_integrated_demo()` | Every step in `--driver hybrid` |
| `visualization/renderer.py` *(modified)* | Live gauges & CV inset | Added Steering/Throttle/Brake bar gauges to `_draw_hud()` and top-right Picture-in-Picture `_draw_perception_inset()` | Multi-panel telemetry UI | `action`, `ego_rgb`, `roi_edges`, `visual_info` | Updated Pygame window / RGB frame | Called by `main.py --mode demo --render` | Every rendered demo frame |
| `main.py` *(modified)* | Final integrated demo | Added `--mode demo` & `--driver {ppo,hybrid}` via `run_integrated_demo()` computing `EpisodeMetrics` | End-to-end system orchestration | `--driver`, `--track`, `--checkpoint`, `--render` | Logged `EpisodeMetrics` + live demo window | Connects `agent/`, `controllers/`, `environment/`, `perception/`, `visualization/` | `python main.py --mode demo` |
| `tests/test_integration.py` | End-to-end integration tests | Tests `HybridVisionController` lap completion on `circuit` & `oval`, PPO checkpoint demo lap, HUD gauges + CV inset render, and CLI `--mode demo` | Full-stack regression verification | `RacingEnv`, `ppo_best.zip`, `PygameRenderer` | 4 passing tests | Tests all packages together | `pytest` |
| `README.md` & `EXPLANATION.md` *(modified)* | Final documentation | Documented all CLI modes, final benchmark results, Known Limitations, Future Improvements, and full learning guide | Engineering documentation | Observed metrics & verified paths | Complete project docs | Root repository docs | Read by user/reviewers |

#### D. Important technical concepts
- **Closed-loop hybrid driving:** Even small OpenCV estimation noise (`0.035` normalized MAE) propagates into steering commands, explaining why `HybridVisionController` has `2.34%` brief off-track steps vs. `0.00%` for exact-geometry `BaselineController`—a real-world robotics trade-off between ideal simulation and noisy sensor perception.
- **Modular substitutability:** Because `PPO`, `BaselineController`, and `HybridVisionController` share the same `predict(...) -> (action, state)` interface and feed `RacingEnv`, swapping drivers requires zero changes to physics or evaluation.

#### E. Execution flow
`main.py --mode demo --driver ppo --render` loads `ppo_best.zip`, initializes `RacingEnv`, `PygameRenderer`, and `HybridObservationBuilder` → each 50 Hz frame renders `ego_rgb`, computes OpenCV `roi_edges` & `VisualEstimate`, gets `[steer, throttle, brake]` from PPO (or `HybridVisionController` when `--driver hybrid`), steps `RacingEnv`, draws the circuit + car + gauges + CV inset, and logs final `EpisodeMetrics` upon lap completion.

#### F. Phase flowchart

```mermaid
flowchart LR
    SIM["RacingEnv (Track + Physics)"] -->|"Ego Camera 160x120"| CV["perception/ (OpenCV + Telemetry)"]
    SIM -->|"9-D Structured Obs"| PPO["PPO (ppo_best.zip)"]
    CV -->|"8-D Hybrid Obs"| HYB["HybridVisionController"]
    PPO -->|"--driver ppo"| ACT["Action (steer, throttle, brake)"]
    HYB -->|"--driver hybrid"| ACT
    ACT --> SIM
    SIM --> UI["PygameRenderer (Track + Gauges + CV Inset)"]
    CV --> UI
```

#### G. Testing and verification
- **Commands:**
  - `.\.venv\Scripts\python.exe -m pytest -v`
  - `.\.venv\Scripts\python.exe main.py --mode demo --driver ppo --track circuit`
  - `.\.venv\Scripts\python.exe main.py --mode demo --driver hybrid --track circuit`
- **Actual results:** **44 passed in 25.46s** across all 8 test files.
  - `Demo [PPO (ppo_best.zip)]` on `default_circuit`: `completed_lap=True`, `lap_time=17.22 s`, `avg_speed=29.86 m/s`, `max_speed=35.00 m/s`, `off_track=0.00%`, `reward=527.19`, `steer_smoothness=0.0280`.
  - `Demo [HybridVision (OpenCV + Telemetry)]` on `default_circuit`: `completed_lap=True`, `lap_time=41.96 s`, `avg_speed=11.90 m/s`, `max_speed=17.33 m/s`, `off_track=2.34%`, `reward=358.03`, `steer_smoothness=0.0077`.
- **Known limitations:** PPO runs on the 9-D structured state while OpenCV drives `HybridVisionController`; training PPO directly on the 8-D hybrid vector is a natural next extension.

#### H. What I should understand
All subsystems—physics, Gymnasium, rule-based control, PPO, evaluation, OpenCV vision, and live visualization—now operate together cleanly through modular interfaces, with documented strengths, measured results, and honest limitations.

#### I. Interview preparation
1. **Why did `HybridVisionController` have `2.34%` off-track steps while `BaselineController` had `0.00%`?**
   `HybridVisionController` estimates road position purely from discretized `160×120` OpenCV edge scans (`0.0352` normalized MAE), introducing realistic sensor estimation error on sharp bends compared to exact mathematical `TrackProjection`.
2. **How would you train PPO directly on OpenCV vision without rewriting the simulator?**
   Create a Gymnasium `ObservationWrapper` around `RacingEnv` that calls `render_ego_camera()` and `HybridObservationBuilder.build()`, exposing the 8-D hybrid `Box` observation space directly to `train_ppo()`.
3. **Why show Steering/Throttle/Brake gauges and the OpenCV inset simultaneously in `--mode demo --render`?**
   Observing actuator commands alongside camera edge detections makes debugging cornering errors, braking timing, and sensor failures immediate.
4. **What are the biggest physics differences between our simulator and real-world racing?**
   Our kinematic bicycle model omits lateral tire slip, friction limits, weight transfer, and suspension dynamics.
5. **How do you ensure your project's reported benchmark numbers are trustworthy?**
   By running independent deterministic evaluation seeds without model updates, keeping Random/Baseline/PPO under identical scenarios, and never reporting unexecuted tests or estimated metrics.

---

## 5. Complete File Directory Explanation

```text
autonomous-racing-ai/
├── .gitignore                        # Ignores .venv, caches, logs/*.log/*.csv, and checkpoints/*.zip
├── EXPLANATION.md                    # Central conceptual & technical learning guide for Phases 1-8
├── README.md                         # Setup, CLI modes, measured benchmarks, limitations, and future work
├── main.py                           # CLI entry point dispatching foundation, preview, baseline, train, drive, evaluate, perception, demo
├── requirements.txt                  # Minimal CPU-only Python 3.12 dependencies across all 8 phases
├── configs/
│   └── default.json                  # Default project name, seed, runtime paths, logging, and CPU PPO hyperparameters
├── agent/
│   ├── __init__.py                   # Exports PolicySpec, PPO builders/loaders, and ModelManager
│   ├── policy.py                     # Defines CPU [64, 64] Actor-Critic MLP architecture kwargs
│   ├── ppo_agent.py                  # Creates and loads Stable-Baselines3 PPO models on CPU
│   └── model_manager.py              # Saves, lists, and resolves checkpoints ('best', 'latest', or path)
├── controllers/
│   ├── __init__.py                   # Exports BaselineConfig, BaselineController, HybridVisionController
│   └── baseline_controller.py        # Rule-based structured driver and OpenCV+telemetry HybridVisionController
├── environment/
│   ├── __init__.py                   # Exports Track, Vehicle, Physics, EnvConfig, and RacingEnv
│   ├── track.py                      # Closed Catmull-Rom & oval tracks, boundaries, projection, wrap-around progress
│   ├── vehicle.py                    # VehicleParams validation, VehicleState, clamped ControlInput, Vehicle.reset
│   ├── physics.py                    # Fixed-timestep (0.02 s) 2D kinematic bicycle physics integrator
│   └── racing_env.py                 # Gymnasium Env wrapper with 9-D normalized obs, 3-D actions, and shaped rewards
├── evaluation/
│   ├── __init__.py                   # Exports metrics, scenarios, RandomPolicy, compare_policies, and plotters
│   ├── metrics.py                    # EpisodeMetrics, EvaluationSummary, run_episode, and evaluate_policy
│   ├── evaluate.py                   # RandomPolicy, multi-scenario compare_policies, and Pandas CSV export
│   └── plots.py                      # Headless Matplotlib training curve and policy comparison PNG generators
├── perception/
│   ├── __init__.py                   # Exports ImageProcessor, RoadDetector, HybridObservationBuilder, state classes
│   ├── image_processor.py            # OpenCV resize (160x120), grayscale, Gaussian blur, Canny edges, ROI mask
│   ├── road_detector.py              # Near/mid/far scan-band edge clustering, contours, and road geometry estimates
│   └── visual_observation.py         # Separates GroundTruthState, TelemetryReading, VisualEstimate into 8-D hybrid obs
├── training/
│   ├── __init__.py                   # Exports configuration, seeding, and logging utilities
│   ├── config.py                     # Frozen config dataclasses, JSON loader, path resolution, seeding, logging
│   ├── callbacks.py                  # Rolling reward logging, periodic checkpoints, eval tracking, best-model saving
│   └── train.py                      # Monitor-wrapped CPU PPO training loop with checkpoint resume support
├── visualization/
│   ├── __init__.py                   # Exports PygameRenderer and RenderConfig
│   └── renderer.py                   # Decoupled 2D Pygame renderer, HUD gauges, OpenCV inset, and ego-camera renderer
├── tests/
│   ├── test_foundation.py            # Phase 1: 6 tests for config, seeding, logging, and CLI foundation
│   ├── test_vehicle.py               # Phase 2: 3 tests for vehicle params, control clamping, and reset
│   ├── test_physics.py               # Phase 2: 9 tests for kinematics, drag, turning, track boundaries, headless render
│   ├── test_environment.py           # Phase 3: 8 tests for Gymnasium check_env, rewards, termination, truncation
│   ├── test_baseline.py              # Phase 4: 4 tests for baseline steering, braking, lap completion, metrics
│   ├── test_agent.py                 # Phase 5: 4 tests for CPU PPO policy, weight updates, save/load/resume
│   ├── test_evaluation.py            # Phase 6: 3 tests for RandomPolicy, CSV export, and Matplotlib PNG plots
│   ├── test_perception.py            # Phase 7: 3 tests for OpenCV ROI/edges, road detection, hybrid correlation
│   └── test_integration.py           # Phase 8: 4 end-to-end tests for PPO demo, Hybrid Vision laps, and HUD inset
├── checkpoints/                      # Saved PPO models (ppo_best.zip, ppo_latest.zip, ppo_step_*.zip)
└── logs/                             # Runtime logs, evaluation_results.csv, monitor CSV, and PNG charts
```

---

## 6. End-to-End System Flowchart

```mermaid
flowchart TD
    STATE["Simulator State (Track + VehicleState)"] -->|"Mode: Structured RL"| OBS9["RacingEnv 9-D Observation"]
    STATE -->|"Mode: Hybrid Vision"| CAM["render_ego_camera (160x120 RGB) + Onboard Telemetry"]
    CAM --> CV["perception/ (OpenCV Gray -> Blur -> Canny -> ROI -> RoadDetector)"]
    CV --> OBS8["HybridObservationBuilder (8-D Hybrid Vector)"]

    OBS9 --> PPO["PPO Actor-Critic (ppo_best.zip)"]
    OBS9 --> BASE["BaselineController"]
    OBS8 --> HYB["HybridVisionController"]

    PPO --> ACT["Action (Steering, Throttle, Brake)"]
    BASE --> ACT
    HYB --> ACT

    ACT --> PHY["KinematicBicyclePhysics (dt = 0.02 s)"]
    PHY --> NEXT["Updated VehicleState + TrackProjection"]
    NEXT --> REW["Reward + Lap Progress + Evaluation Metrics"]
    NEXT --> UI["PygameRenderer (Track + Gauges + OpenCV Inset)"]
```

---

## 7. Glossary

- **Reinforcement Learning (RL):** Training an agent to make sequential decisions by maximizing cumulative rewards through trial and error.
- **Agent:** The decision-maker (e.g., our PPO model or `BaselineController`) choosing actions from observations.
- **Environment:** The external world (`RacingEnv`) that updates physics and returns observations, rewards, and done flags.
- **Observation:** The numerical snapshot given to the agent (our 9-D structured vector or 8-D hybrid vector).
- **Action:** The control vector sent to the car: `[steering ∈ [-1, 1], throttle ∈ [0, 1], brake ∈ [0, 1]]`.
- **Reward:** A scalar score returned each step encouraging on-track progress and lap completion while penalizing crashes, off-track grass driving, stalling, and steering jitter.
- **Policy:** The mapping from observations to actions ($\pi(a \mid s)$).
- **Actor:** The PPO neural network (`pi`) that outputs continuous driving actions.
- **Critic:** The PPO neural network (`vf`) that estimates expected future return $V(s)$ from a state.
- **PPO (Proximal Policy Optimization):** An Actor-Critic RL algorithm that clips policy updates (`clip_range = 0.2`) so learning stays stable.
- **GAE (Generalized Advantage Estimation):** A method balancing bias and variance to score how much better an action performed than expected.
- **Bicycle Model:** A simplified 2-wheel kinematic car representation pairing one front steerable wheel and one rear wheel separated by the wheelbase.
- **Steering Angle ($\delta$):** Angle of the front wheels relative to the car body (`±0.55 rad` max).
- **Slip Angle ($\beta$):** Angle between the car's velocity direction and its chassis heading in the kinematic bicycle model.
- **Yaw Rate ($\dot{\psi}$):** Rate of chassis rotation around the vertical axis in radians per second.
- **Lateral Offset:** Signed perpendicular distance from the track centerline (`+` left, `-` right).
- **Heading Error:** Angle difference between the car's nose and the road tangent, wrapped to $[-\pi, \pi]$.
- **Gymnasium:** The standard Python RL interface (`reset()`, `step()`, `Box` spaces, `check_env()`).
- **Episode:** One driving run from `reset()` until termination or truncation.
- **Terminated:** Episode ended due to task physics/outcome (barrier crash, stall, or completing the target lap).
- **Truncated:** Episode stopped because the maximum step limit (`2500` steps) was reached.
- **ROI (Region of Interest):** A pixel mask restricting OpenCV processing to the forward road corridor.
- **Edge Detection (Canny):** An algorithm finding sharp brightness transitions (such as white track borders against dark asphalt/green grass).
- **Contours:** Connected edge curves extracted via `cv2.findContours()` representing road boundary shapes.
- **Hybrid Perception:** Fusing onboard vehicle telemetry with OpenCV camera estimates without relying on ground-truth map coordinates.
- **Lap Time:** Elapsed simulation time (`steps × 0.02 s`) required to complete a full circuit lap.
- **Control Smoothness:** Measured via `mean_abs_steer_delta` (average `|steer_t - steer_{t-1}|`); lower values indicate smoother steering.

---

## 8. Current Project Status

- **Latest completed phase:** Phase 8 — Final Integration & Demonstration *(All 8 phases complete)*.
- **Current working phase:** Complete (ready for optional extensions such as Hybrid-Vision PPO training).
- **Implemented features:**
  - Reproducible config, seeding, and console/file logging (`training/config.py`).
  - Closed Catmull-Rom & oval tracks, boundaries, projection, wrap-around lap progress (`environment/track.py`).
  - Fixed-timestep `0.02 s` kinematic bicycle physics decoupled from Pygame (`environment/vehicle.py`, `environment/physics.py`).
  - `check_env()`-verified `RacingEnv` (`environment/racing_env.py`).
  - `BaselineController` and OpenCV+telemetry `HybridVisionController` (`controllers/baseline_controller.py`).
  - CPU-only PyTorch + SB3 PPO training, callbacks, checkpointing, and resume (`agent/`, `training/`).
  - Multi-scenario evaluation, Pandas CSV exports, and Matplotlib PNG plots (`evaluation/`).
  - OpenCV preprocessing, road geometry detection, and source-separated `HybridObservationBuilder` (`perception/`).
  - Interactive preview, HUD gauges, Picture-in-Picture OpenCV overlay, and integrated `--mode demo` (`visualization/renderer.py`, `main.py`).
- **Pending features / future extensions:** Training PPO directly on the 8-D hybrid vision vector, dynamic tire-slip physics, domain-randomized tracks, and multi-car racing.
- **Known issues / limitations:** Kinematic physics without tire drift; clean synthetic camera lighting without glare or shadows.
- **Latest test status:** **`44 passed in 25.46s`** (`.\.venv\Scripts\python.exe -m pytest -v`) across all 8 test files; verified `PPO` (`17.22 s`) and `HybridVision` (`41.96 s`) demo laps on `default_circuit`.
- **Next planned milestone:** User exploration/experiments (e.g., training PPO on hybrid vision observations or tuning reward smoothness).
