# Autonomous Racing AI

A modular, CPU-friendly reinforcement learning and computer vision project where an autonomous agent learns to drive around closed racing circuits from scratch. Built with a custom 2D kinematic simulator, Gymnasium, PyTorch (CPU), Stable-Baselines3 (PPO), Pygame, and OpenCV.

---

## Key Features

- **Custom 2D Racing Simulator:** Smooth closed Catmull-Rom circuits and oval layouts with exact track-relative coordinates (`lateral_offset`, `heading_error`, `progress`), off-track detection, and wrap-around lap timing.
- **Kinematic Bicycle Physics:** Fixed-timestep (`50 Hz`, `dt = 0.02 s`) vehicle dynamics with steering limits, throttle/brake integration, and rolling/aerodynamic drag—decoupled from rendering.
- **Gymnasium Environment (`RacingEnv`):** Continuous 3-DoF control (`[steering, throttle, brake]`), normalized 9-feature observation space with road lookahead angles, and anti-exploit reward shaping verified by `check_env()`.
- **CPU-Friendly PPO Driver:** Lightweight `[64, 64]` Actor-Critic MLPs trained entirely on CPU via Stable-Baselines3 with `Monitor` logging, best-model checkpointing, and resume support.
- **OpenCV Hybrid Perception:** Classical `160×120` forward ego-camera preprocessing (grayscale, Gaussian blur, Canny edges, corridor ROI masking) and scan-band road geometry estimation fused with onboard vehicle telemetry.
- **Rule-Based & Vision Baselines:** Includes a PD + lookahead structured controller (`BaselineController`) and a closed-loop vision+telemetry controller (`HybridVisionController`) for fair benchmarking.
- **Automated Evaluation & Visualization:** Reproducible multi-scenario benchmarking across clean/perturbed starts and unseen track layouts, exporting Pandas CSV reports, Matplotlib charts, and live Pygame telemetry overlays.

---

## Architecture Overview

```mermaid
flowchart LR
    SIM["2D Track & Kinematic Physics"] -->|"9-D Structured State"| ENV["Gymnasium RacingEnv"]
    ENV --> PPO["CPU PPO Agent (Actor-Critic)"]
    ENV --> BASE["Baseline Controller"]
    SIM -->|"160x120 Ego Camera"| CV["OpenCV Perception (ROI + Canny)"]
    SIM -->|"Speed / Steer / Yaw"| CV
    CV -->|"8-D Hybrid Vector"| HYB["Hybrid Vision Controller"]
    PPO --> SIM
    BASE --> SIM
    HYB --> SIM
    SIM --> VIS["Pygame Renderer + Live HUD"]
    ENV --> EVAL["Evaluation & Matplotlib Reports"]
```

For a deep conceptual walkthrough, architecture breakdown, glossary, and module-by-module reference, see [EXPLANATION.md](EXPLANATION.md).

---

## Project Structure

```text
autonomous-racing-ai/
├── agent/
│   ├── __init__.py
│   ├── model_manager.py          # Checkpoint saving, resolving ('best'/'latest'), and listing
│   ├── policy.py                 # CPU-friendly [64, 64] Actor-Critic MLP specification
│   └── ppo_agent.py              # Stable-Baselines3 PPO builder and loader
├── configs/
│   └── default.json              # Default seed, paths, logging, and PPO hyperparameters
├── controllers/
│   ├── __init__.py
│   └── baseline_controller.py    # Rule-based BaselineController & HybridVisionController
├── environment/
│   ├── __init__.py
│   ├── physics.py                # Fixed-timestep 2D kinematic bicycle physics
│   ├── racing_env.py             # Gymnasium Env wrapper, spaces, and reward shaping
│   ├── track.py                  # Closed Catmull-Rom & oval tracks, projection, lap progress
│   └── vehicle.py                # Vehicle parameters, state, and clamped control inputs
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py               # RandomPolicy, multi-scenario benchmarks, CSV export
│   ├── metrics.py                # EpisodeMetrics, EvaluationSummary, and rollout runner
│   └── plots.py                  # Matplotlib training curve and policy comparison charts
├── perception/
│   ├── __init__.py
│   ├── image_processor.py        # OpenCV resize, grayscale, blur, Canny edges, ROI mask
│   ├── road_detector.py          # Road boundary clustering, contours, and curve estimation
│   └── visual_observation.py     # Source separation (Ground Truth / Telemetry / Vision)
├── training/
│   ├── __init__.py
│   ├── callbacks.py              # Progress logging, periodic checkpoints, best-model saver
│   ├── config.py                 # Config dataclasses, JSON loader, seeding, and logger
│   └── train.py                  # Monitor-wrapped CPU PPO training & resume pipeline
├── visualization/
│   ├── __init__.py
│   └── renderer.py               # Decoupled Pygame renderer, HUD gauges, and ego camera
├── tests/
│   ├── test_agent.py
│   ├── test_baseline.py
│   ├── test_environment.py
│   ├── test_evaluation.py
│   ├── test_foundation.py
│   ├── test_integration.py
│   ├── test_perception.py
│   ├── test_physics.py
│   └── test_vehicle.py
├── EXPLANATION.md
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Requires **Python 3.10–3.12** (tested on **Python 3.12.10**, Windows 11, CPU-only).

1. **Clone the repository and create a virtual environment:**

   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install CPU-only PyTorch (recommended for systems without an NVIDIA GPU):**

   ```powershell
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Install the remaining dependencies:**

   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## Usage

### Interactive Manual Driving
Drive the car manually with `W`/`Up` (throttle), `S`/`Down` (brake), `A`/`Left` & `D`/`Right` (steer), `R` (reset), and `Esc` (quit):

```powershell
python main.py --mode preview --track circuit
python main.py --mode preview --track oval
```

### Train & Resume PPO (CPU)
Train a new PPO agent (default `60,000` timesteps) or resume from an existing checkpoint:

```powershell
python main.py --mode train --track circuit --timesteps 60000
python main.py --mode train --track circuit --timesteps 30000 --resume latest
```

### Integrated Autonomous Demo (Live Pygame + OpenCV Inset)
Watch the trained PPO driver or the closed-loop OpenCV Hybrid Vision driver complete laps with live Steering/Throttle/Brake gauges and the Picture-in-Picture OpenCV edge feed:

```powershell
python main.py --mode demo --driver ppo --track circuit --render
python main.py --mode demo --driver hybrid --track circuit --render
```

### Benchmark & Plotting
Run the full comparison (`Random` vs. `Baseline` vs. `PPO`) across clean/jittered starts and both track layouts (`logs/evaluation_results.csv`, `logs/training_curve.png`, `logs/policy_comparison.png`):

```powershell
python main.py --mode evaluate --episodes 5
```

### Additional Modes

```powershell
python main.py --mode baseline --track circuit --episodes 3 --render
python main.py --mode drive --track circuit --checkpoint best --episodes 1 --render
python main.py --mode perception --track circuit
```

### Automated Tests

```powershell
python -m pytest -v
```

---

## Benchmark Results

Measured on CPU (`Intel Core i5-12450H`, `8 GB RAM`, no GPU) after `60,416` training steps (~82 s training time) on `default_circuit`:

| Driver / Policy | Scenario | Completion | Off-Track | Lap Time | Avg Speed | Max Speed | Mean Reward | Steer Roughness (`|Δsteer|`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | `circuit_clean` | 0% | 0.00% | N/A (stalled) | 0.03 m/s | 0.21 m/s | -29.66 | 0.6622 |
| Rule-Based Baseline | `circuit_clean` | 100% | 0.00% | 41.56 s | 12.58 m/s | 19.56 m/s | 465.75 | 0.0069 |
| Hybrid Vision (`OpenCV + Telemetry`) | `circuit_clean` | 100% | 2.34% | 41.96 s | 11.90 m/s | 17.33 m/s | 358.03 | 0.0077 |
| **Trained PPO (`ppo_best.zip`)** | `circuit_clean` | **100%** | **0.00%** | **17.22 s** | **29.86 m/s** | **35.00 m/s** | **527.19** | 0.0280 |
| Rule-Based Baseline | `oval_clean` *(unseen)* | 100% | 0.00% | 33.58 s | 12.13 m/s | 20.86 m/s | 370.13 | 0.0072 |
| **Trained PPO (`ppo_best.zip`)** | `oval_clean` *(unseen)* | **100%** | **0.00%** | **13.94 s** | **28.66 m/s** | **35.00 m/s** | **419.26** | 0.0393 |

Across 5 jittered-start episodes (`±1.5 m` lateral offset, `±0.1 rad` heading), PPO maintained **100% lap completion** and **0.00% off-track** on both `default_circuit` (`17.23 s` mean) and the unseen `oval` (`13.97 s` mean). On 300 ego-camera frames, the OpenCV detector achieved **`1.000` confidence** and **`0.0352` normalized lateral offset MAE**.

---

## Known Limitations

- **Kinematic physics:** Models geometric steering and longitudinal drag without lateral tire slip, weight transfer, or surface friction loss.
- **Synthetic camera lighting:** `render_ego_camera()` renders clean flat lighting without shadows, glare, or perspective foreshortening.
- **Single-vehicle circuit:** Does not yet include opponent traffic cars or dynamic obstacles.
- **Structured vs. vision PPO:** The PPO agent trains on the 9-D structured state, while OpenCV perception drives `HybridVisionController`.

---

## Future Improvements

- Train PPO directly on the 8-D `HybridObservation` vector with camera noise augmentation.
- Upgrade `environment/physics.py` to a dynamic bicycle model with lateral tire force limits.
- Add procedural track generation and multi-agent traffic/obstacles for broader generalization.
