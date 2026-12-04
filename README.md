# 🏎️ Autonomous Racing AI

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Stable--Baselines3](https://img.shields.io/badge/SB3-PPO-2E8B57?style=for-the-badge)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Env-0081A7?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame-2D%20Sim-FF9F1C?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-44%20Passing-2EA44F?style=for-the-badge)

> A modular, CPU-friendly **Reinforcement Learning** and **Computer Vision** project where an autonomous agent learns to race around closed circuits from scratch—combining a custom 2D kinematic simulator, Gymnasium, Stable-Baselines3 (PPO), Pygame, and OpenCV.

---

## ✨ Key Features

- 🛣️ **Custom 2D Racing Simulator:** Smooth closed Catmull-Rom circuits and oval layouts with exact track-relative coordinates (`lateral_offset`, `heading_error`, `progress`), off-track detection, and wrap-around lap timing.
- ⚙️ **Kinematic Bicycle Physics:** Fixed-timestep (`50 Hz`, `dt = 0.02 s`) vehicle dynamics with steering limits, throttle/brake integration, and rolling/aerodynamic drag—fully decoupled from rendering.
- 🎮 **Gymnasium Environment (`RacingEnv`):** Continuous 3-DoF control (`[steering, throttle, brake]`), normalized 9-feature observation space with road lookahead angles, and anti-exploit reward shaping verified by `check_env()`.
- 🧠 **CPU-Friendly PPO Driver:** Lightweight `[64, 64]` Actor-Critic MLPs trained entirely on CPU via Stable-Baselines3 with `Monitor` logging, best-model checkpointing, and resume support.
- 👁️ **OpenCV Hybrid Perception:** Classical `160×120` forward ego-camera preprocessing (grayscale, Gaussian blur, Canny edges, corridor ROI masking) and scan-band road geometry estimation fused with onboard vehicle telemetry.
- 🧭 **Rule-Based & Vision Baselines:** Includes a PD + lookahead structured controller (`BaselineController`) and a closed-loop vision+telemetry controller (`HybridVisionController`) for fair benchmarking.
- 📊 **Automated Evaluation & Visualization:** Reproducible multi-scenario benchmarking across clean/perturbed starts and unseen track layouts, exporting Pandas CSV reports, Matplotlib charts, and live Pygame telemetry overlays.

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    SIM["⚙️ 2D Track & Kinematic Physics"] -->|"9-D Structured State"| ENV["🎮 Gymnasium RacingEnv"]
    ENV --> PPO["🧠 CPU PPO Agent (Actor-Critic)"]
    ENV --> BASE["🧭 Baseline Controller"]
    SIM -->|"160x120 Ego Camera"| CV["👁️ OpenCV Perception (ROI + Canny)"]
    SIM -->|"Speed / Steer / Yaw"| CV
    CV -->|"8-D Hybrid Vector"| HYB["🤖 Hybrid Vision Controller"]
    PPO --> SIM
    BASE --> SIM
    HYB --> SIM
    SIM --> VIS["🖥️ Pygame Renderer + Live HUD"]
    ENV --> EVAL["📊 Evaluation & Matplotlib Reports"]

    style SIM fill:#1f3b4d,stroke:#4ea8de,color:#ffffff
    style ENV fill:#1b4332,stroke:#52b788,color:#ffffff
    style PPO fill:#7f1d1d,stroke:#f87171,color:#ffffff
    style BASE fill:#3b2f63,stroke:#a78bfa,color:#ffffff
    style CV fill:#4a2545,stroke:#f472b6,color:#ffffff
    style HYB fill:#78350f,stroke:#fbbf24,color:#ffffff
    style VIS fill:#1e293b,stroke:#94a3b8,color:#ffffff
    style EVAL fill:#0f4c5c,stroke:#38bdf8,color:#ffffff
```

> [!NOTE]
> For a complete conceptual walkthrough, architecture breakdown, file-by-file tables, glossary, and interview Q&A, see **[EXPLANATION.md](EXPLANATION.md)**.

---

## 📁 Project Structure

```text
autonomous-racing-ai/
├── 🧠 agent/                  # CPU-friendly PPO policy, SB3 wrapper, checkpoint manager
├── ⚙️ configs/                # Default seed, paths, logging, and PPO hyperparameters
├── 🧭 controllers/            # Rule-based BaselineController & HybridVisionController
├── 🏎️ environment/            # Track geometry, Vehicle state, bicycle physics, RacingEnv
├── 📊 evaluation/             # Shared rollout metrics, multi-track benchmarks, Matplotlib plots
├── 👁️ perception/             # OpenCV preprocessing, road boundary detection, hybrid fusion
├── 🏋️ training/               # Config loader, training callbacks, Monitor-wrapped PPO trainer
├── 🖥️ visualization/          # Decoupled Pygame renderer, HUD gauges, ego-camera capture
├── 🧪 tests/                  # 44 automated unit & integration tests across all modules
├── 📘 EXPLANATION.md          # Complete project learning guide
├── 🚀 main.py                 # Unified CLI entry point
└── 📦 requirements.txt        # Minimal CPU-only dependencies
```

---

## 🚀 Installation

Requires **Python 3.10–3.12** (tested on **Python 3.12.10**, Windows 11, CPU-only).

1. **Clone the repository and create a virtual environment:**

   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install CPU-only PyTorch (recommended on systems without an NVIDIA GPU):**

   ```powershell
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Install the remaining dependencies:**

   ```powershell
   python -m pip install -r requirements.txt
   ```

> [!TIP]
> Installing `torch` from PyTorch's CPU wheel index downloads `~127 MB` instead of the `2+ GB` CUDA bundle—ideal for CPU-only laptops.

---

## 🎮 Usage

### 🕹️ Interactive Manual Driving
Drive manually with `W`/`Up` (throttle), `S`/`Down` (brake), `A`/`Left` & `D`/`Right` (steer), `R` (reset), and `Esc` (quit):

```powershell
python main.py --mode preview --track circuit
python main.py --mode preview --track oval
```

### 🏋️ Train & Resume PPO (CPU)
Train a new PPO agent (default `60,000` timesteps) or resume from a saved checkpoint:

```powershell
python main.py --mode train --track circuit --timesteps 60000
python main.py --mode train --track circuit --timesteps 30000 --resume latest
```

### 🏁 Integrated Autonomous Demo (Live Pygame + OpenCV Inset)
Watch the trained PPO driver or the closed-loop OpenCV Hybrid Vision driver race with live Steering/Throttle/Brake gauges and the Picture-in-Picture OpenCV edge feed:

```powershell
python main.py --mode demo --driver ppo --track circuit --render
python main.py --mode demo --driver hybrid --track circuit --render
```

### 📈 Benchmark, Perception & Tests

```powershell
# Multi-scenario Random vs. Baseline vs. PPO benchmark (CSV + PNG plots)
python main.py --mode evaluate --episodes 5

# Other standalone modes
python main.py --mode baseline --track circuit --episodes 3 --render
python main.py --mode drive --track circuit --checkpoint best --episodes 1 --render
python main.py --mode perception --track circuit

# Run full test suite (44 tests)
python -m pytest -v
```

---

## 📊 Benchmark Results

Measured on CPU (`Intel Core i5-12450H`, `8 GB RAM`, no GPU) after `60,416` training steps (~82 s training time) on `default_circuit`:

| Driver / Policy | Scenario | Completion | Off-Track | Lap Time | Avg Speed | Max Speed | Mean Reward | Steer Roughness (`|Δsteer|`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🎲 Random | `circuit_clean` | 0% | 0.00% | N/A *(stalled)* | 0.03 m/s | 0.21 m/s | -29.66 | 0.6622 |
| 🧭 Rule-Based Baseline | `circuit_clean` | 100% | 0.00% | 41.56 s | 12.58 m/s | 19.56 m/s | 465.75 | **0.0069** |
| 👁️ Hybrid Vision (`OpenCV + Telemetry`) | `circuit_clean` | 100% | 2.34% | 41.96 s | 11.90 m/s | 17.33 m/s | 358.03 | 0.0077 |
| 🏆 **Trained PPO (`ppo_best.zip`)** | `circuit_clean` | **100%** | **0.00%** | **17.22 s** | **29.86 m/s** | **35.00 m/s** | **527.19** | 0.0280 |
| 🧭 Rule-Based Baseline | `oval_clean` *(unseen)* | 100% | 0.00% | 33.58 s | 12.13 m/s | 20.86 m/s | 370.13 | **0.0072** |
| 🏆 **Trained PPO (`ppo_best.zip`)** | `oval_clean` *(unseen)* | **100%** | **0.00%** | **13.94 s** | **28.66 m/s** | **35.00 m/s** | **419.26** | 0.0393 |

- ✅ **Generalization across jittered starts (`±1.5 m`, `±0.1 rad`, 5 episodes):** PPO achieved **100% lap completion** and **0.00% off-track** on both `default_circuit` (`17.23 s` mean) and the unseen `oval` (`13.97 s` mean).
- ✅ **OpenCV accuracy (300 ego-camera frames):** `1.000` detection confidence and `0.0352` normalized lateral offset MAE.

### 🖼️ Visual Results

| Training Progress | Policy Comparison |
| :---: | :---: |
| ![PPO Training Curve](logs/training_curve.png) | ![Policy Comparison](logs/policy_comparison.png) |

**OpenCV Road Boundary & Center Detection:**

![OpenCV Perception Debug](logs/perception_debug.png)

---

## ⚠️ Known Limitations

- **Kinematic physics:** Models geometric steering and longitudinal drag without lateral tire slip, weight transfer, or surface friction loss.
- **Synthetic camera lighting:** `render_ego_camera()` renders clean flat lighting without shadows, glare, or perspective foreshortening.
- **Single-vehicle circuit:** Does not yet include opponent traffic cars or dynamic obstacles.
- **Structured vs. vision PPO:** The PPO agent trains on the 9-D structured state, while OpenCV perception drives `HybridVisionController`.

---

## 🔮 Future Improvements

- Train PPO directly on the 8-D `HybridObservation` vector with camera noise augmentation.
- Upgrade `environment/physics.py` to a dynamic bicycle model with lateral tire force limits.
- Add procedural track generation and multi-agent traffic/obstacles for broader generalization.
