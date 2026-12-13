# VR Shooter DES

![Environment to Graph](assets/map_to_graph.png)

*Example environment layout (left) and corresponding graph representation (right).*

## Overview
This project implements a discrete-event simulation framework for modeling school shooter behavior, informed by virtual reality (VR) experimental data. The system integrates:

- Discrete-event simulation (DES) of shooter dynamics
- Graph-based modeling of environments
- Learned behavioral policies via Graph Neural Networks (GNNs)
- Reinforcement learning (RL) agents for decision-making

The goal is to study and simulate shooter movement, decision processes, and intervention strategies in structured environments.

---

## Features
- Discrete-event simulation engine for event-driven modeling
- GNN-based probability modeling of movement and behavior
- Reinforcement learning (DQN/DDQN) for policy learning
- Support for multiple environment layouts and scenarios
- Precomputed path and statistics caching for fast execution

---

## Project Structure
```
.
├── src/
│   ├── des/        # Discrete-event simulation logic
│   ├── gnn/        # Graph neural network models
│   ├── rl/         # Reinforcement learning agents and environments
│   └── utils/      # Shared utilities
│
├── data/           # Generated caches and results (inputs are in vr-shooter-data)
│
├── models/         # Trained models
│   ├── gnn/
│   └── rl/
│
├── tests/          # Tests
│
├── README.md
├── pyproject.toml  # Dependencies and lint rules
└── .gitignore
```

---

## Setup

Needs Python 3.12 from [python.org](https://www.python.org). From the repository root, in Git Bash:

### 1. Create environment
```bash
python -m venv .venv
source .venv/Scripts/activate            # PowerShell: .\.venv\Scripts\Activate.ps1   Linux: .venv/bin/activate
```

### 2. Install dependencies
```bash
python -m pip install --upgrade pip      # pip 25.1+ is needed for --group
pip install --group all
```

Dependencies are listed in `pyproject.toml`. Everything runs on a CPU.

Check the install:
```bash
pytest                                   # pretrained models reproduce the recorded results
ruff check                               # lint
```

---

### 3. Get the data

The participant runs, building layouts and incident records are in
[vr-shooter-data](https://github.com/chrismcclurg/vr-shooter-data). Clone it next to this repository:

```bash
git clone https://github.com/chrismcclurg/vr-shooter-data ../vr-shooter-data
```

To keep it somewhere else, set `VR_SHOOTER_DATA` to its `data/` folder. The datasets `E2` and `E3`
are its `2023_no-robot` and `2024_no-robot` trajectories; `E4` and `E5` are
`2024_robot-aggressive-high` and `2024_robot-passive-high`.

---

## Usage

Run these from the repository root with the environment activated.

### Run DES
```bash
python -m src.des.main
```

### Train GNN model
Overwrites the weights in `models/gnn/model03/train/weights/`.
```bash
python -m src.gnn.train
```

### Train RL agent
Needs the shooter paths that `src.des.main` generates, so run that once first.
```bash
python -m src.rl.train
```

### Test GNN model on real data
```bash
python -m src.gnn.test_real
```

### Test GNN model on VR data
```bash
python -m src.gnn.test_sim
```

### Compare heuristic and RL policies
```bash
python -m src.rl.test
```

---

## Data

The participant runs, building layouts and incident records are not stored here; they are in
[vr-shooter-data](https://github.com/chrismcclurg/vr-shooter-data) (see [Get the data](#3-get-the-data)).

Included here:
- Precomputed cache for generated paths and node statistics
- Pretrained model weights (see [Models](#models))

---

## Cache

Precomputed paths and statistics may be included to accelerate simulation runtime.

These files:
- are derived from underlying data
- are not strictly required
- can be regenerated if needed (by running the DES with desired settings)

---

## Models

The `models/` directory contains PyTorch weights (`.pt`):
- GNN model, one file per cross-validation split
- RL policy and target networks

These are included to allow immediate use of pretrained models. They were converted from the original
TensorFlow 2.10 files, which are not kept in this repository. The converted models make the same predictions
as the originals on the participant test splits and the five real incidents, and the RL policy takes the
same actions.

A new training run uses different random initial weights in PyTorch than it did in TensorFlow, so its
numbers will differ slightly from the published ones.

---

## Reproducibility

The simulation pipeline consists of:
1. Environment and graph construction
2. Transition modeling (GNN)
3. Event modeling (Sampling, means)
4. Optional policy learning (RL)

Due to stochastic components, results may vary slightly across runs.

---

## Notes

- Cache and model artifacts are separated from source code
- The repository is intended as a **research codebase and reference implementation**

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{mcclurg2026develop,
  title={Developing a Discrete-Event Simulator of School Shooter Behavior from VR Data},
  author={McClurg, Christopher A and Wagner, Alan R},
  booktitle={2026 Annual Modeling and Simulation Conference (ANNSIM)},
  pages={1--13},
  year={2026},
  organization={IEEE}
}
```

Preprint: [arXiv:2602.06023](https://arxiv.org/abs/2602.06023)

---

## License

This project is licensed under the MIT License. See the LICENSE file for details.
