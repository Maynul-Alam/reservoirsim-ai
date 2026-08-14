# ReservoirSim AI

**Physics-Based Reservoir Simulation, History Matching & ML-Assisted Production Optimization.**

This repository contains a modular, research-oriented 1D single-phase reservoir simulator built in Python. It integrates:

- Implicit finite-difference numerical solver
- Synthetic data generation
- History matching (parameter estimation)
- Sensitivity analysis
- Forecasting
- Machine learning surrogate modeling

## Project Status

🚧 Under active development. Stage 3 (Project Setup) completed.

## Installation

```bash
git clone https://github.com/yourusername/reservoirsim-ai.git
cd reservoirsim-ai
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt


---

## 5. Configuration Management

Hard-coding parameters (like grid size, permeability, time steps) inside Python scripts leads to fragile, unreproducible code. We will use a **YAML configuration file** for all physical and numerical parameters.

Create the directory:
```bash
mkdir -p configs