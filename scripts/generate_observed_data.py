"""
Generate synthetic observed data for history matching.
"""

import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

import pandas as pd
from reservoirsim_ai.data_generation.synthetic_data import generate_synthetic_data
from reservoirsim_ai.simulation.simulation import SimulationConfig

# True reservoir properties (we will try to recover these later)
reservoir_config = {
    "reservoir": {
        "length": 1000.0,
        "nx": 20,
        "porosity": 0.20,          # True porosity
        "permeability": 1.0e-13,   # True permeability (100 mD)
        "thickness": 10.0,
        "width": 100.0,
    },
    "fluid": {
        "viscosity": 0.001,
        "compressibility": 1.0e-9,
        "formation_volume_factor": 1.0,
    },
    "rock": {
        "compressibility": 1.0e-10,
    },
    "initial": {
        "pressure": 20.0e6,        # True initial pressure
    }
}

# Simulation settings
sim_config = SimulationConfig(
    total_time=100 * 86400,   # 100 days
    time_step=86400,          # 1 day
    well_index=0,
    well_type='bhp',
    bhp=18.0e6,               # 18 MPa BHP
    output_interval=1,
)

# Generate observed data with 5% noise
df_observed, true_params = generate_synthetic_data(
    reservoir_config,
    sim_config,
    noise_std=0.05,
    seed=42
)

# Save to CSV
df_observed.to_csv('data/synthetic/observed_data.csv', index=False)

print("✅ Synthetic data generated and saved!")
print(f"   File: data/synthetic/observed_data.csv")
print(f"   Data points: {len(df_observed)}")
print(f"\n📊 True Parameters (for validation):")
for key, value in true_params.items():
    print(f"   {key}: {value}")
print(f"\n📈 First 5 rows:")
print(df_observed[['time', 'pressure_mpa', 'rate_m3d', 'cumulative']].head())