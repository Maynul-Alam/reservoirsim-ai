"""Unit tests for synthetic data generation."""

import pytest
import numpy as np
import pandas as pd
from reservoirsim_ai.data_generation.synthetic_data import (
    generate_synthetic_data,
    add_missing_observations
)
from reservoirsim_ai.simulation.simulation import SimulationConfig


def test_generate_synthetic_data():
    """Test synthetic data generation."""
    reservoir_config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 20,
            "porosity": 0.20,
            "permeability": 1.0e-13,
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
            "pressure": 20.0e6,
        }
    }
    
    sim_config = SimulationConfig(
        total_time=30 * 86400,  # 30 days
        time_step=86400,        # 1 day
        well_index=0,
        well_type='rate',
        rate=0.001,
        output_interval=1,
    )
    
    df, true_params = generate_synthetic_data(
        reservoir_config,
        sim_config,
        noise_std=0.05,
        seed=42
    )
    
    # Check data
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 31  # time 0 + 30 steps
    assert 'time' in df.columns
    assert 'pressure' in df.columns
    assert 'rate' in df.columns
    assert 'cumulative' in df.columns
    
    # Check true parameters
    assert 'permeability' in true_params
    assert 'porosity' in true_params
    
    # Check that noise was added
    assert not np.allclose(df['pressure'], 20.0e6)
    
    print(f"✅ Synthetic data test passed!")
    print(f"   Data points: {len(df)}")
    print(f"   True porosity: {true_params['porosity']:.2f}")
    print(f"   True permeability: {true_params['permeability']:.2e}")


def test_missing_observations():
    """Test adding missing observations."""
    reservoir_config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 20,
            "porosity": 0.20,
            "permeability": 1.0e-13,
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
            "pressure": 20.0e6,
        }
    }
    
    sim_config = SimulationConfig(
        total_time=30 * 86400,
        time_step=86400,
        well_index=0,
        well_type='rate',
        rate=0.001,
        output_interval=1,
    )
    
    df, _ = generate_synthetic_data(
        reservoir_config,
        sim_config,
        noise_std=0.05,
        seed=42
    )
    
    df_missing = add_missing_observations(df, fraction_missing=0.2)
    
    # Check that some values are missing
    n_missing = df_missing['pressure'].isna().sum() + df_missing['rate'].isna().sum()
    assert n_missing > 0
    
    print(f"✅ Missing observations test passed!")
    print(f"   Missing pressure values: {df_missing['pressure'].isna().sum()}")
    print(f"   Missing rate values: {df_missing['rate'].isna().sum()}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])