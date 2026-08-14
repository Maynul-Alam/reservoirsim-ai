"""Unit tests for forward simulation."""

import pytest
import numpy as np
import pandas as pd
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import Simulation, SimulationConfig, run_simulation


def test_simulation_constant_rate():
    """Test forward simulation with constant rate."""
    config = {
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
    
    res = Reservoir.from_config(config)
    
    # Setup simulation
    sim_config = SimulationConfig(
        total_time=10 * 86400,  # 10 days
        time_step=86400,        # 1 day
        well_index=0,
        well_type='rate',
        rate=0.001,             # m³/s
        output_interval=1,
    )
    
    df = run_simulation(res, sim_config)
    
    # Check results
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 11  # time 0 + 10 steps
    assert 'time' in df.columns
    assert 'pressure' in df.columns
    assert 'rate' in df.columns
    assert 'cumulative' in df.columns
    
    # Check that pressure declines
    assert df['pressure'].iloc[0] > df['pressure'].iloc[-1]
    
    # Check that cumulative production increases
    assert df['cumulative'].iloc[-1] > df['cumulative'].iloc[0]
    
    # Check that rate is constant (for rate control)
    rates = df['rate'].iloc[1:]  # Skip time 0
    assert all(np.isclose(r, 0.001) for r in rates)
    
    print(f"✅ Constant rate simulation test passed!")
    print(f"   Final pressure: {df['pressure'].iloc[-1]/1e6:.2f} MPa")
    print(f"   Cumulative production: {df['cumulative'].iloc[-1]:.2f} m³")


def test_simulation_bhp():
    """Test forward simulation with BHP control."""
    config = {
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
    
    res = Reservoir.from_config(config)
    
    # Setup simulation with BHP
    sim_config = SimulationConfig(
        total_time=10 * 86400,  # 10 days
        time_step=86400,        # 1 day
        well_index=0,
        well_type='bhp',
        bhp=19.0e6,             # 19 MPa
        well_radius=0.1,
        skin=0.0,
        output_interval=1,
    )
    
    df = run_simulation(res, sim_config)
    
    # Check results
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 11
    
    # Check that pressure declines (overall trend)
    assert df['pressure'].iloc[0] > df['pressure'].iloc[-1]
    
    # Check that cumulative production increases
    assert df['cumulative'].iloc[-1] > df['cumulative'].iloc[0]
    
    # Check that rates are non-negative
    assert all(r >= 0 for r in df['rate'])
    
    # Check that at least some production occurred
    assert df['cumulative'].iloc[-1] > 0
    
    print(f"✅ BHP simulation test passed!")
    print(f"   Final pressure: {df['pressure'].iloc[-1]/1e6:.2f} MPa")
    print(f"   Cumulative production: {df['cumulative'].iloc[-1]:.2f} m³")
    print(f"   Max rate: {max(df['rate']):.6e} m³/s")
    print(f"   Min rate: {min(df['rate']):.6e} m³/s")


def test_simulation_pressure_profiles():
    """Test that pressure profiles are saved correctly."""
    config = {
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
    
    res = Reservoir.from_config(config)
    
    sim_config = SimulationConfig(
        total_time=5 * 86400,
        time_step=86400,
        well_index=0,
        well_type='rate',
        rate=0.001,
        output_interval=1,
    )
    
    sim = Simulation(res, sim_config)
    df = sim.run()
    profiles = sim.get_pressure_profiles()
    
    # Check profiles
    assert len(profiles) == len(df)  # One profile per output step
    assert profiles[0][0] == 0.0  # First profile at time 0
    assert len(profiles[0][1]) == res.nx  # One pressure value per grid block
    
    # Check that profiles change over time
    first_profile = profiles[0][1]
    last_profile = profiles[-1][1]
    # At least some pressure change should occur
    assert np.any(first_profile != last_profile)
    
    print(f"✅ Pressure profiles test passed!")
    print(f"   Number of profiles: {len(profiles)}")
    print(f"   Grid blocks: {len(profiles[0][1])}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])