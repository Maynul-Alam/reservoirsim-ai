"""
Analytical validation tests for the reservoir simulator.

These tests compare numerical results against known analytical solutions
to prove the simulator is physically correct.
"""

import numpy as np
import pytest

# ============================================================
# CRITICAL: These imports MUST be at the top of the file!
# Without these, Python doesn't know what "Reservoir" is.
# ============================================================
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.solver.pressure_solver import simulate_time_step


def test_material_balance():
    """
    Test that the average pressure decline matches material balance.

    For a closed reservoir with constant rate production:
        avg_p(t) = p_i - (q * t) / (phi * V_b * c_t)
    """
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
    
    p_i = res.initial_pressure
    phi = res.porosity[0]
    ct = res.compressibility
    bulk_volume = res.bulk_volume.sum()
    
    well_rate = 0.001
    well_index = 0
    dt = 86400.0
    n_steps = 10
    
    for _ in range(n_steps):
        simulate_time_step(res, dt, well_rate, well_index)
    
    p_avg_numerical = np.mean(res.pressure)
    total_time = n_steps * dt
    pressure_drop = (well_rate * total_time) / (phi * bulk_volume * ct)
    p_avg_analytical = p_i - pressure_drop
    
    relative_error = abs(p_avg_numerical - p_avg_analytical) / p_avg_analytical
    
    assert relative_error < 0.005, (
        f"Material balance error: {relative_error:.2%}"
    )
    
    print(f"✅ Material balance test passed!")
    print(f"   Error: {relative_error:.4%}")


def test_pressure_profile_darcy():
    """
    Test that the pressure profile follows the correct physics for a closed reservoir.
    """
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
    
    well_rate = 0.001
    well_index = 0
    dt = 86400.0
    n_steps = 365
    
    for _ in range(n_steps):
        simulate_time_step(res, dt, well_rate, well_index)
    
    pressure = res.pressure
    centers = res.centers
    L = res.length
    k = res.permeability[0]
    mu = res.viscosity
    area = res.thickness * res.width
    
    # Analytical pressure profile for closed reservoir at steady state
    p_well = pressure[0]
    analytical_pressure = p_well + (well_rate * mu / (k * area)) * (centers - centers**2 / (2 * L))
    
    # Check if numerical profile matches analytical profile
    relative_error = np.abs(pressure - analytical_pressure) / np.max(np.abs(analytical_pressure))
    max_relative_error = np.max(relative_error)
    
    assert max_relative_error < 0.15, (
        f"Pressure profile error: {max_relative_error:.2%}"
    )
    
    # Check gradient behavior
    gradients = np.diff(pressure) / np.diff(centers)
    center_midpoints = (centers[:-1] + centers[1:]) / 2
    analytical_gradients = (well_rate * mu / (k * area)) * (1 - center_midpoints / L)
    
    correlation = np.corrcoef(gradients, analytical_gradients)[0, 1]
    assert correlation > 0.9, (
        f"Gradient correlation: {correlation:.4f} (should be > 0.9)"
    )
    
    print(f"✅ Darcy profile test passed!")
    print(f"   Max pressure error: {max_relative_error:.2%}")
    print(f"   Gradient correlation: {correlation:.4f}")