"""Unit tests for pressure solver."""

import pytest
import numpy as np
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.solver.pressure_solver import (
    build_tridiagonal_system,
    solve_pressure,
    simulate_time_step
)


def test_no_flow_no_production():
    """Test that pressure remains constant with no production."""
    config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 10,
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
    initial_pressure = res.pressure.copy()
    
    # Take a time step with no production
    dt = 86400.0  # 1 day
    well_rate = 0.0
    well_index = 0
    
    simulate_time_step(res, dt, well_rate, well_index)
    
    # Pressure should remain unchanged
    np.testing.assert_allclose(res.pressure, initial_pressure, rtol=1e-10)


def test_tridiagonal_system_structure():
    """Test that tridiagonal system has correct structure."""
    config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 10,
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
    dt = 86400.0
    source_terms = np.zeros(res.nx)
    
    lower, main, upper, rhs = build_tridiagonal_system(res, dt, source_terms)
    
    # Check lengths
    assert len(lower) == res.nx - 1
    assert len(main) == res.nx
    assert len(upper) == res.nx - 1
    assert len(rhs) == res.nx
    
    # Check main diagonal is positive
    assert np.all(main > 0)
    
    # Check upper/lower diagonals are negative (or zero for boundaries)
    assert np.all(upper <= 0)
    assert np.all(lower <= 0)