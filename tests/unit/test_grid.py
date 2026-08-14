import pytest
import numpy as np
from reservoirsim_ai.grid.grid import create_1d_grid
from reservoirsim_ai.grid.reservoir import Reservoir


def test_create_1d_grid():
    """Test grid generation."""
    centers, dx = create_1d_grid(100.0, 10)
    
    assert dx == 10.0
    assert len(centers) == 10
    assert centers[0] == 5.0
    assert centers[-1] == 95.0
    assert np.allclose(np.diff(centers), dx)


def test_reservoir_initialization():
    """Test reservoir model creation."""
    config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 50,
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
    
    assert res.nx == 50
    assert res.dx == 20.0  # 1000 / 50
    assert res.centers[0] == 10.0
    assert res.centers[-1] == 990.0
    assert res.pressure.shape == (50,)
    assert np.all(res.pressure == 20.0e6)
    assert res.bulk_volume.shape == (50,)
    assert res.bulk_volume[0] == 20.0 * 10.0 * 100.0  # dx * h * w
    assert res.pore_volume[0] == 0.20 * res.bulk_volume[0]