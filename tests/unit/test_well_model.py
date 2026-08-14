"""Unit tests for well model and BHP control."""

import pytest
import numpy as np
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.solver.pressure_solver import simulate_time_step_bhp
from reservoirsim_ai.wells.well import calculate_productivity_index, calculate_rate_from_bhp


def test_productivity_index():
    """Test PI calculation with Peaceman's formula."""
    k = 1.0e-13  # 100 mD
    h = 10.0
    mu = 0.001
    rw = 0.1
    dx = 50.0  # grid spacing

    J = calculate_productivity_index(k, h, mu, rw, grid_spacing=dx)

    # Expected PI: 2*pi*k*h / (mu * ln(re/rw))
    re = 0.158 * dx  # 7.9 m
    expected_J = (2 * np.pi * k * h) / (mu * np.log(re / rw))

    assert J > 0
    assert abs(J - expected_J) / expected_J < 1e-10


def test_rate_from_bhp():
    """Test rate calculation from BHP."""
    p_block = 20.0e6  # 20 MPa
    bhp = 18.0e6      # 18 MPa
    J = 1.0e-10       # PI

    rate = calculate_rate_from_bhp(p_block, bhp, J)

    # Expected: q = J * (p_block - bhp) = 1e-10 * 2e6 = 2e-4 m³/s
    expected_rate = 2.0e-4
    assert rate == expected_rate

    # Test zero rate when BHP equals block pressure
    rate_zero = calculate_rate_from_bhp(p_block, p_block, J)
    assert rate_zero == 0.0

    # Test capping at zero when BHP > block pressure (injection prevented)
    rate_injection = calculate_rate_from_bhp(p_block, 22.0e6, J)
    assert rate_injection == 0.0


def test_bhp_simulation_behavior():
    """
    Test that BHP simulation produces physical behavior.

    Expected physics:
    1. When p_block > bhp, rate is positive (production)
    2. When p_block < bhp, rate is zero (well stops)
    3. After well stops, pressure may recover (re-equilibration), causing
       intermittent production. This is physically correct.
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

    # Set BHP slightly below initial pressure
    bhp = 19.0e6
    well_index = 0
    dt = 86400.0  # 1 day
    n_steps = 15  # 15 days to see intermittent behavior

    rates = []
    pressures = []

    for _ in range(n_steps):
        rate = simulate_time_step_bhp(res, dt, bhp, well_index)
        rates.append(rate)
        pressures.append(res.pressure[well_index])

    # 1. Check that initial rate is positive
    assert rates[0] > 0, f"Initial rate should be positive, got {rates[0]}"

    # 2. Check that all rates are non-negative (no injection)
    assert all(r >= 0 for r in rates), "All rates should be non-negative"

    # 3. Check that the well produces at some point (total production > 0)
    total_production = sum(rates) * dt
    assert total_production > 0, "Total production should be positive"

    # 4. Check that pressure is physically reasonable
    # Pressure should not exceed initial pressure (no injection)
    assert max(pressures) <= config["initial"]["pressure"] * 1.01, "Pressure exceeded initial (injection detected)"

    # 5. Check that pressure stays above a reasonable minimum
    # Physical: pressure should not drop below BHP by more than 20%
    min_pressure = min(pressures)
    assert min_pressure >= bhp * 0.8, f"Pressure dropped too far below BHP: {min_pressure/1e6:.2f} MPa"

    # 6. Check that the rate trend is generally declining over time
    # Use the first half and second half average rates
    half_point = len(rates) // 2
    first_half_avg = np.mean(rates[:half_point])
    second_half_avg = np.mean(rates[half_point:])
    # The average rate should decline (depletion effect)
    # Allow occasional increases due to pressure recovery
    assert first_half_avg > second_half_avg, (
        f"Average rate increased from {first_half_avg:.4e} to {second_half_avg:.4e} - "
        "depletion effect not observed"
    )

    print(f"✅ BHP simulation test passed!")
    print(f"   Initial rate: {rates[0]:.6e} m³/s")
    print(f"   Final rate: {rates[-1]:.6e} m³/s")
    print(f"   Initial pressure: {pressures[0]/1e6:.2f} MPa")
    print(f"   Final pressure: {pressures[-1]/1e6:.2f} MPa")
    print(f"   Total production: {total_production:.2f} m³")
    print(f"   First half avg rate: {first_half_avg:.6e} m³/s")
    print(f"   Second half avg rate: {second_half_avg:.6e} m³/s")


# ============================================================
# This allows you to run the test file directly with Python
# ============================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])