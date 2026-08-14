"""Well models and productivity index calculations."""

import numpy as np
from typing import Tuple, Optional


def calculate_productivity_index(
    permeability: float,
    thickness: float,
    viscosity: float,
    well_radius: float = 0.1,
    skin: float = 0.0,
    drainage_radius: Optional[float] = None,
    grid_spacing: Optional[float] = None,
) -> float:
    """
    Calculate Productivity Index using Peaceman's well model.

    Parameters
    ----------
    permeability : float
        Reservoir permeability (m²)
    thickness : float
        Reservoir thickness (m)
    viscosity : float
        Fluid viscosity (Pa·s)
    well_radius : float, default=0.1
        Wellbore radius (m)
    skin : float, default=0.0
        Skin factor (dimensionless)
    drainage_radius : float, optional
        Drainage radius (m). If not provided, calculated from grid_spacing.
    grid_spacing : float, optional
        Grid block spacing (m). Required if drainage_radius is not provided.

    Returns
    -------
    J : float
        Productivity Index (m³/(s·Pa))

    Notes
    -----
    Peaceman's formula: J = (2 * pi * k * h) / (mu * (ln(re/rw) + S))
    For 1D Cartesian grids, re = 0.158 * dx (Peaceman's equivalent radius).
    """
    if permeability <= 0:
        raise ValueError("Permeability must be positive")
    if thickness <= 0:
        raise ValueError("Thickness must be positive")
    if viscosity <= 0:
        raise ValueError("Viscosity must be positive")
    if well_radius <= 0:
        raise ValueError("Well radius must be positive")

    # Determine drainage radius
    if drainage_radius is None:
        if grid_spacing is None:
            raise ValueError("Either drainage_radius or grid_spacing must be provided")
        # Peaceman's equivalent radius for 1D Cartesian grid
        drainage_radius = 0.158 * grid_spacing
        print(f"Using Peaceman equivalent radius: re = {drainage_radius:.3f} m")
    else:
        if drainage_radius <= well_radius:
            raise ValueError("Drainage radius must be greater than well radius")

    # Calculate Productivity Index
    denominator = viscosity * (np.log(drainage_radius / well_radius) + skin)
    J = (2 * np.pi * permeability * thickness) / denominator

    return J


def calculate_rate_from_bhp(
    pressure_block: float,
    bhp: float,
    productivity_index: float,
) -> float:
    """
    Calculate well rate from BHP and PI.

    Parameters
    ----------
    pressure_block : float
        Pressure in the grid block containing the well (Pa)
    bhp : float
        Bottom-hole flowing pressure (Pa)
    productivity_index : float
        Productivity Index (m³/(s·Pa))

    Returns
    -------
    rate : float
        Production rate (m³/s, positive for production)

    Notes
    -----
    q = J * (p_block - p_bhp)
    If p_block < p_bhp, rate becomes negative (injection). For production wells,
    we cap at zero to avoid unphysical injection.
    """
    if productivity_index <= 0:
        raise ValueError("Productivity Index must be positive")

    rate = productivity_index * (pressure_block - bhp)

    # For production wells, prevent reverse flow (injection)
    if rate < 0:
        rate = 0.0

    return rate