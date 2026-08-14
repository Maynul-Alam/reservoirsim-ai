"""Pressure solver using implicit finite difference."""

import numpy as np
from typing import Tuple

from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.solver.tridiagonal import thomas_solver
from reservoirsim_ai.wells.well import calculate_productivity_index, calculate_rate_from_bhp


def build_tridiagonal_system(
    reservoir: Reservoir,
    dt: float,
    source_terms: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the tridiagonal system for the pressure equation.

    Parameters
    ----------
    reservoir : Reservoir
        Reservoir model with current pressure state.
    dt : float
        Time step size (seconds).
    source_terms : np.ndarray
        Source/sink terms for each grid block (1/s).

    Returns
    -------
    lower : np.ndarray
        Lower diagonal (size n-1)
    main : np.ndarray
        Main diagonal (size n)
    upper : np.ndarray
        Upper diagonal (size n-1)
    rhs : np.ndarray
        Right-hand side vector (size n)
    """
    nx = reservoir.nx
    dx = reservoir.dx
    k = reservoir.permeability
    phi = reservoir.porosity
    mu = reservoir.viscosity
    ct = reservoir.compressibility

    # Coefficients
    a = k / (mu * dx * dx)  # Transmissibility coefficient
    b = phi * ct / dt       # Storage coefficient

    # Initialize arrays
    main = np.zeros(nx)
    upper = np.zeros(nx - 1)
    lower = np.zeros(nx - 1)
    rhs = np.zeros(nx)

    # Current pressure (known from previous time step)
    p_old = reservoir.pressure

    # Build interior blocks (i = 1 to nx-2)
    for i in range(1, nx - 1):
        lower[i - 1] = -a[i]
        main[i] = 2.0 * a[i] + b[i]
        upper[i] = -a[i]
        rhs[i] = b[i] * p_old[i] + source_terms[i]

    # Left boundary (i = 0) - No-flow (Neumann)
    # For no-flow, we eliminate the term from the ghost block
    # The equation becomes: (a[0] + b[0]) * p0 - a[0] * p1 = b[0] * p_old[0] + q[0]
    main[0] = a[0] + b[0]
    upper[0] = -a[0]
    rhs[0] = b[0] * p_old[0] + source_terms[0]

    # Right boundary (i = nx-1) - No-flow (Neumann)
    # The equation becomes: -a[nx-1] * p[nx-2] + (a[nx-1] + b[nx-1]) * p[nx-1] = b[nx-1] * p_old[nx-1] + q[nx-1]
    lower[-1] = -a[-1]
    main[-1] = a[-1] + b[-1]
    rhs[-1] = b[-1] * p_old[-1] + source_terms[-1]

    return lower, main, upper, rhs


def solve_pressure(
    reservoir: Reservoir,
    dt: float,
    source_terms: np.ndarray
) -> np.ndarray:
    """
    Solve for pressure at new time step.

    Parameters
    ----------
    reservoir : Reservoir
        Reservoir model with current pressure state.
    dt : float
        Time step size (seconds).
    source_terms : np.ndarray
        Source/sink terms for each grid block (1/s).

    Returns
    -------
    p_new : np.ndarray
        Pressure at new time step.
    """
    lower, main, upper, rhs = build_tridiagonal_system(
        reservoir, dt, source_terms
    )

    p_new = thomas_solver(lower, main, upper, rhs)

    return p_new


def simulate_time_step(
    reservoir: Reservoir,
    dt: float,
    well_rate: float,
    well_index: int
) -> None:
    """
    Advance reservoir by one time step with constant rate well control.

    Parameters
    ----------
    reservoir : Reservoir
        Reservoir model (updated in-place).
    dt : float
        Time step size (seconds).
    well_rate : float
        Well production rate (m³/s, positive for production).
    well_index : int
        Grid block index containing the well.
    """
    nx = reservoir.nx

    # Build source terms
    source_terms = np.zeros(nx)

    # Well is a sink (negative source)
    # q = -rate / (dx * thickness * width)  # volume per bulk volume per second
    dx = reservoir.dx
    thickness = reservoir.thickness
    width = reservoir.width
    bulk_volume = dx * thickness * width

    source_terms[well_index] = -well_rate / bulk_volume

    # Solve for new pressure
    p_new = solve_pressure(reservoir, dt, source_terms)

    # Update reservoir state
    reservoir.pressure = p_new


def simulate_time_step_bhp(
    reservoir: Reservoir,
    dt: float,
    bhp: float,
    well_index: int,
    well_radius: float = 0.1,
    skin: float = 0.0,
) -> float:
    """
    Advance reservoir by one time step with constant BHP well control.

    Parameters
    ----------
    reservoir : Reservoir
        Reservoir model (updated in-place).
    dt : float
        Time step size (seconds).
    bhp : float
        Bottom-hole flowing pressure (Pa).
    well_index : int
        Grid block index containing the well.
    well_radius : float, default=0.1
        Wellbore radius (m).
    skin : float, default=0.0
        Skin factor.

    Returns
    -------
    rate : float
        The production rate during this time step (m³/s, positive for production).
    """
    # Calculate Productivity Index
    # Use Peaceman's formula with equivalent radius
    grid_spacing = reservoir.dx
    permeability = reservoir.permeability[well_index]
    thickness = reservoir.thickness
    viscosity = reservoir.viscosity

    J = calculate_productivity_index(
        permeability=permeability,
        thickness=thickness,
        viscosity=viscosity,
        well_radius=well_radius,
        skin=skin,
        grid_spacing=grid_spacing,
    )

    # Current pressure in the well block
    p_block = reservoir.pressure[well_index]

    # Calculate rate from BHP
    rate = calculate_rate_from_bhp(p_block, bhp, J)

    # Apply rate as a source/sink term
    # Build source terms array
    nx = reservoir.nx
    source_terms = np.zeros(nx)

    # Convert rate to source term (volume per bulk volume per second)
    dx = reservoir.dx
    thickness = reservoir.thickness
    width = reservoir.width
    bulk_volume = dx * thickness * width

    source_terms[well_index] = -rate / bulk_volume  # Negative for production

    # Solve for new pressure
    p_new = solve_pressure(reservoir, dt, source_terms)

    # Update reservoir state
    reservoir.pressure = p_new

    return rate