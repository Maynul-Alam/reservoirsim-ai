"""Grid generation and geometry calculations."""

import numpy as np
from typing import Tuple


def create_1d_grid(length: float, nx: int) -> Tuple[np.ndarray, float]:
    """
    Create a 1D block-centered grid.
    
    Parameters
    ----------
    length : float
        Total reservoir length (m).
    nx : int
        Number of grid blocks.
    
    Returns
    -------
    centers : np.ndarray
        Array of block center positions (m), shape (nx,).
    dx : float
        Grid block spacing (m).
    """
    if nx <= 0:
        raise ValueError("Number of grid blocks must be positive.")
    if length <= 0:
        raise ValueError("Reservoir length must be positive.")
    
    dx = length / nx
    centers = np.array([(i + 0.5) * dx for i in range(nx)])
    return centers, dx