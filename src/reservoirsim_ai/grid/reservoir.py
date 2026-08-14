"""Reservoir properties and state."""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# Add this import line to bring in the grid creation function
from reservoirsim_ai.grid.grid import create_1d_grid


@dataclass
class Reservoir:
    """1D reservoir model with grid, properties, and state."""
    
    # Grid geometry
    nx: int
    length: float
    dx: float
    centers: np.ndarray
    thickness: float
    width: float
    
    # Rock properties (arrays of length nx)
    porosity: np.ndarray
    permeability: np.ndarray
    
    # Fluid properties (scalars, homogeneous)
    viscosity: float
    compressibility: float  # total compressibility (fluid + rock)
    formation_volume_factor: float
    
    # Initial condition
    initial_pressure: float
    
    # Current state (will be updated during simulation)
    pressure: np.ndarray = field(init=False)
    
    # Derived properties (computed on init)
    bulk_volume: np.ndarray = field(init=False)
    pore_volume: np.ndarray = field(init=False)
    
    def __post_init__(self):
        """Compute derived properties and initialize state."""
        # Validate dimensions
        if self.porosity.shape != (self.nx,):
            raise ValueError(f"Porosity array must have shape ({self.nx},)")
        if self.permeability.shape != (self.nx,):
            raise ValueError(f"Permeability array must have shape ({self.nx},)")
        
        # Compute volumes
        self.bulk_volume = np.full(self.nx, self.dx * self.thickness * self.width)
        self.pore_volume = self.porosity * self.bulk_volume
        
        # Initialize pressure state
        self.pressure = np.full(self.nx, self.initial_pressure)
    
    def reset(self) -> None:
        """Reset pressure to initial condition."""
        self.pressure = np.full(self.nx, self.initial_pressure)
    
    @classmethod
    def from_config(cls, config: dict) -> "Reservoir":
        """
        Factory method to create Reservoir from configuration dictionary.
        
        This allows us to load parameters from the YAML config file.
        """
        # Extract grid
        length = config["reservoir"]["length"]
        nx = config["reservoir"]["nx"]
        thickness = config["reservoir"]["thickness"]
        width = config["reservoir"]["width"]
        
        # Create grid
        centers, dx = create_1d_grid(length, nx)
        
        # Extract properties (homogeneous, but stored as arrays for extensibility)
        porosity = np.full(nx, config["reservoir"]["porosity"])
        permeability = np.full(nx, config["reservoir"]["permeability"])
        
        # Fluid properties
        viscosity = config["fluid"]["viscosity"]
        total_compressibility = config["fluid"]["compressibility"] + config["rock"]["compressibility"]
        b_factor = config["fluid"]["formation_volume_factor"]
        
        # Initial pressure
        initial_pressure = config["initial"]["pressure"]
        
        return cls(
            nx=nx,
            length=length,
            dx=dx,
            centers=centers,
            thickness=thickness,
            width=width,
            porosity=porosity,
            permeability=permeability,
            viscosity=viscosity,
            compressibility=total_compressibility,
            formation_volume_factor=b_factor,
            initial_pressure=initial_pressure,
        )