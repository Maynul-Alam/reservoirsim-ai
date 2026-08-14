"""Forward simulation orchestration.

This module provides the main simulation engine that coordinates
grid, reservoir, solver, and well model into a complete simulation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field

from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.solver.pressure_solver import simulate_time_step, simulate_time_step_bhp


@dataclass
class SimulationConfig:
    """Configuration for a forward simulation run."""
    
    # Time stepping
    total_time: float  # Total simulation time (seconds)
    time_step: float   # Time step size (seconds)
    
    # Well control
    well_index: int    # Grid block index containing the well
    well_type: str     # 'rate' or 'bhp'
    
    # Rate control parameters
    rate: Optional[float] = None  # Constant rate (m³/s) if well_type='rate'
    
    # BHP control parameters
    bhp: Optional[float] = None   # Bottom-hole pressure (Pa) if well_type='bhp'
    well_radius: float = 0.1      # Wellbore radius (m)
    skin: float = 0.0             # Skin factor
    
    # Output
    output_interval: int = 1      # Save results every N time steps
    
    def __post_init__(self):
        """Validate configuration."""
        if self.total_time <= 0:
            raise ValueError("total_time must be positive")
        if self.time_step <= 0:
            raise ValueError("time_step must be positive")
        if self.time_step > self.total_time:
            raise ValueError("time_step cannot exceed total_time")
        if self.well_index < 0:
            raise ValueError("well_index must be non-negative")
        
        if self.well_type not in ['rate', 'bhp']:
            raise ValueError(f"well_type must be 'rate' or 'bhp', got {self.well_type}")
        
        if self.well_type == 'rate':
            if self.rate is None:
                raise ValueError("rate must be provided for well_type='rate'")
            if self.rate < 0:
                raise ValueError("rate must be non-negative (positive for production)")
        elif self.well_type == 'bhp':
            if self.bhp is None:
                raise ValueError("bhp must be provided for well_type='bhp'")
            if self.bhp <= 0:
                raise ValueError("bhp must be positive")


class Simulation:
    """
    Forward simulation engine for reservoir model.
    
    This class orchestrates the entire simulation workflow:
    1. Initializes the reservoir state
    2. Steps through time using the chosen well control
    3. Stores results at specified intervals
    4. Returns results as a Pandas DataFrame
    """
    
    def __init__(self, reservoir: Reservoir, config: SimulationConfig):
        """
        Initialize the simulation.
        
        Parameters
        ----------
        reservoir : Reservoir
            Reservoir model to simulate.
        config : SimulationConfig
            Simulation configuration.
        """
        self.reservoir = reservoir
        self.config = config
        
        # Reset reservoir to initial state
        self.reservoir.reset()
        
        # Storage for results
        self._times = []
        self._pressures = []  # Pressure at well block
        self._rates = []      # Production rate
        self._cumulative = [] # Cumulative production
        
        # Also store full pressure profiles at specific intervals
        self._full_profiles = []  # List of (time, pressure_array)
    
    def run(self) -> pd.DataFrame:
        """
        Run the forward simulation.
        
        Returns
        -------
        pd.DataFrame
            Results with columns: time, pressure, rate, cumulative
        """
        # Reset storage
        self._times = []
        self._pressures = []
        self._rates = []
        self._cumulative = []
        self._full_profiles = []
        
        # Get parameters
        total_time = self.config.total_time
        dt = self.config.time_step
        well_index = self.config.well_index
        
        # Calculate number of steps
        n_steps = int(np.ceil(total_time / dt))
        actual_dt = total_time / n_steps  # Adjust to exactly hit total_time
        
        # Initialize cumulative production
        cum_prod = 0.0
        
        # Store initial state (time = 0)
        self._times.append(0.0)
        self._pressures.append(self.reservoir.pressure[well_index])
        self._rates.append(0.0)
        self._cumulative.append(0.0)
        self._full_profiles.append((0.0, self.reservoir.pressure.copy()))
        
        # Main simulation loop
        for step in range(1, n_steps + 1):
            current_time = step * actual_dt
            
            # Take a time step
            if self.config.well_type == 'rate':
                # Constant rate
                rate = self.config.rate
                simulate_time_step(self.reservoir, actual_dt, rate, well_index)
            else:
                # Constant BHP
                rate = simulate_time_step_bhp(
                    self.reservoir,
                    actual_dt,
                    self.config.bhp,
                    well_index,
                    self.config.well_radius,
                    self.config.skin
                )
            
            # Update cumulative production
            cum_prod += rate * actual_dt
            
            # Store results if output_interval is met or it's the last step
            if step % self.config.output_interval == 0 or step == n_steps:
                self._times.append(current_time)
                self._pressures.append(self.reservoir.pressure[well_index])
                self._rates.append(rate)
                self._cumulative.append(cum_prod)
                self._full_profiles.append((current_time, self.reservoir.pressure.copy()))
        
        # Create DataFrame
        df = pd.DataFrame({
            'time': self._times,
            'pressure': self._pressures,
            'rate': self._rates,
            'cumulative': self._cumulative,
        })
        
        # Add derived columns
        df['pressure_mpa'] = df['pressure'] / 1e6
        df['rate_m3d'] = df['rate'] * 86400  # Convert m³/s to m³/day
        df['cumulative_m3'] = df['cumulative']
        
        return df
    
    def get_pressure_profiles(self) -> List[Tuple[float, np.ndarray]]:
        """
        Get the full pressure profiles saved during simulation.
        
        Returns
        -------
        List[Tuple[float, np.ndarray]]
            List of (time, pressure_array) tuples.
        """
        return self._full_profiles


def run_simulation(
    reservoir: Reservoir,
    config: SimulationConfig
) -> pd.DataFrame:
    """
    Convenience function to run a forward simulation.
    
    Parameters
    ----------
    reservoir : Reservoir
        Reservoir model.
    config : SimulationConfig
        Simulation configuration.
    
    Returns
    -------
    pd.DataFrame
        Results DataFrame.
    """
    sim = Simulation(reservoir, config)
    return sim.run()