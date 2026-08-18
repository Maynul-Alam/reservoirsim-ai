"""
Objective function for history matching.

This module defines the mismatch between observed and simulated data.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import SimulationConfig, run_simulation


class ObjectiveFunction:
    """
    Objective function for history matching.
    
    Computes the mismatch between observed and simulated production data.
    """
    
    def __init__(
        self,
        observed_data: pd.DataFrame,
        base_config: Dict,
        sim_config: SimulationConfig,
        weights: Optional[Dict[str, float]] = None,
        parameter_names: Optional[List[str]] = None,
    ):
        """
        Initialize the objective function.
        
        Parameters
        ----------
        observed_data : pd.DataFrame
            Observed data with columns: time, pressure, rate, cumulative
        base_config : Dict
            Base reservoir configuration (parameters to be optimized will override)
        sim_config : SimulationConfig
            Simulation configuration
        weights : Dict, optional
            Weights for different data types: 'pressure', 'rate', 'cumulative'
        parameter_names : List[str], optional
            Names of parameters to optimize (e.g., ['permeability', 'porosity'])
        """
        self.observed = observed_data
        self.base_config = base_config
        self.sim_config = sim_config
        self.parameter_names = parameter_names or ['permeability', 'porosity']
        
        # Default weights
        if weights is None:
            self.weights = {
                'pressure': 1.0,
                'rate': 0.5,
                'cumulative': 0.1,
            }
        else:
            self.weights = weights
        
        # Store observed times for interpolation
        self.times = observed_data['time'].values
        
        # Number of parameters
        self.n_params = len(self.parameter_names)
    
    def build_reservoir_config(self, parameters: np.ndarray) -> Dict:
        """
        Build reservoir configuration from parameter vector.
        
        Parameters
        ----------
        parameters : np.ndarray
            Parameter values in the order of parameter_names
        
        Returns
        -------
        Dict
            Reservoir configuration with updated parameters
        """
        config = self.base_config.copy()
        
        # Update parameters
        for name, value in zip(self.parameter_names, parameters):
            if name in config['reservoir']:
                config['reservoir'][name] = value
            elif name in config['initial']:
                config['initial'][name] = value
            elif name in config['fluid']:
                config['fluid'][name] = value
            elif name in config['rock']:
                config['rock'][name] = value
            else:
                raise ValueError(f"Unknown parameter name: {name}")
        
        return config
    
    def run_forward_simulation(self, parameters: np.ndarray) -> pd.DataFrame:
        """
        Run forward simulation with given parameters.
        
        Parameters
        ----------
        parameters : np.ndarray
            Parameter values
        
        Returns
        -------
        pd.DataFrame
            Simulated data with derived columns
        """
        # Build configuration
        config = self.build_reservoir_config(parameters)
        
        # Create reservoir
        reservoir = Reservoir.from_config(config)
        
        # Run simulation
        df_sim = run_simulation(reservoir, self.sim_config)
        
        # Interpolate to observed times
        df_sim_interp = pd.DataFrame({
            'time': self.times,
            'pressure': np.interp(self.times, df_sim['time'], df_sim['pressure']),
            'rate': np.interp(self.times, df_sim['time'], df_sim['rate']),
            'cumulative': np.interp(self.times, df_sim['time'], df_sim['cumulative']),
        })
        
        # Add derived columns for plotting
        df_sim_interp['pressure_mpa'] = df_sim_interp['pressure'] / 1e6
        df_sim_interp['rate_m3d'] = df_sim_interp['rate'] * 86400
        df_sim_interp['cumulative_m3'] = df_sim_interp['cumulative']
        
        return df_sim_interp
    
    def compute_mismatch(self, parameters: np.ndarray) -> float:
        """
        Compute mismatch between observed and simulated data.
        
        Parameters
        ----------
        parameters : np.ndarray
            Parameter values
        
        Returns
        -------
        float
            Objective function value (weighted sum of squared errors)
        """
        # Run simulation with given parameters
        df_sim = self.run_forward_simulation(parameters)
        
        # Set time as index for both dataframes
        obs = self.observed.set_index('time')
        sim = df_sim.set_index('time')
        
        # Align indices to observed times
        sim_aligned = sim.reindex(obs.index)
        
        # Calculate mismatch
        mismatch = 0.0
        
        # Pressure mismatch
        if 'pressure' in obs.columns and 'pressure' in sim_aligned.columns:
            # Remove NaN values
            valid_mask = ~(obs['pressure'].isna() | sim_aligned['pressure'].isna())
            if valid_mask.sum() > 0:
                obs_vals = obs.loc[valid_mask, 'pressure'].values
                sim_vals = sim_aligned.loc[valid_mask, 'pressure'].values
                mse = np.mean((obs_vals - sim_vals) ** 2)
                mismatch += self.weights.get('pressure', 1.0) * mse
        
        # Rate mismatch
        if 'rate' in obs.columns and 'rate' in sim_aligned.columns:
            valid_mask = ~(obs['rate'].isna() | sim_aligned['rate'].isna())
            if valid_mask.sum() > 0:
                obs_vals = obs.loc[valid_mask, 'rate'].values
                sim_vals = sim_aligned.loc[valid_mask, 'rate'].values
                mse = np.mean((obs_vals - sim_vals) ** 2)
                mismatch += self.weights.get('rate', 0.5) * mse
        
        # Cumulative production mismatch
        if 'cumulative' in obs.columns and 'cumulative' in sim_aligned.columns:
            valid_mask = ~(obs['cumulative'].isna() | sim_aligned['cumulative'].isna())
            if valid_mask.sum() > 0:
                obs_vals = obs.loc[valid_mask, 'cumulative'].values
                sim_vals = sim_aligned.loc[valid_mask, 'cumulative'].values
                mse = np.mean((obs_vals - sim_vals) ** 2)
                mismatch += self.weights.get('cumulative', 0.1) * mse
        
        return mismatch
    
    def __call__(self, parameters: np.ndarray) -> float:
        """Make the objective function callable."""
        return self.compute_mismatch(parameters)


def create_objective_function(
    observed_data: pd.DataFrame,
    base_config: Dict,
    sim_config: SimulationConfig,
    parameter_names: List[str],
    weights: Optional[Dict[str, float]] = None,
) -> ObjectiveFunction:
    """
    Convenience function to create an objective function.
    
    Returns
    -------
    ObjectiveFunction
        Callable objective function object
    """
    return ObjectiveFunction(
        observed_data=observed_data,
        base_config=base_config,
        sim_config=sim_config,
        weights=weights,
        parameter_names=parameter_names,
    )