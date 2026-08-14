"""
Synthetic data generation for history matching.

This module generates "observed" data from the simulator with added noise.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import SimulationConfig, run_simulation


def generate_synthetic_data(
    reservoir_config: Dict,
    sim_config: SimulationConfig,
    noise_std: float = 0.05,
    seed: Optional[int] = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    Generate synthetic observed data from the simulator.
    
    Parameters
    ----------
    reservoir_config : Dict
        Reservoir configuration dictionary (contains true parameters).
    sim_config : SimulationConfig
        Simulation configuration.
    noise_std : float, default=0.05
        Standard deviation of Gaussian noise as fraction of value (5%).
    seed : int, optional
        Random seed for reproducibility.
    
    Returns
    -------
    df_observed : pd.DataFrame
        Observed data with columns: time, pressure, rate, cumulative
    true_params : Dict
        The true parameters used for generation
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create reservoir with true parameters
    reservoir = Reservoir.from_config(reservoir_config)
    
    # Store true parameters
    true_params = {
        'permeability': reservoir.permeability[0],
        'porosity': reservoir.porosity[0],
        'initial_pressure': reservoir.initial_pressure,
        'compressibility': reservoir.compressibility,
    }
    
    # Run simulation
    df_true = run_simulation(reservoir, sim_config)
    
    # Add noise to observed data
    df_observed = df_true.copy()
    
    # Add noise to pressure (well pressure)
    pressure_noise = np.random.normal(0, noise_std * df_true['pressure'].std(), len(df_true))
    df_observed['pressure'] = df_true['pressure'] + pressure_noise
    df_observed['pressure_mpa'] = df_observed['pressure'] / 1e6
    
    # Add noise to rate (production rate)
    rate_noise = np.random.normal(0, noise_std * df_true['rate'].std(), len(df_true))
    df_observed['rate'] = np.maximum(0, df_true['rate'] + rate_noise)  # No negative rates
    df_observed['rate_m3d'] = df_observed['rate'] * 86400
    
    # Cumulative production (additive noise, cumulative errors)
    cum_noise = np.cumsum(np.random.normal(0, noise_std * df_true['cumulative'].std() / 10, len(df_true)))
    df_observed['cumulative'] = df_true['cumulative'] + cum_noise
    df_observed['cumulative_m3'] = df_observed['cumulative']
    
    return df_observed, true_params


def save_synthetic_data(df: pd.DataFrame, filepath: str) -> None:
    """Save synthetic data to CSV file."""
    df.to_csv(filepath, index=False)


def load_synthetic_data(filepath: str) -> pd.DataFrame:
    """Load synthetic data from CSV file."""
    return pd.read_csv(filepath)


def add_missing_observations(
    df: pd.DataFrame,
    fraction_missing: float = 0.1
) -> pd.DataFrame:
    """
    Randomly remove observations to simulate missing data.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with observed data.
    fraction_missing : float, default=0.1
        Fraction of observations to remove.
    
    Returns
    -------
    df_missing : pd.DataFrame
        DataFrame with missing observations (NaN values).
    """
    df_missing = df.copy()
    n_samples = len(df_missing)
    n_missing = int(fraction_missing * n_samples)
    
    # Randomly select indices to set to NaN
    missing_indices = np.random.choice(n_samples, n_missing, replace=False)
    
    # Only remove pressure and rate observations (keep time)
    for idx in missing_indices:
        if np.random.random() > 0.5:
            df_missing.loc[idx, 'pressure'] = np.nan
            df_missing.loc[idx, 'pressure_mpa'] = np.nan
        else:
            df_missing.loc[idx, 'rate'] = np.nan
            df_missing.loc[idx, 'rate_m3d'] = np.nan
    
    return df_missing