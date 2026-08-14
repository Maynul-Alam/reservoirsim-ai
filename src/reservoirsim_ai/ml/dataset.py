"""
Dataset generation for ML surrogate modeling.

This module generates training data by running the simulator
with random parameter combinations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
from tqdm import tqdm
import time

from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import SimulationConfig, run_simulation


def generate_training_data(
    base_config: Dict,
    sim_config: SimulationConfig,
    parameter_names: List[str],
    parameter_ranges: Dict[str, Tuple[float, float]],
    n_samples: int = 1000,
    output_columns: List[str] = ['final_pressure', 'cumulative_production', 'avg_rate'],
    seed: Optional[int] = 42,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Generate training data for ML surrogate.
    
    Parameters
    ----------
    base_config : Dict
        Base reservoir configuration
    sim_config : SimulationConfig
        Simulation configuration
    parameter_names : List[str]
        Names of parameters to vary
    parameter_ranges : Dict[str, Tuple[float, float]]
        Ranges for each parameter [(min, max), ...]
    n_samples : int, default=1000
        Number of samples to generate
    output_columns : List[str], default=['final_pressure', 'cumulative_production', 'avg_rate']
        Outputs to predict
    seed : int, optional
        Random seed for reproducibility
    verbose : bool, default=True
        Print progress
    
    Returns
    -------
    X : pd.DataFrame
        Input features (parameters)
    y : pd.DataFrame
        Output targets (simulation results)
    metadata : Dict
        Metadata about the dataset
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Initialize storage
    X_list = []
    y_list = []
    
    # Time tracking
    start_time = time.time()
    
    # Create progress bar
    iterator = tqdm(range(n_samples), desc="Generating samples") if verbose else range(n_samples)
    
    for i in iterator:
        # Sample random parameters
        params = {}
        for name in parameter_names:
            min_val, max_val = parameter_ranges[name]
            params[name] = np.random.uniform(min_val, max_val)
        
        # Build configuration
        config = base_config.copy()
        for name, value in params.items():
            if name in config['reservoir']:
                config['reservoir'][name] = value
            elif name in config['initial']:
                config['initial'][name] = value
            elif name in config['fluid']:
                config['fluid'][name] = value
            elif name in config['rock']:
                config['rock'][name] = value
        
        # Run simulation
        reservoir = Reservoir.from_config(config)
        df = run_simulation(reservoir, sim_config)
        
        # Extract outputs
        outputs = {}
        if 'final_pressure' in output_columns:
            outputs['final_pressure'] = df['pressure'].iloc[-1]
        if 'cumulative_production' in output_columns:
            outputs['cumulative_production'] = df['cumulative'].iloc[-1]
        if 'avg_rate' in output_columns:
            outputs['avg_rate'] = df['rate'].mean()
        if 'max_rate' in output_columns:
            outputs['max_rate'] = df['rate'].max()
        if 'min_pressure' in output_columns:
            outputs['min_pressure'] = df['pressure'].min()
        
        # Store
        X_list.append(params)
        y_list.append(outputs)
    
    # Convert to DataFrames
    X = pd.DataFrame(X_list)
    y = pd.DataFrame(y_list)
    
    # Ensure columns are in expected order
    X = X[parameter_names]
    y = y[output_columns]
    
    elapsed_time = time.time() - start_time
    
    metadata = {
        'n_samples': n_samples,
        'parameter_names': parameter_names,
        'parameter_ranges': parameter_ranges,
        'output_columns': output_columns,
        'elapsed_time': elapsed_time,
        'avg_time_per_sample': elapsed_time / n_samples,
    }
    
    if verbose:
        print(f"\n✅ Dataset generation complete!")
        print(f"   Samples: {n_samples}")
        print(f"   Features: {len(parameter_names)}")
        print(f"   Targets: {len(output_columns)}")
        print(f"   Time: {elapsed_time:.2f} seconds")
        print(f"   Avg per sample: {elapsed_time/n_samples:.4f} seconds")
    
    return X, y, metadata


def split_dataset(
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    shuffle: bool = True,
    seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train, validation, and test sets.
    
    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    if seed is not None:
        np.random.seed(seed)
    
    n = len(X)
    indices = np.arange(n)
    
    if shuffle:
        np.random.shuffle(indices)
    
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_dataset(
    X: pd.DataFrame,
    y: pd.DataFrame,
    filepath: str,
) -> None:
    """Save dataset to CSV files."""
    X.to_csv(f"{filepath}_X.csv", index=False)
    y.to_csv(f"{filepath}_y.csv", index=False)


def load_dataset(filepath: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load dataset from CSV files."""
    X = pd.read_csv(f"{filepath}_X.csv")
    y = pd.read_csv(f"{filepath}_y.csv")
    return X, y