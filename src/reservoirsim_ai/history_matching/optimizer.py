"""
Optimization routines for history matching.

This module provides optimization methods to find parameters that
minimize the objective function.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable, Any
from scipy.optimize import minimize, differential_evolution, basinhopping
from dataclasses import dataclass, field

from reservoirsim_ai.history_matching.objective import ObjectiveFunction
from reservoirsim_ai.simulation.simulation import SimulationConfig


@dataclass
class OptimizationResult:
    """Results from history matching optimization."""
    
    success: bool
    message: str
    n_iterations: int
    n_evaluations: int
    optimal_params: np.ndarray
    objective_value: float
    parameter_names: List[str]
    history: Optional[List[Tuple[np.ndarray, float]]] = None
    
    def get_parameters_dict(self) -> Dict[str, float]:
        """Return optimal parameters as a dictionary."""
        return {name: float(value) for name, value in zip(self.parameter_names, self.optimal_params)}
    
    def summary(self) -> str:
        """Print summary of optimization results."""
        lines = [
            "=" * 60,
            "OPTIMIZATION RESULTS",
            "=" * 60,
            f"Success: {self.success}",
            f"Message: {self.message}",
            f"Iterations: {self.n_iterations}",
            f"Evaluations: {self.n_evaluations}",
            f"Final Objective: {self.objective_value:.6e}",
            "",
            "Optimal Parameters:",
        ]
        for name, value in zip(self.parameter_names, self.optimal_params):
            lines.append(f"  {name}: {value:.6e}")
        
        return "\n".join(lines)


class HistoryMatchingOptimizer:
    """
    Optimizer for history matching.
    
    Supports multiple optimization algorithms:
    - Nelder-Mead (derivative-free, local)
    - Differential Evolution (global)
    - Basin-hopping (global with local refinement)
    """
    
    def __init__(
        self,
        objective_function: Callable[[np.ndarray], float],
        parameter_bounds: List[Tuple[float, float]],
        parameter_names: List[str],
        method: str = 'nelder-mead',
        max_iterations: int = 1000,
        initial_guess: Optional[np.ndarray] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        """
        Initialize the optimizer.
        
        Parameters
        ----------
        objective_function : Callable
            Objective function to minimize
        parameter_bounds : List[Tuple[float, float]]
            Bounds for each parameter [(lower, upper), ...]
        parameter_names : List[str]
            Names of parameters being optimized
        method : str, default='nelder-mead'
            Optimization method: 'nelder-mead', 'differential_evolution', 'basinhopping'
        max_iterations : int, default=1000
            Maximum number of iterations
        initial_guess : np.ndarray, optional
            Initial guess for parameters
        verbose : bool, default=False
            Print progress information
        seed : int, optional
            Random seed for reproducibility
        """
        self.objective = objective_function
        self.bounds = parameter_bounds
        self.parameter_names = parameter_names
        self.method = method
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.seed = seed
        
        # Set initial guess
        if initial_guess is None:
            # Use middle of bounds
            self.initial_guess = np.array([(b[0] + b[1]) / 2 for b in self.bounds])
        else:
            self.initial_guess = initial_guess
        
        # Storage for history
        self.history = []
    
    def _callback(self, xk: np.ndarray) -> None:
        """Callback function to store optimization history."""
        fval = self.objective(xk)
        self.history.append((xk.copy(), fval))
        if self.verbose:
            print(f"  Iteration {len(self.history)}: Objective = {fval:.6e}")
    
    def optimize(self) -> OptimizationResult:
        """Run the optimization."""
        if self.method == 'nelder-mead':
            return self._optimize_nelder_mead()
        elif self.method == 'differential_evolution':
            return self._optimize_differential_evolution()
        elif self.method == 'basinhopping':
            return self._optimize_basinhopping()
        else:
            raise ValueError(f"Unsupported method: {self.method}")
    
    def _optimize_nelder_mead(self) -> OptimizationResult:
        """Optimize using Nelder-Mead algorithm."""
        if self.verbose:
            print("Running Nelder-Mead optimization...")
        
        result = minimize(
            self.objective,
            self.initial_guess,
            method='Nelder-Mead',
            bounds=self.bounds,
            callback=self._callback,
            options={
                'maxiter': self.max_iterations,
                'xatol': 1e-6,
                'fatol': 1e-6,
                'adaptive': True,
            }
        )
        
        return OptimizationResult(
            success=result.success,
            message=result.message,
            n_iterations=result.nit if hasattr(result, 'nit') else len(self.history),
            n_evaluations=result.nfev if hasattr(result, 'nfev') else len(self.history),
            optimal_params=result.x,
            objective_value=result.fun,
            parameter_names=self.parameter_names,
            history=self.history if self.history else None,
        )
    
    def _optimize_differential_evolution(self) -> OptimizationResult:
        """Optimize using Differential Evolution."""
        if self.verbose:
            print("Running Differential Evolution optimization...")
        
        # Set bounds in scipy format
        bounds_scipy = [(b[0], b[1]) for b in self.bounds]
        
        result = differential_evolution(
            self.objective,
            bounds=bounds_scipy,
            maxiter=self.max_iterations,
            popsize=10,
            tol=1e-6,
            mutation=(0.5, 1.0),
            recombination=0.7,
            seed=self.seed,
            callback=self._callback if self.verbose else None,
        )
        
        return OptimizationResult(
            success=result.success,
            message=result.message,
            n_iterations=result.nit if hasattr(result, 'nit') else len(self.history),
            n_evaluations=result.nfev if hasattr(result, 'nfev') else len(self.history),
            optimal_params=result.x,
            objective_value=result.fun,
            parameter_names=self.parameter_names,
            history=self.history if self.history else None,
        )
    
    def _optimize_basinhopping(self) -> OptimizationResult:
        """Optimize using Basin-hopping."""
        if self.verbose:
            print("Running Basin-hopping optimization...")
        
        # Set bounds in scipy format
        bounds_scipy = [(b[0], b[1]) for b in self.bounds]
        
        # Create a function that enforces bounds
        def objective_with_bounds(x):
            # Ensure bounds are respected
            x_clipped = np.clip(x, [b[0] for b in self.bounds], [b[1] for b in self.bounds])
            return self.objective(x_clipped)
        
        result = basinhopping(
            objective_with_bounds,
            self.initial_guess,
            niter=self.max_iterations // 10,
            T=1.0,
            stepsize=0.1,
            minimizer_kwargs={
                'method': 'Nelder-Mead',
                'bounds': bounds_scipy,
                'options': {'maxiter': 100, 'adaptive': True},
            },
            seed=self.seed,
            callback=self._callback if self.verbose else None,
        )
        
        return OptimizationResult(
            success=result.success,
            message=result.message,
            n_iterations=result.niter if hasattr(result, 'niter') else len(self.history),
            n_evaluations=result.nfev if hasattr(result, 'nfev') else len(self.history),
            optimal_params=result.x,
            objective_value=result.fun,
            parameter_names=self.parameter_names,
            history=self.history if self.history else None,
        )


def run_history_matching(
    observed_data: pd.DataFrame,
    base_config: Dict,
    sim_config: SimulationConfig,
    parameter_bounds: List[Tuple[float, float]],
    parameter_names: List[str],
    method: str = 'nelder-mead',
    max_iterations: int = 1000,
    initial_guess: Optional[np.ndarray] = None,
    weights: Optional[Dict[str, float]] = None,
    verbose: bool = True,
    seed: Optional[int] = 42,
) -> OptimizationResult:
    """
    Convenience function to run history matching.
    
    Parameters
    ----------
    observed_data : pd.DataFrame
        Observed data with columns: time, pressure, rate, cumulative
    base_config : Dict
        Base reservoir configuration
    sim_config : SimulationConfig
        Simulation configuration
    parameter_bounds : List[Tuple[float, float]]
        Bounds for each parameter
    parameter_names : List[str]
        Names of parameters to optimize
    method : str, default='nelder-mead'
        Optimization method
    max_iterations : int, default=1000
        Maximum iterations
    initial_guess : np.ndarray, optional
        Initial guess for parameters
    weights : Dict[str, float], optional
        Weights for objective function
    verbose : bool, default=True
        Print progress
    seed : int, default=42
        Random seed for reproducibility
    
    Returns
    -------
    OptimizationResult
        Optimization results
    """
    # Create objective function
    obj_func = ObjectiveFunction(
        observed_data=observed_data,
        base_config=base_config,
        sim_config=sim_config,
        weights=weights,
        parameter_names=parameter_names,
    )
    
    # Create optimizer
    optimizer = HistoryMatchingOptimizer(
        objective_function=obj_func,
        parameter_bounds=parameter_bounds,
        parameter_names=parameter_names,
        method=method,
        max_iterations=max_iterations,
        initial_guess=initial_guess,
        verbose=verbose,
        seed=seed,
    )
    
    # Run optimization
    result = optimizer.optimize()
    
    return result