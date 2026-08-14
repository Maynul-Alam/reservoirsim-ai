"""
Run history matching on synthetic data.

This script demonstrates the complete history matching workflow.
"""

import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from reservoirsim_ai.data_generation.synthetic_data import generate_synthetic_data
from reservoirsim_ai.simulation.simulation import SimulationConfig
from reservoirsim_ai.history_matching.optimizer import run_history_matching
from reservoirsim_ai.history_matching.objective import ObjectiveFunction


def main():
    print("=" * 70)
    print("HISTORY MATCHING DEMO")
    print("=" * 70)
    
    # ============================================================
    # 1. Generate synthetic "observed" data with known true parameters
    # ============================================================
    print("\n📊 Generating synthetic observed data...")
    
    true_config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 20,
            "porosity": 0.20,           # TRUE: 0.20
            "permeability": 1.0e-13,    # TRUE: 1.0e-13 (100 mD)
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
    
    sim_config = SimulationConfig(
        total_time=100 * 86400,
        time_step=86400,
        well_index=0,
        well_type='bhp',
        bhp=18.0e6,
        output_interval=1,
    )
    
    df_observed, true_params = generate_synthetic_data(
        true_config,
        sim_config,
        noise_std=0.05,
        seed=42
    )
    
    print(f"   Data points: {len(df_observed)}")
    print(f"   True permeability: {true_params['permeability']:.2e} m²")
    print(f"   True porosity: {true_params['porosity']:.3f}")
    
    # ============================================================
    # 2. Define base configuration for history matching
    # ============================================================
    print("\n⚙️ Setting up history matching...")
    
    # Base configuration (parameters to be optimized will override)
    base_config = {
        "reservoir": {
            "length": 1000.0,
            "nx": 20,
            "porosity": 0.15,           # Initial guess: 0.15
            "permeability": 5.0e-14,    # Initial guess: 5.0e-14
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
    
    # Parameters to optimize: [permeability, porosity]
    parameter_names = ['permeability', 'porosity']
    parameter_bounds = [
        (1.0e-15, 1.0e-12),  # permeability bounds
        (0.05, 0.35),        # porosity bounds
    ]
    initial_guess = np.array([5.0e-14, 0.15])
    
    # ============================================================
    # 3. Run history matching
    # ============================================================
    print(f"\n🔄 Running history matching...")
    print(f"   Parameters: {parameter_names}")
    print(f"   Method: Nelder-Mead")
    print(f"   Initial guess: {initial_guess}")
    
    result = run_history_matching(
        observed_data=df_observed,
        base_config=base_config,
        sim_config=sim_config,
        parameter_bounds=parameter_bounds,
        parameter_names=parameter_names,
        method='nelder-mead',
        max_iterations=200,
        initial_guess=initial_guess,
        weights={'pressure': 1.0, 'rate': 0.5, 'cumulative': 0.1},
        verbose=True,
        seed=42,
    )
    
    # ============================================================
    # 4. Display results
    # ============================================================
    print(f"\n" + "=" * 70)
    print("HISTORY MATCHING RESULTS")
    print("=" * 70)
    print(result.summary())
    
    # Compare recovered vs true parameters
    print("\n📊 Parameter Recovery:")
    recovered_params = result.get_parameters_dict()
    
    for name in parameter_names:
        true_val = true_params.get(name, np.nan)
        rec_val = recovered_params.get(name, np.nan)
        error = abs(rec_val - true_val) / true_val * 100 if true_val > 0 else np.nan
        print(f"   {name}:")
        print(f"      True: {true_val:.4e}")
        print(f"      Recovered: {rec_val:.4e}")
        print(f"      Error: {error:.1f}%")
    
    # ============================================================
    # 5. Visualize results
    # ============================================================
    print("\n📈 Generating comparison plots...")
    
    # Run final simulation with optimized parameters
    obj_func = ObjectiveFunction(
        observed_data=df_observed,
        base_config=base_config,
        sim_config=sim_config,
        parameter_names=parameter_names,
    )
    df_optimized = obj_func.run_forward_simulation(result.optimal_params)
    
    # Run simulation with true parameters
    obj_func_true = ObjectiveFunction(
        observed_data=df_observed,
        base_config=true_config,
        sim_config=sim_config,
        parameter_names=parameter_names,
    )
    df_true = obj_func_true.run_forward_simulation(
        np.array([true_params['permeability'], true_params['porosity']])
    )
    
    # Run simulation with initial guess
    df_initial = obj_func.run_forward_simulation(initial_guess)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('History Matching Results', fontsize=16, fontweight='bold')
    
    # Pressure comparison
    ax1 = axes[0, 0]
    ax1.plot(df_observed['time']/86400, df_observed['pressure_mpa'], 'ko', markersize=4, label='Observed')
    ax1.plot(df_initial['time']/86400, df_initial['pressure_mpa'], 'r--', label='Initial Guess', alpha=0.7)
    ax1.plot(df_true['time']/86400, df_true['pressure_mpa'], 'g--', label='True Model', alpha=0.7)
    ax1.plot(df_optimized['time']/86400, df_optimized['pressure_mpa'], 'b-', linewidth=2, label='History Matched')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Pressure (MPa)')
    ax1.set_title('Well Pressure')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Rate comparison
    ax2 = axes[0, 1]
    ax2.plot(df_observed['time']/86400, df_observed['rate_m3d'], 'ko', markersize=4, label='Observed')
    ax2.plot(df_initial['time']/86400, df_initial['rate_m3d'], 'r--', label='Initial Guess', alpha=0.7)
    ax2.plot(df_true['time']/86400, df_true['rate_m3d'], 'g--', label='True Model', alpha=0.7)
    ax2.plot(df_optimized['time']/86400, df_optimized['rate_m3d'], 'b-', linewidth=2, label='History Matched')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Rate (m³/day)')
    ax2.set_title('Production Rate')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Cumulative production comparison
    ax3 = axes[1, 0]
    ax3.plot(df_observed['time']/86400, df_observed['cumulative'], 'ko', markersize=4, label='Observed')
    ax3.plot(df_initial['time']/86400, df_initial['cumulative'], 'r--', label='Initial Guess', alpha=0.7)
    ax3.plot(df_true['time']/86400, df_true['cumulative'], 'g--', label='True Model', alpha=0.7)
    ax3.plot(df_optimized['time']/86400, df_optimized['cumulative'], 'b-', linewidth=2, label='History Matched')
    ax3.set_xlabel('Time (days)')
    ax3.set_ylabel('Cumulative Production (m³)')
    ax3.set_title('Cumulative Production')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Optimization history (objective function vs iterations)
    ax4 = axes[1, 1]
    if result.history:
        history_vals = [h[1] for h in result.history]
        ax4.semilogy(history_vals, 'b-', linewidth=2)
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('Objective Function')
        ax4.set_title('Optimization Convergence')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('history_matching_results.png', dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: history_matching_results.png")
    plt.show()
    
    print(f"\n✅ History matching complete!")
    print(f"   Optimal objective: {result.objective_value:.6e}")
    print(f"   Iterations: {result.n_iterations}")
    
    return result


if __name__ == "__main__":
    main()