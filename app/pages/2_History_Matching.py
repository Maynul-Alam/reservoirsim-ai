"""
History Matching Page - Run history matching and visualize results.
"""

import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(project_root, 'src'))

from reservoirsim_ai.data_generation.synthetic_data import generate_synthetic_data
from reservoirsim_ai.simulation.simulation import SimulationConfig
from reservoirsim_ai.history_matching.optimizer import run_history_matching
from reservoirsim_ai.history_matching.objective import ObjectiveFunction

st.set_page_config(page_title="History Matching", page_icon="📈", layout="wide")

st.title("📈 History Matching")
st.markdown("Recover unknown reservoir parameters from production data.")

# Sidebar controls
st.sidebar.header("History Matching Parameters")

# Data generation
st.sidebar.subheader("Synthetic Data")
noise_level = st.sidebar.slider("Noise Level (%)", 0, 20, 5, step=1) / 100
n_observed = st.sidebar.slider("Data Points", 20, 200, 100, step=10)

# Optimization
st.sidebar.subheader("Optimization")
method = st.sidebar.selectbox("Optimization Method", ["nelder-mead", "differential_evolution"])
max_iter = st.sidebar.slider("Max Iterations", 50, 500, 200, step=50)

# Run button
if st.sidebar.button("🔄 Run History Matching", type="primary"):
    with st.spinner("Running history matching..."):
        
        # Generate synthetic data
        true_config = {
            "reservoir": {
                "length": 1000.0,
                "nx": 20,
                "porosity": 0.20,
                "permeability": 1.0e-13,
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
            noise_std=noise_level,
            seed=42
        )
        
        # Downsample if needed
        if len(df_observed) > n_observed:
            indices = np.linspace(0, len(df_observed)-1, n_observed, dtype=int)
            df_observed = df_observed.iloc[indices]
        
        # Setup history matching
        base_config = {
            "reservoir": {
                "length": 1000.0,
                "nx": 20,
                "porosity": 0.15,
                "permeability": 5.0e-14,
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
        
        parameter_names = ['permeability', 'porosity']
        parameter_bounds = [
            (1.0e-15, 1.0e-12),
            (0.05, 0.35),
        ]
        initial_guess = np.array([5.0e-14, 0.15])
        
        # Run history matching
        result = run_history_matching(
            observed_data=df_observed,
            base_config=base_config,
            sim_config=sim_config,
            parameter_bounds=parameter_bounds,
            parameter_names=parameter_names,
            method=method,
            max_iterations=max_iter,
            initial_guess=initial_guess,
            weights={'pressure': 1.0, 'rate': 0.5, 'cumulative': 0.1},
            verbose=False,
            seed=42,
        )
        
        # Store results
        st.session_state['hm_result'] = result
        st.session_state['hm_observed'] = df_observed
        st.session_state['hm_true_params'] = true_params
        st.session_state['hm_config'] = base_config
        st.session_state['hm_sim_config'] = sim_config
        
        st.success("✅ History matching complete!")

# Display results
if 'hm_result' in st.session_state:
    result = st.session_state['hm_result']
    df_observed = st.session_state['hm_observed']
    true_params = st.session_state['hm_true_params']
    base_config = st.session_state['hm_config']
    sim_config = st.session_state['hm_sim_config']
    
    st.markdown("---")
    
    # Parameter recovery
    st.subheader("📊 Parameter Recovery")
    
    recovered = result.get_parameters_dict()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Permeability",
            f"{recovered['permeability']:.2e} m²",
            delta=f"{recovered['permeability']/true_params['permeability']*100-100:.1f}%"
        )
        st.caption(f"True: {true_params['permeability']:.2e} m²")
    
    with col2:
        st.metric(
            "Porosity",
            f"{recovered['porosity']:.3f}",
            delta=f"{recovered['porosity']/true_params['porosity']*100-100:.1f}%"
        )
        st.caption(f"True: {true_params['porosity']:.3f}")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Objective", f"{result.objective_value:.4e}")
    with col2:
        st.metric("Iterations", result.n_iterations)
    with col3:
        st.metric("Success", "✅" if result.success else "❌")
    
    st.markdown("---")
    
    # Plot results
    st.subheader("📈 Comparison Plots")
    
    # Run simulations for initial guess and optimized parameters
    obj_func = ObjectiveFunction(
        observed_data=df_observed,
        base_config=base_config,
        sim_config=sim_config,
        parameter_names=['permeability', 'porosity'],
    )
    
    df_optimized = obj_func.run_forward_simulation(result.optimal_params)
    df_initial = obj_func.run_forward_simulation(np.array([5.0e-14, 0.15]))
    
    # True simulation
    true_config = base_config.copy()
    true_config['reservoir']['permeability'] = true_params['permeability']
    true_config['reservoir']['porosity'] = true_params['porosity']
    obj_func_true = ObjectiveFunction(
        observed_data=df_observed,
        base_config=true_config,
        sim_config=sim_config,
        parameter_names=['permeability', 'porosity'],
    )
    df_true = obj_func_true.run_forward_simulation(
        np.array([true_params['permeability'], true_params['porosity']])
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('History Matching Results', fontsize=16, fontweight='bold')
    
    # Pressure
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
    
    # Rate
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
    
    # Cumulative
    ax3 = axes[1, 0]
    ax3.plot(df_observed['time']/86400, df_observed['cumulative'], 'ko', markersize=4, label='Observed')
    ax3.plot(df_initial['time']/86400, df_initial['cumulative'], 'r--', label='Initial Guess', alpha=0.7)
    ax3.plot(df_true['time']/86400, df_true['cumulative'], 'g--', label='True Model', alpha=0.7)
    ax3.plot(df_optimized['time']/86400, df_optimized['cumulative'], 'b-', linewidth=2, label='History Matched')
    ax3.set_xlabel('Time (days)')
    ax3.set_ylabel('Cumulative (m³)')
    ax3.set_title('Cumulative Production')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Optimization history
    ax4 = axes[1, 1]
    if result.history:
        history_vals = [h[1] for h in result.history]
        ax4.semilogy(history_vals, 'b-', linewidth=2)
        ax4.set_xlabel('Iteration')
        ax4.set_ylabel('Objective Function')
        ax4.set_title('Optimization Convergence')
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Summary
    st.markdown("---")
    st.subheader("📋 Summary")
    st.text(result.summary())
    
else:
    st.info("👈 Configure parameters in the sidebar and click 'Run History Matching' to start.")
    
    with st.expander("📋 What is History Matching?"):
        st.markdown("""
        **History Matching** is the process of adjusting reservoir model parameters 
        so that simulated production matches observed data.
        
        **How it works:**
        1. Generate synthetic "observed" data with known true parameters
        2. Define an objective function measuring mismatch
        3. Use optimization to find parameters that minimize mismatch
        4. Compare recovered parameters to true values
        
        **Parameters being optimized:**
        - **Permeability** — Controls how easily fluid flows
        - **Porosity** — Controls how much fluid is stored
        """)