"""
Surrogate Model Page - Compare ML models and visualize results.
"""

import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(project_root, 'src'))

from sklearn.metrics import r2_score

from reservoirsim_ai.ml import generate_training_data, split_dataset, compare_surrogates
from reservoirsim_ai.simulation.simulation import SimulationConfig

st.set_page_config(page_title="Surrogate Model", page_icon="🤖", layout="wide")

st.title("🤖 ML Surrogate Model")
st.markdown("Train and compare machine learning models that approximate the reservoir simulator.")

# ============================================================
# Define base_config and sim_config globally (outside any block)
# ============================================================
base_config = {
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

# Sidebar controls
st.sidebar.header("Surrogate Model Parameters")

# Data generation
st.sidebar.subheader("Training Data")
n_samples = st.sidebar.slider("Number of Samples", 100, 1000, 500, step=100)

# Model selection
st.sidebar.subheader("Models")
model_types = st.sidebar.multiselect(
    "Select Models to Train",
    ["linear", "ridge", "random_forest", "gradient_boosting"],
    default=["linear", "ridge", "random_forest", "gradient_boosting"]
)

# Run button
if st.sidebar.button("🚀 Train Surrogate Models", type="primary"):
    with st.spinner("Generating data and training models..."):
        
        parameter_names = ['permeability', 'porosity']
        parameter_ranges = {
            'permeability': (1.0e-15, 1.0e-12),
            'porosity': (0.05, 0.35),
        }
        
        output_columns = ['final_pressure', 'cumulative_production', 'avg_rate']
        
        # Generate data
        X, y, metadata = generate_training_data(
            base_config=base_config,
            sim_config=sim_config,
            parameter_names=parameter_names,
            parameter_ranges=parameter_ranges,
            n_samples=n_samples,
            output_columns=output_columns,
            seed=42,
            verbose=False,
        )
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
            X, y, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        
        # Train models
        start_time = time.time()
        results = compare_surrogates(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            X_val=X_val,
            y_val=y_val,
            model_types=model_types,
            scale=True,
            verbose=False,
        )
        elapsed = time.time() - start_time
        
        # Store results in session state
        st.session_state['surrogate_results'] = results
        st.session_state['surrogate_X_train'] = X_train
        st.session_state['surrogate_X_test'] = X_test
        st.session_state['surrogate_y_test'] = y_test
        st.session_state['surrogate_elapsed'] = elapsed
        st.session_state['surrogate_metadata'] = metadata
        st.session_state['surrogate_trained'] = True  # Flag to indicate training done
        
        st.success(f"✅ Training complete! ({elapsed:.2f} seconds)")

# Display results only if training has been done
if st.session_state.get('surrogate_trained', False):
    results = st.session_state['surrogate_results']
    X_test = st.session_state['surrogate_X_test']
    y_test = st.session_state['surrogate_y_test']
    metadata = st.session_state['surrogate_metadata']
    
    st.markdown("---")
    
    # Summary
    st.subheader("📊 Model Comparison")
    
    # Create comparison table
    comparison = []
    for model_type, result in results.items():
        row = {
            'Model': model_type,
            'Train Time (s)': f"{result.train_time:.3f}",
            'Test R²': f"{result.metrics_test['avg_r2']:.4f}",
            'Test RMSE': f"{result.metrics_test['avg_rmse']:.3e}",
            'Speed-up': f"{metadata['avg_time_per_sample'] / result.predict_time:.1f}x",
        }
        comparison.append(row)
    
    df_comparison = pd.DataFrame(comparison)
    df_comparison = df_comparison.sort_values('Test R²', ascending=False)
    
    st.dataframe(df_comparison, use_container_width=True)
    
    # Best model
    best_model = df_comparison.iloc[0]['Model']
    best_r2 = float(df_comparison.iloc[0]['Test R²'])
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🏆 Best Model", best_model)
    with col2:
        st.metric("Test R²", f"{best_r2:.4f}", delta="Excellent" if best_r2 > 0.9 else "Good")
    with col3:
        st.metric("Samples", metadata['n_samples'])
    
    st.markdown("---")
    
    # Plots
    st.subheader("📈 Visualizations")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('ML Surrogate Model Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: R² comparison
    ax1 = axes[0, 0]
    models = df_comparison['Model'].values
    r2_scores = [float(r) for r in df_comparison['Test R²'].values]
    colors = ['green' if r2 > 0.9 else 'orange' if r2 > 0.7 else 'red' for r2 in r2_scores]
    ax1.bar(models, r2_scores, color=colors)
    ax1.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='Excellent (0.9)')
    ax1.axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='Good (0.7)')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('R² Score')
    ax1.set_title('Test R² Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # Plot 2: Training time
    ax2 = axes[0, 1]
    train_times = [float(r.train_time) for r in results.values()]
    ax2.bar(results.keys(), train_times)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Training Time (seconds)')
    ax2.set_title('Training Time Comparison')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Actual vs Predicted (Best model)
    ax3 = axes[1, 0]
    best_result = results[best_model]
    X_test_scaled = best_result.scaler.transform(X_test) if best_result.scaler else X_test.values
    y_pred = best_result.model.predict(X_test_scaled)
    
    target_idx = 0
    target_name = y_test.columns[target_idx]
    y_true = y_test.iloc[:, target_idx].values
    y_pred_i = y_pred[:, target_idx] if y_pred.ndim > 1 else y_pred
    
    ax3.scatter(y_true, y_pred_i, alpha=0.5)
    ax3.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Perfect Prediction')
    ax3.set_xlabel(f'True {target_name}')
    ax3.set_ylabel(f'Predicted {target_name}')
    ax3.set_title(f'Actual vs Predicted: {best_model} ({target_name})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    r2 = r2_score(y_true, y_pred_i)
    ax3.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax3.transAxes, fontsize=12, verticalalignment='top')
    
    # Plot 4: Feature importance
    ax4 = axes[1, 1]
    if best_result.feature_importance is not None:
        imp_df = best_result.feature_importance
        ax4.barh(imp_df['feature'], imp_df['importance'])
        ax4.set_xlabel('Importance')
        ax4.set_title(f'Feature Importance: {best_model}')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Feature importance not available\nfor this model type', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Feature Importance')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Speed comparison
    st.markdown("---")
    st.subheader("⏱️ Speed Comparison")
    
    # Time for one simulation
    from reservoirsim_ai.grid.reservoir import Reservoir
    from reservoirsim_ai.simulation.simulation import run_simulation
    
    config = base_config.copy()  # Now base_config is defined globally
    
    # Simulator time
    start = time.time()
    reservoir = Reservoir.from_config(config)
    df = run_simulation(reservoir, sim_config)
    simulator_time = time.time() - start
    
    # Get best model's predict time
    surrogate_time = best_result.predict_time if best_result.predict_time > 0 else 0.001
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Full Simulator", f"{simulator_time:.4f}s")
    with col2:
        st.metric("ML Surrogate", f"{surrogate_time:.4f}s")
    with col3:
        speedup = simulator_time / surrogate_time
        st.metric("Speed-up", f"{speedup:.1f}x")
    
else:
    st.info("👈 Configure parameters in the sidebar and click 'Train Surrogate Models' to start.")
    
    with st.expander("📋 What is a Surrogate Model?"):
        st.markdown("""
        **A surrogate model** is a machine learning model that approximates a computationally expensive simulation.
        
        **Why use it?**
        - Full simulator: ~0.1-0.5 seconds per evaluation
        - ML Surrogate: ~0.001 seconds per prediction
        - Speed-up: 50-100x faster!
        
        **Models available:**
        - **Linear Regression** — Fastest, but least accurate
        - **Ridge Regression** — Linear with regularization
        - **Random Forest** — Ensemble of decision trees (best for non-linear)
        - **Gradient Boosting** — Sequential ensemble (very accurate)
        
        **Expected Results:**
        - Random Forest: R² > 0.95
        - Gradient Boosting: R² > 0.94
        - Ridge: R² ~ 0.85
        - Linear: R² ~ 0.82
        """)