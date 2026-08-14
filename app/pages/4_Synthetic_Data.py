"""
Synthetic Data Page - Generate and view observed data.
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

from reservoirsim_ai.data_generation.synthetic_data import generate_synthetic_data, save_synthetic_data
from reservoirsim_ai.simulation.simulation import SimulationConfig

st.set_page_config(page_title="Synthetic Data", page_icon="📊", layout="wide")

st.title("📊 Synthetic Data Generation")
st.markdown("Generate synthetic 'observed' data with controlled noise for history matching.")

# Sidebar controls
st.sidebar.header("Data Generation Parameters")

# Reservoir parameters
st.sidebar.subheader("Reservoir Properties")
true_porosity = st.sidebar.slider("True Porosity", 0.05, 0.35, 0.20, step=0.01)
true_permeability = st.sidebar.slider("True Permeability (mD)", 1, 500, 100, step=10)

# Data parameters
st.sidebar.subheader("Data Parameters")
noise_level = st.sidebar.slider("Noise Level (%)", 0, 20, 5, step=1) / 100
n_points = st.sidebar.slider("Data Points", 20, 200, 100, step=10)

# Run button
if st.sidebar.button("📊 Generate Data", type="primary"):
    with st.spinner("Generating synthetic data..."):
        
        # Convert permeability from mD to m²
        permeability_m2 = true_permeability * 9.869e-16
        
        config = {
            "reservoir": {
                "length": 1000.0,
                "nx": 20,
                "porosity": true_porosity,
                "permeability": permeability_m2,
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
        
        # Generate data
        df, true_params = generate_synthetic_data(
            config,
            sim_config,
            noise_std=noise_level,
            seed=42,
        )
        
        # Downsample if needed
        if len(df) > n_points:
            indices = np.linspace(0, len(df)-1, n_points, dtype=int)
            df = df.iloc[indices]
        
        # Store in session state
        st.session_state['synthetic_df'] = df
        st.session_state['synthetic_true_params'] = true_params
        st.session_state['synthetic_noise'] = noise_level
        
        st.success("✅ Synthetic data generated!")

# Display results
if 'synthetic_df' in st.session_state:
    df = st.session_state['synthetic_df']
    true_params = st.session_state['synthetic_true_params']
    noise_level = st.session_state['synthetic_noise']
    
    st.markdown("---")
    
    # True parameters
    st.subheader("📊 True Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Permeability", f"{true_params['permeability']:.2e} m²")
        st.caption(f"{true_params['permeability']/9.869e-16:.0f} mD")
    with col2:
        st.metric("Porosity", f"{true_params['porosity']:.3f}")
    with col3:
        st.metric("Noise Level", f"{noise_level*100:.0f}%")
    
    st.markdown("---")
    
    # Plot data
    st.subheader("📈 Data Visualization")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Synthetic Observed Data', fontsize=16, fontweight='bold')
    
    # Pressure with noise
    ax1 = axes[0, 0]
    ax1.plot(df['time']/86400, df['pressure_mpa'], 'bo', markersize=4, label='Observed (with noise)')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Pressure (MPa)')
    ax1.set_title('Well Pressure')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Rate with noise
    ax2 = axes[0, 1]
    ax2.plot(df['time']/86400, df['rate_m3d'], 'go', markersize=4, label='Observed (with noise)')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Rate (m³/day)')
    ax2.set_title('Production Rate')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Cumulative with noise
    ax3 = axes[1, 0]
    ax3.plot(df['time']/86400, df['cumulative'], 'bo', markersize=4, label='Observed (with noise)')
    ax3.set_xlabel('Time (days)')
    ax3.set_ylabel('Cumulative (m³)')
    ax3.set_title('Cumulative Production')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Missing data visualization
    ax4 = axes[1, 1]
    missing_pressure = df['pressure'].isna().sum()
    missing_rate = df['rate'].isna().sum()
    ax4.bar(['Pressure', 'Rate'], [len(df)-missing_pressure, len(df)-missing_rate], 
            label='Available', color='green', alpha=0.7)
    ax4.bar(['Pressure', 'Rate'], [missing_pressure, missing_rate],
            bottom=[len(df)-missing_pressure, len(df)-missing_rate],
            label='Missing', color='red', alpha=0.7)
    ax4.set_xlabel('Data Type')
    ax4.set_ylabel('Number of Observations')
    ax4.set_title('Data Availability')
    ax4.legend()
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Data table
    st.subheader("📋 Data Table")
    
    # Show data with formatting
    display_df = df.copy()
    display_df['pressure_mpa'] = display_df['pressure_mpa'].round(3)
    display_df['rate_m3d'] = display_df['rate_m3d'].round(2)
    display_df['cumulative'] = display_df['cumulative'].round(2)
    display_df['time_days'] = (display_df['time'] / 86400).round(1)
    
    st.dataframe(display_df[['time_days', 'pressure_mpa', 'rate_m3d', 'cumulative']], use_container_width=True)
    
    # Download button
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name="synthetic_observed_data.csv",
        mime="text/csv",
    )
    
else:
    st.info("👈 Configure parameters in the sidebar and click 'Generate Data' to start.")