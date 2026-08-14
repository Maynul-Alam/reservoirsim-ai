"""
Simulation Page - Run forward simulations and visualize results.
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

from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import SimulationConfig, run_simulation

st.set_page_config(page_title="Simulation", page_icon="⚙️", layout="wide")

st.title("⚙️ Forward Simulation")
st.markdown("Run reservoir simulations and visualize pressure and production behavior.")

# Sidebar controls
st.sidebar.header("Simulation Parameters")

# Reservoir parameters
st.sidebar.subheader("Reservoir Properties")
length = st.sidebar.slider("Length (m)", 500, 5000, 1000, step=100)
nx = st.sidebar.slider("Grid Blocks", 10, 50, 20, step=5)
porosity = st.sidebar.slider("Porosity", 0.05, 0.35, 0.20, step=0.01)
permeability = st.sidebar.slider("Permeability (mD)", 1, 500, 100, step=10)
thickness = st.sidebar.slider("Thickness (m)", 5, 50, 10, step=5)
width = st.sidebar.slider("Width (m)", 50, 500, 100, step=50)

# Convert permeability from mD to m²
permeability_m2 = permeability * 9.869e-16

# Well parameters
st.sidebar.subheader("Well Control")
well_type = st.sidebar.selectbox("Well Type", ["BHP", "Rate"])
well_index = st.sidebar.slider("Well Position (Grid Block)", 0, nx-1, 0)

if well_type == "BHP":
    bhp = st.sidebar.slider("BHP (MPa)", 5, 25, 18, step=1) * 1e6
    rate = None
else:
    rate = st.sidebar.slider("Rate (m³/day)", 1, 100, 10, step=1) / 86400  # Convert to m³/s
    bhp = None

# Simulation time
st.sidebar.subheader("Simulation Time")
total_days = st.sidebar.slider("Total Time (days)", 10, 365, 100, step=10)
time_step_days = st.sidebar.slider("Time Step (days)", 1, 10, 1, step=1)

# Build configuration
config = {
    "reservoir": {
        "length": float(length),
        "nx": int(nx),
        "porosity": float(porosity),
        "permeability": float(permeability_m2),
        "thickness": float(thickness),
        "width": float(width),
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

# Create simulation config
sim_config = SimulationConfig(
    total_time=total_days * 86400,
    time_step=time_step_days * 86400,
    well_index=well_index,
    well_type='bhp' if well_type == "BHP" else 'rate',
    bhp=bhp if well_type == "BHP" else None,
    rate=rate if well_type == "Rate" else None,
    output_interval=1,
)

# Run simulation button
if st.sidebar.button("▶️ Run Simulation", type="primary"):
    with st.spinner("Running simulation..."):
        # Create reservoir
        reservoir = Reservoir.from_config(config)
        
        # Run simulation
        df = run_simulation(reservoir, sim_config)
        
        # Store in session state
        st.session_state['simulation_df'] = df
        st.session_state['simulation_reservoir'] = reservoir
        st.session_state['simulation_config'] = config
        
        st.success("✅ Simulation complete!")

# Display results
if 'simulation_df' in st.session_state:
    df = st.session_state['simulation_df']
    reservoir = st.session_state['simulation_reservoir']
    
    st.markdown("---")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Initial Pressure", f"{df['pressure_mpa'].iloc[0]:.1f} MPa")
    with col2:
        st.metric("Final Pressure", f"{df['pressure_mpa'].iloc[-1]:.1f} MPa")
    with col3:
        st.metric("Cumulative Production", f"{df['cumulative'].iloc[-1]:.1f} m³")
    with col4:
        recovery = df['cumulative'].iloc[-1] / reservoir.pore_volume.sum() * 100
        st.metric("Recovery", f"{recovery:.1f}% PV")
    
    # Tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["📊 Production History", "📈 Pressure Profile", "📋 Data Table"])
    
    with tab1:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Pressure
        axes[0, 0].plot(df['time']/86400, df['pressure_mpa'], 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Time (days)')
        axes[0, 0].set_ylabel('Pressure (MPa)')
        axes[0, 0].set_title('Well Pressure')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Rate
        axes[0, 1].plot(df['time']/86400, df['rate_m3d'], 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Time (days)')
        axes[0, 1].set_ylabel('Rate (m³/day)')
        axes[0, 1].set_title('Production Rate')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Cumulative
        axes[1, 0].fill_between(df['time']/86400, 0, df['cumulative'], alpha=0.3, color='blue')
        axes[1, 0].plot(df['time']/86400, df['cumulative'], 'b-', linewidth=2)
        axes[1, 0].set_xlabel('Time (days)')
        axes[1, 0].set_ylabel('Cumulative (m³)')
        axes[1, 0].set_title('Cumulative Production')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Rate vs Pressure (IPR)
        axes[1, 1].scatter(df['pressure_mpa'], df['rate_m3d'], c=df['time']/86400, cmap='viridis', s=30, alpha=0.7)
        axes[1, 1].set_xlabel('Pressure (MPa)')
        axes[1, 1].set_ylabel('Rate (m³/day)')
        axes[1, 1].set_title('IPR Curve')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab2:
        # Pressure profile evolution
        st.subheader("Pressure Profile Evolution")
        
        # We need to re-run simulation to get profiles
        # For now, show final pressure profile
        fig, ax = plt.subplots(figsize=(10, 6))
        
        centers = reservoir.centers
        pressure = reservoir.pressure
        
        ax.plot(centers / 1000, pressure / 1e6, 'b-', linewidth=2)
        ax.axhline(y=sim_config.bhp/1e6 if well_type == "BHP" else 0, 
                   color='r', linestyle='--', alpha=0.7, label='BHP')
        ax.set_xlabel('Distance from Well (km)')
        ax.set_ylabel('Pressure (MPa)')
        ax.set_title('Final Pressure Profile')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        st.pyplot(fig)
        
        # Show grid properties
        st.subheader("Grid Properties")
        grid_data = pd.DataFrame({
            'Block': range(len(centers)),
            'Center (m)': centers,
            'Pressure (MPa)': pressure / 1e6,
            'Porosity': reservoir.porosity,
            'Permeability (m²)': reservoir.permeability,
        })
        st.dataframe(grid_data, use_container_width=True)
    
    with tab3:
        st.subheader("Simulation Data")
        st.dataframe(df, use_container_width=True)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="simulation_results.csv",
            mime="text/csv",
        )
else:
    st.info("👈 Configure parameters in the sidebar and click 'Run Simulation' to start.")
    
    # Show default configuration
    with st.expander("📋 Current Configuration"):
        st.json({
            "Reservoir": {
                "Length": length,
                "Grid Blocks": nx,
                "Porosity": porosity,
                "Permeability": f"{permeability} mD",
            },
            "Well": {
                "Type": well_type,
                "Position": f"Block {well_index}",
            },
            "Simulation": {
                "Total Time": f"{total_days} days",
                "Time Step": f"{time_step_days} days",
            }
        })