"""
Simple demo to visualize your reservoir simulator.
"""

import sys
import os

# Add the project root to Python path so imports work
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import matplotlib.pyplot as plt
import numpy as np
from reservoirsim_ai.grid.reservoir import Reservoir
from reservoirsim_ai.simulation.simulation import SimulationConfig, run_simulation

print("=" * 70)
print("RESERVOIR SIMULATOR DEMO")
print("=" * 70)

# Create reservoir configuration
config = {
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

reservoir = Reservoir.from_config(config)

print(f"\n📍 RESERVOIR PROPERTIES:")
print(f"   Length: {reservoir.length} m")
print(f"   Grid blocks: {reservoir.nx}")
print(f"   Initial pressure: {reservoir.initial_pressure/1e6:.1f} MPa")
print(f"   Pore volume: {reservoir.pore_volume.sum():.2f} m³")

# Run simulation
sim_config = SimulationConfig(
    total_time=365 * 86400,  # 1 year
    time_step=86400,         # 1 day
    well_index=0,
    well_type='bhp',
    bhp=18.0e6,              # 18 MPa
    output_interval=30,
)

print(f"\n⚙️ SIMULATION:")
print(f"   Total time: {sim_config.total_time/86400:.0f} days")
print(f"   BHP: {sim_config.bhp/1e6:.1f} MPa")

df = run_simulation(reservoir, sim_config)

print(f"\n📊 RESULTS:")
print(f"   Final pressure: {df['pressure_mpa'].iloc[-1]:.2f} MPa")
print(f"   Cumulative production: {df['cumulative'].iloc[-1]:.2f} m³")
print(f"   Recovery: {df['cumulative'].iloc[-1] / reservoir.pore_volume.sum() * 100:.2f}% PV")

# Plot results
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('Reservoir Simulation Results', fontsize=14, fontweight='bold')

axes[0,0].plot(df['time']/86400, df['pressure_mpa'], 'b-', linewidth=2)
axes[0,0].set_xlabel('Time (days)')
axes[0,0].set_ylabel('Pressure (MPa)')
axes[0,0].set_title('Well Pressure')
axes[0,0].grid(True, alpha=0.3)

axes[0,1].plot(df['time']/86400, df['rate_m3d'], 'g-', linewidth=2)
axes[0,1].set_xlabel('Time (days)')
axes[0,1].set_ylabel('Rate (m³/day)')
axes[0,1].set_title('Production Rate')
axes[0,1].grid(True, alpha=0.3)

axes[1,0].fill_between(df['time']/86400, 0, df['cumulative'], alpha=0.3, color='blue')
axes[1,0].plot(df['time']/86400, df['cumulative'], 'b-', linewidth=2)
axes[1,0].set_xlabel('Time (days)')
axes[1,0].set_ylabel('Cumulative (m³)')
axes[1,0].set_title('Cumulative Production')
axes[1,0].grid(True, alpha=0.3)

sc = axes[1,1].scatter(df['pressure_mpa'], df['rate_m3d'], 
                       c=df['time']/86400, cmap='viridis', s=50, alpha=0.7)
axes[1,1].plot(df['pressure_mpa'], df['rate_m3d'], 'b-', alpha=0.3)
axes[1,1].set_xlabel('Pressure (MPa)')
axes[1,1].set_ylabel('Rate (m³/day)')
axes[1,1].set_title('IPR Curve')
axes[1,1].grid(True, alpha=0.3)
plt.colorbar(sc, ax=axes[1,1], label='Time (days)')

plt.tight_layout()
plt.savefig('demo_results.png', dpi=150)
print(f"\n✅ Plot saved: demo_results.png")
plt.show()

print(f"\n🚀 Demo complete!")