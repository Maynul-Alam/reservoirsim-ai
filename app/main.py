"""
ReservoirSim AI - Streamlit Dashboard
Main entry point for the interactive reservoir simulation platform.
"""

import streamlit as st
import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

# Page configuration
st.set_page_config(
    page_title="ReservoirSim AI",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
st.sidebar.title("🛢️ ReservoirSim AI")
st.sidebar.markdown("---")
st.sidebar.markdown("**Navigation**")
st.sidebar.markdown("📊 [Home](#)")
st.sidebar.markdown("⚙️ Simulation")
st.sidebar.markdown("📈 History Matching")
st.sidebar.markdown("🤖 Surrogate Model")
st.sidebar.markdown("📊 Synthetic Data")
st.sidebar.markdown("---")
st.sidebar.markdown("**Project Info**")
st.sidebar.markdown("v0.1.0")
st.sidebar.markdown("Made for MSc Application Portfolio")

# Main content
st.title("🛢️ ReservoirSim AI")
st.subheader("Physics-Based Reservoir Simulation, History Matching & ML-Assisted Production Optimization")

st.markdown("---")

# Overview
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🏗️ Simulator", "1D Single-Phase", "Implicit FD")
    st.caption("Finite-difference pressure solver")

with col2:
    st.metric("📊 History Matching", "2 Parameters", "Nelder-Mead")
    st.caption("Permeability & Porosity")

with col3:
    st.metric("🤖 ML Surrogate", "R² > 0.96", "70x Speed-up")
    st.caption("Random Forest model")

st.markdown("---")

# Project description
st.markdown("""
### 📋 Project Overview

**ReservoirSim AI** is a research-oriented reservoir simulation framework built for MSc application portfolio.

#### Key Features:
- ✅ **Physics-Based Simulator** — 1D single-phase flow with implicit finite-difference solver
- ✅ **Well Models** — Constant rate & BHP with Productivity Index
- ✅ **History Matching** — Parameter estimation using Nelder-Mead optimization
- ✅ **ML Surrogate** — Machine learning models (Random Forest, Gradient Boosting)
- ✅ **Interactive Dashboard** — Visualize and control simulations in real-time

#### Research Questions:
1. *"How accurately can we recover reservoir parameters from production data?"*
2. *"Can ML models approximate the simulator for rapid history matching?"*

---

### 🚀 Quick Start

Use the sidebar to navigate between pages:
- **Simulation** — Run forward simulations and visualize pressure profiles
- **History Matching** — Recover unknown parameters from synthetic data
- **Surrogate Model** — Compare ML models and see speed-up
- **Synthetic Data** — Generate and view observed data with noise
""")

# Footer
st.markdown("---")
st.caption("© 2026 ReservoirSim AI | Built with Python, NumPy, SciPy, Scikit-learn, Streamlit")