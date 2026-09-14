import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
import os
import sys

# Add src to path to import optimization functions directly if needed, or we can use mock data
sys.path.append(str(Path(__file__).resolve().parents[2]))
try:
    from src.optimization.deterministic_opt import solve_deterministic_maintenance
    from src.optimization.robust_opt import solve_robust_maintenance
    HAS_OPT = True
except ImportError:
    HAS_OPT = False

st.set_page_config(page_title="Maintenance Optimization", layout="wide")
st.title("⚙️ Maintenance Scheduling Optimization")

st.markdown("""
This module solves the Mixed Integer Linear Programming (MILP) problem to schedule maintenance.
- **Deterministic**: Assumes the Median RUL is exactly true.
- **Robust**: Considers the uncertainty interval [Lower, Upper] to minimize expected cost.
""")

col1, col2 = st.columns(2)
with col1:
    strategy = st.radio("Select Strategy", ["Deterministic", "Robust"])
with col2:
    capacity = st.slider("Hangar Capacity (Max simultaneous)", 1, 5, 2)
    duration = st.slider("Maintenance Duration (Days)", 1, 10, 5)

if st.button("Run Optimization"):
    with st.spinner(f"Solving {strategy} MILP with Google OR-Tools..."):
        # Generate dummy fleet for optimization
        np.random.seed(42)
        n = 8
        rul_lower = np.random.randint(10, 60, n)
        rul_median = rul_lower + np.random.randint(5, 15, n)
        rul_upper = rul_median + np.random.randint(10, 25, n)
        
        if HAS_OPT:
            if strategy == "Deterministic":
                schedule = solve_deterministic_maintenance(rul_median, capacity, duration)
            else:
                schedule = solve_robust_maintenance(rul_lower, rul_median, rul_upper, capacity, duration)
                
            if not schedule.empty:
                st.success("Optimal schedule found!")
                st.dataframe(schedule)
                
                # Gantt Chart
                fig = px.timeline(
                    schedule, 
                    x_start="scheduled_time", 
                    x_end="maintenance_end", 
                    y="aircraft_id",
                    title="Maintenance Schedule (Gantt)"
                )
                fig.update_yaxes(autorange="reversed", type='category')
                fig.layout.xaxis.type = 'linear'
                for i in range(len(fig.data)):
                    fig.data[i].x = schedule['maintenance_end'] - schedule['scheduled_time']
                    fig.data[i].base = schedule['scheduled_time']
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("No feasible solution found.")
        else:
            st.error("Optimization module not found. Run from project root.")
