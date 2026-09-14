import streamlit as st
import requests
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="AeroOpt-AI Dashboard", layout="wide", page_icon="✈️")

st.title("✈️ AeroOpt-AI Dashboard")
st.markdown("### Data-Driven Robust Optimization for Predictive Aircraft Maintenance")

st.markdown("""
Welcome to the AeroOpt-AI monitoring platform. 
Use the sidebar to navigate between:
- **Fleet**: Real-time overview of aircraft health and Remaining Useful Life (RUL).
- **Optimization**: Run deterministic or robust MILP maintenance scheduling.
- **Simulation**: Benchmark maintenance policies in a discrete event simulation.
""")

st.divider()

col1, col2, col3 = st.columns(3)

try:
    # Attempt to fetch health from API
    # Assumes API is running on localhost:8000
    res = requests.get("http://localhost:8000/fleet", timeout=2)
    if res.status_code == 200:
        data = res.json()
        col1.metric("Active Aircraft", data.get("active_aircraft", 10))
        col2.metric("Average Health Score", f"{data.get('average_health_score', 0.85)*100:.1f}%")
        col3.metric("Critical Warnings", data.get("critical_warnings", 0), delta="-1" if data.get("critical_warnings", 0) == 0 else "0", delta_color="inverse")
except Exception:
    st.warning("⚠️ FastAPI Backend is not reachable. Please run `uvicorn api.main:app` in a terminal.")
    col1.metric("Active Aircraft", "N/A")
    col2.metric("Average Health Score", "N/A")
    col3.metric("Critical Warnings", "N/A")

st.divider()
st.info("👈 Please select a module from the sidebar.")
