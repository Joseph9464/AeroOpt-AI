import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Policy Simulation", layout="wide")
st.title("📊 Fleet Policy Simulation")

st.markdown("""
Compare different maintenance policies over time using a Discrete Event Simulator.
""")

col1, col2, col3 = st.columns(3)
with col1:
    num_aircraft = st.number_input("Number of Aircraft", 5, 50, 10)
with col2:
    horizon = st.number_input("Simulation Horizon (Days)", 30, 3650, 365)
with col3:
    policy = st.selectbox("Maintenance Policy", ["periodic", "ml_deterministic", "ml_robust"])

if st.button("Run Simulation"):
    with st.spinner("Running Simulation..."):
        try:
            req_data = {
                "num_aircraft": num_aircraft,
                "horizon": horizon,
                "policy": policy
            }
            res = requests.post("http://localhost:8000/simulate", json=req_data, timeout=10)
            
            if res.status_code == 200:
                data = res.json()
                results = data['results']
                
                st.success("Simulation Complete!")
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Cost", f"${results['total_cost']:,.0f}")
                c2.metric("Total Failures", results['total_failures'])
                c3.metric("Fleet Availability", f"{results['availability']:.2f}%")
                
            else:
                st.error(f"Error from API: {res.text}")
        except Exception as e:
            st.error(f"Failed to connect to API. Is FastAPI running? Error: {e}")
            st.info("Run `uvicorn api.main:app` in a terminal.")

st.divider()
st.markdown("""
### Explanation of Policies:
- **periodic**: Maintenance every N cycles regardless of actual condition. Causes unnecessary maintenance and unexpected failures.
- **ml_deterministic**: Maintenance scheduled right before the median predicted RUL. Can cause failures if the model overestimates the RUL.
- **ml_robust**: Maintenance scheduled based on the lower bound (10th percentile) of the prediction interval. Extreme safety and very low failure rate.
""")
