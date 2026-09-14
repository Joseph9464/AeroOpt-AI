import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Fleet Status", layout="wide")
st.title("🛫 Fleet Status & RUL Predictions")

# Mocking the fleet predictions for the dashboard (would normally come from API)
np.random.seed(42)
n_aircraft = 15
data = {
    'Aircraft_ID': [f'AC-{100+i}' for i in range(n_aircraft)],
    'Cycles_Flown': np.random.randint(50, 250, n_aircraft),
    'RUL_Lower': np.random.randint(10, 80, n_aircraft),
}
df = pd.DataFrame(data)
df['RUL_Median'] = df['RUL_Lower'] + np.random.randint(10, 30, n_aircraft)
df['RUL_Upper'] = df['RUL_Median'] + np.random.randint(10, 40, n_aircraft)
df['Health_Status'] = np.where(df['RUL_Lower'] < 20, 'Critical', 
                               np.where(df['RUL_Lower'] < 50, 'Warning', 'Healthy'))

st.markdown("### Fleet Overview")

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Total Aircraft", len(df))
col2.metric("Critical Status", len(df[df['Health_Status'] == 'Critical']))
col3.metric("Average RUL (Median)", f"{df['RUL_Median'].mean():.1f} cycles")

st.divider()

# RUL Plot with Uncertainty
st.markdown("### Remaining Useful Life (RUL) with Uncertainty Bounds")

fig = go.Figure()

# Add intervals
for i, row in df.iterrows():
    fig.add_trace(go.Scatter(
        x=[row['Aircraft_ID'], row['Aircraft_ID']],
        y=[row['RUL_Lower'], row['RUL_Upper']],
        mode='lines',
        line=dict(color='rgba(100,100,100,0.5)', width=8),
        showlegend=False
    ))

# Add Median Points
colors = {'Critical': 'red', 'Warning': 'orange', 'Healthy': 'green'}
marker_colors = df['Health_Status'].map(colors)

fig.add_trace(go.Scatter(
    x=df['Aircraft_ID'],
    y=df['RUL_Median'],
    mode='markers',
    marker=dict(color=marker_colors, size=12, symbol='diamond'),
    name='Median RUL'
))

fig.update_layout(
    xaxis_title="Aircraft ID",
    yaxis_title="Remaining Useful Life (Cycles)",
    hovermode="x unified"
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Detailed Data")
st.dataframe(df.style.applymap(lambda v: 'color: red' if v == 'Critical' else ('color: orange' if v == 'Warning' else 'color: green'), subset=['Health_Status']))
