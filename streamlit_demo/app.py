"""Read-only portfolio demo; no live fleet connection or training."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.optimization.maintenance_v2 import plan

st.set_page_config(page_title="AeroOpt-AI | Maintenance intelligence",layout="wide")
st.title("AeroOpt-AI")
st.caption("Industrial predictive maintenance · research prototype")
st.warning("NASA C-MAPSS contains simulated engine degradation. This demonstration is not a certified maintenance tool.")
tab1,tab2,tab3=st.tabs(["Predictive intelligence","Maintenance planner","Fleet evaluation"])
with tab1:
    st.subheader("Verified initial FD001 benchmark")
    st.caption("100 test engines · exploratory results · source: GitHub Actions run 48327456290")
    df=pd.DataFrame({"Model":["Constant","Ridge","Random forest","Gradient boosting"],"MAE":[38.4,25.033017435,19.387107686,18.163530158],"RMSE":[48.745256179,30.367365807,27.000357235,24.941623151]})
    st.dataframe(df,hide_index=True)
    st.bar_chart(df.set_index("Model")["MAE"])
    st.info("The original validation rule selected the constant model. Test results are descriptive, not a basis for retrospective model selection.")
    st.metric("Initial interval coverage","99%")
    st.caption("Nominal 90%; mean width 109.97 cycles. Wide intervals limit decision usefulness.")
    v2=ROOT/"demo"/"v2_metrics.json"
    if v2.exists():
        result=json.loads(v2.read_text())
        st.subheader("Frozen v2 cross-domain evaluation")
        st.write("Selected on grouped FD001 validation:",result["selected"])
        st.dataframe(pd.DataFrame(result["test"]).T)
        st.json(result["validation_mae"])
    st.markdown("[Reproducible initial benchmark](https://github.com/Joseph9464/AeroOpt-AI/actions/runs/48327456290)")
with tab2:
    st.subheader("Interactive capacity-constrained scheduling")
    st.caption("Illustrative forecasts and costs; change inputs to explore the MILP. These are not live aircraft readings.")
    fleet=st.slider("Number of virtual assets",3,10,6)
    shop=st.slider("Workshop slots",1,4,2)
    point=st.slider("Base point RUL (cycles)",2,25,10)
    uncertainty=st.slider("Uncertainty margin (cycles)",0,15,4)
    forecasts=np.maximum(0,point+np.arange(fleet)*2-4)
    lower=np.maximum(0,forecasts-uncertainty)
    mode=st.radio("Planning policy",["Point forecast","Conservative lower bound"],horizontal=True)
    deadline=np.maximum(0,(forecasts if mode=="Point forecast" else lower)-2)
    starts,status=plan(deadline,np.full(12,shop))
    st.write("Solver status:",status)
    st.dataframe(pd.DataFrame({"Asset":[f"E{i+1:02d}" for i in range(fleet)],"Point RUL":forecasts,"Lower bound":lower,"Deadline":deadline,"Start day":[str(t) if t is not None else "Deferred" for t in starts]}),hide_index=True)
    load=np.zeros(12)
    for t in starts:
        if t is not None: load[t:t+3]+=1
    st.bar_chart(pd.DataFrame({"Occupied slots":load,"Capacity":np.full(12,shop)}))
    st.caption("Three-day intervention; soft deadline violations are penalized, not prohibited. A deferred job is not a guarantee of safe operation.")
with tab3:
    p=ROOT/"demo"/"simulation_summary.json"
    if p.exists():
        result=json.loads(p.read_text())
        st.dataframe(pd.DataFrame(result["summary"]),hide_index=True)
        st.dataframe(pd.DataFrame(result["paired"]),hide_index=True)
        st.caption(result["limitations"])
    else:
        st.info("The revised fleet replay results will appear here only after a verified run is published. No simulated outcomes are fabricated.")
    st.markdown("[Source code and protocol](https://github.com/Joseph9464/AeroOpt-AI/tree/portfolio-ai-2027)")
