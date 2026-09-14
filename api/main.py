from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import numpy as np

# In a real scenario, we would import the ML model and optimization module here
from src.simulation.simulator import FleetSimulator

app = FastAPI(title="AeroOpt-AI API", version="1.0.0")

class SimulationRequest(BaseModel):
    num_aircraft: int = 10
    horizon: int = 365
    policy: str = "ml_robust"

@app.get("/")
def read_root():
    return {"message": "Welcome to AeroOpt-AI API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/fleet")
def get_fleet_status():
    """Mock endpoint to return current fleet status."""
    return {
        "active_aircraft": 10,
        "average_health_score": 0.85,
        "critical_warnings": 1
    }

@app.post("/simulate")
def run_simulation(req: SimulationRequest):
    if req.policy not in ["periodic", "ml_deterministic", "ml_robust"]:
        raise HTTPException(status_code=400, detail="Invalid policy")
        
    sim = FleetSimulator(num_aircraft=req.num_aircraft, horizon=req.horizon, policy=req.policy)
    sim.run()
    results = sim.get_results()
    
    return {
        "status": "success",
        "parameters": req.dict(),
        "results": results,
        "history_summary": {
            "final_day": sim.history[-1] if sim.history else None
        }
    }

# To run: uvicorn api.main:app --reload
