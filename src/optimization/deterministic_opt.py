import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp
from pathlib import Path
import os
import argparse

def solve_deterministic_maintenance(rul_predictions, capacity=2, duration=3):
    """
    Solves the deterministic maintenance scheduling problem using MILP.
    
    Args:
        rul_predictions (list or array): Predicted RUL for each aircraft/engine.
        capacity (int): Max number of simultaneous maintenances.
        duration (int): Duration of maintenance for each aircraft.
    """
    # Create the linear solver with the SCIP backend.
    solver = pywraplp.Solver.CreateSolver('SCIP')
    if not solver:
        raise Exception("SCIP solver not available.")

    num_aircraft = len(rul_predictions)
    # Horizon is maximum possible RUL + some buffer to allow scheduling all
    horizon = int(max(rul_predictions)) + duration * num_aircraft
    
    # Decision Variables
    # x[i, t] = 1 if aircraft i starts maintenance at time t
    x = {}
    for i in range(num_aircraft):
        for t in range(horizon):
            x[i, t] = solver.IntVar(0, 1, f'x_{i}_{t}')
            
    # Constraints
    
    # 1. Each aircraft must be scheduled exactly once
    for i in range(num_aircraft):
        solver.Add(sum(x[i, t] for t in range(horizon)) == 1)
        
    # 2. Capacity constraint: at most `capacity` aircraft in maintenance at any time t
    for t in range(horizon):
        active_maintenance = []
        for i in range(num_aircraft):
            # Aircraft i is in maintenance at time t if it started at tau in [t - duration + 1, t]
            for tau in range(max(0, t - duration + 1), t + 1):
                active_maintenance.append(x[i, tau])
        solver.Add(sum(active_maintenance) <= capacity)
        
    # Objective Function
    # We want to minimize cost:
    # - Wasted life cost: scheduling too early (RUL - t)
    # - Risk cost: scheduling too late (exponential or heavy linear penalty if t > RUL)
    
    objective = solver.Objective()
    for i in range(num_aircraft):
        rul = rul_predictions[i]
        for t in range(horizon):
            # Cost formulation
            if t < rul:
                # Wasted life penalty (e.g., 10 units per cycle left)
                cost = 10 * (rul - t)
            else:
                # Severe penalty for scheduling after predicted RUL (risk of failure)
                cost = 1000 + 500 * (t - rul)
            
            objective.SetCoefficient(x[i, t], float(cost))
            
    objective.SetMinimization()
    
    # Solve
    print("Solving deterministic MILP...")
    status = solver.Solve()
    
    schedule = []
    if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
        print(f"Total Cost: {solver.Objective().Value()}")
        for i in range(num_aircraft):
            for t in range(horizon):
                if x[i, t].solution_value() > 0.5:
                    schedule.append({
                        'aircraft_id': i,
                        'predicted_rul': rul_predictions[i],
                        'scheduled_time': t,
                        'maintenance_end': t + duration
                    })
    else:
        print("No feasible solution found.")
        
    return pd.DataFrame(schedule)

def main():
    project_root = Path(__file__).resolve().parents[2]
    models_dir = project_root / "models"
    results_dir = project_root / "experiments" / "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Load ML predictions
    preds_file = models_dir / "predictions_advanced.csv"
    if not preds_file.exists():
        print("Predictions file not found. Run advanced_model.py first.")
        return
        
    df_preds = pd.read_csv(preds_file)
    
    # For optimization demo, take a subset of the fleet (e.g., 5 aircraft)
    df_subset = df_preds.head(5).copy()
    rul_predictions = df_subset['Pred_Median'].values
    
    print(f"Optimizing maintenance for {len(rul_predictions)} aircraft...")
    print(f"Predicted RULs: {rul_predictions}")
    
    df_schedule = solve_deterministic_maintenance(rul_predictions, capacity=1, duration=5)
    
    print("\nOptimal Schedule:")
    print(df_schedule)
    
    df_schedule.to_csv(results_dir / "deterministic_schedule.csv", index=False)
    print(f"\nSchedule saved to {results_dir}")

if __name__ == "__main__":
    main()
