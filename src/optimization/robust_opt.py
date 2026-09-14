import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp
from pathlib import Path
import os
import argparse

def solve_robust_maintenance(rul_lower, rul_median, rul_upper, capacity=2, duration=3):
    """
    Solves the robust maintenance scheduling problem using MILP (Scenario-based).
    Minimizes the expected cost across 3 scenarios: pessimistic, nominal, optimistic.
    
    Args:
        rul_lower: 10th percentile RUL predictions
        rul_median: 50th percentile RUL predictions
        rul_upper: 90th percentile RUL predictions
        capacity (int): Max number of simultaneous maintenances.
        duration (int): Duration of maintenance for each aircraft.
    """
    solver = pywraplp.Solver.CreateSolver('SCIP')
    if not solver:
        raise Exception("SCIP solver not available.")

    num_aircraft = len(rul_median)
    horizon = int(max(rul_upper)) + duration * num_aircraft
    
    # Decision Variables: schedule t
    x = {}
    for i in range(num_aircraft):
        for t in range(horizon):
            x[i, t] = solver.IntVar(0, 1, f'x_{i}_{t}')
            
    # Constraints
    for i in range(num_aircraft):
        solver.Add(sum(x[i, t] for t in range(horizon)) == 1)
        
    for t in range(horizon):
        active_maintenance = []
        for i in range(num_aircraft):
            for tau in range(max(0, t - duration + 1), t + 1):
                active_maintenance.append(x[i, tau])
        solver.Add(sum(active_maintenance) <= capacity)
        
    # Objective: Minimize Expected Cost across Scenarios
    # Scenarios: s1 (lower, prob=0.2), s2 (median, prob=0.6), s3 (upper, prob=0.2)
    scenarios = [
        {'rul': rul_lower, 'prob': 0.2},
        {'rul': rul_median, 'prob': 0.6},
        {'rul': rul_upper, 'prob': 0.2}
    ]
    
    objective = solver.Objective()
    
    for i in range(num_aircraft):
        for t in range(horizon):
            expected_cost = 0
            for s in scenarios:
                rul = s['rul'][i]
                prob = s['prob']
                
                if t < rul:
                    cost = 10 * (rul - t)
                else:
                    cost = 1000 + 500 * (t - rul)
                expected_cost += prob * cost
                
            objective.SetCoefficient(x[i, t], float(expected_cost))
            
    objective.SetMinimization()
    
    print("Solving robust MILP...")
    status = solver.Solve()
    
    schedule = []
    if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
        print(f"Total Expected Cost: {solver.Objective().Value()}")
        for i in range(num_aircraft):
            for t in range(horizon):
                if x[i, t].solution_value() > 0.5:
                    schedule.append({
                        'aircraft_id': i,
                        'pred_lower': rul_lower[i],
                        'pred_median': rul_median[i],
                        'pred_upper': rul_upper[i],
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
    
    # Load ML predictions
    preds_file = models_dir / "predictions_advanced.csv"
    df_preds = pd.read_csv(preds_file)
    
    df_subset = df_preds.head(5).copy()
    
    print(f"Robust Optimization for {len(df_subset)} aircraft...")
    
    df_schedule = solve_robust_maintenance(
        rul_lower=df_subset['Pred_Lower'].values,
        rul_median=df_subset['Pred_Median'].values,
        rul_upper=df_subset['Pred_Upper'].values,
        capacity=1,
        duration=5
    )
    
    print("\nRobust Optimal Schedule:")
    print(df_schedule)
    df_schedule.to_csv(results_dir / "robust_schedule.csv", index=False)

if __name__ == "__main__":
    main()
