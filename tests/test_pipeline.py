import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import compute_metrics
from src.simulation.simulator import FleetSimulator
from src.optimization.deterministic_opt import solve_deterministic_maintenance

def test_metrics():
    y_true = np.array([100, 50, 10])
    y_pred = np.array([110, 50, 5])
    metrics = compute_metrics(y_true, y_pred)
    
    assert 'MAE' in metrics
    assert 'RMSE' in metrics
    assert 'Score' in metrics
    assert metrics['MAE'] > 0

def test_simulator_init():
    sim = FleetSimulator(num_aircraft=5, horizon=10, policy="periodic")
    assert len(sim.fleet) == 5
    assert sim.horizon == 10

def test_simulator_run():
    sim = FleetSimulator(num_aircraft=2, horizon=5, policy="ml_robust")
    sim.run()
    results = sim.get_results()
    assert 'total_cost' in results
    assert 'availability' in results

def test_deterministic_optimization():
    rul_predictions = [20, 25, 30]
    schedule = solve_deterministic_maintenance(rul_predictions, capacity=1, duration=5)
    
    assert not schedule.empty
    assert len(schedule) == 3
    # Check capacity constraint indirectly: none should overlap exactly
    starts = schedule['scheduled_time'].values
    starts.sort()
    # Given capacity=1, duration=5, diff between starts should be >= 5
    assert np.all(np.diff(starts) >= 5)
