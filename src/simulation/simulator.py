import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class Aircraft:
    id: int
    true_rul: int
    current_age: int = 0
    in_maintenance: bool = False
    maintenance_days_left: int = 0
    failures: int = 0
    total_maintenance_cost: float = 0
    total_downtime: int = 0

class FleetSimulator:
    def __init__(self, num_aircraft: int, horizon: int, policy: str = "periodic", maintenance_duration: int = 5):
        self.num_aircraft = num_aircraft
        self.horizon = horizon
        self.policy = policy
        self.maintenance_duration = maintenance_duration
        self.time = 0
        self.fleet = self._init_fleet()
        
        # Costs
        self.cost_maintenance = 1000
        self.cost_failure = 50000
        self.cost_downtime = 500  # per day
        
        # Stats tracking
        self.history = []

    def _init_fleet(self) -> List[Aircraft]:
        np.random.seed(42)
        fleet = []
        for i in range(self.num_aircraft):
            # True initial RUL sampled from a distribution
            true_rul = np.random.randint(50, 150)
            fleet.append(Aircraft(id=i, true_rul=true_rul))
        return fleet
        
    def _get_ml_predictions(self) -> Dict[int, Dict[str, float]]:
        """Mocks ML predictions with uncertainty based on true RUL."""
        preds = {}
        for a in self.fleet:
            if a.in_maintenance:
                continue
            # Error decreases as we get closer to failure (typical in RUL)
            noise_scale = max(2.0, a.true_rul * 0.2)
            median_pred = max(1.0, np.random.normal(a.true_rul, noise_scale))
            
            preds[a.id] = {
                'lower': max(1.0, median_pred - 1.28 * noise_scale), # approx 10th percentile
                'median': median_pred,
                'upper': median_pred + 1.28 * noise_scale # approx 90th percentile
            }
        return preds

    def _make_decisions(self, preds: Dict[int, Dict[str, float]]) -> List[int]:
        """Decides which aircraft to send to maintenance based on policy."""
        to_maintain = []
        if self.policy == "periodic":
            # Simple threshold rule (e.g., maintain every 100 cycles)
            for a in self.fleet:
                if not a.in_maintenance and a.current_age >= 100:
                    to_maintain.append(a.id)
                    
        elif self.policy == "ml_deterministic":
            # Send if predicted median RUL <= threshold (e.g., 5 days buffer)
            for a_id, p in preds.items():
                if p['median'] <= 5:
                    to_maintain.append(a_id)
                    
        elif self.policy == "ml_robust":
            # Send if predicted lower bound RUL <= threshold (very safe)
            for a_id, p in preds.items():
                if p['lower'] <= 10:
                    to_maintain.append(a_id)
                    
        return to_maintain

    def run(self):
        for t in range(self.horizon):
            self.time = t
            
            # 1. Predictions
            preds = self._get_ml_predictions()
            
            # 2. Decisions
            maintenance_decisions = self._make_decisions(preds)
            
            # 3. State Update & Cost calculation
            daily_cost = 0
            active_aircraft = 0
            
            for a in self.fleet:
                if a.in_maintenance:
                    a.maintenance_days_left -= 1
                    a.total_downtime += 1
                    daily_cost += self.cost_downtime
                    if a.maintenance_days_left <= 0:
                        a.in_maintenance = False
                        a.current_age = 0
                        a.true_rul = np.random.randint(120, 180) # new component
                else:
                    if a.id in maintenance_decisions:
                        a.in_maintenance = True
                        a.maintenance_days_left = self.maintenance_duration
                        a.total_maintenance_cost += self.cost_maintenance
                        daily_cost += self.cost_maintenance
                    else:
                        a.current_age += 1
                        a.true_rul -= 1
                        active_aircraft += 1
                        
                        # Failure check
                        if a.true_rul <= 0:
                            a.failures += 1
                            a.in_maintenance = True
                            a.maintenance_days_left = self.maintenance_duration * 2 # longer repair
                            a.total_maintenance_cost += self.cost_failure
                            daily_cost += self.cost_failure
            
            # Log step
            self.history.append({
                'time': t,
                'active_aircraft': active_aircraft,
                'daily_cost': daily_cost,
                'total_failures': sum(a.failures for a in self.fleet)
            })

    def get_results(self) -> dict:
        total_cost = sum(a.total_maintenance_cost for a in self.fleet) + sum(a.total_downtime * self.cost_downtime for a in self.fleet)
        total_failures = sum(a.failures for a in self.fleet)
        total_downtime = sum(a.total_downtime for a in self.fleet)
        availability = 1 - (total_downtime / (self.num_aircraft * self.horizon))
        
        return {
            'policy': self.policy,
            'total_cost': total_cost,
            'total_failures': total_failures,
            'availability': availability * 100
        }

if __name__ == "__main__":
    print("Running simulations...")
    results = []
    for policy in ["periodic", "ml_deterministic", "ml_robust"]:
        sim = FleetSimulator(num_aircraft=10, horizon=365, policy=policy)
        sim.run()
        res = sim.get_results()
        results.append(res)
        print(f"Policy: {policy:18} | Cost: ${res['total_cost']:9.2f} | Failures: {res['total_failures']:2} | Availability: {res['availability']:5.2f}%")
