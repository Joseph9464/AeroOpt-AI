# Scientific Methodology

This document outlines the theoretical foundations and algorithms implemented in AeroOpt-AI.

## 1. Degradation Modeling and RUL Prediction
We model the degradation of aircraft engines using a purely data-driven approach applied to multivariate sensor timeseries (NASA C-MAPSS dataset).

**Algorithm:** Gradient Boosting Regressor (using Quantile Loss).
Let $X_t$ be the sensor readings at cycle $t$. We predict the Remaining Useful Life (RUL):
$$ RUL = f_\theta(X_t) $$

To capture the uncertainty, we use Quantile Regression to estimate the conditional quantiles:
- $\hat{q}_{0.1}(X_t)$: 10th percentile (pessimistic bound)
- $\hat{q}_{0.5}(X_t)$: 50th percentile (median, nominal prediction)
- $\hat{q}_{0.9}(X_t)$: 90th percentile (optimistic bound)

## 2. Maintenance Optimization Problem
We formulate the scheduling problem as a Mixed Integer Linear Program (MILP).

### Sets & Indices
- $i \in \{1, \dots, N\}$: Aircraft/Engine
- $t \in \{1, \dots, H\}$: Time index (days/cycles)

### Parameters
- $C_{maint}$: Fixed cost of maintenance.
- $C_{waste}(t) = c \cdot (RUL_i - t)^+$: Wasted life cost if maintained early.
- $C_{risk}(t) = \text{heavy penalty if } t > RUL_i$: Risk of failure.
- $K$: Maximum hangar capacity.
- $D$: Duration of maintenance.

### Decision Variables
- $x_{i,t} \in \{0, 1\}$: 1 if maintenance for aircraft $i$ starts at time $t$.

### Objective
Minimize the total expected maintenance cost:
$$ \min \sum_{i=1}^N \sum_{t=1}^H x_{i,t} \cdot \left( C_{maint} + \text{Cost}(i, t) \right) $$

### Constraints
1. **Completion Constraint:** Every aircraft must be maintained exactly once.
$$ \sum_{t=1}^H x_{i,t} = 1 \quad \forall i $$

2. **Capacity Constraint:** The number of aircraft in maintenance simultaneously cannot exceed $K$.
$$ \sum_{i=1}^N \sum_{\tau = t-D+1}^t x_{i,\tau} \le K \quad \forall t $$

## 3. Robust Optimization
Because $RUL$ is uncertain, a deterministic approach using the median $\hat{q}_{0.5}$ can lead to catastrophic failures if the true RUL is closer to $\hat{q}_{0.1}$.
We apply a **Scenario-Based Optimization** framework.
Let $S = \{s_{pessimistic}, s_{nominal}, s_{optimistic}\}$ be the set of scenarios derived from the ML quantiles, with probabilities $P_s \in \{0.2, 0.6, 0.2\}$.

The objective becomes:
$$ \min \sum_{i=1}^N \sum_{t=1}^H x_{i,t} \cdot \mathbb{E}_s[\text{Cost}_s(i, t)] $$
Where $\text{Cost}_s$ is computed using the $RUL$ bound of scenario $s$. This naturally shifts the optimal schedule to earlier dates to avoid the massive failure penalties of the pessimistic scenario, resulting in a **Robust Policy**.

## 4. Limitations
- The current model assumes independent component failures.
- Hangar capacity is modeled simply; real logistics involve parts availability and mechanic shifts.
- The simulator uses a simplistic failure model.
