# AeroOpt-AI

**Data-Driven Robust Optimization for Predictive Aircraft Maintenance**

## Problem
Airline operators face a critical challenge in balancing aircraft availability, maintenance costs, and safety. Unexpected failures lead to severe operational disruptions (AOG - Aircraft on Ground), while overly conservative maintenance schedules waste remaining useful life (RUL) of components.

## Motivation
Combining machine learning for predictive maintenance with mathematical optimization allows airlines to transition from traditional "preventive" or "reactive" maintenance to a truly "predictive and optimized" strategy. This project bridges the gap between raw data predictions and actionable business decisions.

## Scientific Contribution
AeroOpt-AI introduces a decision-support pipeline that integrates:
1. Data-driven RUL prediction using machine learning.
2. Uncertainty quantification to bound predictions.
3. Mathematical optimization (Mixed Integer Linear Programming) to schedule maintenance.
4. Robust optimization to account for prediction uncertainty.
5. Fleet-wide simulation for policy evaluation.

## Architecture
The project follows a modular, scalable architecture separating data engineering, ML modeling, optimization, simulation, backend APIs, and frontend dashboards.

## Dataset
Uses the NASA C-MAPSS dataset for turbofan engine degradation simulation.

## Machine Learning
Predicts the Remaining Useful Life (RUL) of aircraft components using baseline models and advanced regressors (e.g., XGBoost, LSTM).

## Uncertainty Quantification
Enhances ML predictions with confidence intervals using methods such as Prediction Intervals, Quantile Regression, or Ensembles.

## Mathematical Optimization
Formulates the maintenance scheduling problem as a MILP to minimize costs (maintenance, downtime, disruption, and risk) subject to operational constraints (resource limits, fleet availability).

## Robust Optimization
Extends the deterministic model to handle uncertainty in RUL predictions, providing schedules that remain feasible and cost-effective under worst-case degradation scenarios.

## Simulation
A discrete-event simulation environment to compare different maintenance policies (e.g., periodic vs. ML-based vs. robust optimization) across a virtual fleet.

## Results
The benchmark results (`docs/benchmark_results.md`) show that:
1. **Periodic Maintenance** incurs massive costs due to unnecessary replacements and unexpected failures.
2. **ML Deterministic** eliminates most failures but is sensitive to prediction overestimation.
3. **ML Robust** perfectly eliminates failures by scheduling cautiously based on uncertainty bounds, achieving the best risk-adjusted cost.

## Installation
```bash
git clone <repository>
cd aeroopt-ai
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
### 1. Data Setup
```bash
python scripts/download_data.py --dummy
python src/data/make_dataset.py
python src/preprocessing/preprocessor.py
```

### 2. Model Training
```bash
python src/models/baseline.py
python src/models/advanced_model.py
```

### 3. Launch Platform
**Terminal 1 (Backend API):**
```bash
uvicorn api.main:app --reload
```
**Terminal 2 (Frontend Dashboard):**
```bash
streamlit run frontend/app.py
```

## API
Access the Swagger UI documentation at `http://localhost:8000/docs` when the API is running.

## Experiments
Run the automatic benchmark script:
```bash
python scripts/run_benchmark.py
```

## Limitations
(To be defined)

## Future Work
(To be defined)

## References
- NASA C-MAPSS Dataset
- Remaining Useful Life Prediction literature
- Robust Optimization applied to Maintenance Scheduling

## Author
(Your Name/Portfolio)
