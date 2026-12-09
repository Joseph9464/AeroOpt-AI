# AeroOpt-AI

**Data-Driven Robust Optimization for Predictive Aircraft Maintenance**

## Live demonstration

[Launch AeroOpt-AI on Streamlit](https://joseph-aeroopt-ai.streamlit.app/). This CPU-only research demonstration displays measured predictive results, a capacity-constrained interactive maintenance planner with illustrative inputs, and paired simulated fleet results. It does not connect to operational aircraft or provide certified maintenance advice.

### Verified v2 evaluation

[GitHub Actions run 48329832836](https://github.com/Joseph9464/AeroOpt-AI/actions/runs/48329832836) completed successfully, including eight targeted automated tests and dashboard smoke tests. Random Forest was selected by grouped FD001 validation (MAE 25.94 cycles). On the independent FD003 transfer set (100 engines), MAE was 29.25 cycles, RMSE 36.67 cycles and empirical interval coverage 90%, with mean width 106.01 cycles and 10% lower-bound violations. The FD001 v2 holdout is exploratory.

In the 30 paired fleet simulations (five seeds, two workshop capacities, three policies; eight assets, 180 days), the conservative MILP had a mean hypothetical cost of 16,600 versus 31,500 for periodic maintenance and 82,500 for point-forecast MILP. This is a descriptive 47.3% cost reduction versus the periodic baseline in these scenarios. Both the periodic and conservative policies had zero observed failures; the point policy averaged 1.4. Conservative availability averaged 98.64%, compared with 97.38% for periodic maintenance and 98.76% for the point policy. Costs and capacity are hypothetical, the underlying degradation trajectories are simulated, and five paired seeds are insufficient to establish general performance or safety.

[Predictive metrics](demo/v2_metrics.json) · [Simulation metrics](demo/simulation_summary.json) · [Initial benchmark](docs/fd001_initial_results.md).

## Industrial intelligence v2 (development branch)

The revised research pipeline separates model fitting from engine-grouped validation and conformal calibration. It compares a constant model, age-only ridge, sensor ridge, random forest, XGBoost and a causal 20-cycle LSTM. A three-fold development-only rule selects the model; the official FD001 holdout is exploratory because initial outcomes are known. FD003 is an independent zero-shot transfer test with a changed fault mode. Its complete training trajectories are used only for fleet replay, never to train, tune or calibrate the predictor.

The scheduling module uses a rolling binary MILP with explicit multi-day workshop occupancy, hypothetical costs and soft deadline penalties. It compares periodic maintenance, point forecasts and conservative interval lower endpoints, with identical exogenous episode sequences for each seed. Conservative deadlines are a robust surrogate over an interval, not a proof of safety. The simulation assumes one observed operating cycle per day and synthetic repair/replacement rules.

### Reproduce the revised pipeline

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r streamlit_demo/requirements.txt scikit-learn==1.6.1 xgboost-cpu==3.0.2 pytest==8.3.5
python -m pytest -q tests/test_rul_benchmark.py tests/test_rul_v2.py tests/test_maintenance_v2.py
python scripts/fetch_fd001.py --destination data/nasa
python -m src.models.rul_v2 --raw data/nasa --output artifacts/v2
python -m src.optimization.maintenance_v2 --replay artifacts/v2/replay.csv --output artifacts/v2
mkdir -p demo
cp artifacts/v2/metrics.json demo/v2_metrics.json
cp artifacts/v2/simulation_summary.json demo/simulation_summary.json
streamlit run streamlit_demo/app.py
```

[Verified initial FD001 results](docs/fd001_initial_results.md) · [Evaluation protocol](docs/evaluation_protocol.md) · [CI workflow](.github/workflows/industrial-evaluation.yml).

The v2 workflow exports measured predictive metrics, per-engine predictions, replay forecasts, per-seed policy metrics, traces, paired cost comparisons and environment/provenance information. The lightweight dashboard can display the verified initial results even without v2 artifacts. It contains an illustrative interactive MILP planner and never fabricates absent experimental results. The deployment has been reported working by the project owner. The v2 result files are copied from the verified CI logs; the updated hosted dashboard should be checked after synchronization.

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
The pipeline accepts NASA C-MAPSS turbofan engine degradation data. The legacy quickstart uses a small synthetic dataset (`--dummy`) for smoke testing only; it is not evidence of performance on NASA C-MAPSS.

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
The legacy [benchmark](docs/benchmark_results.md) is a synthetic illustration, not a held-out evaluation of learned RUL models. Both the deterministic and lower-bound threshold policies report zero failures in the two published scenarios; the deterministic policy has lower cost and higher availability in both. The simulator samples mock predictions around the hidden true RUL, so these results do not establish real-world predictive performance, robust feasibility, or superiority of either policy.

## Installation
```bash
git clone https://github.com/Joseph9464/AeroOpt-AI.git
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
The legacy simulator uses oracle-based noisy predictions and threshold policies rather than trained-model outputs and a fleet-wide MILP. It has no paired multi-seed uncertainty analysis. The initial benchmark does not establish operational safety. This repository is a research prototype, not a certified aviation maintenance system.

## Future Work
Evaluate learned models on official C-MAPSS data with engine-disjoint development splits; calibrate predictive intervals on independent engines; connect predictions to capacity-constrained scheduling; evaluate paired policies under common simulated trajectories and report uncertainty. See [evaluation protocol](docs/evaluation_protocol.md).

## References
- NASA C-MAPSS Dataset
- Remaining Useful Life Prediction literature
- Robust Optimization applied to Maintenance Scheduling

## Author
Obafèmi Joseph ALLAGBE
