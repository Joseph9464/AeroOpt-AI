import pandas as pd
import numpy as np
import pickle
import argparse
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
import os
import sys

# Add src to path for absolute imports
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.evaluation.metrics import compute_metrics
from src.models.baseline import prepare_training_data, prepare_test_data

def train_quantile_models(processed_dir: Path, interim_dir: Path, models_dir: Path):
    print("Loading data for Advanced ML (Quantile Regression)...")
    train_df = pd.read_csv(processed_dir / "train_FD001.csv")
    test_df = pd.read_csv(processed_dir / "test_FD001.csv")
    rul_df = pd.read_csv(interim_dir / "RUL_FD001.csv")
    
    X_train, y_train, features = prepare_training_data(train_df)
    X_test, y_test = prepare_test_data(test_df, rul_df, features)
    
    os.makedirs(models_dir, exist_ok=True)
    
    quantiles = {'lower': 0.10, 'median': 0.50, 'upper': 0.90}
    models = {}
    predictions = {}
    
    print("\nTraining Gradient Boosting Regressors for Quantiles...")
    for name, q in quantiles.items():
        print(f"Training {name} quantile (q={q})...")
        model = GradientBoostingRegressor(
            loss='quantile', alpha=q,
            n_estimators=100, max_depth=4,
            random_state=42
        )
        model.fit(X_train, y_train)
        models[name] = model
        
        preds = model.predict(X_test)
        preds = np.clip(preds, 0, None)
        predictions[name] = preds
        
        with open(models_dir / f"gb_{name}.pkl", "wb") as f:
            pickle.dump(model, f)
            
    # Evaluate median model as the main point prediction
    median_metrics = compute_metrics(y_test, predictions['median'], prefix="GB_Median_")
    print(f"\nAdvanced Model (Median) Metrics: {median_metrics}")
    
    # Calculate Coverage and Interval Width (Uncertainty Estimation)
    # A good uncertainty model should have ~80% coverage for 10th-90th percentiles
    coverage = np.mean((y_test >= predictions['lower']) & (y_test <= predictions['upper']))
    avg_width = np.mean(predictions['upper'] - predictions['lower'])
    
    print(f"\nUncertainty Metrics:")
    print(f"Coverage (target ~0.80): {coverage:.4f}")
    print(f"Average Interval Width: {avg_width:.2f}")
    
    # Optional: Save predictions for analysis
    results_df = pd.DataFrame({
        'True_RUL': y_test,
        'Pred_Lower': predictions['lower'],
        'Pred_Median': predictions['median'],
        'Pred_Upper': predictions['upper']
    })
    results_df.to_csv(models_dir / "predictions_advanced.csv", index=False)
    print(f"\nPredictions and intervals saved to {models_dir / 'predictions_advanced.csv'}")

def main():
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    interim_dir = project_root / "data" / "interim"
    models_dir = project_root / "models"
    
    train_quantile_models(processed_dir, interim_dir, models_dir)

if __name__ == "__main__":
    main()
