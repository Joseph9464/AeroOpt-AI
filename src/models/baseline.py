import pandas as pd
import numpy as np
import pickle
import argparse
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import os
import sys

# Add src to path for absolute imports
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.evaluation.metrics import compute_metrics

def prepare_training_data(df: pd.DataFrame):
    """Extracts features and target from training dataframe."""
    drop_cols = ['unit_number', 'time_in_cycles', 'RUL']
    features = [c for c in df.columns if c not in drop_cols]
    
    X = df[features]
    y = df['RUL']
    return X, y, features

def prepare_test_data(df_test: pd.DataFrame, df_rul: pd.DataFrame, features: list):
    """
    Extracts the last cycle of each unit for testing, as CMAPSS
    RUL test file only gives RUL for the last observed cycle.
    """
    # Get last cycle for each unit
    last_cycle_idx = df_test.groupby('unit_number')['time_in_cycles'].idxmax()
    df_test_last = df_test.loc[last_cycle_idx].reset_index(drop=True)
    
    X_test = df_test_last[features]
    y_test = df_rul['RUL'].values
    
    return X_test, y_test

def train_baselines(processed_dir: Path, interim_dir: Path, models_dir: Path):
    print("Loading data...")
    train_df = pd.read_csv(processed_dir / "train_FD001.csv")
    test_df = pd.read_csv(processed_dir / "test_FD001.csv")
    rul_df = pd.read_csv(interim_dir / "RUL_FD001.csv")
    
    X_train, y_train, features = prepare_training_data(train_df)
    X_test, y_test = prepare_test_data(test_df, rul_df, features)
    
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Linear Regression
    print("\nTraining Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    
    y_pred_lr = lr_model.predict(X_test)
    y_pred_lr = np.clip(y_pred_lr, 0, None) # RUL cannot be negative
    
    lr_metrics = compute_metrics(y_test, y_pred_lr, prefix="LR_")
    print(f"LR Metrics: {lr_metrics}")
    
    with open(models_dir / "baseline_lr.pkl", "wb") as f:
        pickle.dump(lr_model, f)
        
    # 2. Random Forest
    print("\nTraining Random Forest Regressor...")
    rf_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    y_pred_rf = rf_model.predict(X_test)
    y_pred_rf = np.clip(y_pred_rf, 0, None)
    
    rf_metrics = compute_metrics(y_test, y_pred_rf, prefix="RF_")
    print(f"RF Metrics: {rf_metrics}")
    
    with open(models_dir / "baseline_rf.pkl", "wb") as f:
        pickle.dump(rf_model, f)
        
    print(f"\nModels saved to {models_dir}")

def main():
    project_root = Path(__file__).resolve().parents[2]
    processed_dir = project_root / "data" / "processed"
    interim_dir = project_root / "data" / "interim"
    models_dir = project_root / "models"
    
    train_baselines(processed_dir, interim_dir, models_dir)

if __name__ == "__main__":
    main()
