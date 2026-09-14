import pandas as pd
import numpy as np
from pathlib import Path
import os
import argparse

def get_cmapss_columns():
    """Returns the column names for C-MAPSS dataset."""
    columns = ['unit_number', 'time_in_cycles']
    columns += [f'op_setting_{i}' for i in range(1, 4)]
    columns += [f'sensor_{i}' for i in range(1, 22)]
    return columns

def load_data(data_path: Path, filename: str) -> pd.DataFrame:
    """Loads a single C-MAPSS file."""
    file_path = data_path / filename
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} not found. Please run download_data.py first.")
        
    df = pd.read_csv(file_path, sep=r'\s+', header=None)
    df.drop(columns=[26, 27], inplace=True, errors='ignore')
    df.columns = get_cmapss_columns()
    return df

def add_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """Calculates and adds RUL (Remaining Useful Life) to training data."""
    # Get the maximum cycle for each unit
    rul_df = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    rul_df.columns = ['unit_number', 'max_cycle']
    
    # Merge back and calculate RUL
    train_df = train_df.merge(rul_df, on='unit_number', how='left')
    train_df['RUL'] = train_df['max_cycle'] - train_df['time_in_cycles']
    train_df.drop(columns=['max_cycle'], inplace=True)
    return train_df

def process_cmapss(raw_dir: Path, interim_dir: Path, dataset_id: str = "FD001"):
    """Processes a specific subset of C-MAPSS."""
    print(f"Processing dataset {dataset_id}...")
    
    # Process Train
    train_df = load_data(raw_dir, f'train_{dataset_id}.txt')
    train_df = add_rul(train_df)
    train_df.to_csv(interim_dir / f'train_{dataset_id}.csv', index=False)
    
    # Process Test
    test_df = load_data(raw_dir, f'test_{dataset_id}.txt')
    test_df.to_csv(interim_dir / f'test_{dataset_id}.csv', index=False)
    
    # Process True RUL for Test
    rul_file = raw_dir / f'RUL_{dataset_id}.txt'
    if rul_file.exists():
        rul_df = pd.read_csv(rul_file, sep=r'\s+', header=None, names=['RUL'])
        rul_df['unit_number'] = np.arange(1, len(rul_df) + 1)
        rul_df.to_csv(interim_dir / f'RUL_{dataset_id}.csv', index=False)
    else:
        print(f"Warning: {rul_file} not found.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="FD001", help="Dataset ID (e.g., FD001)")
    args = parser.parse_args()
    
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"
    interim_dir = project_root / "data" / "interim"
    
    os.makedirs(interim_dir, exist_ok=True)
    process_cmapss(raw_dir, interim_dir, args.dataset)
    print(f"Data saved to {interim_dir}")

if __name__ == "__main__":
    main()
