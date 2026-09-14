import os
import urllib.request
import zipfile
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def generate_dummy_cmapss(raw_dir: Path):
    """
    Generates a dummy CMAPSS dataset for testing the pipeline
    if the real dataset is not available.
    """
    print("Generating dummy C-MAPSS data for testing...")
    os.makedirs(raw_dir, exist_ok=True)
    
    # Generate dummy train_FD001.txt
    np.random.seed(42)
    units = 5
    cycles_per_unit = np.random.randint(150, 250, size=units)
    
    train_data = []
    for unit_id, cycles in enumerate(cycles_per_unit, start=1):
        for cycle in range(1, cycles + 1):
            row = [unit_id, cycle]
            # 3 operational settings
            row.extend(np.random.randn(3).tolist())
            # 21 sensor readings
            row.extend((np.random.randn(21) + (cycle / cycles)).tolist())
            train_data.append(row)
            
    df_train = pd.DataFrame(train_data)
    df_train.to_csv(raw_dir / "train_FD001.txt", sep=" ", header=False, index=False)
    
    # Generate dummy test_FD001.txt and RUL_FD001.txt
    test_data = []
    rul_data = []
    test_cycles_per_unit = np.random.randint(50, 150, size=units)
    test_rul = np.random.randint(20, 100, size=units)
    
    for unit_id, (cycles, rul) in enumerate(zip(test_cycles_per_unit, test_rul), start=1):
        for cycle in range(1, cycles + 1):
            row = [unit_id, cycle]
            row.extend(np.random.randn(3).tolist())
            row.extend((np.random.randn(21) + (cycle / (cycles + rul))).tolist())
            test_data.append(row)
        rul_data.append([rul])
        
    df_test = pd.DataFrame(test_data)
    df_test.to_csv(raw_dir / "test_FD001.txt", sep=" ", header=False, index=False)
    
    df_rul = pd.DataFrame(rul_data)
    df_rul.to_csv(raw_dir / "RUL_FD001.txt", sep=" ", header=False, index=False)
    
    print(f"Dummy data generated in {raw_dir}")

def main():
    parser = argparse.ArgumentParser(description="Download or generate C-MAPSS dataset.")
    parser.add_argument("--dummy", action="store_true", help="Generate dummy dataset for testing")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    
    print("=======================================================")
    print("AeroOpt-AI: NASA C-MAPSS Dataset Setup")
    print("=======================================================\n")
    
    if args.dummy:
        generate_dummy_cmapss(raw_dir)
        return

    print("The NASA C-MAPSS dataset requires acceptance of terms.")
    print("Please download it manually from the NASA Prognostics Data Repository:")
    print("URL: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/")
    print("\nOr from Kaggle:")
    print("URL: https://www.kaggle.com/datasets/behrad3d/nasa-cmaps")
    print("\nOnce downloaded, extract the ZIP file and place the .txt files (train_FD001.txt, etc.) in:")
    print(f"-> {raw_dir}")
    print("\nIf you just want to test the pipeline without downloading the data, run:")
    print("python scripts/download_data.py --dummy")

if __name__ == "__main__":
    main()
