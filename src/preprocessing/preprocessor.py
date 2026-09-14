import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
from pathlib import Path
import os

class CMAPSSPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        # Features that are constant in CMAPSS FD001 (based on literature)
        # However, it's safer to identify them dynamically
        self.drop_sensors = []
        self.features = []

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """Fits the scaler and transforms the training data."""
        df = df_train.copy()
        
        # Identify constant columns (std == 0)
        sensor_cols = [c for c in df.columns if 'sensor' in c or 'op_setting' in c]
        self.drop_sensors = [c for c in sensor_cols if df[c].std() < 1e-4]
        
        # Keep non-constant features
        self.features = [c for c in sensor_cols if c not in self.drop_sensors]
        
        # Scale
        df[self.features] = self.scaler.fit_transform(df[self.features])
        
        # Drop constant columns
        df.drop(columns=self.drop_sensors, inplace=True, errors='ignore')
        
        return df

    def transform(self, df_test: pd.DataFrame) -> pd.DataFrame:
        """Transforms the test data using the fitted scaler."""
        df = df_test.copy()
        df[self.features] = self.scaler.transform(df[self.features])
        df.drop(columns=self.drop_sensors, inplace=True, errors='ignore')
        return df

def main():
    project_root = Path(__file__).resolve().parents[2]
    interim_dir = project_root / "data" / "interim"
    processed_dir = project_root / "data" / "processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    # Load interim data
    train_df = pd.read_csv(interim_dir / "train_FD001.csv")
    test_df = pd.read_csv(interim_dir / "test_FD001.csv")
    
    # Preprocess
    preprocessor = CMAPSSPreprocessor()
    train_processed = preprocessor.fit_transform(train_df)
    test_processed = preprocessor.transform(test_df)
    
    # Save
    train_processed.to_csv(processed_dir / "train_FD001.csv", index=False)
    test_processed.to_csv(processed_dir / "test_FD001.csv", index=False)
    
    # Save preprocessor
    with open(processed_dir / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
        
    print(f"Preprocessed data and scaler saved to {processed_dir}")

if __name__ == "__main__":
    main()
