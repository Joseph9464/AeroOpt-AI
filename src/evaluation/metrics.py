import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def compute_metrics(y_true, y_pred, prefix=""):
    """
    Computes standard regression metrics and a custom RUL penalty metric.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Custom CMAPSS asymmetric penalty score
    # Penalizes late predictions (RUL_pred > RUL_true) more than early predictions
    d = y_pred - y_true
    score = np.sum(np.where(d < 0, np.exp(-d/13) - 1, np.exp(d/10) - 1))
    
    metrics = {
        f"{prefix}MAE": mae,
        f"{prefix}RMSE": rmse,
        f"{prefix}R2": r2,
        f"{prefix}Score": score
    }
    
    return metrics
