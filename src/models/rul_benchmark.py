"""Leakage-aware FD001 benchmark. Run with python -m src.models.rul_benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.make_dataset import get_cmapss_columns
from src.evaluation.metrics import compute_metrics


def read_trajectories(path):
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != 26 or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Invalid C-MAPSS data: {path}")
    frame.columns = get_cmapss_columns()
    for col in ("unit_number", "time_in_cycles"):
        if (frame[col] < 1).any() or (frame[col] % 1 != 0).any():
            raise ValueError(f"Invalid {col}")
        frame[col] = frame[col].astype(int)
    if frame.duplicated(["unit_number", "time_in_cycles"]).any():
        raise ValueError("Duplicate engine-cycle pairs")
    frame = frame.sort_values(["unit_number", "time_in_cycles"]).reset_index(drop=True)
    for _, group in frame.groupby("unit_number"):
        if not np.array_equal(group.time_in_cycles.to_numpy(), np.arange(1, len(group)+1)):
            raise ValueError("Non-contiguous engine trajectory")
    return frame


def features(frame):
    """Only current and trailing observations; no lifetime-derived feature."""
    frame = frame.sort_values(["unit_number", "time_in_cycles"]).copy()
    sensors = [c for c in frame if c.startswith("sensor_")]
    groups = frame.groupby("unit_number", sort=False)
    for col in sensors:
        frame[col+"_mean5"] = groups[col].transform(lambda s: s.rolling(5, min_periods=1).mean())
        frame[col+"_delta5"] = groups[col].diff(5).fillna(0)
    return frame


def split_engines(frame, seed=2027):
    ids = np.sort(frame.unit_number.unique())
    if len(ids) < 10:
        raise ValueError("At least ten training engines required")
    ids = np.random.default_rng(seed).permutation(ids)
    n = len(ids)
    return tuple(np.split(ids, [int(.6*n), int(.8*n)]))


def truncated(frame, ids, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for _, group in frame[frame.unit_number.isin(ids)].groupby("unit_number", sort=True):
        lo = max(0, len(group)//4)
        hi = max(lo+1, 3*len(group)//4)
        chosen.append(group.iloc[int(rng.integers(lo, hi))])
    return pd.DataFrame(chosen).reset_index(drop=True)


def conformal_radius(y, lo, hi, alpha=.1):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    scores = np.maximum(0, np.maximum(np.asarray(lo)-y, y-np.asarray(hi)))
    n = len(scores)
    k = int(np.ceil((n+1)*(1-alpha)))
    return float(np.sort(scores)[k-1]) if 0 < k <= n else float("inf")


def ordered_quantiles(models, x):
    predictions = np.vstack([np.maximum(0, model.predict(x)) for model in models])
    return np.sort(predictions, axis=0)


def benchmark(raw, output, source_label, seed=2027):
    paths = [raw / f"{name}_FD001.txt" for name in ("train", "test", "RUL")]
    train, test = map(read_trajectories, paths[:2])
    if source_label == "nasa-fd001" and (train.unit_number.nunique() != 100 or test.unit_number.nunique() != 100):
        raise ValueError("Expected 100 training and 100 test engines for FD001")
    train = features(train)
    train["RUL"] = train.groupby("unit_number").time_in_cycles.transform("max")-train.time_in_cycles
    test = features(test)
    fit_ids, val_ids, cal_ids = split_engines(train, seed)
    fit = train[train.unit_number.isin(fit_ids)]
    val = truncated(train, val_ids, seed+1)
    cal = truncated(train, cal_ids, seed+2)
    last = test.groupby("unit_number", sort=True).tail(1).sort_values("unit_number")
    labels = pd.read_csv(paths[2], sep=r"\s+", header=None)
    if labels.shape != (len(last), 1) or not np.array_equal(last.unit_number.to_numpy(), np.arange(1,len(last)+1)):
        raise ValueError("Official test RUL labels do not align with engine IDs")
    ytest = labels.iloc[:,0].to_numpy(dtype=float)
    if not np.isfinite(ytest).all() or (ytest < 0).any():
        raise ValueError("Invalid RUL labels")
    cols = [c for c in fit if c not in ("unit_number","RUL") and fit[c].std() > 1e-8]
    X,y = fit[cols], fit.RUL
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=2, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=100,max_depth=3,random_state=seed),
    }
    validation = {}
    for name, model in models.items():
        model.fit(X,y)
        validation[name] = float(np.mean(np.abs(val.RUL-np.maximum(0,model.predict(val[cols])))))
    baseline = float(y.median())
    validation["constant"] = float(np.mean(np.abs(val.RUL-baseline)))
    selected = min(validation, key=validation.get)
    # Fit quantile models exclusively on fit engines.
    quantiles = [GradientBoostingRegressor(loss="quantile",alpha=q,n_estimators=100,max_depth=3,random_state=seed).fit(X,y) for q in (.05,.5,.95)]
    clo,_,chi = ordered_quantiles(quantiles,cal[cols])
    radius = conformal_radius(cal.RUL.to_numpy(),clo,chi)
    lo,median,hi = ordered_quantiles(quantiles,last[cols])
    pred = np.full(len(last),baseline) if selected=="constant" else np.maximum(0,models[selected].predict(last[cols]))
    output.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame({"engine_id":last.unit_number.to_numpy(),"true_rul":ytest,"selected_prediction":pred,"quantile_median":median,"lower":np.maximum(0,lo-radius),"upper":hi+radius})
    table.to_csv(output/"predictions.csv",index=False)
    test_metrics = {name:compute_metrics(ytest,np.maximum(0,model.predict(last[cols]))) for name,model in models.items()}
    test_metrics["constant"] = compute_metrics(ytest,np.full(len(last),baseline))
    metrics = {"source_label":source_label,"seed":seed,"file_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               "engine_groups":{"fit":fit_ids.tolist(),"validation":val_ids.tolist(),"calibration":cal_ids.tolist()},
               "selected_by_validation_mae":selected,"validation_mae":validation,"test_metrics":test_metrics,
               "interval_target":.9,"conformal_radius":radius if np.isfinite(radius) else None,
               "coverage":float(np.mean((ytest>=table.lower)&(ytest<=table.upper))),
               "lower_bound_violation":float(np.mean(ytest<table.lower)),
               "mean_width":float(np.mean(table.upper-table.lower)) if np.isfinite(radius) else None,
               "limitations":"Calibration uses one pseudo-truncated observation per engine; official test truncation may differ. Source label is user-declared, not authenticated by shape or hashes."}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source-label",choices=["nasa-fd001","synthetic"],required=True)
    args=parser.parse_args()
    result=benchmark(args.raw,args.output,args.source_label)
    print(json.dumps(result,indent=2))
