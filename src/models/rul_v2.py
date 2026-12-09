"""Frozen v2 protocol: FD001 grouped CV and FD003 external transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.models.rul_benchmark import read_trajectories, features, conformal_radius
from src.evaluation.metrics import compute_metrics

SEED = 2027
WINDOW = 20
MODELS = ("constant", "age_ridge", "ridge", "random_forest", "xgboost", "lstm")


def prepare(path, complete=False):
    raw = read_trajectories(path)
    sensor_cols = [c for c in raw if c.startswith("sensor_") or c.startswith("op_setting_")]
    seq = []
    for _, g in raw.groupby("unit_number", sort=True):
        x = g[sensor_cols].to_numpy(dtype=np.float32)
        padded = np.concatenate([np.repeat(x[:1], WINDOW-1, axis=0), x])
        seq.extend(padded[i:i+WINDOW] for i in range(len(x)))
    frame = features(raw).reset_index(drop=True)
    if complete:
        frame["RUL"] = frame.groupby("unit_number").time_in_cycles.transform("max")-frame.time_in_cycles
    return frame, np.asarray(seq, dtype=np.float32)


class RULNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rnn = nn.LSTM(d, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class Predictor:
    def __init__(self, name):
        self.name = name

    def fit(self, frame, seq):
        self.cols = [c for c in frame if c not in ("unit_number","RUL") and frame[c].std() > 1e-8]
        y = frame.RUL.to_numpy()
        if self.name == "constant":
            self.model = float(np.median(y))
        elif self.name == "lstm":
            torch.manual_seed(SEED)
            torch.set_num_threads(2)
            self.mu = seq.mean(axis=(0,1))
            self.sd = np.maximum(seq.std(axis=(0,1)),1e-4)
            x = torch.from_numpy(np.clip((seq-self.mu)/self.sd,-20,20))
            self.model = RULNet(seq.shape[-1])
            loader = DataLoader(TensorDataset(x, torch.from_numpy(y.astype(np.float32)/100)),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED))
            optim = torch.optim.Adam(self.model.parameters(),lr=.003)
            for _ in range(12):
                self.model.train()
                for xb,yb in loader:
                    optim.zero_grad()
                    loss = nn.functional.mse_loss(self.model(xb),yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(),5.)
                    optim.step()
        else:
            if self.name == "age_ridge":
                self.cols = ["time_in_cycles"]
            self.model = {
                "age_ridge":make_pipeline(StandardScaler(),Ridge(alpha=10)),
                "ridge":make_pipeline(StandardScaler(),Ridge(alpha=10)),
                "random_forest":RandomForestRegressor(n_estimators=100,min_samples_leaf=5,n_jobs=2,random_state=SEED),
                "xgboost":XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=SEED),
            }[self.name]
            self.model.fit(frame[self.cols],y)
        return self

    def predict(self, frame, seq):
        if self.name == "constant":
            p = np.full(len(frame),self.model)
        elif self.name == "lstm":
            self.model.eval()
            with torch.no_grad():
                x = torch.from_numpy(np.clip((seq-self.mu)/self.sd,-20,20))
                p = np.concatenate([self.model(chunk).numpy()*100 for chunk in x.split(512)])
        else:
            p = self.model.predict(frame[self.cols])
        return np.maximum(0,p)


def prefix_indices(frame, fractions=(.15,.35,.55,.75,.9)):
    return np.array([g.index[min(len(g)-1,int(f*(len(g)-1)))] for _,g in frame.groupby("unit_number") for f in fractions],dtype=int)


def calibration_indices(frame):
    rng = np.random.default_rng(SEED+1)
    return np.array([g.index[int(rng.integers(len(g)))] for _,g in frame.groupby("unit_number")],dtype=int)


def run(raw, output):
    output.mkdir(parents=True,exist_ok=True)
    train, seq = prepare(raw/"train_FD001.txt",True)
    ids = np.random.default_rng(SEED).permutation(train.unit_number.unique())
    cal_ids = ids[:20]
    dev = train[~train.unit_number.isin(cal_ids)]
    folds = GroupKFold(n_splits=3)
    scores = {name:[] for name in MODELS}
    for fit, valid in folds.split(dev,groups=dev.unit_number):
        tr = dev.iloc[fit]
        ix = prefix_indices(dev.iloc[valid])
        tr = tr[tr.time_in_cycles % 3 == 1]
        for name in MODELS:
            model = Predictor(name).fit(tr,seq[tr.index])
            pred = model.predict(train.loc[ix],seq[ix])
            scores[name].append(float(np.mean(np.abs(pred-train.loc[ix,"RUL"].to_numpy()))))
    means = {k:float(np.mean(v)) for k,v in scores.items()}
    chosen = min(means,key=means.get)
    fit = dev[dev.time_in_cycles % 3 == 1]
    model = Predictor(chosen).fit(fit,seq[fit.index])
    ci = calibration_indices(train[train.unit_number.isin(cal_ids)])
    cp = model.predict(train.loc[ci],seq[ci])
    radius = conformal_radius(train.loc[ci,"RUL"].to_numpy(),cp,cp,.1)
    if not np.isfinite(radius):
        raise ValueError("Calibration interval unbounded")
    results = {"selected":chosen,"validation_mae":means,"fold_mae":scores,"calibration_radius":radius,"calibration_engines":cal_ids.tolist(),"test":{}}
    for subset in ("FD001","FD003"):
        test, ts = prepare(raw/f"test_{subset}.txt")
        last = test.groupby("unit_number").tail(1).sort_values("unit_number")
        y = pd.read_csv(raw/f"RUL_{subset}.txt",sep=r"\s+",header=None).iloc[:,0].to_numpy()
        if len(y)!=len(last) or not np.array_equal(last.unit_number,np.arange(1,len(last)+1)):
            raise ValueError("Misaligned RUL labels")
        p = model.predict(last,ts[last.index])
        lo,hi = np.maximum(0,p-radius),p+radius
        results["test"][subset] = {**compute_metrics(y,p),"coverage":float(np.mean((lo<=y)&(y<=hi))),"mean_width":float(np.mean(hi-lo)),"lower_violation":float(np.mean(y<lo)),"engines":len(y)}
        pd.DataFrame({"engine":last.unit_number.to_numpy(),"true_rul":y,"prediction":p,"lower":lo,"upper":hi}).to_csv(output/f"{subset}_predictions.csv",index=False)
    # FD003 run-to-failure trajectories are never used to fit, tune or calibrate.
    replay, rs = prepare(raw/"train_FD003.txt",True)
    p = model.predict(replay,rs)
    pd.DataFrame({"engine":replay.unit_number,"cycle":replay.time_in_cycles,"true_rul":replay.RUL,"prediction":p,"lower":np.maximum(0,p-radius)}).to_csv(output/"replay.csv",index=False)
    results["limitations"] = "FD001 exploratory; FD003 frozen zero-shot transfer under fault-mode shift. Calibration coverage is marginal only under exchangeability. NASA data are simulated."
    (output/"metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print("V2_METRICS "+json.dumps(results,allow_nan=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.raw,args.output)
