"""Rolling maintenance MILP and paired replay on independent FD003 trajectories.

One operating day equals one recorded engine cycle. Costs and shop constraints
are hypothetical. Policies receive only causal point/lower forecasts and age.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix


def plan(deadlines, capacity, duration=3, horizon=10, late_cost=5000.):
    """One start or defer per engine. Capacity includes already booked jobs.

    The integer deadline is the latest predicted safe start. Using an interval
    lower endpoint enforces the deadline for every RUL in that interval when
    feasible. Lateness is penalized, not prohibited: this is a soft robust
    surrogate, not a safety guarantee. Deferral is penalized if due in horizon.
    """
    deadlines = np.asarray(deadlines,dtype=float)
    capacity = np.asarray(capacity,dtype=float)
    n = len(deadlines)
    if n==0:
        return [], "empty"
    if len(capacity)!=horizon+duration-1 or np.any(capacity<0):
        raise ValueError("Invalid residual shop capacity")
    k = horizon+1
    c = np.zeros(n*k)
    a = lil_matrix((n+len(capacity),n*k))
    for i,d in enumerate(deadlines):
        for t in range(horizon):
            j=i*k+t
            a[i,j]=1
            a[n+t:n+t+duration,j]=1
            c[j]=1000+12*max(d-t,0)+late_cost*max(t-d,0)
        a[i,i*k+horizon]=1
        c[i*k+horizon]=late_cost*max(horizon-d,0)
    res=milp(c,integrality=np.ones(n*k),bounds=Bounds(0,1),
             constraints=LinearConstraint(a.tocsr(),np.r_[np.ones(n),np.zeros(len(capacity))],np.r_[np.ones(n),capacity]),
             options={"time_limit":2.,"mip_rel_gap":.01})
    if res.x is None:
        return [None]*n,"no_incumbent"
    x=np.rint(res.x).reshape(n,k)
    if not np.all(x.sum(axis=1)==1) or np.any((a.tocsr()@x.ravel())[n:]>capacity+1e-8):
        raise RuntimeError("Invalid MILP incumbent")
    starts=x.argmax(axis=1)
    return [int(t) if t<horizon else None for t in starts], "optimal" if res.status==0 else "incumbent"


def replay(frame, policy, seed, shop=2, days=180, fleet=8):
    rng=np.random.default_rng(seed)
    trajectories={int(i):g.sort_values("cycle").reset_index(drop=True) for i,g in frame.groupby("engine")}
    ids=np.array(sorted(trajectories))
    # Independent exogenous sequences assigned per asset, shared across policies.
    episodes=rng.choice(ids,size=(fleet,days+1),replace=True)
    offsets=[int(rng.integers(0,max(1,len(trajectories[episodes[i,0]])//2))) for i in range(fleet)]
    state=[{"episode":0,"pos":offsets[i],"remaining":0,"queued":False} for i in range(fleet)]
    cost=failures=down=preventive=unused=solver_fallback=0
    trace=[]
    for day in range(days):
        def trajectory(i):
            return trajectories[episodes[i,state[i]["episode"]]]
        # Emergency repair queue takes priority; all repairs consume capacity.
        free=shop-sum(s["remaining"]>0 for s in state)
        for s in state:
            if s["queued"] and free>0:
                s["queued"]=False
                s["remaining"]=5
                free-=1
        active=[i for i,s in enumerate(state) if s["remaining"]==0 and not s["queued"]]
        forecasts=[trajectory(i).iloc[state[i]["pos"]] for i in active]
        if policy=="periodic":
            starts=[i for i in sorted(active,key=lambda i:state[i]["pos"],reverse=True) if state[i]["pos"]>=110][:free]
        else:
            field="prediction" if policy=="point_milp" else "lower"
            d=[max(0,int(np.floor(row[field]))-2) for row in forecasts]
            capacity=[shop-sum(s["remaining"]>t for s in state) for t in range(12)]
            schedule,status=plan(d,capacity)
            solver_fallback+=status=="no_incumbent"
            starts=[i for i,t in zip(active,schedule) if t==0]
        if len(starts)>free:
            raise RuntimeError("Shop capacity exceeded")
        for i in starts:
            s=state[i]
            unused+=int(trajectory(i).iloc[s["pos"]]["true_rul"])
            s["remaining"]=3
            preventive+=1
            cost+=1000
        for i,s in enumerate(state):
            if s["remaining"]>0 or s["queued"]:
                down+=1
                cost+=500
                if s["remaining"]>0:
                    s["remaining"]-=1
                    if s["remaining"]==0:
                        s["episode"]+=1
                        s["pos"]=0
            else:
                s["pos"]+=1
                if s["pos"]>=len(trajectory(i)):
                    failures+=1
                    cost+=50000
                    s["queued"]=True
        trace.append({"day":day+1,"cost":cost,"failures":failures,"availability":1-down/((day+1)*fleet)})
    return {"policy":policy,"seed":seed,"shop":shop,"days":days,"fleet":fleet,"cost":cost,"failures":failures,"downtime_days":down,"availability":1-down/(days*fleet),"preventive":preventive,"unused_cycles":unused,"solver_fallbacks":solver_fallback},trace


def run(path,output):
    frame=pd.read_csv(path)
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; histories=[]
    for shop in (1,2):
        for seed in range(2027,2032):
            for policy in ("periodic","point_milp","conservative_milp"):
                row,trace=replay(frame,policy,seed,shop)
                rows.append(row)
                histories.extend({**t,"seed":seed,"shop":shop,"policy":policy} for t in trace)
    df=pd.DataFrame(rows)
    df.to_csv(output/"simulation.csv",index=False)
    pd.DataFrame(histories).to_csv(output/"simulation_trace.csv",index=False)
    summary=df.groupby(["shop","policy"])[["cost","failures","availability","unused_cycles","solver_fallbacks"]].agg(["mean","std"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary=summary.reset_index().to_dict("records")
    paired=[]
    for shop,g in df.groupby("shop"):
        pivot=g.pivot(index="seed",columns="policy",values="cost")
        for policy in ("point_milp","conservative_milp"):
            delta=(pivot[policy]-pivot["periodic"]).to_numpy()
            boot=np.random.default_rng(42).choice(delta,size=(2000,len(delta)),replace=True).mean(axis=1)
            paired.append({"shop":int(shop),"policy":policy,"mean_cost_delta":float(delta.mean()),"bootstrap_95_low":float(np.quantile(boot,.025)),"bootstrap_95_high":float(np.quantile(boot,.975))})
    result={"summary":summary,"paired":paired,"limitations":"Hypothetical costs and capacity, five paired seeds, FD003 simulated trajectories and zero-shot forecasts. Not operational aviation evidence."}
    (output/"simulation_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("SIM_METRICS "+json.dumps(result,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.replay,args.output)
