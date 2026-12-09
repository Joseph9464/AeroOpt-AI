import numpy as np
import pandas as pd
from src.optimization.maintenance_v2 import plan, replay


def test_capacity_and_duration():
    starts,status=plan([0,0,0],np.ones(12),duration=3)
    assert status=="optimal"
    occupied=np.zeros(12)
    for start in starts:
        if start is not None:
            occupied[start:start+3]+=1
    assert occupied.max()<=1


def test_no_capacity_defers():
    starts,status=plan([0,1],np.zeros(12))
    assert starts==[None,None]
    assert status=="optimal"


def test_replay_reproducibility_and_accounting():
    frame=pd.DataFrame([{"engine":i,"cycle":c,"true_rul":15-c,"prediction":15-c,"lower":max(0,12-c)}
                        for i in range(1,4) for c in range(1,16)])
    a,_=replay(frame,"conservative_milp",2027,shop=1,days=20,fleet=3)
    b,_=replay(frame,"conservative_milp",2027,shop=1,days=20,fleet=3)
    assert a==b
    assert 0<=a["availability"]<=1
    assert a["cost"]==1000*a["preventive"]+50000*a["failures"]+500*a["downtime_days"]
