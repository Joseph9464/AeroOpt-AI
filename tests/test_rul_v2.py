import numpy as np
import pandas as pd
from src.models.rul_v2 import prefix_indices, calibration_indices


def test_prefix_and_calibration_engine_counts():
    frame=pd.DataFrame({"unit_number":np.repeat([1,2,3],20),"time_in_cycles":np.tile(np.arange(1,21),3)})
    ix=prefix_indices(frame)
    assert len(ix)==15
    assert all(frame.loc[ix].groupby("unit_number").size()==5)
    ci=calibration_indices(frame)
    assert len(ci)==3
    assert frame.loc[ci].unit_number.nunique()==3
