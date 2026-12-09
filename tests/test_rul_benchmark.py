import numpy as np
import pandas as pd

from src.models.rul_benchmark import features, split_engines, conformal_radius, truncated


def fixture():
    return pd.DataFrame({"unit_number":np.repeat(np.arange(1,21),10),
                         "time_in_cycles":np.tile(np.arange(1,11),20),
                         "sensor_1":np.arange(200,dtype=float)})


def test_disjoint_engine_split():
    groups=split_engines(fixture())
    assert len(set(np.concatenate(groups)))==20
    assert sum(map(len,groups))==20
    assert not set(groups[0]) & set(groups[1])
    assert not set(groups[0]) & set(groups[2])
    assert not set(groups[1]) & set(groups[2])


def test_trailing_features_do_not_see_future():
    data=fixture()
    prefix=data[data.time_in_cycles<=5]
    a=features(data).query("time_in_cycles <= 5").reset_index(drop=True)
    b=features(prefix).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b)


def test_calibration_one_observation_per_engine():
    data=fixture()
    result=truncated(data,[1,2,3],2027)
    assert list(result.unit_number)==[1,2,3]


def test_finite_sample_conformal_order_statistic():
    y=np.arange(1,11,dtype=float)
    assert conformal_radius(y,np.zeros(10),np.zeros(10),alpha=.2)==9
    assert np.isinf(conformal_radius(y[:2],np.zeros(2),np.zeros(2),alpha=.1))
