import pandas as pd
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.native_sampling import read_native_csv


def test_native_event_sampling_uses_right_limit_and_preserves_nearby_continuous_samples(tmp_path):
    spec=ScenarioSpec('s','GRID33-K2',(EventSpec('e','source_trip',1,.2),),TaskSpec(end_s=1,confirmation_s=.1))
    path=tmp_path/'native.csv'
    pd.DataFrame(dict(time=[.19,.2,.2+1e-12,.2+1e-12,.2+1e-10,.21],value=[1,1,1,-4000,10,0])).to_csv(path,index=False)
    frame,alignment=read_native_csv(path,spec)
    assert frame[frame.time==.2].value.iloc[0]==-4000
    assert frame[frame.time==.2+1e-10].value.iloc[0]==10
    assert len(alignment)==1
