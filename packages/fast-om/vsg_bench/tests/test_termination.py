import numpy as np
import pytest
from vsg_bench.metrics import Trace, score
from vsg_bench.specs import TaskSpec
from vsg_bench.termination import terminate_trace, censor_contacts


def trace():
    t=np.arange(11)*.01
    f=np.full((11,3),60.);f[5:,0]=65.
    theta=np.zeros_like(f);theta[5:,0]=7.
    return Trace(t,f,theta,np.zeros_like(f),voltage_v=np.full_like(f,100.),
                 current_rms_a=np.ones_like(f),fault_active=np.zeros(11,bool),active_agents=np.ones_like(f,bool))


def test_native_substep_failure_stops_at_next_decision_sample_and_excludes_later_ise():
    task=TaskSpec(end_s=.1,confirmation_s=.01)
    raw=trace()
    clipped,report=terminate_trace(raw,task,.024)
    assert clipped.time[-1]==.03 and report['discarded_post_failure_samples']==7
    assert report['slip_detection']=='native_substep'
    assert score(clipped,task,first_slip_s=.024)['frequency_ise_hz2_s']==0.
    assert score(raw,task,first_slip_s=.024)['frequency_ise_hz2_s']>0
    assert score(clipped,task,first_slip_s=.024)['censoring_horizon_s']==.1
    assert not score(clipped,task,first_slip_s=.024)['survived']


def test_safety_failure_precedes_later_native_slip_and_censors_future_contacts():
    raw=trace();task=TaskSpec(end_s=.1,confirmation_s=.01,safety_frequency_error_hz=1.)
    clipped,report=terminate_trace(raw,task,.074)
    assert clipped.time[-1]==.05 and report['first_slip_s'] is None
    assert report['first_safety_failure_s']==.05
    assert censor_contacts([.03,.06,-1.],.05)==[.03,-1.,-1.]
    assert not score(clipped,task)['safety_pass']


def test_retired_source_does_not_cause_native_sampled_slip_or_safety_failure():
    raw=trace();raw.active_agents[4:,0]=False
    task=TaskSpec(end_s=.1,confirmation_s=.01,safety_frequency_error_hz=1.)
    clipped,report=terminate_trace(raw,task)
    assert clipped.time[-1]==.1 and report['first_slip_s'] is None
    assert report['termination']=='requested_horizon'


def test_native_initial_safety_violation_is_invalid_and_offline_slip_has_explicit_precision():
    raw=trace()
    with pytest.raises(ValueError,match='initial state'):
        terminate_trace(raw,TaskSpec(end_s=.1,confirmation_s=.01,safety_min_voltage_v=200.))
    clipped,report=terminate_trace(raw,TaskSpec(end_s=.1,confirmation_s=.01))
    assert clipped.time[-1]==.05 and report['slip_detection']=='recorded_decision_samples'
