import numpy as np
from scipy.linalg import expm
from vsg_bench.synchronous_machine import ClassicalGovernorConfig,derivative,advance


def test_governor_step_matches_independent_linear_matrix_exponential():
    c=ClassicalGovernorConfig();pref=500e6;step=100e6;dt=.03
    state=np.array([0.,0.,pref])
    # Exact augmented system for [angle deviation,w,Pm-Pref,constant].
    a=np.array([[0.,1.,0.,0.],[0.,-c.damping_w_per_rad_s/c.inertia_w_s_per_rad,1/c.inertia_w_s_per_rad,-step/c.inertia_w_s_per_rad],
        [0.,-c.governor_w_per_rad_s/c.governor_tau_s,-1/c.governor_tau_s,0.],[0.,0.,0.,0.]])
    exact=(expm(dt*a)@np.array([0.,0.,0.,1.]))[:3]+np.array([c.omega0*dt,0.,pref])
    actual=advance(state,c,pref+step,pref,dt)
    np.testing.assert_allclose(actual,exact,rtol=1e-10,atol=1e-4)
    assert actual[1]<0 and actual[2]>pref
    assert c.metadata()['role']=='uncontrolled_synchronous_machine'


def test_governor_mechanical_limits_and_steady_frequency_balance():
    c=ClassicalGovernorConfig();pref=500e6;electrical=600e6
    w=(pref-electrical)/(c.damping_w_per_rad_s+c.governor_w_per_rad_s)
    pm=pref-c.governor_w_per_rad_s*w
    np.testing.assert_allclose(derivative([0.,w,pm],c,electrical,pref)[1:],0.,atol=1e-6)
    saturated=derivative([0.,-100.,c.maximum_power_w],c,electrical,pref)
    assert saturated[2]==0
