import numpy as np
import pytest
from scipy.integrate import solve_ivp
from vsg_bench.units import SwingBase


def test_inertia_and_droop_units_match_single_machine_step_response():
    base=SwingBase(10e6,60.,1e9)
    m,d=base.m_from_h(2.),base.d_from_droop(.05)
    assert base.h_from_m(m)==pytest.approx(2.)
    assert base.droop_from_d(d)==pytest.approx(.05)
    step_w=1e6
    initial_rocof=(step_w/base.controller_power_w/m)/(2*np.pi)
    assert initial_rocof==pytest.approx(60/(2*2)*.1)
    trajectory=solve_ivp(lambda t,w: [(step_w/base.controller_power_w-d*w[0])/m],(0,3),[0.],rtol=1e-10,atol=1e-12)
    assert trajectory.y[0,-1]/(2*np.pi)==pytest.approx(.05*60*.1,abs=1e-6)
