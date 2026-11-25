import numpy as np
from vsg_bench.operating39 import solve_periodic_point,read_circuit,PeriodicFaultPlant39
from vsg_bench.probe39_periodic import native_source


def test_original39_periodic_point_preserves_declared_setpoints_and_full_electrical_balance():
    point=solve_periodic_point();manifest,data,_,_=read_circuit()
    omega=120*np.pi+point.delta_omega
    residual=1j*omega*point.state_phasor-data['A']@point.state_phasor-data['B']@point.input_phasor
    assert np.max(abs(residual))/np.max(abs(data['B']@point.input_phasor))<1e-10
    np.testing.assert_allclose(point.power_w,
        np.array(manifest['pset_w'])-np.array(manifest['baseline_D'])*point.delta_omega*1e9,rtol=0,atol=.001)
    assert point.frequency_hz>60.05  # Existing rated-frequency threshold is not satisfied at initialization.
    assert point.power_w[0]<0
    source,generated=native_source()
    assert source.count('initial equation')==1
    assert 'deltaOmegaStart=' in source and 'thetaStart=' in source
    assert all(f'{name}=' in source for name in data['state_names'])
    np.testing.assert_array_equal(generated.theta,point.theta)


def test_periodic39_dynamic_state_and_local_reset_preserve_other_instance():
    plant=PeriodicFaultPlant39(2)
    signal=plant.reset(durations=0)
    baseline=plant.periodic_point.frequency_hz
    np.testing.assert_allclose(signal['frequency'],baseline,rtol=0,atol=1e-12)
    for _ in range(5):signal=plant.step(np.broadcast_to(plant.baseline_M,(2,10)),np.broadcast_to(plant.baseline_D,(2,10)))
    assert np.max(abs(signal['frequency']-baseline))<1e-8
    retained={k:getattr(plant,k)[1].copy() for k in ('x','theta','delta_omega','time')}
    plant.reset(indices=[0],durations=0)
    for key,value in retained.items():np.testing.assert_array_equal(getattr(plant,key)[1],value)
    assert plant.time[0]==0 and plant.time[1]>.04
