import numpy as np
import pytest
from vsg_bench.gfl_current import GFLCurrentConfig,NativeGFLCurrent


def test_gfl_native_balanced_pq_conservation_and_available_power(tmp_path):
    kernel=NativeGFLCurrent(directory=tmp_path)
    t=np.arange(10)*.001
    v=np.sqrt(2/3)*22000*np.cos(120*np.pi*t[:,None]+np.array([0,-2*np.pi/3,2*np.pi/3]))
    out=kernel.injection(v,60e6,20e6,50e6)
    np.testing.assert_allclose(out['power_w'],50e6,rtol=0,atol=1e-7)
    np.testing.assert_allclose(out['reactive_var'],20e6,rtol=0,atol=1e-7)
    np.testing.assert_allclose(out['current_abc_a'].sum(axis=1),0,atol=1e-12)
    np.testing.assert_allclose(np.sum(v*out['current_abc_a'],axis=1),out['power_w'],rtol=0,atol=1e-7)


def test_gfl_native_unbalanced_zero_voltage_limits_and_offline(tmp_path):
    kernel=NativeGFLCurrent(directory=tmp_path);rng=np.random.default_rng(17)
    v=rng.normal(size=(500,3))*22000;v[:5]=0
    out=kernel.injection(v,120e6,-120e6,100e6)
    assert np.max(abs(out['current_abc_a']))<=kernel.config.current_peak_limit_a+1e-10
    assert np.max(np.hypot(out['power_w'],out['reactive_var']))<=100e6+1e-7
    np.testing.assert_array_equal(out['current_abc_a'][:5],0)
    np.testing.assert_array_equal(kernel.injection(v,80e6,20e6,100e6,False)['current_abc_a'],0)
    assert out['capacity_limited'].all() and out['voltage_regularized'][:5].all()


def test_gfl_native_power_filter_zoh_composition_and_bounds(tmp_path):
    kernel=NativeGFLCurrent(directory=tmp_path);state=np.array([0.,80e6])
    once=kernel.advance_power(state,60e6,50e6,.2)
    twice=kernel.advance_power(kernel.advance_power(state,60e6,50e6,.1),60e6,50e6,.1)
    np.testing.assert_allclose(once,50e6+(state-50e6)*np.exp(-2),atol=1e-8,rtol=0)
    np.testing.assert_allclose(once,twice,atol=1e-8,rtol=0)
    with pytest.raises(ValueError):kernel.injection(np.zeros((1,3)),0.,0.,-1.)
    with pytest.raises(ValueError):kernel.injection(np.zeros((1,3)),0.,0.,1.,1)
    with pytest.raises(ValueError):GFLCurrentConfig(voltage_floor_pu=2.)


def test_gfl_native_frozen_source_and_corrupt_library_rejected(tmp_path):
    import hashlib
    from pathlib import Path
    kernel=NativeGFLCurrent(directory=tmp_path)
    source=Path(kernel.runtime_manifest['source'])
    assert source.parent.parent==tmp_path
    assert hashlib.sha256(source.read_bytes()).hexdigest()==kernel.runtime_manifest['source_sha256']
    library=source.parent/'gfl_current.so'
    # Never truncate a mapped shared object: the loader still needs its fini data.
    # Replace the path atomically, retaining the inode used by the loaded kernel.
    corrupted=library.with_suffix('.corrupt.so')
    corrupted.write_bytes(library.read_bytes()+b'corrupt_fixture')
    corrupted.replace(library)
    with pytest.raises(ValueError,match='library identity'):NativeGFLCurrent(directory=tmp_path)
    out=kernel.injection(np.zeros((1,3)),0.,0.,100e6)
    np.testing.assert_array_equal(out['current_abc_a'],0)
