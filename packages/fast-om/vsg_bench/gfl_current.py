"""Declared voltage-following PQ/current-limited GFL component preparation.

Native C++ computes batched injection and exact ZOH power-command updates.
An ideal instantaneous local voltage frame replaces PLL dynamics explicitly.
This module does not claim coupled EnvPool grid or wind-map qualification.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import numpy as np


@dataclass(frozen=True)
class GFLCurrentConfig:
    rated_va: float=100e6
    voltage_ll_rms_v: float=22000.
    current_limit_pu: float=1.2
    voltage_floor_pu: float=.1
    power_tau_s: float=.1

    def __post_init__(self):
        if any(not math.isfinite(v) or v<=0 for v in asdict(self).values()):
            raise ValueError('GFL bases, limits and time constants must be positive finite')
        if self.voltage_floor_pu>1:raise ValueError('GFL voltage floor must not exceed nominal voltage')

    @property
    def current_peak_limit_a(self):return np.sqrt(2/3)*self.current_limit_pu*self.rated_va/self.voltage_ll_rms_v

    def metadata(self):
        return dict(parameters=asdict(self),model='GFL_PQ_current_injection_ideal_local_voltage_frame_v1',
            voltage_frame='amplitude_invariant_Clarke_zero_sequence_current_is_zero',
            reactive_sign='positive_Q_injected_into_grid',current_limit='radial_alpha_beta_peak_amplitude',
            apparent_power_limit='radial_requested_P_Q_before_voltage_regularization',
            available_power='instantaneous_upper_bound_on_filtered_P_command',
            power_filter='first_order_exact_ZOH_reference_available_rating_target',
            role='wind_GFL_injection_not_VSG_agent_or_fixed_EMF_voltage_source',
            scope='component_preparation_not_coupled_grid_or_paper_reproduction',
            exclusions=['PLL_dynamics','PWM_inner_current_loop_LCL','wind_turbine_DC_energy',
                'LVRT_reactive_priority','real_device_trip_reconnection','native_grid_qualification'])


class NativeGFLCurrent:
    def __init__(self,config=GFLCurrentConfig(),directory: Path | None=None):
        source=Path(__file__).parent/'components/gfl_current.cc'
        code=source.read_bytes();sha=hashlib.sha256(code).hexdigest()
        directory=directory or Path(__file__).resolve().parents[1]/'outputs/vsg_bench/gfl_component_build'
        target=directory/sha;target.mkdir(parents=True,exist_ok=True)
        library=target/'gfl_current.so'
        import fcntl
        with (target/'build.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            frozen=target/'gfl_current.cc'
            if frozen.exists():
                if hashlib.sha256(frozen.read_bytes()).hexdigest()!=sha:raise ValueError('GFL frozen component source changed')
            else:frozen.write_bytes(code)
            if not library.exists():
                temporary=target/'gfl_current.building.so'
                built=subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(frozen),'-o',str(temporary)],capture_output=True,text=True)
                (target/'build.log').write_text(built.stdout+built.stderr)
                if built.returncode:raise RuntimeError('GFL component C++ build failed')
                temporary.replace(library)
                (target/'manifest.json').write_text(json.dumps(dict(source_sha256=sha,
                    binary_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),source=str(frozen),
                    scope='component_kernel_not_live_EnvPool_extension'),indent=2))
            manifest=json.loads((target/'manifest.json').read_text())
            if manifest['source_sha256']!=sha or manifest['binary_sha256']!=hashlib.sha256(library.read_bytes()).hexdigest():
                raise ValueError('GFL component library identity changed')
        self.config=config;self.runtime_manifest=manifest;self.library=ctypes.CDLL(str(library))
        pointer=ctypes.POINTER(ctypes.c_double);byte=ctypes.POINTER(ctypes.c_uint8)
        self.library.gfl_current.argtypes=[ctypes.c_int,pointer,pointer,pointer,pointer,byte]+[ctypes.c_double]*4+[pointer]
        self.library.gfl_current.restype=None
        self.library.gfl_power_step.argtypes=[ctypes.c_int,pointer,pointer,pointer]+[ctypes.c_double]*3+[pointer]
        self.library.gfl_power_step.restype=None

    @staticmethod
    def _vector(value,n):
        a=np.ascontiguousarray(np.broadcast_to(value,(n,)),dtype=np.float64)
        if not np.isfinite(a).all():raise ValueError('Nonfinite GFL input')
        return a

    @staticmethod
    def _pointer(value):return value.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def injection(self,voltage,power_state,q_reference,available_power,online=True):
        v=np.ascontiguousarray(voltage,dtype=np.float64)
        if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():raise ValueError('GFL voltage is finite [batch,3]')
        n=len(v);p,q,available=[self._vector(x,n) for x in (power_state,q_reference,available_power)]
        if np.any(p<0) or np.any(available<0):raise ValueError('Wind filtered and available powers are nonnegative')
        enabled=np.broadcast_to(online,(n,))
        if enabled.dtype!=bool:raise ValueError('GFL enable mask must be boolean')
        enabled=np.ascontiguousarray(enabled,dtype=np.uint8);out=np.empty((n,8))
        c=self.config
        self.library.gfl_current(n,self._pointer(v),self._pointer(p),self._pointer(q),self._pointer(available),
            enabled.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),c.rated_va,c.voltage_ll_rms_v,
            c.current_limit_pu,c.voltage_floor_pu,self._pointer(out))
        if not np.isfinite(out).all():raise FloatingPointError('GFL output nonfinite')
        return dict(current_abc_a=out[:,:3],power_w=out[:,3],reactive_var=out[:,4],
            capacity_limited=out[:,5].astype(bool),current_limited=out[:,6].astype(bool),
            voltage_regularized=out[:,7].astype(bool))

    def advance_power(self,state,reference,available,dt_s):
        state=np.ascontiguousarray(state,dtype=np.float64)
        if state.ndim!=1 or not len(state) or not np.isfinite(state).all() or np.any(state<0):raise ValueError('GFL power state must be nonnegative finite batch')
        if not math.isfinite(dt_s) or dt_s<=0:raise ValueError('GFL power step must be positive finite')
        pref,available=[self._vector(value,len(state)) for value in (reference,available)]
        if np.any(available<0):raise ValueError('Negative wind availability')
        out=np.empty_like(state);c=self.config
        self.library.gfl_power_step(len(state),self._pointer(state),self._pointer(pref),self._pointer(available),
            c.rated_va,c.power_tau_s,dt_s,self._pointer(out))
        return out
