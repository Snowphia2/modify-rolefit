"""Ten-agent cooperative environment around the full-state EMT plant.

Early physical failures remain finite terminal transitions. No samples after a
failure enter the rollout. Non-finite solver outputs are replaced by the last
finite observation and marked invalid, with an absorbing worst-case penalty.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import deque
import numpy as np
from .reward import GDReward


@dataclass(frozen=True)
class EnvConfig:
    decision_dt: float = 0.01
    integration_dt: float = 0.0001
    horizon_s: float = 20.0
    gamma: float = 0.995
    reward_scale: float = 100.0
    action_smoothing: float = 0.2
    max_spread_hz: float = 2.0
    max_frequency_deviation_hz: float = 3.0
    max_angle_excursion_rad: float = 2*np.pi
    min_voltage_ratio: float = 0.2
    failure_hold_s: float = 0.1


class VSGVectorEnv:
    """Fixed scenario slots, one simultaneous action per machine per slot.

    Observation uses own frequency, source bus voltage, power, applied commands,
    relative phase and broadcast mean frequency / GD features. The critic also
    receives every observation, all bus voltages and the scenario fraction.
    """
    n_agents = 10
    local_bus_indices = np.array([38,30,31,20,33,23,34,36,37,29])

    def __init__(self, plant, config: EnvConfig = EnvConfig()):
        self.plant, self.config = plant, config
        self.n_envs = plant.n_envs
        self.fractions = np.asarray(plant.fractions, dtype=float).copy()
        self.horizon = round(config.horizon_s / config.decision_dt)
        self.counter = np.zeros(self.n_envs, dtype=int)
        self.commands = np.zeros((self.n_envs, 10, 2))
        self.M = np.full((self.n_envs, 10), .02)
        self.D = np.full((self.n_envs, 10), .2)
        self.rewards = [GDReward() for _ in range(self.n_envs)]
        self.gd = np.zeros((self.n_envs, 5))
        self.hold = np.zeros(self.n_envs)
        self.episode_return = np.zeros(self.n_envs)
        self.episode_raw_return = np.zeros(self.n_envs)
        self.max_spread = np.zeros(self.n_envs)
        self.min_v = np.ones(self.n_envs)
        self.state = plant.observe()
        self.baseline = {key: np.array(value, copy=True) for key,value in self.state.items()}
        self.last_finite_state = {key: np.array(value, copy=True) for key,value in self.state.items()}
        self.obs_dim = 28
        self.state_dim = 10*self.obs_dim + 39 + 2
        self._done = np.zeros(self.n_envs, dtype=bool)

    def observations(self):
        s, b = self.state, self.baseline
        freq = s['frequency']; mean = freq.mean(axis=1, keepdims=True)
        phase = s['theta']-s['theta'][:, :1] - (b['theta']-b['theta'][:, :1])
        vr = s['voltage']/np.maximum(b['voltage'], 1.)
        local = np.stack([
            (freq-mean)/.1,
            np.broadcast_to((mean-b['frequency'].mean(axis=1,keepdims=True))/.2,freq.shape),
            np.sin(phase), np.cos(phase),
            vr[:, self.local_bus_indices]-1.,
            (s['power']-b['power'])/1e9,
            self.commands[:,:,0],self.commands[:,:,1],
            np.broadcast_to((self.counter/self.horizon)[:,None],freq.shape),
            (freq-b['frequency'])/.2,
            np.broadcast_to((np.ptp(freq,axis=1)/.1)[:,None],freq.shape),
            np.broadcast_to((s['time']-20.)[:,None]/20.,freq.shape),
            np.broadcast_to(self.gd[:,0,None]/10.,freq.shape),
        ], axis=-1)
        gd_tail = np.broadcast_to(self.gd[:, None, 1:], (self.n_envs,10,4))
        ids = np.broadcast_to(np.eye(10), (self.n_envs,10,10))
        # Fourteen physical/history scalars + four GD entries + ten identities.
        power_absolute = (s['power']/1e9)[:,:,None]
        obs = np.concatenate([local,power_absolute,gd_tail,ids],axis=-1)
        obs = np.clip(obs,-20,20).astype(np.float32)
        global_state = np.concatenate([obs.reshape(self.n_envs,-1),np.clip(vr,0,3),
            self.fractions[:,None]/5., (self.counter/self.horizon)[:,None]],axis=-1).astype(np.float32)
        assert obs.shape == (self.n_envs,10,self.obs_dim)
        assert np.isfinite(obs).all() and np.isfinite(global_state).all()
        return obs, global_state

    def reset(self, indices=None):
        if indices is None: indices=np.arange(self.n_envs)
        indices=np.asarray(indices,dtype=int)
        self.plant.reset(indices)
        fresh=self.plant.observe()
        for key in self.state:
            self.state[key][indices]=fresh[key][indices]
            self.baseline[key][indices]=fresh[key][indices]
            self.last_finite_state[key][indices]=fresh[key][indices]
        for i in indices:
            self.counter[i]=0; self.commands[i]=0; self.M[i]=.02; self.D[i]=.2
            self.rewards[i].reset(); self.gd[i]=0; self.hold[i]=0
            self.episode_return[i]=0; self.episode_raw_return[i]=0
            self.max_spread[i]=0; self.min_v[i]=1; self._done[i]=False
        return self.observations()

    def step(self, actions):
        if self._done.any(): raise RuntimeError('Reset finished slots before stepping')
        action=np.asarray(actions,dtype=float)
        if action.shape != (self.n_envs,10,2) or not np.isfinite(action).all():
            raise ValueError('Expected finite actions [N,10,2]')
        action=np.clip(action,-1,1)
        self.commands += self.config.action_smoothing*(action-self.commands)
        self.M=.02*4.**self.commands[:,:,0]
        self.D=.2*4.**self.commands[:,:,1]
        output=self.plant.step(self.M,self.D)
        self.counter+=1
        finite=np.ones(self.n_envs,dtype=bool)
        for value in output.values():
            a=np.asarray(value).reshape(self.n_envs,-1)
            finite &= np.isfinite(a).all(axis=1)
        for key in output:
            output[key][~finite]=self.last_finite_state[key][~finite]
        self.state=output
        freq=output['frequency']; spread=np.ptp(freq,axis=1)
        vr=output['voltage']/np.maximum(self.baseline['voltage'],1.)
        min_v=vr.min(axis=1)
        phase=output['theta']-output['theta'][:,:1]
        phase-=self.baseline['theta']-self.baseline['theta'][:,:1]
        excursion=np.max(np.abs(phase),axis=1)
        excessive=(spread>self.config.max_spread_hz)|(min_v<self.config.min_voltage_ratio)
        self.hold=np.where(excessive,self.hold+self.config.decision_dt,0.)
        slip=excursion>=self.config.max_angle_excursion_rad
        extreme=np.max(np.abs(freq-60.),axis=1)>self.config.max_frequency_deviation_hz
        terminated=(~finite)|slip|extreme|(self.hold>=self.config.failure_hold_s)
        truncated=(self.counter>=self.horizon)&(~terminated)
        raw=np.empty(self.n_envs)
        for i in range(self.n_envs): raw[i],self.gd[i]=self.rewards[i].step(float(spread[i]))
        reward=np.clip(raw/self.config.reward_scale,-1.,0.)
        # An absorbing worst-case tail removes the incentive to crash to avoid
        # future negative reward. The terminal row is retained; later rows do not exist.
        remaining=np.maximum(self.horizon-self.counter+1,1)
        tail=(1.-self.config.gamma**remaining)/(1.-self.config.gamma)
        reward[terminated]=-tail[terminated]
        self.episode_return+=reward; self.episode_raw_return+=raw
        self.max_spread=np.maximum(self.max_spread,spread); self.min_v=np.minimum(self.min_v,min_v)
        info={'raw_reward':raw,'spread_hz':spread,'min_voltage_ratio':min_v,
              'angle_excursion_rad':excursion,'invalid_transition':~finite,'episodes':[]}
        for i in np.flatnonzero(terminated|truncated):
            reason=('nonfinite' if not finite[i] else 'pole_slip' if slip[i] else
                    'frequency_limit' if extreme[i] else 'sustained_oscillation_or_low_voltage'
                    if terminated[i] else 'time_limit')
            info['episodes'].append(dict(slot=int(i),fraction=float(self.fractions[i]),
                steps=int(self.counter[i]),return_=float(self.episode_return[i]),
                raw_return=float(self.episode_raw_return[i]),reason=reason,
                max_spread_hz=float(self.max_spread[i]),min_voltage_ratio=float(self.min_v[i])))
        self._done=terminated|truncated
        self.last_finite_state={key:np.array(value,copy=True) for key,value in self.state.items()}
        obs,state=self.observations()
        return obs,state,reward.astype(np.float32),terminated,truncated,info
