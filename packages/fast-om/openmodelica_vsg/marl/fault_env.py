"""Ten-agent finite-horizon survival task with terminal synchronism checks."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .fault_plant import FaultPlant

@dataclass(frozen=True)
class FaultConfig:
    horizon_s: float=20.
    survival_only: bool=False
    window_s: float=2.
    sync_hz: float=.01
    oscillation_hz: float=.01
    angle_deg: float=.5
    action_factor: float=4.
    smoothing: float=.2
    failure_penalty: float=1.
    gamma: float=.9995


def recovery_metrics(frequency,theta):
    relative=theta[:,:,None]-theta[:,None,:]
    return dict(sync_hz=float(np.ptp(frequency,axis=1).max()),
                oscillation_hz=float(np.ptp(frequency,axis=0).max()),
                angle_deg=float(np.ptp(relative,axis=0).max()*180/np.pi))

def recovered(metrics,config):
    return metrics['sync_hz']<config.sync_hz and metrics['oscillation_hz']<config.oscillation_hz and metrics['angle_deg']<config.angle_deg

class FaultEnv:
    obs_dim=21
    state_dim=110
    def __init__(self,plant:FaultPlant,config:FaultConfig=FaultConfig()):
        self.plant=plant; self.config=config; self.n=plant.n_envs
        self.horizon=round(config.horizon_s/plant.dt)
        self.width=round(config.window_s/plant.dt)+1
        self.command=np.zeros((self.n,10,2)); self.M=np.zeros((self.n,10)); self.D=self.M.copy()
        self.fhistory=np.zeros((self.n,self.width,10)); self.thistory=self.fhistory.copy()
        self.count=np.zeros(self.n,dtype=int); self.returns=np.zeros(self.n)
        self.reset()

    def reset(self,indices=None,durations=None):
        ids=np.arange(self.n) if indices is None else np.asarray(indices,dtype=int)
        self.state=self.plant.reset(ids,durations)
        self.command[ids]=0; self.M[ids]=self.plant.baseline_M; self.D[ids]=self.plant.baseline_D
        self.count[ids]=0; self.returns[ids]=0
        self.fhistory[ids]=self.state['frequency'][ids,None]; self.thistory[ids]=self.state['theta'][ids,None]
        return self.observation()

    def observation(self):
        f=self.state['frequency']; theta=self.state['theta']; phase=theta-theta.mean(1,keepdims=True)
        time=self.state['time']; voltage=self.state['source_voltage']
        # Branch-end voltage is in machine order, including internal transformer nodes.
        local=np.stack([(f-60)/2,(f-f.mean(1,keepdims=True))/.1,np.sin(phase),np.cos(phase),
                        self.state['power']/1e9,voltage/22000,self.command[:,:,0],self.command[:,:,1],
                        np.broadcast_to((self.plant.mask!=0)[:,None],f.shape),
                        np.broadcast_to(((self.config.horizon_s-time)/self.config.horizon_s)[:,None],f.shape),
                        np.broadcast_to((time/self.config.horizon_s)[:,None],f.shape)],axis=-1)
        obs=np.concatenate([local,np.broadcast_to(np.eye(10),(self.n,10,10))],axis=-1)
        critic=local.reshape(self.n,-1)
        return obs.astype(np.float32),critic.astype(np.float32)

    def step(self,actions):
        actions=np.asarray(actions)
        if actions.shape!=self.command.shape or not np.isfinite(actions).all(): raise ValueError('Invalid action')
        self.command+=(np.clip(actions,-1,1)-self.command)*self.config.smoothing
        self.M=self.plant.baseline_M*self.config.action_factor**self.command[:,:,0]
        self.D=self.plant.baseline_D*self.config.action_factor**self.command[:,:,1]
        self.state=self.plant.step(self.M,self.D)
        self.count+=1
        for i in range(self.n):
            pos=self.count[i]%self.width
            self.fhistory[i,pos]=self.state['frequency'][i]; self.thistory[i,pos]=self.state['theta'][i]
        invalid=~np.isfinite(self.plant.x).all(1)
        for val in self.state.values(): invalid|=~np.isfinite(val).reshape(self.n,-1).all(1)
        slip=self.plant.first_slip>=0
        deadline=self.count>=self.horizon
        terminated=slip|deadline; truncated=np.zeros(self.n,dtype=bool)
        reward=np.full(self.n,self.plant.dt/self.config.horizon_s)
        episodes=[]
        for i in np.flatnonzero(terminated & ~invalid):
            metrics=recovery_metrics(self.fhistory[i],self.thistory[i]) if deadline[i] and not self.config.survival_only else None
            success=bool(deadline[i] and not slip[i] and (self.config.survival_only or recovered(metrics,self.config)))
            reason=('survived' if self.config.survival_only else 'success') if success else 'pole_slip' if slip[i] else 'timeout_unsettled'
            if not success: reward[i]-=self.config.failure_penalty
            episodes.append(dict(slot=int(i),duration_s=float(self.plant.duration[i]),reason=reason,success=success,
                                 end_s=float(self.plant.time[i]),slip_s=float(self.plant.first_slip[i]) if slip[i] else None,
                                 steps=int(self.count[i]),metrics=metrics,actual_open_s=self.plant.actual_open[i].tolist(),
                                 episode_return=float(self.returns[i]+reward[i])))
        self.returns+=reward
        obs,state=self.observation()
        return obs,state,reward.astype(np.float32),terminated,truncated,dict(episodes=episodes,invalid_transition=invalid)
