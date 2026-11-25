"""Independent PPO/SAC local features over native parallel electrical grids."""
from __future__ import annotations
import copy
import numpy as np
import torch
from .envpool_batch import NativeGridBatch
from .sampling import ScenarioSampler
from .checkpoint_state import sampler_state,restore_sampler_state
from .controllers import RelativeActionAdapter
from .train import observations,ring
from .features import kang_reward,yang_reward
from .signals import control_mask,control_signals
from .metrics import Trace,score,signals_unsafe


class NativeIndependentBatch:
    def __init__(self,source,method: str,num_envs: int,num_threads: int=1,seed: int=7):
        if method not in {'kang_ppo_adapted','yang_sac_adapted'}:raise ValueError('Unknown independent batch method')
        self.method=method
        self.sampler=ScenarioSampler(source,seed,electrical_backend='envpool',envpool_threads=num_threads)
        self.physics=NativeGridBatch(self.sampler.scenarios,num_envs,num_threads)
        self.num_envs=num_envs;self.n_agents=self.physics.n_agents
        self.adjacency=ring(self.n_agents)
        self.total_joint_steps=0;self.operating_agent_steps=0
        self.pending_reset=np.zeros(num_envs,bool)
        self.adapters=[None]*num_envs;self.histories=[None]*num_envs
        self.observations=None;self.raw=None;self.episodes=[]
        self.reset()

    def reset(self,ids=None):
        ids=np.arange(self.num_envs,dtype=np.int32) if ids is None else self.physics._indices(ids,self.num_envs)
        specs=[self.sampler.choose(self.total_joint_steps) for _ in ids]
        models=[next(i for i,s in enumerate(self.sampler.scenarios) if s.digest==selected.digest) for selected in specs]
        self.physics.reset(ids,np.array(models,np.int32))
        for slot in ids:
            view=self.physics.views[slot]
            self.adapters[slot]=RelativeActionAdapter(view.baseline,1)
            signals=self.physics.signals[slot]
            if signals_unsafe(signals,view.scenario.task):raise ValueError('Initial independent batch state violates safety')
            self.histories[slot]={name:[values[0].copy()] for name,values in signals.items() if name in
                ('time','frequency','theta','power','voltage','source_current_rms_a','fault_active','active_agents')}
            obs,raw=observations(signals,None,self.method,self.adjacency,self.adapters[slot].command,view.scenario.task.end_s)
            if self.observations is None:
                self.observations=np.empty((self.num_envs,*obs.shape[1:]),np.float32)
                self.raw=np.empty((self.num_envs,*raw.shape[1:]),raw.dtype)
            self.observations[slot]=obs[0];self.raw[slot]=raw[0];self.pending_reset[slot]=False
        return self.observations.copy()

    def step(self,actions):
        if self.pending_reset.any():raise RuntimeError('Reset completed independent slots before stepping')
        actions=np.asarray(actions)
        if actions.shape!=(self.num_envs,self.n_agents,2) or not np.isfinite(actions).all():raise ValueError('Invalid independent batch action')
        previous=self.physics.signals.copy()
        active=np.concatenate([control_mask(s) for s in previous])
        parameters=np.concatenate([adapter.apply(actions[i:i+1]) for i,adapter in enumerate(self.adapters)])
        successor=self.physics.advance(parameters)
        reward=np.empty((self.num_envs,) if self.method=='kang_ppo_adapted' else (self.num_envs,self.n_agents),np.float32)
        ended=np.empty(self.num_envs,bool);episodes=[]
        for slot,(signals,view) in enumerate(zip(successor,self.physics.views,strict=True)):
            obs,raw=observations(signals,previous[slot],self.method,self.adjacency,self.adapters[slot].command,view.scenario.task.end_s)
            self.observations[slot]=obs[0];self.raw[slot]=raw[0]
            slipped=view.plant.first_slip[0]>=0;unsafe=signals_unsafe(signals,view.scenario.task)
            ended[slot]=slipped or unsafe or signals['time'][0]>=view.scenario.task.end_s-1e-8
            if self.method=='kang_ppo_adapted':reward[slot]=kang_reward(raw,active_agents=control_mask(signals))[0]-float(slipped or unsafe)
            else:
                angular=2*np.pi*(control_signals(signals)['frequency']-60)
                reward[slot]=yang_reward(angular,self.adjacency,parameters[slot:slot+1]-view.baseline,control_mask(signals))[0]
            for name in self.histories[slot]:self.histories[slot][name].append(signals[name][0].copy())
            if ended[slot]:
                h={key:np.asarray(value) for key,value in self.histories[slot].items()}
                fault=next((e for e in view.scenario.events if e.kind=='three_phase_ground_fault'),None)
                cleared=fault is None or np.all(view.plant.actual_open[0]>=0)
                start=float(view.plant.actual_open[0].max()) if fault and cleared else fault.on_s if fault else min((e.on_s for e in view.scenario.events),default=0.)
                if start>=h['time'][-1]:start=float(h['time'][0])
                trace=Trace(h['time'],h['frequency'],h['theta'],h['power'],h.get('voltage'),h.get('source_current_rms_a'),h.get('fault_active'),h.get('active_agents'))
                metrics=score(trace,view.scenario.task,start_s=start,first_slip_s=float(view.plant.first_slip[0]) if slipped else None,cleared=bool(cleared))
                episodes.append(dict(slot=slot,scenario_id=view.scenario.scenario_id,metrics=metrics,end_joint_steps=self.total_joint_steps+self.num_envs))
        self.total_joint_steps+=self.num_envs;self.operating_agent_steps+=int(active.sum())
        self.pending_reset=ended.copy();self.episodes.extend(episodes)
        return dict(observations=self.observations.copy(),raw=self.raw.copy(),rewards=reward,terminated=ended,
            truncated=np.zeros(self.num_envs,bool),active_agents=active,
            next_active_agents=np.concatenate([control_mask(s) for s in successor]),episodes=episodes)

    def snapshot(self):
        return dict(version=1,method=self.method,physics=self.physics.snapshot(),sampler=sampler_state(self.sampler),
            commands=[torch.from_numpy(a.command.copy()) for a in self.adapters],
            histories=[{key:torch.from_numpy(np.asarray(value)) for key,value in h.items()} for h in self.histories],
            observations=torch.from_numpy(self.observations.copy()),raw=torch.from_numpy(self.raw.copy()),
            pending_reset=torch.from_numpy(self.pending_reset.copy()),total_joint_steps=self.total_joint_steps,
            operating_agent_steps=self.operating_agent_steps,episodes=self.episodes.copy())

    def restore(self,state):
        candidate=copy.copy(self)
        candidate.physics=NativeGridBatch(self.sampler.scenarios,self.num_envs,self.physics.num_threads)
        candidate.sampler=copy.deepcopy(self.sampler);candidate.adapters=[None]*self.num_envs
        try:result=candidate._restore_inplace(state)
        except BaseException:candidate.close();raise
        old=self.physics;self.__dict__.update(candidate.__dict__);old.close();return result

    def _restore_inplace(self,state):
        if state.get('version')!=1 or state.get('method')!=self.method:raise ValueError('Independent batch snapshot method differs')
        if len(state['commands'])!=self.num_envs or len(state['histories'])!=self.num_envs:raise ValueError('Independent batch slot count differs')
        self.physics.restore(state['physics']);restore_sampler_state(self.sampler,state['sampler'])
        self.total_joint_steps=state['total_joint_steps'];self.operating_agent_steps=state['operating_agent_steps']
        if type(self.total_joint_steps) is not int or self.total_joint_steps<0 or self.total_joint_steps%self.num_envs:
            raise ValueError('Independent batch progress invalid')
        self.pending_reset=state['pending_reset'].cpu().numpy().copy()
        self.observations=state['observations'].cpu().numpy().copy();self.raw=state['raw'].cpu().numpy().copy()
        self.histories=[]
        for slot,view in enumerate(self.physics.views):
            adapter=RelativeActionAdapter(view.baseline,1);command=state['commands'][slot].cpu().numpy().copy()
            if command.shape!=adapter.command.shape or not np.isfinite(command).all():raise ValueError('Independent command invalid')
            adapter.command[:]=command;self.adapters[slot]=adapter
            h={key:[row.copy() for row in tensor.cpu().numpy()] for key,tensor in state['histories'][slot].items()}
            if any(not values or not np.array_equal(values[-1],self.physics.signals[slot][key][0]) for key,values in h.items()):
                raise ValueError('Independent history differs from physical state')
            previous={key:np.array(values[-2])[None] for key,values in h.items()} if len(h['time'])>=2 else None
            if previous is not None:
                previous['control_indices']=view.control_indices
            obs,raw=observations(self.physics.signals[slot],previous,self.method,self.adjacency,command,view.scenario.task.end_s)
            if not np.array_equal(obs[0],self.observations[slot]) or not np.array_equal(raw[0],self.raw[slot]):
                raise ValueError('Independent observations differ from history')
            self.histories.append(h)
        self.episodes=state['episodes'].copy();return self.observations.copy()

    def close(self):self.physics.close()
