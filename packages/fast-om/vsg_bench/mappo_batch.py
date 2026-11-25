"""Per-grid causal histories/rewards over one native multi-scenario physics pool."""
from __future__ import annotations
from dataclasses import replace
import copy
import numpy as np
import torch
from .envpool_batch import NativeGridBatch
from .sampling import ScenarioSampler
from .modeling import ModelingState,ModelingConfig
from .modeling_checkpoint import modeling_state,restore_modeling_state
from .controllers import RelativeActionAdapter
from .checkpoint_state import sampler_state,restore_sampler_state
from .metrics import signals_unsafe,Trace,score
from .signals import control_mask


class NativeMAPPOBatch:
    def __init__(self,source,config: ModelingConfig,num_envs: int,num_threads: int=1,seed: int=7):
        self.sampler=ScenarioSampler(source,seed,electrical_backend='envpool',envpool_threads=num_threads)
        self.physics=NativeGridBatch(self.sampler.scenarios,num_envs,num_threads)
        self.config=replace(config,context_version=2 if self.physics.n_sources!=self.physics.n_agents else 1)
        self.num_envs=num_envs;self.n_agents=self.physics.n_agents
        self.pending_reset=np.zeros(num_envs,bool)
        self.total_joint_steps=0;self.operating_agent_steps=0
        self.builders=[None]*num_envs;self.adapters=[None]*num_envs;self.histories=[None]*num_envs
        self.observations=None;self.states=None;self.episodes=[]
        self.reset()

    def reset(self,ids=None):
        ids=np.arange(self.num_envs,dtype=np.int32) if ids is None else self.physics._indices(ids,self.num_envs)
        chosen=[self.sampler.choose(self.total_joint_steps) for _ in ids]
        models=[next(i for i,s in enumerate(self.sampler.scenarios) if s.digest==picked.digest) for picked in chosen]
        self.physics.reset(ids,np.array(models,dtype=np.int32))
        for slot in ids:
            view=self.physics.views[slot]
            self.builders[slot]=ModelingState(view,self.config)
            self.adapters[slot]=RelativeActionAdapter(view.baseline,1,self.config.action_factor,self.config.action_smoothing)
            signals=self.physics.signals[slot]
            if signals_unsafe(signals,view.scenario.task):raise ValueError('Initial native batch state violates safety envelope')
            self.histories[slot]={name:[value[0].copy()] for name,value in signals.items() if name in
                ('time','frequency','theta','power','voltage','source_current_rms_a','fault_active','active_agents')}
            obs,state=self.builders[slot].observe(signals,self.adapters[slot].command)
            if self.observations is None:
                self.observations=np.empty((self.num_envs,*obs.shape[1:]),np.float32)
                self.states=np.empty((self.num_envs,*state.shape[1:]),np.float32)
            self.observations[slot]=obs[0];self.states[slot]=state[0]
            self.pending_reset[slot]=False
        return self.observations.copy(),self.states.copy()

    def step(self,actions):
        if self.pending_reset.any():raise RuntimeError('Consume terminal observations and reset completed slots before stepping')
        actions=np.asarray(actions)
        if actions.shape!=(self.num_envs,self.n_agents,2) or not np.isfinite(actions).all():raise ValueError('Invalid batched MAPPO actions')
        before=self.physics.signals.copy()
        before_history=[(b.history.d,b.history.normal) for b in self.builders]
        active=np.concatenate([control_mask(s) for s in before])
        parameters=np.concatenate([a.apply(actions[i:i+1]) for i,a in enumerate(self.adapters)])
        successor=self.physics.advance(parameters)
        rewards=np.empty(self.num_envs,np.float32);ended=np.empty(self.num_envs,bool)
        episodes=[]
        for slot,(builder,view,signals) in enumerate(zip(self.builders,self.physics.views,successor,strict=True)):
            obs,state=builder.observe(signals,self.adapters[slot].command)
            self.observations[slot]=obs[0];self.states[slot]=state[0]
            slipped=view.plant.first_slip[0]>=0
            unsafe=signals_unsafe(signals,view.scenario.task)
            deadline=signals['time'][0]>=view.scenario.task.end_s-1e-8
            fault=next((e for e in view.scenario.events if e.kind=='three_phase_ground_fault'),None)
            cleared=fault is None or np.all(view.plant.actual_open[0]>=0)
            failure=bool(slipped or unsafe or (deadline and (not cleared or not builder.history.normal)))
            ended[slot]=slipped or unsafe or deadline
            rewards[slot]=builder.reward(before[slot],signals,*before_history[slot],bool(ended[slot]),failure)[0]
            for name in self.histories[slot]:self.histories[slot][name].append(signals[name][0].copy())
            if ended[slot]:
                history={k:np.asarray(v) for k,v in self.histories[slot].items()}
                opened=view.plant.actual_open[0]
                start=float(opened.max()) if fault and cleared else fault.on_s if fault else min((e.on_s for e in view.scenario.events),default=0.)
                if start>=history['time'][-1]:start=float(history['time'][0])
                slip=float(view.plant.first_slip[0]) if slipped else None
                trace=Trace(history['time'],history['frequency'],history['theta'],history['power'],
                    history.get('voltage'),history.get('source_current_rms_a'),history.get('fault_active'),history.get('active_agents'))
                metrics=score(trace,view.scenario.task,start_s=start,first_slip_s=slip,cleared=bool(cleared))
                episodes.append(dict(slot=slot,scenario_id=view.scenario.scenario_id,metrics=metrics,
                    end_joint_steps=self.total_joint_steps+self.num_envs))
        self.total_joint_steps+=self.num_envs
        self.operating_agent_steps+=int(active.sum())
        self.pending_reset=ended.copy();self.episodes.extend(episodes)
        return dict(observations=self.observations.copy(),states=self.states.copy(),rewards=rewards,
            terminated=ended,truncated=np.zeros(self.num_envs,bool),active_agents=active,
            operating_sources=np.concatenate([s['active_agents'] for s in successor]),episodes=episodes,
            joint_steps=self.total_joint_steps)

    def snapshot(self):
        return dict(version=1,physics=self.physics.snapshot(),config=self.builders[0].metadata(),
            sampler=sampler_state(self.sampler),pending_reset=torch.from_numpy(self.pending_reset.copy()),
            total_joint_steps=self.total_joint_steps,operating_agent_steps=self.operating_agent_steps,
            commands=[torch.from_numpy(a.command.copy()) for a in self.adapters],
            builders=[modeling_state(b) for b in self.builders],
            observations=torch.from_numpy(self.observations.copy()),states=torch.from_numpy(self.states.copy()),
            histories=[{key:torch.from_numpy(np.asarray(value)) for key,value in h.items()} for h in self.histories],
            episodes=self.episodes.copy())

    def restore(self,state):
        candidate=copy.copy(self)
        candidate.physics=NativeGridBatch(self.sampler.scenarios,self.num_envs,self.physics.num_threads)
        candidate.sampler=copy.deepcopy(self.sampler)
        candidate.builders=[None]*self.num_envs;candidate.adapters=[None]*self.num_envs
        candidate.histories=[None]*self.num_envs
        try: result=candidate._restore_inplace(state)
        except BaseException:
            candidate.close();raise
        old=self.physics
        self.__dict__.update(candidate.__dict__)
        old.close()
        return result

    def _restore_inplace(self,state):
        if state.get('version')!=1 or state.get('config')!=ModelingState(self.physics.views[0],self.config).metadata():raise ValueError('Native MAPPO batch configuration differs')
        for key in ('commands','builders','histories'):
            if len(state[key])!=self.num_envs:raise ValueError('Native MAPPO batch slot count differs')
        self.physics.restore(state['physics'])
        restore_sampler_state(self.sampler,state['sampler'])
        self.total_joint_steps=state['total_joint_steps'];self.operating_agent_steps=state['operating_agent_steps']
        if type(self.total_joint_steps) is not int or self.total_joint_steps<0 or self.total_joint_steps%self.num_envs:
            raise ValueError('Native MAPPO batch joint-step count invalid')
        self.pending_reset=state['pending_reset'].cpu().numpy().copy()
        self.histories=[]
        for slot,view in enumerate(self.physics.views):
            adapter=RelativeActionAdapter(view.baseline,1,self.config.action_factor,self.config.action_smoothing)
            command=state['commands'][slot].cpu().numpy().copy()
            if command.shape!=adapter.command.shape or not np.isfinite(command).all():raise ValueError('Native MAPPO command invalid')
            adapter.command[:]=command;self.adapters[slot]=adapter
            builder=ModelingState(view,self.config);restore_modeling_state(builder,state['builders'][slot]);self.builders[slot]=builder
            history={key:[row.copy() for row in tensor.cpu().numpy()] for key,tensor in state['histories'][slot].items()}
            if any(not np.array_equal(values[-1],self.physics.signals[slot][key][0]) for key,values in history.items()):
                raise ValueError('Native MAPPO history differs from physical snapshot')
            self.histories.append(history)
        self.observations=state['observations'].cpu().numpy().copy();self.states=state['states'].cpu().numpy().copy()
        for slot in range(self.num_envs):
            obs,critic=self.builders[slot].observe(self.physics.signals[slot],self.adapters[slot].command)
            if not np.array_equal(obs[0],self.observations[slot]) or not np.array_equal(critic[0],self.states[slot]):
                raise ValueError('Native MAPPO observations differ from restored causal histories')
        self.episodes=state['episodes'].copy()
        return self.observations.copy(),self.states.copy()

    def close(self):self.physics.close()
