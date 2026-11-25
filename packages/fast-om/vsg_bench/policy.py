"""Frozen learned controller. Loading never updates network parameters."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from openmodelica_vsg.marl.mappo import MAPPOPolicy

from .algorithms.ppo import IndependentPPO, PPOConfig
from .algorithms.sac import IndependentSAC, SACConfig
from .controllers import RelativeActionAdapter
from .train import observations, ring
from .specs import TaskSpec
from .modeling import ModelingState, ModelingConfig, PROFILES
from .ippo import FEATURES


class FrozenPolicy:
    def __init__(self, checkpoint: Path, backend):
        torch.set_num_threads(1)
        value = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.metadata = value["metadata"]
        if self.metadata["scenario"]["map_id"] != backend.scenario.map_id:
            raise ValueError("Checkpoint map differs from evaluation map")
        if self.metadata.get("n_agents", backend.n_agents) != backend.n_agents:
            raise ValueError("Checkpoint actuator count differs")
        if self.metadata.get("control_source_indices", backend.control_indices.tolist()) != backend.control_indices.tolist():
            raise ValueError("Checkpoint actuator-to-source mapping differs")
        if self.metadata["scenario"].get("decision_s", .01) != backend.scenario.decision_s:
            raise ValueError("Frozen checkpoint decision period differs; no implicit resampling")
        self.method = self.metadata["method"]
        self.observation_contract = dict(task_source="training_checkpoint",
            task=self.metadata["scenario"]["task"], decision_s=backend.scenario.decision_s,
            evaluation_task_affects="scoring_and_safety_termination_only")
        self.end_scale = self.metadata["scenario"]["task"]["end_s"]
        self.adjacency = ring(backend.n_agents)
        self.adapter = RelativeActionAdapter(backend.baseline, backend.plant.n_envs)
        self.previous = None
        config = dict(self.metadata["algorithm"])
        if self.method in PROFILES:
            self.algorithm = MAPPOPolicy(self.metadata["obs_dim"], self.metadata["state_dim"],
                                         backend.n_agents, self.metadata["hidden_dim"])
            self.algorithm.load_state_dict(value["policy"])
            self.algorithm.eval()
            modeling = self.metadata["modeling"]
            self.builder = ModelingState(backend, ModelingConfig(**modeling["config"]),
                                         modeling["time_scale_s"],
                                         monitor_task=TaskSpec(**modeling.get("monitor_task", self.metadata["scenario"]["task"])))
            self.observation_contract.update(task=self.builder.metadata()["monitor_task"],
                time_scale_s=self.builder.time_scale_s, information_mode=self.builder.config.information_mode)
            self.adapter = RelativeActionAdapter(backend.baseline, backend.plant.n_envs,
                self.builder.config.action_factor, self.builder.config.action_smoothing)
        elif self.method in {"kang_ppo_adapted", "ippo_local"}:
            if self.method == 'ippo_local':
                contract = self.metadata['observation_contract']
                if (contract.get('version') != 1 or tuple(contract['features']) != FEATURES
                        or self.metadata['obs_dim'] != len(FEATURES)):
                    raise ValueError('Frozen local IPPO observation contract differs')
                self.observation_contract.update(information_mode='local_source_only',
                                                 local_observation=contract)
            config["hidden"] = tuple(config["hidden"])
            self.algorithm = IndependentPPO(backend.n_agents, self.metadata.get("obs_dim", 3), PPOConfig(**config))
            self.algorithm.policies.load_state_dict(value["policies"])
            self.algorithm.policies.eval()
        elif self.method == "yang_sac_adapted":
            config["hidden"] = tuple(config["hidden"])
            self.algorithm = IndependentSAC(backend.n_agents, self.metadata.get("obs_dim", 7), SACConfig(**config))
            for agent, state in zip(self.algorithm.agents, value["agents"], strict=True):
                agent.actor.load_state_dict(state["actor"])
                agent.actor.eval()
        else:
            raise ValueError("Unrecognized checkpoint method")

    def parameters(self, signals: dict) -> np.ndarray:
        if self.method in PROFILES:
            assert isinstance(self.algorithm, MAPPOPolicy)
            obs, state = self.builder.observe(signals, self.adapter.command)
            action = self.algorithm.act(torch.from_numpy(obs), torch.from_numpy(state), deterministic=True)[0].numpy()
            return self.adapter.apply(action)
        obs, _ = observations(signals, self.previous, self.method, self.adjacency,
                              self.adapter.command, self.end_scale,
                              self.metadata.get('observation_contract', {}).get('reference_hz', 60.),
                              self.metadata.get('observation_contract', {}).get('voltage_base_v', 22000.))
        with torch.no_grad():
            if isinstance(self.algorithm, IndependentPPO):
                action = self.algorithm.act(obs, deterministic=True)['action']
            else:
                assert isinstance(self.algorithm, IndependentSAC)
                action = self.algorithm.act(obs, deterministic=True)
        self.previous = signals
        return self.adapter.apply(action)
