"""Training-only electrical scenario sampling with lazy independent backends."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .backends import ElectricalBackend
from .specs import ScenarioSpec
from .suite import Suite


@dataclass(frozen=True)
class CurriculumStage:
    start_joint_step: int
    scenario_ids: tuple[str, ...]

    def __post_init__(self):
        if type(self.start_joint_step) is not int or self.start_joint_step < 0:
            raise ValueError("Curriculum progress is a nonnegative integer joint-step count")
        if not self.scenario_ids or len(set(self.scenario_ids)) != len(self.scenario_ids):
            raise ValueError("Curriculum stage needs unique scenario identities")


@dataclass(frozen=True)
class TrainingCurriculum:
    suite: Suite
    stages: tuple[CurriculumStage, ...]

    def __post_init__(self):
        if self.suite.split != "train":
            raise ValueError("Curriculum may only use the training split")
        if not self.stages or self.stages[0].start_joint_step != 0:
            raise ValueError("Curriculum begins at joint step zero")
        if any(b.start_joint_step <= a.start_joint_step for a, b in zip(self.stages, self.stages[1:])):
            raise ValueError("Curriculum stages must have increasing step thresholds")
        known = {s.scenario_id for s in self.suite.scenarios}
        if any(not set(stage.scenario_ids) <= known for stage in self.stages):
            raise ValueError("Curriculum contains a scenario outside its training suite")
        if set(self.stages[-1].scenario_ids) != known:
            raise ValueError("Final curriculum stage must cover the complete training suite")


class ScenarioSampler:
    def __init__(self, source: ScenarioSpec | Suite | TrainingCurriculum, seed: int,
                 electrical_backend: str = "python", envpool_threads: int = 1):
        if electrical_backend not in {"python","envpool"} or type(envpool_threads) is not int or envpool_threads<1:
            raise ValueError("Invalid electrical runtime configuration")
        self.electrical_backend,self.envpool_threads=electrical_backend,envpool_threads
        self.curriculum = source if isinstance(source, TrainingCurriculum) else None
        if self.curriculum:
            source = self.curriculum.suite
        if isinstance(source, Suite):
            if source.split not in {"train", "probe"}:
                raise ValueError("Training must not sample validation or test suites")
            self.scenarios = source.scenarios
            self.suite_id = source.suite_id
            self.split = source.split
        else:
            self.scenarios = (source,)
            self.suite_id = source.scenario_id
            self.split = "single_scenario_explicit_training"
        first = self.scenarios[0]
        if any(s.map_id != first.map_id or s.decision_s != first.decision_s or s.task != first.task
               for s in self.scenarios):
            raise ValueError("Training suite requires one map, period and task definition")
        self.rng = np.random.default_rng(seed)
        self.cache: dict[str, ElectricalBackend] = {}
        self.sampled_ids: list[str] = []
        self.progress_joint_steps = 0
        self.sample_history: list[dict] = []

    @property
    def digest(self) -> str:
        raw = json.dumps(self.metadata(), sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def metadata(self) -> dict:
        result = dict(suite_id=self.suite_id, split=self.split,
                    scenarios=[s.to_dict() for s in self.scenarios], sampler="uniform_episode_reset")
        if self.curriculum:
            result.update(sampler="uniform_within_stage_at_episode_reset",
                          curriculum=[dict(start_joint_step=s.start_joint_step, scenario_ids=list(s.scenario_ids))
                                      for s in self.curriculum.stages],
                          stage_clock="cumulative_joint_steps_changes_at_next_episode_reset")
        if self.electrical_backend!='python': result['electrical_runtime']=dict(engine=self.electrical_backend,num_threads=self.envpool_threads)
        return result

    def build_backend(self,spec: ScenarioSpec):
        if spec.digest in self.cache: return self.cache[spec.digest]
        if self.electrical_backend=='envpool':
            from .native_backend import native_backend
            backend=native_backend(spec,num_threads=self.envpool_threads)
        else: backend=ElectricalBackend(spec)
        self.cache[spec.digest]=backend
        return backend

    def close(self):
        for backend in self.cache.values():
            if hasattr(backend,'close'): backend.close()

    def choose(self, completed_joint_steps: int | None = None) -> ScenarioSpec:
        progress = self.progress_joint_steps if completed_joint_steps is None else completed_joint_steps
        if type(progress) is not int or progress < self.progress_joint_steps:
            raise ValueError("Sampling progress must be a nondecreasing joint-step count")
        self.progress_joint_steps = progress
        stage_index = None
        eligible = self.scenarios
        if self.curriculum:
            stage_index = max(i for i, stage in enumerate(self.curriculum.stages) if stage.start_joint_step <= progress)
            identities = set(self.curriculum.stages[stage_index].scenario_ids)
            eligible = tuple(s for s in self.scenarios if s.scenario_id in identities)
        spec = eligible[int(self.rng.integers(len(eligible)))]
        self.sampled_ids.append(spec.scenario_id)
        self.sample_history.append(dict(scenario_id=spec.scenario_id, completed_joint_steps=progress, stage_index=stage_index))
        return spec

    def next(self,completed_joint_steps: int | None=None) -> ElectricalBackend:
        return self.build_backend(self.choose(completed_joint_steps))


def read_training_source(path: Path) -> ScenarioSpec | Suite | TrainingCurriculum:
    data = json.loads(path.read_text())
    if "curriculum" in data:
        suite = Suite.read(path)
        return TrainingCurriculum(suite, tuple(CurriculumStage(stage["start_joint_step"], tuple(stage["scenario_ids"]))
                                                for stage in data["curriculum"]))
    return Suite.read(path) if "scenarios" in data else ScenarioSpec.from_dict(data)
