#!/usr/bin/env python
"""MAPDN: 真实 MMARL 工况 + 角色 LLM + 策略 LLM + 策略切换 rollout。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from harl.algorithms.actors import ALGO_REGISTRY
from harl.common.llm_role import LLMConfig, Role
from harl.envs.mapdn_llm.mapdn_llm_manager import MapdnLLMManager
from harl.envs.mapdn_llm.stage import BaseStageSelector, build_mapdn_stage_selector
from harl.utils.trans_tools import _t2n
from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.mapdn_transient.overrides import LoadAddGridParams
from mmarl_custom.customized_envs.mapdn_transient_curriculum.entrypoint import (
    EvalEntrypoint as MapdnCurriculumEvalEntrypoint,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnCurriculumEvalEnvConfig,
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumEnvConfig,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    MapdnGridParams,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BALANCED_CHECKPOINT = REPO_ROOT / 'mmarl_models/mapdn_baseline_raw/models'
REDISTRIBUTION_STAGE_CHECKPOINT = REPO_ROOT / 'sources/new_arch/results/260716/1601/58-045-mapdn/train/result/models'
STABILIZATION_STAGE_CHECKPOINT = REPO_ROOT / 'sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models'

NATURAL_RUN_CONFIG = REPO_ROOT / 'sources/new_arch/runs/260715/mapdn_case33_natural/config.py'
LOAD_RISE_RUN_CONFIG = REPO_ROOT / 'sources/new_arch/runs/260716/mapdn_case33_load_rise/config.py'
DOUBLE_RUN_CONFIG = REPO_ROOT / 'sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py'

LOAD_RISE_RESUME_COMMON = REPO_ROOT / 'sources/new_arch/runs/260716/mapdn_case33_load_rise_resume/common.py'
LOAD_RISE_MODULE_NAME = 'sources.new_arch.runs.260716.mapdn_case33_load_rise.config'
DOUBLE_MODULE_NAME = 'sources.new_arch.runs.260716.mapdn_case33_agent4_outage.config'
LOAD_RISE_RESUME_MODULE_NAME = 'sources.new_arch.runs.260716.mapdn_case33_load_rise_resume.common'

DEFAULT_LLM_MODEL = 'gpt-5.4'
DEFAULT_LLM_BASE_URL = 'https://api.gpt.ge/v1'
DEFAULT_MAX_CYCLES = 240
DEFAULT_LLM_FIRE_STEPS = '60,110,160,210'
DEFAULT_OUTPUT_BASE = REPO_ROOT / 'outputs-2609/mapdn_llm_stage_switched'
COMBINED_SINGLE_STAGE_LOAD_ADD_MIN = 0.4
COMBINED_SINGLE_STAGE_LOAD_ADD_MAX = 0.6
COMBINED_DOUBLE_STAGE_LOAD_ADD_MIN = 0.6
COMBINED_DOUBLE_STAGE_LOAD_ADD_MAX = 0.8
COMBINED_DOUBLE_ACTION_REDUCTION = -2.8


@dataclass
class StageWindowSpec:
    stage_name: str
    start_step: int
    end_step: int
    case_label: str
    disturbance_summary: str
    run_config_path: Path
    checkpoint_path: Path


STAGE_WINDOWS = [
    StageWindowSpec(
        stage_name='balanced',
        start_step=0,
        end_step=40,
        case_label='natural',
        disturbance_summary='真实自然工况，无扰动；参考 mapdn_case33_natural/config.py。',
        run_config_path=NATURAL_RUN_CONFIG,
        checkpoint_path=BALANCED_CHECKPOINT,
    ),
    StageWindowSpec(
        stage_name='redistribution',
        start_step=40,
        end_step=140,
        case_label='load_rise',
        disturbance_summary='真实轻度负荷上升工况；复用 mapdn_case33_load_rise 的 load_add_case33_mild 参数，仅把窗口平移到 [40, 140)。',
        run_config_path=LOAD_RISE_RUN_CONFIG,
        checkpoint_path=REDISTRIBUTION_STAGE_CHECKPOINT,
    ),
    StageWindowSpec(
        stage_name='stabilization',
        start_step=140,
        end_step=240,
        case_label='load_rise_plus_agent0_agent4_outage',
        disturbance_summary='真实复合工况；复用 mapdn_case33_agent4_outage 的 load_add_case33_mild + agent0_outage_case33 + agent4_outage_case33 参数，仅把窗口平移到 [140, 240)。',
        run_config_path=DOUBLE_RUN_CONFIG,
        checkpoint_path=STABILIZATION_STAGE_CHECKPOINT,
    ),
]


@dataclass
class StageController:
    current_stage: str
    min_hold_steps: int
    last_switch_step: int = 0

    def observe(self, target_stage: str, step_idx: int) -> tuple[str, bool]:
        if target_stage == self.current_stage:
            return self.current_stage, False
        if step_idx - self.last_switch_step < self.min_hold_steps:
            return self.current_stage, False
        self.current_stage = target_stage
        self.last_switch_step = step_idx
        return self.current_stage, True


@dataclass
class EpisodeSummary:
    episode_idx: int
    steps_survived: int
    episode_reward: float
    final_stage: str
    stage_switches: int


@dataclass
class PolicyRuntime:
    rnn_states: np.ndarray
    masks: np.ndarray


@dataclass
class PolicyBundle:
    name: str
    actor: list[Any]
    recurrent_n: int
    rnn_hidden_size: int

    def reset_runtime(self, env_num: int, num_agents: int) -> PolicyRuntime:
        return PolicyRuntime(
            rnn_states=np.zeros(
                (env_num, num_agents, self.recurrent_n, self.rnn_hidden_size),
                dtype=np.float32,
            ),
            masks=np.ones((env_num, num_agents, 1), dtype=np.float32),
        )


class MapdnLLMParentAdapter:
    def __init__(self, runtime_env: Any) -> None:
        self.runtime_env = runtime_env
        self.env = getattr(runtime_env, 'library_env', None)
        self.real_env = getattr(runtime_env, 'root_env', None)
        self.agents = list(getattr(runtime_env, 'agents'))
        self.n_agents = int(getattr(runtime_env, 'n_agents'))
        self.cur_roles: dict[str, Role] = {}
        self.confirmed_stage = 'balanced'
        self.target_stage = 'balanced'
        self.last_stage_selector_output: Any | None = None
        self._stage_prompt_context: dict[str, Any] = {}
        if self.env is None or self.real_env is None:
            raise RuntimeError(f'当前运行时环境缺少 library_env/root_env: {type(runtime_env).__name__}')

    @property
    def cur_step(self) -> int:
        return int(getattr(self.runtime_env, 'cur_step', 0))

    def set_stage_selector(self, selector: Any | None) -> None:
        self.stage_selector = selector

    def set_confirmed_stage(self, stage: str) -> None:
        self.confirmed_stage = stage

    def set_target_stage(self, stage: str, selector_output: Any | None = None) -> None:
        self.target_stage = stage
        self.last_stage_selector_output = selector_output

    def set_stage_prompt_context(self, context: dict[str, Any] | None) -> None:
        if context:
            self._stage_prompt_context.update(context)

    def get_stage_prompt_context(self) -> dict[str, Any]:
        return dict(self._stage_prompt_context)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='MAPDN: 真实 MMARL 工况 + role LLM + stage LLM rollout'
    )
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument(
        '--algo',
        default='mappo',
        help='checkpoint 训练时使用的算法名；这里用于正确构造 actor，不影响策略切换逻辑',
    )
    parser.add_argument('--balanced-checkpoint', type=Path, default=BALANCED_CHECKPOINT)
    parser.add_argument('--redistribution-checkpoint', type=Path, default=REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument('--stabilization-checkpoint', type=Path, default=STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--llm-model', default=DEFAULT_LLM_MODEL)
    parser.add_argument('--llm-base-url', default=DEFAULT_LLM_BASE_URL)
    parser.add_argument('--stage-switch-llm-model', default=None)
    parser.add_argument('--stage-switch-llm-base-url', default=None)
    parser.add_argument('--llm-fire-steps', default=DEFAULT_LLM_FIRE_STEPS)
    parser.add_argument('--disable-role-llm', action='store_true', help='关闭角色 LLM；阶段 LLM 将收到角色未知提示')
    parser.add_argument('--disable-stage-switch-llm', action='store_true', help='关闭阶段 LLM；按问题节点数规则切换')
    parser.add_argument('--initial-stage', choices=['balanced', 'redistribution', 'stabilization'], default='balanced')
    parser.add_argument('--min-stage-hold-steps', type=int, default=0)
    parser.add_argument('--max-cycles', type=int, default=DEFAULT_MAX_CYCLES)
    parser.add_argument("--redistribution-load-add-min", type=float, default=COMBINED_SINGLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--redistribution-load-add-max", type=float, default=COMBINED_SINGLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-load-add-min", type=float, default=COMBINED_DOUBLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--stabilization-load-add-max", type=float, default=COMBINED_DOUBLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-action-reduction", type=float, default=COMBINED_DOUBLE_ACTION_REDUCTION)
    return parser.parse_args()


def setup_llm_env(model: str, base_url: str) -> None:
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        print('[ERROR] 缺少 OPENAI_API_KEY。请先 export。', file=sys.stderr)
        sys.exit(2)
    os.environ['OPENAI_MODEL'] = model
    os.environ['OPENAI_BASE_URL'] = base_url


def build_stage_switch_llm_config(args: argparse.Namespace) -> LLMConfig:
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY 未设置，无法初始化策略切换 LLM')
    return LLMConfig(
        model=args.stage_switch_llm_model or args.llm_model,
        api_key=api_key,
        base_url=args.stage_switch_llm_base_url or args.llm_base_url,
    )


def resolve_checkpoint_dir(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f'checkpoint 不存在: {path}')
    if any(path.glob('actor_agent*.pt')):
        return path.resolve()
    models_dir = path / 'models'
    if models_dir.exists() and any(models_dir.glob('actor_agent*.pt')):
        return models_dir.resolve()
    raise FileNotFoundError(f'未找到 models 目录: {path}')


def load_checkpoint_config(models_dir: Path) -> dict[str, Any]:
    cfg_path = models_dir.parent / 'config.json'
    if not cfg_path.exists():
        raise FileNotFoundError(f'未找到 config.json: {cfg_path}')
    return json.loads(cfg_path.read_text())


def parse_fire_steps(value: str) -> list[int]:
    items = [int(item.strip()) for item in value.split(',') if item.strip()]
    return sorted(set(items))


def get_stage_window(step_idx: int, max_cycles: int) -> StageWindowSpec:
    for spec in STAGE_WINDOWS:
        if spec.start_step <= step_idx < min(spec.end_step, max_cycles):
            return spec
    return STAGE_WINDOWS[-1]


VOLTAGE_HISTORY_WINDOW = 20


def build_stage_prompt_context(step_idx: int, max_cycles: int) -> dict[str, str]:
    del step_idx, max_cycles
    return {
        "scenario": "unknown",
        "current_case_label": "unknown",
        "disturbance_summary": "unknown; decide only from current global voltage, roles, and recent trend.",
    }


def collect_global_voltage_snapshot(runtime_env: Any) -> dict[str, float]:
    env = resolve_runtime_env(runtime_env)
    root_env = getattr(env, "root_env", None)
    powergrid = getattr(root_env, "powergrid", None)
    res_bus = getattr(powergrid, "res_bus", None)
    if res_bus is None or "vm_pu" not in res_bus:
        return {"min_vm_pu": float("nan"), "max_vm_pu": float("nan"), "violation_count": 0.0, "all_bus_safe": 0.0}
    values = [float(value) for value in res_bus["vm_pu"].tolist()]
    lower = sum(value < 0.95 for value in values)
    upper = sum(value > 1.05 for value in values)
    return {
        "min_vm_pu": min(values),
        "max_vm_pu": max(values),
        "violation_count": float(lower + upper),
        "all_bus_safe": float(lower + upper == 0),
    }


def update_global_voltage_history(history: list[dict[str, float]], runtime_env: Any) -> dict[str, str]:
    history.append(collect_global_voltage_snapshot(runtime_env))
    del history[:-VOLTAGE_HISTORY_WINDOW]
    return summarize_global_voltage_history(history)


def summarize_global_voltage_history(history: list[dict[str, float]]) -> dict[str, str]:
    if not history:
        return {"history_count": "0", "history_window": str(VOLTAGE_HISTORY_WINDOW)}
    first, last = history[0], history[-1]
    return {
        "history_count": str(len(history)),
        "history_window": str(VOLTAGE_HISTORY_WINDOW),
        "history_min_start": "{:.4f}".format(first["min_vm_pu"]),
        "history_min_end": "{:.4f}".format(last["min_vm_pu"]),
        "history_min_delta": "{:+.4f}".format(last["min_vm_pu"] - first["min_vm_pu"]),
        "history_max_start": "{:.4f}".format(first["max_vm_pu"]),
        "history_max_end": "{:.4f}".format(last["max_vm_pu"]),
        "history_max_delta": "{:+.4f}".format(last["max_vm_pu"] - first["max_vm_pu"]),
        "history_violations_start": str(int(first["violation_count"])),
        "history_violations_end": str(int(last["violation_count"])),
        "history_safe_coverage": "{:.1f} pct".format(100.0 * sum(item["all_bus_safe"] for item in history) / len(history)),
    }

def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return DEFAULT_OUTPUT_BASE / stamp


def load_module(module_name: str, path: Path) -> Any:
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'无法加载模块: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _rewrite_windows(params: Any, trigger_step: int, restore_step: int) -> None:
    windows = getattr(params, 'windows', None)
    if not windows:
        return
    params.windows = [
        type(window)(trigger_step=trigger_step, restore_step=restore_step)
        for window in windows
    ]


def build_load_rise_playbooks(args: argparse.Namespace | None = None) -> list[PlaybookSpec]:
    resume_module = load_module(LOAD_RISE_RESUME_MODULE_NAME, LOAD_RISE_RESUME_COMMON)
    specs = deepcopy(resume_module.build_load_rise_playbook())
    for spec in specs:
        params = spec.params
        if isinstance(params, LoadAddGridParams):
            _rewrite_windows(params, trigger_step=40, restore_step=140)
            params.add_value_min = getattr(args, "single_load_add_min", COMBINED_SINGLE_STAGE_LOAD_ADD_MIN)
            params.add_value_max = getattr(args, "single_load_add_max", COMBINED_SINGLE_STAGE_LOAD_ADD_MAX)
    return specs


def build_double_stage_playbooks(args: argparse.Namespace | None = None) -> list[PlaybookSpec]:
    outage_module = load_module(DOUBLE_MODULE_NAME, DOUBLE_RUN_CONFIG)
    eval_env_cfg = outage_module.Case33Agent4OutageEvalEnvConfig()
    specs = deepcopy(eval_env_cfg.eval_playbook_specs)
    for spec in specs:
        params = spec.params
        if isinstance(params, MapdnGridParams | LoadAddGridParams):
            _rewrite_windows(params, trigger_step=140, restore_step=240)
        if isinstance(params, LoadAddGridParams):
            params.add_value_min = getattr(args, "double_load_add_min", COMBINED_DOUBLE_STAGE_LOAD_ADD_MIN)
            params.add_value_max = getattr(args, "double_load_add_max", COMBINED_DOUBLE_STAGE_LOAD_ADD_MAX)
        if isinstance(params, MapdnGridParams) and params.outage_agent_indices:
            params.outage_reduction = getattr(args, "double_action_reduction", COMBINED_DOUBLE_ACTION_REDUCTION)
    return specs


def build_combined_eval_playbooks(args: argparse.Namespace | None = None) -> list[PlaybookSpec]:
    return [*build_load_rise_playbooks(args), *build_double_stage_playbooks(args)]


class CombinedCase33TrainEnvConfig(MapdnTransientCurriculumEnvConfig):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = 'case33_3min_final'
        self.max_cycles = DEFAULT_MAX_CYCLES
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False


class CombinedCase33EvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = 'case33_3min_final'
        self.max_cycles = DEFAULT_MAX_CYCLES
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False
        self.eval_playbook_specs = build_combined_eval_playbooks()


@dataclass
class CombinedCase33RunConfig(MapdnTransientCurriculumConfig):
    mode: RunMode = RunMode.EVAL
    env_cfg: CombinedCase33TrainEnvConfig = field(
        default_factory=CombinedCase33TrainEnvConfig
    )
    eval_env_cfg: CombinedCase33EvalEnvConfig = field(
        default_factory=CombinedCase33EvalEnvConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=str(BALANCED_CHECKPOINT))
    )


def build_rollout_run_config(
    args: argparse.Namespace,
    baseline_checkpoint_dir: Path,
) -> CombinedCase33RunConfig:
    run_cfg = CombinedCase33RunConfig(
        checkpoint=CheckpointConfig(path=str(baseline_checkpoint_dir))
    )
    run_cfg.eval_algo_cfg.seed.seed = args.seed
    run_cfg.eval_algo_cfg.seed.seed_specify = True
    run_cfg.eval_algo_cfg.eval.use_eval = True
    run_cfg.eval_algo_cfg.eval.n_eval_rollout_threads = 1
    run_cfg.eval_algo_cfg.eval.eval_episodes = args.episodes
    run_cfg.eval_algo_cfg.render.use_render = False
    run_cfg.eval_env_cfg.max_cycles = args.max_cycles
    run_cfg.eval_env_cfg.eval_playbook_specs = build_combined_eval_playbooks(args)
    run_cfg.env_cfg.max_cycles = args.max_cycles
    return run_cfg


def build_primary_runner(
    args: argparse.Namespace,
    baseline_checkpoint_dir: Path,
    output_dir: Path,
) -> Any:
    run_cfg = build_rollout_run_config(args, baseline_checkpoint_dir)
    experiment = run_cfg.to_experiment()
    entrypoint = MapdnCurriculumEvalEntrypoint(experiment, run_cfg.checkpoint)
    entrypoint._new_arch_results_dir = output_dir
    entrypoint._build_runner_with_checkpoint(
        mode='eval',
        exp_name='mapdn_llm_stage_switched_rollout',
        checkpoint_path=str(baseline_checkpoint_dir),
    )
    if entrypoint._runner is None:
        raise RuntimeError('primary runner 初始化失败')
    return entrypoint._runner


def get_eval_envs(runner: Any) -> Any:
    eval_envs = getattr(runner, 'eval_envs', None)
    if eval_envs is None:
        raise RuntimeError('当前 runner 没有 eval_envs，无法执行手写 eval rollout')
    return eval_envs


def resolve_runtime_env(env: Any) -> Any:
    if hasattr(env, 'envs'):
        envs = getattr(env, 'envs')
        if envs:
            return envs[0]
    return env


def build_llm_manager(runtime_env: Any) -> tuple[MapdnLLMManager, MapdnLLMParentAdapter]:
    env = resolve_runtime_env(runtime_env)
    library_env = getattr(env, 'library_env', None)
    root_env = getattr(env, 'root_env', None)
    if library_env is None or root_env is None:
        raise RuntimeError(f'当前环境不支持挂接 MapdnLLMManager: {type(env).__name__}')
    parent = MapdnLLMParentAdapter(env)
    manager = MapdnLLMManager(parent, library_env, root_env, None)
    return manager, parent


def build_stage_selector_with_manager(
    args: argparse.Namespace,
    llm_manager: MapdnLLMManager,
) -> BaseStageSelector:
    mode = "rule_by_problem_count" if args.disable_stage_switch_llm else "llm"
    if mode == "llm":
        return build_mapdn_stage_selector(llm_manager, build_stage_switch_llm_config(args), mode=mode)
    return build_mapdn_stage_selector(llm_manager, None, mode=mode)


def build_policy_bundle(
    *,
    name: str,
    algo: str,
    models_dir: Path,
    raw_cfg: dict[str, Any],
    obs_spaces: list[Any],
    act_spaces: list[Any],
    num_agents: int,
    device: torch.device,
) -> PolicyBundle:
    algo_args = raw_cfg['algo_args']
    model_args = {**algo_args['model'], **algo_args['algo']}
    hidden_sizes = algo_args['model']['hidden_sizes']
    recurrent_n = algo_args['model']['recurrent_n']
    share_param = bool(algo_args['algo']['share_param'])

    if share_param:
        agent = ALGO_REGISTRY[algo](
            model_args,
            obs_spaces[0],
            act_spaces[0],
            device=device,
        )
        state_dict = torch.load(models_dir / 'actor_agent0.pt', map_location=device)
        agent.actor.load_state_dict(state_dict)
        cast(Any, agent).prep_rollout()
        actor = [agent] * num_agents
    else:
        actor = []
        for agent_id in range(num_agents):
            agent = ALGO_REGISTRY[algo](
                model_args,
                obs_spaces[agent_id],
                act_spaces[agent_id],
                device=device,
            )
            state_dict = torch.load(
                models_dir / f'actor_agent{agent_id}.pt',
                map_location=device,
            )
            agent.actor.load_state_dict(state_dict)
            cast(Any, agent).prep_rollout()
            actor.append(agent)

    return PolicyBundle(
        name=name,
        actor=actor,
        recurrent_n=recurrent_n,
        rnn_hidden_size=hidden_sizes[-1],
    )


def init_policies(
    args: argparse.Namespace,
    runner: Any,
    baseline_raw: dict[str, Any],
    single_raw: dict[str, Any],
    double_raw: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> dict[str, PolicyBundle]:
    return {
        'balanced': build_policy_bundle(
            name='balanced',
            algo=args.algo,
            models_dir=baseline_dir,
            raw_cfg=baseline_raw,
            obs_spaces=runner.envs.observation_space,
            act_spaces=runner.envs.action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
        'redistribution': build_policy_bundle(
            name='redistribution',
            algo=args.algo,
            models_dir=single_dir,
            raw_cfg=single_raw,
            obs_spaces=runner.envs.observation_space,
            act_spaces=runner.envs.action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
        'stabilization': build_policy_bundle(
            name='stabilization',
            algo=args.algo,
            models_dir=double_dir,
            raw_cfg=double_raw,
            obs_spaces=runner.envs.observation_space,
            act_spaces=runner.envs.action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
    }


def normalize_available_actions(
    available_actions: np.ndarray | None,
    num_agents: int,
) -> np.ndarray | None:
    if available_actions is None:
        return None
    arr = np.asarray(available_actions, dtype=object)
    if arr.ndim < 3:
        return None
    if arr.shape[1] != num_agents:
        return None
    return arr


def run_policy_step(
    bundle: PolicyBundle,
    runtime: PolicyRuntime,
    obs: np.ndarray,
    available_actions: np.ndarray | None,
) -> np.ndarray:
    normalized_available_actions = normalize_available_actions(
        available_actions,
        len(bundle.actor),
    )
    actions_collector = []
    for agent_id in range(len(bundle.actor)):
        action, next_rnn_state = bundle.actor[agent_id].act(
            obs[:, agent_id],
            runtime.rnn_states[:, agent_id],
            runtime.masks[:, agent_id],
            normalized_available_actions[:, agent_id]
            if normalized_available_actions is not None
            else None,
            deterministic=True,
        )
        runtime.rnn_states[:, agent_id] = _t2n(next_rnn_state)
        actions_collector.append(_t2n(action))
    return np.array(actions_collector).transpose(1, 0, 2)


def step_env(
    eval_envs: Any,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, float, bool, list[Any] | None]:
    next_obs, _, rewards, dones, infos, next_available_actions = eval_envs.step(actions)
    reward_value = float(np.asarray(rewards).reshape(-1)[0])
    done = bool(np.asarray(dones).reshape(-1)[0])
    return next_obs, next_available_actions, reward_value, done, infos


def extract_llm_obses(obs_batch: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(agent_obs) for agent_obs in obs_batch[0]]


def write_llm_trace(
    trace_dir: Path,
    *,
    episode_idx: int,
    step_idx: int,
    llm_manager: MapdnLLMManager,
    selector_output: Any,
    confirmed_stage: str,
    switched: bool,
    context: dict[str, Any],
) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'episode': episode_idx + 1,
        'step': step_idx,
        'context': context,
        'roles': {
            agent_id: role.value
            for agent_id, role in sorted(llm_manager.parent_env.cur_roles.items())
        },
        'role_llm': {
            'tokens': llm_manager.token_usage,
            'time_sec': llm_manager.time_usage,
            'prompt': llm_manager.last_prompt,
            'response_raw': llm_manager.last_response_raw,
            # 'reasoning': llm_manager.last_reasoning,
        },
        'stage_llm': {
            'target_stage': selector_output.target_stage,
            # 'reasoning': getattr(selector_output, 'reasoning', ''),
            'tokens': getattr(selector_output, 'tokens', -1),
            'time_sec': getattr(selector_output, 'time_sec', -1.0),
            'prompt': getattr(selector_output, 'prompt', ''),
            'response_raw': getattr(selector_output, 'response_raw', ''),
        },
        'controller': {
            'confirmed_stage': confirmed_stage,
            'switched': switched,
        },
    }
    trace_path = trace_dir / f'episode_{episode_idx + 1:02d}_step_{step_idx:04d}.json'
    trace_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return trace_path


def print_rollout_config(
    args: argparse.Namespace,
    fire_steps: list[int],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> None:
    print('[config] MAPDN case33 总步数: 240')
    print('[config] 真实工况窗口: balanced=[0,40), redistribution=[40,140), stabilization=[140,240)')
    print('[config] LLM 调用步: ', fire_steps)
    print('[config] checkpoint 映射:')
    print(f'  balanced -> {baseline_dir}')
    print(f'  redistribution   -> {single_dir}')
    print(f'  stabilization   -> {double_dir}')
    print('[config] 工况来源:')
    print(f'  natural  -> {NATURAL_RUN_CONFIG}')
    print(f'  redistribution   -> {LOAD_RISE_RUN_CONFIG}  (窗口改为 40-140)')
    print(f'  stabilization   -> {DOUBLE_RUN_CONFIG}  (窗口改为 140-240)')


def main() -> None:
    args = parse_args()
    if args.max_cycles != DEFAULT_MAX_CYCLES:
        print(
            f'[warn] 当前 case33 总步数固定按 240 设计；你传入了 max_cycles={args.max_cycles}，脚本仍会按该值写入组合 env。'
        )

    setup_llm_env(args.llm_model, args.llm_base_url)
    fire_steps = parse_fire_steps(args.llm_fire_steps)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    llm_trace_dir = output_dir / 'llm_traces'
    os.environ['STAGE_SWITCH_LLM_LOG_PATH'] = str(output_dir / 'stage_switch_llm.jsonl')

    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_raw = load_checkpoint_config(baseline_dir)
    single_raw = load_checkpoint_config(single_dir)
    double_raw = load_checkpoint_config(double_dir)

    print_rollout_config(args, fire_steps, baseline_dir, single_dir, double_dir)

    runner = build_primary_runner(args, baseline_dir, output_dir)
    eval_envs = get_eval_envs(runner)
    llm_manager, llm_parent = build_llm_manager(eval_envs)
    stage_selector = build_stage_selector_with_manager(args, llm_manager)
    llm_parent.set_stage_selector(stage_selector)
    policies = init_policies(
        args,
        runner,
        baseline_raw,
        single_raw,
        double_raw,
        baseline_dir,
        single_dir,
        double_dir,
    )

    summaries: list[EpisodeSummary] = []
    try:
        for episode_idx in range(args.episodes):
            obs, _, available_actions = eval_envs.reset()
            runtimes = {
                name: bundle.reset_runtime(int(obs.shape[0]), runner.num_agents)
                for name, bundle in policies.items()
            }
            controller = StageController(
                current_stage=args.initial_stage,
                min_hold_steps=max(args.min_stage_hold_steps, 0),
            )
            llm_parent.cur_roles = {}
            llm_parent.set_confirmed_stage(controller.current_stage)
            llm_parent.set_target_stage(controller.current_stage)
            episode_reward = 0.0
            stage_switches = 0
            steps_survived = 0
            voltage_history: list[dict[str, float]] = []

            for _step_idx in range(args.max_cycles):
                cur_step = llm_parent.cur_step
                context = {
                    **build_stage_prompt_context(cur_step, args.max_cycles),
                    **summarize_global_voltage_history(voltage_history),
                }
                llm_parent.set_stage_prompt_context(context)

                if cur_step in fire_steps:
                    llm_obses = extract_llm_obses(obs)
                    roles = {} if args.disable_role_llm else llm_manager.execute_llm_all_agents(llm_obses, np.array([]))
                    if roles or args.disable_role_llm:
                        selector_output = stage_selector.select_target_stage(
                            roles=roles,
                            current_stage=controller.current_stage,
                            step_idx=cur_step,
                            obses=llm_obses,
                        )
                        confirmed_stage, switched = controller.observe(
                            selector_output.target_stage,
                            cur_step,
                        )
                        llm_parent.set_target_stage(
                            selector_output.target_stage,
                            selector_output,
                        )
                        llm_parent.set_confirmed_stage(confirmed_stage)
                        trace_path = write_llm_trace(
                            llm_trace_dir,
                            episode_idx=episode_idx,
                            step_idx=cur_step,
                            llm_manager=llm_manager,
                            selector_output=selector_output,
                            confirmed_stage=confirmed_stage,
                            switched=switched,
                            context=context,
                        )
                        print(
                            f'[episode {episode_idx + 1}] step={cur_step}: '
                            f'roles={{ {", ".join(f"{k}: {v.value}" for k, v in roles.items())} }} '
                            f'-> target_stage={selector_output.target_stage} '
                            f'-> confirmed_stage={confirmed_stage} '
                            f'(switched={switched})'
                        )
                        print(f'[episode {episode_idx + 1}] llm_trace={trace_path}')
                        if switched:
                            stage_switches += 1

                policy_name = controller.current_stage
                actions = run_policy_step(
                    policies[policy_name],
                    runtimes[policy_name],
                    obs,
                    available_actions,
                )
                obs, available_actions, reward_value, done, _infos = step_env(
                    eval_envs,
                    actions,
                )
                update_global_voltage_history(voltage_history, llm_parent.runtime_env)
                episode_reward += reward_value
                steps_survived += 1
                if done:
                    break

            summaries.append(
                EpisodeSummary(
                    episode_idx=episode_idx,
                    steps_survived=steps_survived,
                    episode_reward=episode_reward,
                    final_stage=controller.current_stage,
                    stage_switches=stage_switches,
                )
            )
            print(
                f'[episode {episode_idx + 1}] done: steps={steps_survived} '
                f'reward={episode_reward:.4f} final_stage={controller.current_stage} '
                f'stage_switches={stage_switches}'
            )
    finally:
        if hasattr(eval_envs, 'close'):
            eval_envs.close()
        runner.close()

    payload = {
        'date': '2026-07-19',
        'max_cycles': args.max_cycles,
        'llm_fire_steps': fire_steps,
        'checkpoints': {
            'balanced': str(baseline_dir),
            'redistribution': str(single_dir),
            'stabilization': str(double_dir),
        },
        'stage_windows': [
            asdict(spec)
            | {
                'run_config_path': str(spec.run_config_path),
                'checkpoint_path': str(spec.checkpoint_path),
            }
            for spec in STAGE_WINDOWS
        ],
        'episodes': [asdict(item) for item in summaries],
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    lines = [
        '# MAPDN LLM Stage-Switched Rollout Summary',
        '',
        '- date: 2026-07-19',
        f'- max_cycles: {args.max_cycles}',
        f'- llm_fire_steps: {fire_steps}',
        f'- balanced: `{baseline_dir}`',
        f'- redistribution: `{single_dir}`',
        f'- stabilization: `{double_dir}`',
        '',
        '## Episodes',
    ]
    for item in summaries:
        lines.append(
            f'- episode {item.episode_idx + 1}: steps={item.steps_survived}, reward={item.episode_reward:.4f}, final_stage={item.final_stage}, stage_switches={item.stage_switches}'
        )
    (output_dir / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[done] output_dir={output_dir}')


if __name__ == '__main__':
    main()
