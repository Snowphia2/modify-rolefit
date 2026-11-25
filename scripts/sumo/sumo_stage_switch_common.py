from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from harl.algorithms.actors import ALGO_REGISTRY
from harl.runners import RUNNER_REGISTRY
from harl.utils.trans_tools import _t2n
from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
    PathManager,
)
from mmarl_custom.customized_envs.sumo_transient.entrypoint import (
    EvalEntrypoint as SumoTransientEvalEntrypoint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BALANCED_CHECKPOINT = REPO_ROOT / 'mmarl_models/sumo_variant_3x3_baseline/models'
REDISTRIBUTION_STAGE_CHECKPOINT = REPO_ROOT / 'sources/new_arch/results/260715/2356/23-774-sumo/train/result/models'
STABILIZATION_STAGE_CHECKPOINT = REPO_ROOT / 'sources/new_arch/results/260717/1357/49-168-sumo/train/result/models'
DEFAULT_RESULTS_BASE = REPO_ROOT / 'sources/new_arch/results'
DEFAULT_FAULTY_TS_IDS = ['0', '1', '2', '3', '6', '7', '8']
STAGE_SWITCH_RUN_CONFIG_PATH = REPO_ROOT / 'sources/new_arch/runs/260718/sumo_fault_stage_switch_3x3.py'
STAGE_SWITCH_RUN_MODULE_NAME = 'sources.new_arch.runs.260718.sumo_fault_stage_switch_3x3'


@dataclass
class PolicyBundle:
    name: str
    actor: list[Any]
    recurrent_n: int
    rnn_hidden_size: int

    def reset_runtime(self, env_num: int, num_agents: int) -> tuple[np.ndarray, np.ndarray]:
        rnn_states = np.zeros(
            (env_num, num_agents, self.recurrent_n, self.rnn_hidden_size),
            dtype=np.float32,
        )
        masks = np.ones((env_num, num_agents, 1), dtype=np.float32)
        return rnn_states, masks


@dataclass
class EpisodeResult:
    method: str
    episode_idx: int
    seed: int
    steps_survived: int
    episode_reward: float
    stage_switches: int
    final_stage: str
    max_problem_nodes: int
    max_mean_queue: float
    max_mean_density: float
    final_mean_queue: float
    final_mean_density: float


@dataclass
class MethodSummary:
    method: str
    episodes: int
    mean_reward: float
    mean_steps: float
    mean_stage_switches: float
    mean_max_problem_nodes: float
    mean_max_mean_queue: float
    mean_max_mean_density: float
    mean_final_mean_queue: float
    mean_final_mean_density: float


def _load_stage_switch_run_module() -> Any:
    cached = sys.modules.get(STAGE_SWITCH_RUN_MODULE_NAME)
    if cached is not None:
        return cached

    spec = importlib.util.spec_from_file_location(
        STAGE_SWITCH_RUN_MODULE_NAME,
        STAGE_SWITCH_RUN_CONFIG_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f'无法加载 run config: {STAGE_SWITCH_RUN_CONFIG_PATH}')

    module = importlib.util.module_from_spec(spec)
    sys.modules[STAGE_SWITCH_RUN_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def resolve_checkpoint_dir(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f'checkpoint 不存在: {path}')
    if (path / 'actor_agent0.pt').exists():
        return path
    models_dir = path / 'models'
    if models_dir.exists():
        return models_dir
    raise FileNotFoundError(f'未找到 models 目录: {path}')


def load_checkpoint_config(models_dir: Path) -> dict[str, Any]:
    cfg_path = models_dir.parent / 'config.json'
    if not cfg_path.exists():
        raise FileNotFoundError(f'未找到 config.json: {cfg_path}')
    return json.loads(cfg_path.read_text())


def resolve_optional_checkpoint(path: Path | None, fallback: Path) -> Path:
    target = path if path is not None else fallback
    return resolve_checkpoint_dir(target)


def get_faulty_ts_candidates(args: Any) -> list[str]:
    raw = getattr(args, 'faulty_ts_candidates', '')
    if not raw:
        return list(DEFAULT_FAULTY_TS_IDS)
    return [part.strip() for part in str(raw).split(',') if part.strip()]


def build_eval_harl_config(
    args: Any,
    checkpoint_dir: Path,
    *,
    exp_name: str,
) -> dict[str, Any]:
    module = _load_stage_switch_run_module()
    env_kwargs = {
        'num_seconds': (args.max_cycles + 1) * 30,
        'continuous_rate': args.continuous_rate,
        'delay_steps': args.delay_steps,
        'fault_trigger_interval': args.fault_trigger_interval,
        'normal_end_step': args.normal_end,
        'surge_start_step': args.surge_start,
        'delay_start_step': args.delay_start,
        'delay_end_step': args.delay_end,
        'random_seed': args.seed,
        'faulty_ts_candidates': list(get_faulty_ts_candidates(args)),
    }

    run_cfg = module.RunConfig(
        mode=RunMode.EVAL,
        env_cfg=module.SumoStageSwitchScenario3x3EnvConfig(**env_kwargs),
        eval_env_cfg=module.SumoStageSwitchScenario3x3EvalEnvConfig(**env_kwargs),
        checkpoint=CheckpointConfig(path=str(checkpoint_dir)),
    )
    run_cfg.eval_algo_cfg.seed.seed = args.seed
    run_cfg.eval_algo_cfg.seed.seed_specify = True
    run_cfg.eval_algo_cfg.eval.n_eval_rollout_threads = 1
    run_cfg.eval_algo_cfg.eval.eval_episodes = args.episodes

    experiment = run_cfg.to_experiment()
    entrypoint = SumoTransientEvalEntrypoint(experiment, run_cfg.checkpoint)
    return entrypoint._to_harl_config('eval', exp_name)


def create_primary_runner(
    args: Any,
    algo_args: dict[str, Any],
    env_args: dict[str, Any],
    models_dir: Path,
    env_name: str,
    exp_name: str,
    run_mode: str = 'eval',
    eval_threads: int = 1,
) -> Any:
    runner_args = {
        'env': env_name,
        'algo': args.algo,
        'exp_name': exp_name,
    }
    runner_algo_args = deepcopy(algo_args)
    runner_algo_args['seed']['seed'] = args.seed
    runner_algo_args['seed']['seed_specify'] = True
    runner_algo_args['train']['model_dir'] = str(models_dir)

    if run_mode == 'render':
        runner_algo_args['render']['use_render'] = True
        runner_algo_args['render']['render_episodes'] = args.episodes
        runner_algo_args['render']['n_render_threads'] = 1
    elif run_mode == 'eval':
        runner_algo_args['render']['use_render'] = False
        runner_algo_args['train']['n_rollout_threads'] = 1
        runner_algo_args['eval']['use_eval'] = True
        runner_algo_args['eval']['n_eval_rollout_threads'] = eval_threads
        runner_algo_args['eval']['eval_episodes'] = args.episodes
    else:
        raise ValueError(f'不支持的 run_mode: {run_mode}')

    runner_cls = RUNNER_REGISTRY[args.algo]
    runner = runner_cls(runner_args, runner_algo_args, env_args)
    if run_mode == 'eval':
        runner.manual_render = False
        runner.manual_expand_dims = False
        runner.manual_delay = False
        runner.env_num = eval_threads
    return runner


def build_policy_bundle(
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
            state_dict = torch.load(models_dir / f'actor_agent{agent_id}.pt', map_location=device)
            agent.actor.load_state_dict(state_dict)
            cast(Any, agent).prep_rollout()
            actor.append(agent)

    return PolicyBundle(
        name=name,
        actor=actor,
        recurrent_n=recurrent_n,
        rnn_hidden_size=hidden_sizes[-1],
    )


def select_manual_policy_name(step_idx: int, args: Any) -> str:
    if step_idx < args.surge_start:
        return 'balanced'
    if step_idx < args.delay_start:
        return 'redistribution'
    if step_idx < args.delay_end:
        return 'stabilization'
    return 'redistribution'


def step_with_policy_name(
    runner: Any,
    policies: dict[str, PolicyBundle],
    runtime: dict[str, dict[str, np.ndarray]],
    obs: np.ndarray,
    available_actions: np.ndarray | None,
    policy_name: str,
) -> tuple[np.ndarray, np.ndarray | None, float, bool, list[dict[str, Any]] | None]:
    bundle = policies[policy_name]
    bundle_runtime = runtime[policy_name]
    rnn_states = bundle_runtime['rnn_states']
    masks = bundle_runtime['masks']

    actions_collector = []
    for agent_id in range(runner.num_agents):
        action, next_rnn_state = bundle.actor[agent_id].act(
            obs[:, agent_id],
            rnn_states[:, agent_id],
            masks[:, agent_id],
            available_actions[:, agent_id]
            if available_actions is not None and available_actions[0] is not None
            else None,
            deterministic=True,
        )
        rnn_states[:, agent_id] = _t2n(next_rnn_state)
        actions_collector.append(_t2n(action))

    actions = np.array(actions_collector).transpose(1, 0, 2)

    if runner.manual_expand_dims:
        next_obs, _, rewards, dones, infos, next_available_actions = runner.envs.step(actions[0])
        reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
        done = bool(dones[0])
        next_obs = np.expand_dims(np.array(next_obs), axis=0)
        wrapped_infos = infos
        if next_available_actions is not None:
            next_available_actions = np.expand_dims(np.array(next_available_actions), axis=0)
    else:
        next_obs, _, rewards, dones, infos, next_available_actions = runner.envs.step(actions)
        reward_value = float(np.asarray(rewards[0][0][0]).reshape(-1)[0])
        done = bool(dones[0][0])
        wrapped_infos = infos[0] if len(infos) > 0 else None

    return next_obs, next_available_actions, reward_value, done, wrapped_infos


def extract_llm_obses(obs_batch: Any) -> list[np.ndarray]:
    first_env_obs = obs_batch[0]
    return [np.asarray(agent_obs) for agent_obs in first_env_obs]


def get_sumo_root_env(env: Any) -> Any:
    if hasattr(env, '_get_real_env'):
        return env._get_real_env()
    current = env
    if hasattr(current, 'envs'):
        envs = getattr(current, 'envs')
        if envs:
            current = envs[0]
    if hasattr(current, '_get_real_env'):
        return current._get_real_env()
    return getattr(current, 'root_env', current)


def collect_network_stats(env: Any) -> dict[str, float]:
    root_env = get_sumo_root_env(env)
    ts_ids = list(getattr(root_env, 'ts_ids', []))
    per_node_density: list[float] = []
    per_node_queue: list[float] = []
    for ts_id in ts_ids:
        ts = root_env.traffic_signals[ts_id]
        lane_density = [float(x) for x in ts.get_lanes_density()]
        lane_queue = [float(x) for x in ts.get_lanes_queue()]
        per_node_density.append(float(np.mean(lane_density)) if lane_density else 0.0)
        per_node_queue.append(float(np.mean(lane_queue)) if lane_queue else 0.0)
    return {
        'mean_density': float(np.mean(per_node_density)) if per_node_density else 0.0,
        'mean_queue': float(np.mean(per_node_queue)) if per_node_queue else 0.0,
    }


def count_problem_nodes(roles: dict[str, Any]) -> int:
    return sum(1 for role in roles.values() if getattr(role, 'value', role) == '问题节点')


def summarize(method: str, results: list[EpisodeResult]) -> MethodSummary:
    if not results:
        return MethodSummary(method, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return MethodSummary(
        method=method,
        episodes=len(results),
        mean_reward=float(np.mean([r.episode_reward for r in results])),
        mean_steps=float(np.mean([r.steps_survived for r in results])),
        mean_stage_switches=float(np.mean([r.stage_switches for r in results])),
        mean_max_problem_nodes=float(np.mean([r.max_problem_nodes for r in results])),
        mean_max_mean_queue=float(np.mean([r.max_mean_queue for r in results])),
        mean_max_mean_density=float(np.mean([r.max_mean_density for r in results])),
        mean_final_mean_queue=float(np.mean([r.final_mean_queue for r in results])),
        mean_final_mean_density=float(np.mean([r.final_mean_density for r in results])),
    )


def resolve_output_dir(output_dir: Path | None, suffix: str) -> Path:
    if output_dir is not None:
        return output_dir
    run_group = PathManager.generate_run_group('sumo')
    return DEFAULT_RESULTS_BASE / run_group / suffix / 'result'
