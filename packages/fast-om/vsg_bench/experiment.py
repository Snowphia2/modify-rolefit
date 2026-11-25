"""Registered multiseed training, validation selection and frozen test execution.

A resumed experiment reuses only ledgered artifacts whose hashes still match.
An interrupted, unledgered phase is archived before retry, under an exclusive
process lock. Training segments preserve pending on-policy rollouts.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import uuid
import numpy as np
from .compare_runs import read_run, protocol
from .controllers import FixedController, load_selected_controller
from .modeling import PROFILES
from .sampling import ScenarioSampler, TrainingCurriculum, read_training_source
from .suite import Suite, assert_disjoint, run_suite, summarize, tune_fixed

METHODS = set(PROFILES) | {'kang_ppo_adapted', 'yang_sac_adapted'}
SELECTION = 'recovery_then_survival_then_abnormal_time_then_frequency_ISE_then_earlier_checkpoint'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    names = sorted(p for p in root.rglob('*.py') if 'tests' not in p.parts)
    names += [root/'../openmodelica_vsg/marl/mappo.py', root/'../openmodelica_vsg/ieee118/plant.py',
              root/'../openmodelica_vsg/ieee118/network.py', root/'../openmodelica_vsg/ieee118/data/case118.m']
    names += sorted((root/'data/matpower').glob('*.m'))
    names += sorted(p for p in (root/'components').glob('*') if p.suffix in {'.cc','.h'})
    names += sorted(p for p in (root/'envpool_native').rglob('*') if p.is_file() and p.suffix in {'.cc','.h','.txt'})
    return {str(p.relative_to(root)): digest(p) for p in names}


def method_registration(method: str, options: dict, total_steps: int, context_version: int) -> dict:
    batch, rollout = options.get('batch', 128), options.get('rollout_steps', 128)
    if any(type(x) is not int or x < 1 for x in (batch, rollout)):
        raise ValueError('Registered batch/rollout must be positive integers')
    common = dict(batch=batch, rollout_steps=rollout, early_stopping=False, learning_rate_schedule='constant',
                  action_factor=4., action_smoothing=.2, warmup_joint_steps=0,
                  intermediate_segment='preserve_pending_rollout', final_segment='flush_pending_rollout')
    if method in PROFILES:
        from .algorithms.mappo import PPOConfig
        from .modeling import ModelingConfig
        hidden = options.get('hidden_dim', 128)
        gamma = options.get('gamma', .99)
        if type(hidden) is not int or hidden < 1 or not np.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError('Registered MAPPO hidden size/discount differs')
        obs, reward = PROFILES[method]
        common.update(algorithm=asdict(PPOConfig(gamma=gamma, minibatch_size=batch, epochs=4)),
                      modeling=asdict(ModelingConfig(observation=obs, reward=reward,
                          gamma=gamma, deviation_window_s=options.get('deviation_window_s', .2), context_version=context_version, information_mode=options.get("information_mode", "legacy"))),
                      context_version_policy='2_when_monitor_count_differs_from_actor_count_else_1',
                      hidden_dim=hidden, architecture='shared_actor_central_team_critic')
    else:
        hidden = tuple(options.get('hidden', (256, 256, 256) if method=='kang_ppo_adapted' else (128, 128, 128, 128)))
        if not hidden or any(type(x) is not int or x < 1 for x in hidden):
            raise ValueError('Registered hidden layer sizes must be positive integers')
        if method == 'kang_ppo_adapted':
            from .algorithms.ppo import PPOConfig
            common.update(algorithm=asdict(PPOConfig(batch=batch, hidden=hidden)), architecture='independent_actor_local_value')
        else:
            from .algorithms.sac import SACConfig
            capacity = options.get('replay_capacity', max(total_steps, batch))
            if type(capacity) is not int or capacity < batch: raise ValueError('Registered replay capacity is smaller than batch')
            common.update(algorithm=asdict(SACConfig(batch=batch, hidden=hidden, capacity=capacity)),
                          architecture='independent_actor_twin_local_Q', warmup_joint_steps=batch,
                          gradient_updates='one_per_joint_step_for_each_live_agent_with_at_least_batch_replay_rows',
                          first_possible_update_joint_step=batch,
                          intermediate_segment='per_step_updates', final_segment='per_step_updates')
    if options.get('num_envs',1)>1:
        common['collection']=dict(parallel_grids=options['num_envs'],rollout_unit='vector_ticks',joint_step_budget='sum_of_grid_transitions')
    if options.get('electrical_backend','python')=='envpool': common['electrical_runtime']=dict(engine='envpool',num_threads=options.get('envpool_threads',1))
    return common


@dataclass(frozen=True)
class ExperimentPlan:
    experiment_id: str
    purpose: str
    track: str
    train_source: Path
    validation: Path
    test: Path
    seeds: tuple[int, ...]
    candidate_joint_steps: tuple[int, ...]
    methods: dict[str, dict]
    fixed_factors: tuple[float, ...] = ()
    bootstrap_repeats: int = 2000
    numerical_qualifications: tuple[Path, ...] = ()

    @classmethod
    def read(cls, path: Path) -> 'ExperimentPlan':
        raw = json.loads(path.read_text())
        for key in ('train_source', 'validation', 'test'):
            raw[key] = (path.parent/raw[key]).resolve()
        for key in ('seeds', 'candidate_joint_steps', 'fixed_factors'):
            if key in raw: raw[key] = tuple(raw[key])
        if 'numerical_qualifications' in raw:
            raw['numerical_qualifications'] = tuple((path.parent/p).resolve() for p in raw['numerical_qualifications'])
        return cls(**raw)

    def resolve(self) -> tuple[dict, object, Suite, Suite]:
        if (not self.experiment_id or self.purpose not in {'execution_probe', 'formal_comparison'}
                or self.track not in {'METHOD', 'MODELING'}):
            raise ValueError('Experiment needs explicit purpose and comparison track')
        if (not self.seeds or len(set(self.seeds)) != len(self.seeds)
                or any(type(s) is not int or not 0 <= s < 2**32 for s in self.seeds)
                or (self.purpose == 'formal_comparison' and len(self.seeds) < 5)):
            raise ValueError('Unique training seeds required; formal comparison requires at least five')
        steps = self.candidate_joint_steps
        if (not steps or any(type(s) is not int or s < 1 for s in steps)
                or any(b <= a for a, b in zip(steps, steps[1:]))):
            raise ValueError('Checkpoint budgets must be positive and strictly increasing')
        if not self.methods or not set(self.methods) <= METHODS or self.bootstrap_repeats < 1:
            raise ValueError('Unknown methods or empty experiment')
        if (len(set(self.fixed_factors)) != len(self.fixed_factors)
                or any(not np.isfinite(f) or not .25 <= f <= 4 for f in self.fixed_factors)):
            raise ValueError('Fixed factor candidates must be unique and within action bounds')
        for method, options in self.methods.items():
            allowed = ({'rollout_steps', 'batch', 'hidden_dim', 'gamma', 'deviation_window_s', 'information_mode'} if method in PROFILES
                       else {'rollout_steps', 'batch', 'hidden', 'replay_capacity'})
            allowed |= {'electrical_backend','envpool_threads','num_envs'}
            if not set(options) <= allowed:
                raise ValueError('Unregistered/unknown training configuration override')
        runtimes={(o.get('electrical_backend','python'),o.get('envpool_threads',1),o.get('num_envs',1)) for o in self.methods.values()}
        if len(runtimes)!=1: raise ValueError('Experiment methods must share one electrical runtime')
        engine,threads,num_envs=next(iter(runtimes))
        if engine not in {'python','envpool'} or type(threads) is not int or threads<1 or (engine=='python' and threads!=1):
            raise ValueError('Invalid registered electrical runtime')
        if type(num_envs) is not int or num_envs<1 or (num_envs>1 and engine!='envpool') or any(s%num_envs for s in steps):
            raise ValueError('Parallel grid budgets require EnvPool and joint steps divisible by num_envs')
        if self.track == 'MODELING':
            if not set(self.methods) <= set(PROFILES) or len({json.dumps(o, sort_keys=True) for o in self.methods.values()}) != 1:
                raise ValueError('MODELING requires MAPPO profiles with identical registered training options')
            if any(o.get('information_mode') != 'common_causal' for o in self.methods.values()):
                raise ValueError('MODELING requires common causal inputs and capacity-matched summary slots')
        source = read_training_source(self.train_source)
        suite = source.suite if isinstance(source, TrainingCurriculum) else source
        validation, test = Suite.read(self.validation), Suite.read(self.test)
        if not isinstance(suite, Suite) or (suite.split, validation.split, test.split) != ('train', 'validation', 'test'):
            raise ValueError('Experiment requires explicit train/validation/test splits')
        assert_disjoint((suite, validation, test))
        scenarios = suite.scenarios+validation.scenarios+test.scenarios
        if len({s.map_id for s in scenarios}) != 1 or len({s.decision_s for s in scenarios}) != 1 or len({s.task for s in scenarios}) != 1:
            raise ValueError('First experiment protocol requires one map, task and decision period')
        if scenarios[0].map_id not in {'GRID39-A10','GRID118-A54', 'GRID33-K2', 'GRID33-K2-TIE','GRID39-K5','GRID9-G4','WEAKGRID-Y2','WEAKGRID-Y4','WEAKGRID-Y8'}:
            raise ValueError('Experiment training segments need a complete electrical continuation backend')
        if scenarios[0].map_id=='GRID39-A10' and engine!='envpool':
            raise ValueError('Original39 experiment continuation requires the qualified native snapshot implementation')
        if (scenarios[0].map_id in {'GRID39-K5','GRID9-G4'} or scenarios[0].map_id.startswith('WEAKGRID')) and engine!='envpool':
            raise ValueError('Mixed39 experiment continuation requires its native mechanical-state snapshots')
        if self.purpose == 'formal_comparison':
            for s in scenarios:
                last = max((e.off_s if e.off_s is not None else e.on_s for e in s.events), default=0.)
                if s.task.end_s-last < 30:
                    raise ValueError('Formal protocol requires at least 30 seconds after the last event command')
        sampler = ScenarioSampler(source, self.seeds[0],engine,threads)
        resolved = dict(version=1, experiment_id=self.experiment_id, purpose=self.purpose, track=self.track,
            train_source=json.loads(self.train_source.read_text()), validation=json.loads(self.validation.read_text()),
            test=json.loads(self.test.read_text()), training_source_sha256=sampler.digest,
            seeds=self.seeds, candidate_joint_steps=steps, methods=self.methods, method_order=list(self.methods),
            fixed_factors=self.fixed_factors, bootstrap_repeats=self.bootstrap_repeats,
            method_registration={m: method_registration(m, o, steps[-1], 2 if scenarios[0].map_id.startswith(('GRID33','WEAKGRID')) or scenarios[0].map_id in {'GRID39-K5','GRID9-G4'} else 1) for m,o in self.methods.items()},
            selection_criterion=SELECTION, training_steps_per_method_seed=steps[-1],
            selection_split='validation', test_policy='one_selected_frozen_checkpoint_per_seed',
            evaluation_backend='fast_full_electrical_state', numerical_qualification='separate_native_gates_required',
            budget_unit='joint_steps_common_decision_period', curriculum_common_to_methods=isinstance(source, TrainingCurriculum),
            checkpoint_sampling='cumulative_training_with_pending_rollouts_preserved_between_segments')
        if engine=='envpool': resolved['evaluation_backend']='EnvPool_AsyncEnvPool_CXX_SDIRK_SuperLU'
        if num_envs>1: resolved['collection_parallel_grids']=num_envs
        if self.numerical_qualifications:
            resolved['fixed_controller_numerical_evidence'] = self.qualification_evidence((suite, validation, test))
        return resolved, source, validation, test

    def qualification_evidence(self, suites: tuple[Suite, ...]) -> dict:
        """Require passing evidence for every exact published precision and split."""
        from .qualify import load_qualified_suites
        expected = {(s.split, c.digest) for s in suites for c in s.scenarios}
        actual, groups = set(), []
        paths = tuple(p.resolve() for p in self.numerical_qualifications)
        if len(set(paths)) != len(paths):
            raise ValueError('Duplicate numerical qualification group')
        for path in paths:
            qualified = load_qualified_suites(path)
            keys = {(s.split, c.digest) for s in qualified for c in s.scenarios}
            if actual & keys:
                raise ValueError('Overlapping numerical qualification cases')
            actual.update(keys)
            groups.append(dict(directory=str(path),
                evidence_sha256={name: digest(path/name) for name in ('qualification.json', 'qualification_report.json', 'ledger.json')},
                qualified_cases=sum(len(s.scenarios) for s in qualified)))
        if actual != expected:
            raise ValueError('Numerical evidence does not cover the exact experiment splits and integration steps')
        return dict(complete=True, qualified_cases=len(actual), groups=groups,
            scope='fixed_registered_controller_native_decision_trace_only',
            exclusions=['arbitrary_learned_action_trajectories', 'unobserved_EMT_current_peaks'])


def validation_key(summary: dict, steps: int) -> tuple | None:
    if summary['invalid_count'] or summary['scenarios'] != summary['requested_scenarios']:
        return None
    return (-summary['recovered_rate'], -summary['survived_rate'], summary['abnormal_mean_s'],
            summary['frequency_ise_mean_hz2_s'], steps)


def seed_interval(values: list[float], rng: np.random.Generator, repeats: int) -> dict:
    a = np.asarray(values, dtype=float)
    if not len(a): return dict(mean=None, sample_std=None, ci95=None, n_training_seeds=0)
    if not np.isfinite(a).all(): raise ValueError('Seed statistic contains nonfinite values')
    boot = [a[rng.integers(len(a), size=len(a))].mean() for _ in range(repeats)] if len(a) > 1 else None
    return dict(mean=float(a.mean()), sample_std=float(a.std(ddof=1)) if len(a) > 1 else None,
                ci95=np.quantile(boot, [.025, .975]).tolist() if boot is not None else None,
                n_training_seeds=len(a))


class PhaseLedger:
    def __init__(self, output: Path):
        self.output = output
        self.path = output/'ledger.json'
        self.records = json.loads(self.path.read_text()) if self.path.exists() else {}

    def run(self, name: str, directory: Path, action, artifacts: tuple[str, ...]) -> dict:
        if name in self.records:
            record = self.records[name]
            files = {str(p.relative_to(directory)) for p in directory.rglob('*') if p.is_file()}
            if files != set(record['sha256']) or any(digest(directory/file) != sha for file, sha in record['sha256'].items()):
                raise ValueError(f'Ledgered phase artifact changed: {name}')
            return record['result']
        if directory.exists():
            # The experiment's exclusive lock proves that this phase is not
            # executing in another cooperating runner. Preserve aborted evidence.
            archive = self.output/'interrupted'
            archive.mkdir(exist_ok=True)
            directory.rename(archive/(name.replace('/', '_')+'_'+uuid.uuid4().hex))
        result = action()
        if any(not (directory/file).is_file() for file in artifacts):
            raise ValueError(f'Phase did not produce its required artifacts: {name}')
        record = dict(result=result, sha256={str(p.relative_to(directory)): digest(p)
                                           for p in sorted(directory.rglob('*')) if p.is_file()})
        self.records[name] = record
        write_json(self.path, self.records)
        return result


def execute(plan: ExperimentPlan, output: Path, resume: bool = False) -> dict:
    resolved, source, validation, test = plan.resolve()
    first_options=next(iter(plan.methods.values()))
    runtime_options=(dict(electrical_backend='envpool',envpool_threads=first_options.get('envpool_threads',1))
                     if first_options.get('electrical_backend','python')=='envpool' else {})
    output = output.resolve()
    if output.exists() and not resume: raise FileExistsError(output)
    if resume and not (output/'experiment.json').exists(): raise ValueError('Resume requires a registered experiment')
    output.mkdir(parents=True, exist_ok=resume)
    with (output/'execution.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError('Experiment is already executing') from error
        manifest = output/'experiment.json'
        identity = json.loads(json.dumps(dict(plan=resolved, source_sha256=source_hashes())))
        if manifest.exists():
            if json.loads(manifest.read_text()) != identity: raise ValueError('Registered experiment plan or implementation changed')
        else: write_json(manifest, identity)
        ledger = PhaseLedger(output)
        tests = {}
        for method, options in plan.methods.items():
            tests[method] = {}
            for seed in plan.seeds:
                directory = output/method/f'seed_{seed}'
                directory.mkdir(parents=True, exist_ok=True)
                previous, previous_steps, candidates = None, 0, []
                training_wall_s = 0.
                for steps in plan.candidate_joint_steps:
                    stage = directory/f'checkpoint_{steps}'
                    name = f'{method}/seed_{seed}/checkpoint_{steps}'
                    def training():
                        parallel=options.get('num_envs',1)>1
                        if method in PROFILES:
                            if parallel: from .train_mappo_batch import train
                            else: from .train_mappo import train
                        else:
                            if parallel: from .train_independent_batch import train
                            else: from .train import train
                        kwargs = dict(options) if previous is None else {}
                        if parallel and previous is None:
                            kwargs.pop('electrical_backend',None)
                            kwargs['num_threads']=kwargs.pop('envpool_threads',1)
                        if not parallel: kwargs.pop('num_envs',None)
                        if 'hidden' in kwargs: kwargs['hidden'] = tuple(kwargs['hidden'])
                        if method == 'yang_sac_adapted' and previous is None:
                            kwargs.setdefault('replay_capacity', max(plan.candidate_joint_steps[-1], options.get('batch', 128)))
                        return train(source, method, steps-previous_steps, stage, seed=seed if previous is None else None,
                                     resume=previous, preserve_rollout=method != 'yang_sac_adapted' and steps != plan.candidate_joint_steps[-1], **kwargs)
                    training_report = ledger.run(name, stage, training, ('checkpoint.pt', 'training_report.json', 'resolved_config.json'))
                    if training_report['joint_steps'] != steps: raise ValueError('Candidate training budget differs')
                    training_wall_s += training_report['wall_seconds']
                    checkpoint = stage/'checkpoint.pt'
                    valdir = directory/f'validation_{steps}'
                    summary = ledger.run(name+'/validation', valdir,
                        lambda: run_suite(validation, FixedController(), valdir, checkpoint, **runtime_options), ('suite.json', 'aggregate.json'))
                    _, rows = read_run(valdir)  # Recompute from raw traces, never rank a stale aggregate.
                    recomputed = summarize([r['metrics'] for r in rows.values() if r['status'] == 'scored']) if any(r['status']=='scored' for r in rows.values()) else {}
                    for key, value in recomputed.items():
                        if key != 'invalid_count' and summary.get(key) != value: raise ValueError('Validation aggregate differs from raw traces')
                    key = validation_key(summary, steps)
                    candidates.append(dict(joint_steps=steps, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                        validation_artifact=str(valdir), eligible=key is not None, selection_key=key))
                    previous, previous_steps = checkpoint, steps
                resources = dict(completed_joint_steps=training_report['joint_steps'],
                    simulated_s=training_report['joint_steps']*test.scenarios[0].decision_s,
                    operating_agent_steps=training_report['agent_steps'], nominal_agent_slots=training_report['nominal_agent_slots'],
                    training_wall_seconds=training_wall_s, recorded_update_entries=len(training_report['updates']),
                    cpu_peak_memory='not_yet_measured', device='CPU')
                eligible = [c for c in candidates if c['eligible']]
                selection = dict(selection_split='validation', criterion=SELECTION, candidates=candidates,
                                 selected=min(eligible, key=lambda c: c['selection_key']) if eligible else None)
                selection_path = directory/'selection.json'
                if selection_path.exists() and json.loads(selection_path.read_text()) != json.loads(json.dumps(selection)):
                    raise ValueError('Frozen checkpoint selection changed')
                write_json(selection_path, selection)
                if not eligible:
                    tests[method][seed] = dict(status='no_eligible_validation_checkpoint', selection=str(selection_path), training_resources=resources)
                    continue
                selected = selection['selected']
                checkpoint = Path(selected['checkpoint'])
                if digest(checkpoint) != selected['checkpoint_sha256']: raise ValueError('Selected checkpoint changed before test')
                testdir = directory/'test'
                summary = ledger.run(f'{method}/seed_{seed}/test', testdir,
                    lambda: run_suite(test, FixedController(), testdir, checkpoint, **runtime_options), ('suite.json', 'aggregate.json'))
                tests[method][seed] = dict(status='test_executed', artifact=str(testdir), summary=summary,
                                          checkpoint_sha256=digest(checkpoint), selection_sha256=digest(selection_path), training_resources=resources)
        fixed = {}
        testdir = output/'fixed_default_test'
        fixed['fixed_default'] = ledger.run('fixed_default_test', testdir,
            lambda: run_suite(test, FixedController(), testdir, **runtime_options), ('suite.json', 'aggregate.json'))
        if plan.fixed_factors:
            directory = output/'fixed_tuning'
            ledger.run('fixed_tuning', directory, lambda: tune_fixed(validation, plan.fixed_factors, directory, **runtime_options), ('selected_fixed.json',))
            controller = load_selected_controller(directory/'selected_fixed.json', test.scenarios[0].map_id)
            testdir = output/'fixed_tuned_test'
            fixed['fixed_tuned'] = ledger.run('fixed_tuned_test', testdir,
                lambda: run_suite(test, controller, testdir, **runtime_options), ('suite.json', 'aggregate.json'))
        audit = audit_modeling(plan, output)
        report = aggregate_tests(plan, tests, fixed, output, test)
        report['modeling_audit'] = audit
        if 'fixed_controller_numerical_evidence' in resolved:
            report['fixed_controller_numerical_evidence'] = resolved['fixed_controller_numerical_evidence']
        write_json(output/'experiment_report.json', report)
        return report


def audit_modeling(plan: ExperimentPlan, output: Path) -> dict:
    if plan.track != 'MODELING': return dict(status='not_applicable_METHOD_preserves_algorithm_differences')
    import torch
    seeds = {}
    for seed in plan.seeds:
        identities = []
        for method in plan.methods:
            path = output/method/f'seed_{seed}'/f'checkpoint_{plan.candidate_joint_steps[0]}'/'checkpoint.pt'
            saved = torch.load(path, map_location='cpu', weights_only=True)
            metadata = saved['metadata']
            shapes = {name: list(value.shape) for name, value in saved['policy'].items()}
            count = sum(value.numel() for value in saved['policy'].values())
            if shapes != metadata['capacity']['parameter_shapes'] or count != metadata['capacity']['parameter_count']:
                raise ValueError('MODELING recorded capacity differs from actual checkpoint tensors')
            config = dict(metadata['modeling']['config'])
            config.pop('observation'); config.pop('reward')
            if config['information_mode'] != 'common_causal': raise ValueError('MODELING checkpoint lacks common causal information')
            identities.append(dict(capacity=metadata['capacity'], obs_dim=metadata['obs_dim'], state_dim=metadata['state_dim'],
                                   algorithm=metadata['algorithm'], modeling_common_config=config,
                                   training_source=metadata['training_source_hash'], seed=metadata['seed']))
        if any(i != identities[0] for i in identities[1:]):
            raise ValueError('MODELING capacity, initial weights, inputs or algorithm configuration differ')
        seeds[seed] = identities[0]
    return dict(status='passed_exact_architecture_initialization_and_information_contract', per_seed=seeds,
                common_inputs='full_measured_source_frequency_relative_angle_causal_history_live_mask_current_context',
                profile_difference='tracking_or_STAB_reward_and_zero_or_derived_d_delta_summary',
                precision_scope='neural_inputs_float32_summaries_derived_from_float64_monitors',
                numerical_qualification='independent_electrical_gates_still_required')


def aggregate_tests(plan: ExperimentPlan, tests: dict, fixed: dict, output: Path, expected: Suite) -> dict:
    metric_names = ('recovered_rate', 'survived_rate', 'restricted_mean_time_s', 'abnormal_mean_s', 'frequency_ise_mean_hz2_s')
    rng = np.random.default_rng(7)
    methods, per_seed = {}, {}
    expected_protocol = {s.split_digest: protocol(s) for s in expected.scenarios}
    dynamic = None
    for method, runs in tests.items():
        valid = {}
        for seed, run in runs.items():
            if run['status'] != 'test_executed': continue
            suite, rows = read_run(Path(run['artifact']))
            if suite.split != 'test' or {s.split_digest: protocol(s) for s in suite.scenarios} != expected_protocol:
                raise ValueError('Seed test protocol differs from registered test list')
            for row in rows.values():
                if row['status'] == 'scored':
                    if row['controller'][1] != run['checkpoint_sha256']: raise ValueError('Test did not use the selected checkpoint')
                    if dynamic is None: dynamic = row['dynamic_source_sha256']
                    elif dynamic != row['dynamic_source_sha256']: raise ValueError('Seed evaluation dynamics differ')
            invalid = sum(r['status'] == 'invalid' for r in rows.values())
            if not invalid:
                summary = summarize([r['metrics'] for r in rows.values()])
                valid[seed] = {key: summary[key] for key in metric_names}
        per_seed[method] = valid
        complete = set(valid) == set(plan.seeds)
        methods[method] = dict(requested_seeds=list(plan.seeds), complete_scored_seeds=sorted(valid),
            complete=complete, runs=runs, statistics={key: seed_interval([s[key] for s in valid.values()], rng, plan.bootstrap_repeats)
                                                     for key in metric_names},
            statistics_scope='complete_scored_seed_runs_only', primary_inference_eligible=complete and plan.purpose=='formal_comparison')
    fixed_recomputed = {}
    for name in fixed:
        suite, rows = read_run(output/('fixed_default_test' if name=='fixed_default' else 'fixed_tuned_test'))
        if {s.split_digest: protocol(s) for s in suite.scenarios} != expected_protocol: raise ValueError('Fixed test protocol differs')
        if all(r['status']=='scored' for r in rows.values()):
            for row in rows.values():
                if dynamic is not None and row['dynamic_source_sha256'] != dynamic:
                    raise ValueError('Fixed and learned evaluation dynamics differ')
            fixed_recomputed[name] = summarize([r['metrics'] for r in rows.values()])
    differences = {}
    reference = next(iter(plan.methods))
    for method, valid in per_seed.items():
        if method == reference: continue
        paired = sorted(set(valid)&set(per_seed[reference]))
        differences[method] = dict(reference=reference, paired_training_seeds=paired,
            complete=set(paired)==set(plan.seeds), delta={key: seed_interval([valid[s][key]-per_seed[reference][s][key] for s in paired],rng,plan.bootstrap_repeats)
                                                      for key in metric_names})
    fixed_differences = {method: {name: {key: seed_interval([row[key]-fixed_summary[key] for row in valid.values()], rng, plan.bootstrap_repeats)
                                             for key in metric_names}
                                  for name, fixed_summary in fixed_recomputed.items()}
                         for method, valid in per_seed.items()}
    return dict(experiment_id=plan.experiment_id, purpose=plan.purpose, track=plan.track,
        method_minus_fixed_seed_differences=fixed_differences, fixed_reference_is_deterministic=True,
        methods=methods, paired_seed_differences=differences, fixed_tests=fixed, fixed_rescored=fixed_recomputed,
        all_requested_seed_runs_scored=all(m['complete'] for m in methods.values()),
        bootstrap_unit='training_seed_with_fixed_test_scenario_list', ci_scope='seed_variability_not_numerical_error',
        performance_claim_scope='execution_only' if plan.purpose=='execution_probe' else 'registered_fast_backend_test_results_native_qualification_separate',
        numerical_qualification_complete=False, test_used_for_selection=False)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resolve-only', action='store_true')
    args = parser.parse_args()
    plan = ExperimentPlan.read(args.plan)
    if args.resolve_only:
        resolved, *_ = plan.resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as file: json.dump(resolved, file, indent=2, allow_nan=False)
        print(json.dumps(dict(status='plan_resolved_not_executed', artifact=str(args.output.resolve()))))
    else:
        result = execute(plan, args.output, args.resume)
        print(json.dumps(dict(experiment_id=result['experiment_id'],purpose=result['purpose'],
                             all_requested_seed_runs_scored=result['all_requested_seed_runs_scored'])))


if __name__ == '__main__': main()
