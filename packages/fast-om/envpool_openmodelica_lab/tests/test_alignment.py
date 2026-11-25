"""固定动作逐步对拍；测试参照独立运行，回合内不注入状态。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/envpool"), str(ROOT / "oracle")]
import envpool
from openmodelica_vsg.ieee118.env import FaultConfig as Config118
from openmodelica_vsg.ieee118.env import FaultEnv as Env118
from openmodelica_vsg.ieee118.plant import FaultPlant as Fault118
from openmodelica_vsg.marl.env import EnvConfig, VSGVectorEnv
from openmodelica_vsg.marl.fault_env import FaultConfig as Config39
from openmodelica_vsg.marl.fault_env import FaultEnv as Env39
from openmodelica_vsg.marl.fault_plant import FaultPlant as Fault39
from openmodelica_vsg.marl.plant import LinearPlant

# C++ 与 NumPy 的点积累加顺序及 SuperLU 版本不同，因此检查物理量误差，
# 同时逐步严格检查所有离散事件；阈值以物理单位表示，不根据结果扩大。
ATOL = {
    "frequency": 1e-8,
    "theta": 2e-7,
    "power": 0.5,
    "voltage": 0.002,
    "source_voltage": 0.002,
    "time": 1e-10,
    "x": 1e-4,
    "actual_open": 1e-10,
    "max_slip": 3e-7,
    "first_slip": 1e-10,
    "obs": 2e-5,
    "critic": 2e-5,
    "reward": 1e-7,
    "command": 1e-12,
    "M": 1e-12,
    "D": 1e-12,
    "gd": 2e-5,
    "metrics": 3e-5,
}
ERRORS = {}


def compare(name, actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    if np.iscomplexobj(expected):
        expected = np.stack([expected.real, expected.imag], axis=-1).reshape(actual.shape)
    difference = float(np.max(np.abs(actual - expected), initial=0))
    ERRORS[name] = max(ERRORS.get(name, 0), difference)
    np.testing.assert_allclose(
        actual, expected, rtol=2e-10, atol=ATOL.get(name, 1e-7), err_msg=name
    )


@pytest.fixture(autouse=True)
def single_blas():
    with threadpool_limits(1):
        yield


def reference(
    task,
    h=0.001,
    horizon=0.15,
    on=0.05,
    durations=(0, 0.03, 0.07),
    survival=False,
    method="harmonic_foh",
    warmup=0,
):
    if "118" in task:
        plant = Fault118(3, h=h, fault_on=on, fault_buses=(69, 89) if "Two" in task else (69,))
        env = Env118(plant, Config118(horizon_s=horizon, survival_only=survival))
        env.reset(durations=durations)
    elif "Fault" in task:
        plant = Fault39(
            3, h=h, fault_on=on, matrices_dir=ROOT / "oracle/openmodelica_vsg/build/marl_fault"
        )
        env = Env39(plant, Config39(horizon_s=horizon, survival_only=survival))
        env.reset(durations=durations)
    else:
        plant = LinearPlant(
            3,
            [3, 4, 5],
            h=h,
            method=method,
            warmup_seconds=warmup,
            matrices_dir=ROOT / "oracle/openmodelica_vsg/build/marl_linear",
            snapshot_dir=ROOT / "artifacts/snapshots",
        )
        env = VSGVectorEnv(plant, EnvConfig(horizon_s=horizon, integration_dt=h))
    return env


def check_physical(info, ref):
    for name, expected in ref.state.items():
        compare(name, info[name], expected)
    if ref.plant.x.size:
        x = ref.plant.x
        if np.iscomplexobj(x):
            x = np.stack([x.real, x.imag], axis=-1).reshape(len(x), -1)
        compare("x", info["x"], x)
    if hasattr(ref.plant, "actual_open"):
        compare("actual_open", info["actual_open"], ref.plant.actual_open)
        compare("max_slip", info["max_slip"], ref.plant.max_slip)
        compare("first_slip", info["first_slip"], ref.plant.first_slip)
        np.testing.assert_array_equal(info["mask"], ref.plant.mask)
    assert not info["solver_error"].any()


def run_alignment(
    task,
    h=0.001,
    horizon=0.15,
    on=0.05,
    durations=(0, 0.03, 0.07),
    survival=False,
    method="harmonic_foh",
    warmup=0,
):
    ref = reference(task, h, horizon, on, durations, survival, method, warmup)
    model = (
        ("load39_" + method + f"_h{h:g}.bin")
        if "Load" in task
        else f"fault39_h{h:g}.bin"
        if "39" in task
        else "fault118_69_89.bin"
        if "Two" in task
        else "fault118_69.bin"
    )
    cpp = envpool.make_gymnasium(
        task,
        num_envs=3,
        num_threads=2,
        h=h,
        horizon_s=horizon,
        fault_on=on,
        durations=list(durations),
        fractions=[3, 4, 5],
        survival_only=survival,
        model_file=str(ROOT / "artifacts" / model),
    )
    obs, info = cpp.reset()
    a, b = ref.reset()
    # reset 保留先前指定的故障时长。
    compare("obs", obs, a)
    compare("critic", info["critic"], b)
    check_physical(info, ref)
    rng = np.random.default_rng(123)
    finished = np.zeros(3, bool)
    for step in range(round(horizon / 0.01)):
        action = 0.25 * rng.uniform(-1, 1, (3, ref.plant.theta.shape[1], 2))
        if step % 7 == 0:
            action[:, 0] = [1.0, -1.0]
        if step % 11 == 0:
            action[:, -1] = [-1.0, 1.0]
        observed, reward, term, trunc, info = cpp.step(action)
        expected, state, r, t, tr, extra = ref.step(action)
        compare("obs", observed, expected)
        compare("critic", info["critic"], state)
        compare("reward", reward, r)
        np.testing.assert_array_equal(term, t)
        np.testing.assert_array_equal(trunc, tr)
        np.testing.assert_array_equal(info["invalid_transition"], extra["invalid_transition"])
        compare("command", info["command"], ref.commands if "Load" in task else ref.command)
        compare("M", info["M"], ref.M)
        compare("D", info["D"], ref.D)
        check_physical(info, ref)
        for ep in extra["episodes"]:
            i = ep["slot"]
            compare(
                "reward", info["episode_return"][i], ep.get("episode_return", ep.get("return_"))
            )
            if ep.get("metrics"):
                compare("metrics", info["metrics"][i], list(ep["metrics"].values()))
            reasons = {
                1: "nonfinite",
                2: "pole_slip",
                3: "frequency_limit",
                4: "sustained_oscillation_or_low_voltage",
                5: "time_limit",
                6: "survived",
                7: "success",
                8: "timeout_unsettled",
            }
            assert reasons[int(info["reason"][i])] == ep["reason"]
            if "success" in ep:
                assert info["success"][i] == ep["success"]
        done = t | tr
        finished |= done
        if done.any():
            ids = np.flatnonzero(done).astype(np.int32)
            observed, info = cpp.reset(ids)
            expected, state = ref.reset(ids)
            compare("obs", observed, expected[ids])
            compare("critic", info["critic"], state[ids])
    cpp.close()
    return finished


@pytest.mark.parametrize("task", ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"])
@pytest.mark.parametrize("h", [0.001, 0.0001])
@pytest.mark.parametrize("survival", [False, True])
def test_fault_alignment(task, h, survival):
    assert run_alignment(task, h=h, survival=survival).all()


@pytest.mark.parametrize("method", ["harmonic_foh", "foh", "tustin"])
@pytest.mark.parametrize("h", [0.001, 0.0001])
def test_load_alignment(method, h):
    assert run_alignment("VSG39Load-v0", h=h, method=method).all()


@pytest.mark.parametrize("task", ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"])
def test_parallel_reset_and_autoreset(task):
    n = 4
    kw = dict(num_envs=n, horizon_s=0.05, fault_on=0.02, durations=[0, 0.01, 0.02, 0.03], seed=23)
    serial = envpool.make_gymnasium(task, num_threads=1, **kw)
    parallel = envpool.make_gymnasium(task, num_threads=3, **kw)
    a, ai = serial.reset()
    b, bi = parallel.reset()
    np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(49)
    ng = a.shape[1]
    for step in range(18):
        action = rng.uniform(-1, 1, (n, ng, 2))
        x = serial.step(action)
        y = parallel.step(action)
        for i in range(4):
            np.testing.assert_array_equal(x[i], y[i])
        for key in x[4]:
            if isinstance(x[4][key], dict):
                for field in x[4][key]:
                    np.testing.assert_array_equal(x[4][key][field], y[4][key][field])
            else:
                np.testing.assert_array_equal(x[4][key], y[4][key])
        if step == 7:
            before = x[4]["time"].copy()
            ids = np.array([1], np.int32)
            x = serial.reset(ids)
            y = parallel.reset(ids)
            np.testing.assert_array_equal(x[0], y[0])
            assert x[1]["time"][0] == 0
            # 其他环境通过下一步时间核对，避免把单独重置误当作全体重置。
            x = serial.step(action)
            y = parallel.step(action)
            np.testing.assert_array_equal(x[0], y[0])
            assert x[4]["time"][0] >= before[0] or before[0] >= 0.05
    serial.close()
    parallel.close()


def test_registry_and_invalid_action():
    assert set(envpool.list_all_envs()) == {
        "VSG39Load-v0",
        "VSG39Fault-v0",
        "VSG118Fault-v0",
        "VSG118TwoFault-v0",
        "VSG39FMU-v0",
    }
    e = envpool.make_gymnasium("VSG39Fault-v0", num_envs=1, num_threads=1)
    obs, _ = e.reset()
    assert e.action_space.shape == (10, 2)
    assert obs.shape == (1, 10, 21)
    with pytest.raises(ValueError):
        e.step(np.full((1, 10, 2), np.nan))
    e.close()


def teardown_module():
    (ROOT / "reports/alignment_errors.json").write_text(json.dumps(ERRORS, indent=2) + "\n")


def test_load_native_warmup_and_fraction_reset():
    ref = reference("VSG39Load-v0", h=0.0001, horizon=0.15, warmup=20.0)
    cpp = envpool.make_gymnasium(
        "VSG39Load-v0", num_envs=3, num_threads=2, fractions=[3, 4, 5], horizon_s=0.15
    )
    obs, info = cpp.reset()
    expected, critic = ref.reset()
    compare("obs", obs, expected)
    compare("critic", info["critic"], critic)
    check_physical(info, ref)
    action = np.zeros((3, 10, 2))
    for _ in range(4):
        observed, reward, t, tr, info = cpp.step(action)
        expected, critic, r, et, etr, _ = ref.step(action)
        compare("obs", observed, expected)
        compare("reward", reward, r)
        check_physical(info, ref)
        np.testing.assert_array_equal(t, et)
        np.testing.assert_array_equal(tr, etr)
        ids = np.flatnonzero(et | etr).astype(np.int32)
        if len(ids):
            cpp.reset(ids)
            ref.reset(ids)
    # 改变负荷场景后，使用对应的 C++ 预热结果；不从 Python 注入状态。
    cpp._set_scenarios([0], [], [5.0])
    obs, info = cpp.reset(np.array([0], np.int32))
    ref.plant.fractions[0] = 5
    ref.fractions[0] = 5
    expected, critic = ref.reset([0])
    compare("obs", obs, expected[[0]])
    compare("critic", info["critic"], critic[[0]])
    compare("x", info["x"], ref.plant.x[[0]])
    cpp.close()


@pytest.mark.parametrize("task", ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"])
def test_non_grid_fault_duration(task):
    assert run_alignment(
        task, h=0.001, horizon=0.17, on=0.05, durations=(0, 0.03015, 0.070013), survival=True
    ).all()
