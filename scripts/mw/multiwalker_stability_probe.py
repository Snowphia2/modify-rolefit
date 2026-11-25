"""
================================================================================
  MultiWalker 物理稳定性 + 策略泛化探针
================================================================================
  目的: 不训练, 把 [随机动作] 与 [已训练策略] 部署到 n_walkers ∈ [3..20],
       同一回路对比, 同时回答两个问题:
         1) 物理引擎能不能扛住大 n (Box2D 求解负担 / package 长度)
         2) n=9 训出的共享 actor 能不能直接迁移到 n=10/12/15
            (StochasticPolicy 的 obs 维度 = 31, 与 n 无关 -> 跨 n 部署在结构上成立)

  实现要点 (Linus 风格):
    - 动作来源抽象成 callable: ActFn(obs:(31,)) -> (4,)
    - random / policy 走同一条 probe 主循环, 没有 if 分支
    - share_param=true 训练的 9 份 actor_agent*.pt 参数相同, 只 load 0 号
    - 视频生成走同一个 probe(), 通过可选的 video_path 渗透进去, 不重复主循环

  运行:
    uv run python scripts/mw/multiwalker_stability_probe.py
    uv run python scripts/mw/multiwalker_stability_probe.py --render-n 8
================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

# headless 服务器: 没显示器也要让 pygame.display.set_mode 工作; 必须在 import multiwalker 之前
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio.v2 as imageio  # noqa: E402

# 用 multiwalker_custom 而不是 multiwalker_stable: 后者不支持 terrain_config;
# custom 在 terrain_config=None 时走完全相同的随机 grass 地形 (见 _generate_terrain), 行为兼容.
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (  # noqa: E402
    FPS,
    MAX_AGENTS,
    MultiWalkerEnv,
)
from harl.models.policy_models.stochastic_policy import StochasticPolicy  # noqa: E402


# ==============================================================================
# 类型定义
# ==============================================================================
ActFn = Callable[[np.ndarray], np.ndarray]   # obs (31,) -> action (4,)


@dataclass
class ProbeResult:
    label: str                # "random" / "policy-n9" 等, 用于对照打印
    n: int
    steps_survived: int       # 直到任何 walker fallen / package 倾覆为止
    package_x_progress: float # package 在 x 方向相对起点的位移 (越大越好)
    avg_step_ms: float        # 单 (env_step / agent) 的平均墙钟耗时
    obs_dim_per_agent: int
    state_dim: int


# ==============================================================================
# 动作生成器工厂
# ==============================================================================
def make_random_act_fn(seed: int) -> ActFn:
    """每次调用都返回 [-1, 1]^4 的均匀采样, 用作 baseline"""
    rng = np.random.default_rng(seed)
    return lambda _obs: rng.uniform(-1.0, 1.0, size=4).astype(np.float32)


def make_policy_act_fn(model_dir: Path, device: torch.device = torch.device("cpu")) -> ActFn:
    """
    加载训练好的共享 actor (StochasticPolicy MLP).
    share_param=true 时 actor_agent0..N-1 参数完全一致, 取 0 号即可.
    """
    # ----- 1) 从 config.json 重建 model args -----
    with open(model_dir.parent / "config.json", "r") as f:
        config = json.load(f)
    model_args = config["algo_args"]["model"]
    # 这两个键不在 model 段, 在 algo 段, StochasticPolicy 需要
    model_args["use_policy_active_masks"] = config["algo_args"]["algo"][
        "use_policy_active_masks"
    ]

    # ----- 2) 构造空壳网络 (obs/act space 必须跟训练时一致) -----
    #         训练用 n_walkers=9, 但 obs 维度 31 与 n 无关, 这里随便建一个环境拿 space
    probe_env = MultiWalkerEnv(n_walkers=2)
    probe_env.reset()
    obs_space = probe_env.observation_space[0]
    act_space = probe_env.action_space[0]

    actor = StochasticPolicy(model_args, obs_space, act_space, device=device)
    actor.load_state_dict(torch.load(model_dir / "actor_agent0.pt", map_location=device))
    actor.eval()

    # ----- 3) 闭包封装 forward, 隐藏 rnn/mask 噪音 -----
    rnn_states = np.zeros((1, model_args["recurrent_n"], model_args["hidden_sizes"][-1]),
                          dtype=np.float32)
    masks = np.ones((1, 1), dtype=np.float32)

    @torch.no_grad()
    def act(obs: np.ndarray) -> np.ndarray:
        obs_b = obs[None, :].astype(np.float32)
        action, _, _ = actor(obs_b, rnn_states, masks, deterministic=True)
        return action.cpu().numpy().reshape(4)

    return act


# ==============================================================================
# 单次探测主循环 (random / policy / 录像 三态共用)
# ------------------------------------------------------------------------------
# video_path=None 时 record_frame 是 no-op, 主循环零分支;
# 给了路径就构造 imageio writer, 每步把 rgb_array 帧追加进 mp4 流, 不缓存全帧.
# ==============================================================================
def probe(label: str, n: int, act_fn: ActFn,
          max_steps: int = 200, seed: int = 42,
          video_path: Path | None = None,
          terrain_config: list[dict] | None = None,
          terrain_length: int | None = None,
          stop_on_any_fall: bool = True,
          remove_on_fall: bool = True) -> ProbeResult:
    # 默认 stop_on_any_fall=True 保留"首次摔倒时间"作为稳定性指标 (表格用);
    # 录像时传 False 看完整过程, 配合 remove_on_fall=False 让残骸留在场上.
    env_kwargs = dict(
        n_walkers=n,
        terminate_on_fall=False,
        remove_on_fall=remove_on_fall,
        max_cycles=max_steps,
        render_mode=("rgb_array" if video_path is not None else None),
        terrain_config=terrain_config,
    )
    if terrain_length is not None:
        env_kwargs["terrain_length"] = terrain_length
    env = MultiWalkerEnv(**env_kwargs)
    env._seed(seed)
    env.reset()
    pkg_x_start = float(env.package.position.x)

    # ----- 录像 hook: 启用 / 关闭只在 setup 决定一次, 主循环不知道 -----
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(video_path), fps=FPS, codec="libx264", quality=8)
        def record_frame() -> None:
            frame = env.render()
            if frame is not None:
                writer.append_data(frame)
    else:
        writer = None
        def record_frame() -> None: pass

    t_solver = 0.0
    survived = 0
    try:
        for step in range(max_steps):
            # 给每个 agent 喂动作; 最后一个 is_last=True 才推进 Box2D
            for i in range(n):
                obs_i = env.observe(i)
                act_i = act_fn(obs_i)
                t0 = time.perf_counter()
                env.step(act_i, agent_id=i, is_last=(i == n - 1))
                t_solver += time.perf_counter() - t0
            # === [TEMP] step 300~349 期间, 给 walker 0/1/6/7 水平速度每步 +0.1; 删除整段即恢复 ===
            if False:  # 250 <= step + 1 < 330  
                print(f"step {step + 1} add velocity")
                for wid in (6, 7):
                    env.walkers[wid].hull.linearVelocity.x += 0.1
                for wid in (0, 1):
                    env.walkers[wid].hull.linearVelocity.x += 0.05
            # =================================================================================
            record_frame()
            survived = step + 1
            # env 真正的"完蛋"是 game_over (package 落地或越界);
            # last_dones 在单 walker 摔倒时也会 True (multiwalker_custom.py:671 无条件), 与 terminate_on_fall 无关.
            # stop_on_any_fall=True (表格语义): 记录"首次摔倒"时间;
            # stop_on_any_fall=False (录像语义): 撑到 package 真落地为止.
            if env.game_over or (stop_on_any_fall and any(env.last_dones)):
                break
    finally:
        if writer is not None:
            writer.close()

    return ProbeResult(
        label=label,
        n=n,
        steps_survived=survived,
        package_x_progress=float(env.package.position.x) - pkg_x_start,
        avg_step_ms=1000.0 * t_solver / max(1, survived * n),
        obs_dim_per_agent=int(env.observation_space[0].shape[0]),
        state_dim=int(env.state_space.shape[0]),
    )


# ==============================================================================
# 入口
# ==============================================================================
#   注: 必须选 baseline_compatible_obs=true 训练的 checkpoint, 这样 obs 维度恒为 31,
#       与 n_walkers 无关, 才能把训练时 n=9 的共享 actor 部署到 n=10/12/15.
#       curriculum 系列虽然名字带 variable_n, 但用的是 transient 扩展观测 (35+n), n 一变就 shape 不匹配.
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO_ROOT / "mmarl_models/mw_mappo_0119_scale_n9_baseline/models"
VIDEO_DIR = REPO_ROOT / "outputs-2609/mw_videos"
N_GRID = [3, 5, 8, 10, 12, 15, 20]
SEED = 42


# ------------------------------------------------------------------------------
# 上坡地形构造: [平地 slope_start → 上坡 slope_length @ slope_angle° → 平地补尾]
# 总长固定到 max(default_total, slope_start+slope_length+trailing_min), 防止 walker 走出边缘
# ------------------------------------------------------------------------------
def build_slope_terrain(slope_start: int, slope_length: int, slope_angle: float,
                        default_total: int = 600, trailing_min: int = 100
                        ) -> tuple[list[dict], int]:
    total = max(default_total, slope_start + slope_length + trailing_min)
    config = [
        {"type": "flat", "length": slope_start},
        {"type": "up",   "length": slope_length, "angle": slope_angle},
        {"type": "flat", "length": total - slope_start - slope_length},
    ]
    return config, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-n", type=int, default=None,
                        help="对指定 n 用 policy 额外跑一回合并存 mp4 视频; 不传则只出表格")
    parser.add_argument("--render-steps", type=int, default=500,
                        help="录像回合的最大步数 (默认 500, 表格回合仍是 200)")
    parser.add_argument("--slope-start", type=int, default=None,
                        help="上坡前平地长度 (terrain steps, 用户口中的'时间'). 三个 slope 参数必须同时给")
    parser.add_argument("--slope-length", type=int, default=None,
                        help="上坡段长度 (terrain steps)")
    parser.add_argument("--slope-angle", type=float, default=None,
                        help="上坡角度 (度)")
    args = parser.parse_args()

    # 三个 slope 参数同时给齐才生效
    slope_params = (args.slope_start, args.slope_length, args.slope_angle)
    has_slope = all(p is not None for p in slope_params)
    if any(p is not None for p in slope_params) and not has_slope:
        parser.error("--slope-start/--slope-length/--slope-angle 必须同时提供")

    print(f"MAX_AGENTS (硬上限) = {MAX_AGENTS}")
    print(f"checkpoint        = {CHECKPOINT_DIR}")
    print()

    # 两个动作生成器: 随机基线 + 加载好的策略
    random_fn = make_random_act_fn(seed=SEED)
    policy_fn = make_policy_act_fn(CHECKPOINT_DIR)

    print(f"{'label':>11} | {'n':>3} | {'survived':>9} | {'pkg_dx':>8} | "
          f"{'step_ms':>8} | {'state':>5}")
    print("-" * 64)
    for n in N_GRID:
        for label, fn in [("random", random_fn), ("policy-n9", policy_fn)]:
            r = probe(label, n, fn, max_steps=200, seed=SEED)
            print(f"{r.label:>11} | {r.n:>3} | {r.steps_survived:>9} | "
                  f"{r.package_x_progress:>+8.2f} | {r.avg_step_ms:>8.3f} | "
                  f"{r.state_dim:>5}")
        print("-" * 64)

    # ----- 可选: 录一段 policy 视频 (可叠加上坡地形) -----
    if args.render_n is not None:
        # 文件名带上 slope tag, 同一 n 跑多个角度时不互相覆盖
        slope_tag = (f"_slope{args.slope_angle:.0f}deg"
                     f"@{args.slope_start}+{args.slope_length}" if has_slope else "")
        video_path = VIDEO_DIR / f"mw_n{args.render_n}_policy_seed{SEED}{slope_tag}.mp4"

        terrain_config, terrain_length = (None, None)
        if has_slope:
            terrain_config, terrain_length = build_slope_terrain(
                args.slope_start, args.slope_length, args.slope_angle
            )
            print(f"\n[render] slope = flat({args.slope_start}) "
                  f"→ up({args.slope_length} @ {args.slope_angle}°) "
                  f"→ flat({terrain_length - args.slope_start - args.slope_length})")

        print(f"[render] n={args.render_n}, max_steps={args.render_steps}, out={video_path}")
        r = probe("policy-n9", args.render_n, policy_fn,
                  max_steps=args.render_steps, seed=SEED, video_path=video_path,
                  terrain_config=terrain_config, terrain_length=terrain_length,
                  stop_on_any_fall=False, remove_on_fall=False)
        print(f"[render] done: survived={r.steps_survived} 步 "
              f"({r.steps_survived / FPS:.2f}s @ {FPS}fps), pkg_dx={r.package_x_progress:+.2f}")


if __name__ == "__main__":
    main()
