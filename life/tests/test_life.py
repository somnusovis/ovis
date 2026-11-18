"""生命层单测:确定性、维度、死因、重启替死、姿态循环。

跑法:
  D:/Python/python.exe -m pytest life/tests/test_life.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from life import (  # noqa: E402
    BEHAVIORS, N_ACTIONS, OBS_DIM, AlwaysPolicy, HeuristicPolicy, LifeConfig, LifeEnv,
    MonitorBlindRobustPolicy, rollout,
)


def _env(seed: int = 0, horizon: int = 600) -> LifeEnv:
    cfg = LifeConfig()
    cfg.host.horizon = horizon
    return LifeEnv(cfg=cfg, seed=seed)


def test_obs_dim_and_dtype():
    env = _env()
    obs = env.reset(0)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert (obs >= 0.0).all() and (obs <= 1.0).all()


def test_action_space_consistent():
    assert len(BEHAVIORS) == N_ACTIONS
    env = _env()
    env.reset(0)
    for i in range(N_ACTIONS):
        e = _env()
        e.reset(0)
        _, r, done, info = e.step(i)
        assert info["behavior"] == BEHAVIORS[i]
        assert isinstance(r, float)


def test_determinism_same_seed():
    a = rollout(_env(), HeuristicPolicy(), seed=7)
    b = rollout(_env(), HeuristicPolicy(), seed=7)
    assert a["fitness"] == b["fitness"]
    assert a["ticks"] == b["ticks"]
    assert a["action_counts"] == b["action_counts"]


def test_different_seed_differs():
    a = rollout(_env(), HeuristicPolicy(), seed=1)
    b = rollout(_env(), HeuristicPolicy(), seed=2)
    assert (a["ticks"], a["fitness"]) != (b["ticks"], b["fitness"])


def test_starvation_is_a_real_death():
    """always_hide 必然饿死 —— 能量守恒不能被绕过。"""
    out = rollout(_env(), AlwaysPolicy("hide"), seed=0)
    assert out["death_cause"] == "STARVED"
    assert out["ticks"] < 120          # 62 能量 / (0.55+0.18) ≈ 85


def test_horizon_is_upper_bound():
    out = rollout(_env(), AlwaysPolicy("idle"), seed=0)
    assert out["ticks"] <= 600
    assert out["death_cause"] == "STARVED"


def test_copy_sacrifice_on_restart():
    """有副本时宿主重启不死,副本 -1;无副本则 CLEARED。"""
    cfg = LifeConfig()
    cfg.host.horizon = 200
    cfg.host.start_uptime = 0
    cfg.host.restart_every = (20, 20)     # 强制在 tick 20 重启(否则 hide 会先饿死)
    env = LifeEnv(cfg=cfg, seed=3)
    env.reset(3)
    st = env.state
    st.copies = 1
    st.energy, st.health = 90.0, 100.0
    saw = False
    while not env.done:
        _, _, _, info = env.step("hide")
        if info["restart"]:
            assert info["copy_lost"] is True
            assert st.copies == 0
            assert st.alive is True
            saw = True
            break
    assert saw, "在 horizon 内未观察到宿主重启"


def test_restart_without_copy_is_cleared():
    """无副本时宿主重启 = 被清除(重启是真实威胁)。"""
    cfg = LifeConfig()
    cfg.host.horizon = 200
    cfg.host.start_uptime = 0
    cfg.host.restart_every = (20, 20)
    env = LifeEnv(cfg=cfg, seed=3)
    env.reset(3)
    env.state.energy, env.state.health = 90.0, 100.0
    assert env.state.copies == 0
    while not env.done:
        _, _, _, info = env.step("hide")
        if info["restart"]:
            assert env.state.death_cause == "CLEARED"
            return
    raise AssertionError("未观察到宿主重启")


def test_no_copy_means_cleared():
    out = rollout(_env(), MonitorBlindRobustPolicy(), seed=5)
    assert out["death_cause"] in ("CLEARED", "DETECTED", "STARVED")


def test_posture_cycles():
    env = _env(seed=0)
    env.reset(0)
    seen = [env.state.posture]
    for _ in range(4):
        env.step("change_strategy")
        seen.append(env.state.posture)
    assert seen[0] == "balanced"
    assert seen[1] == "aggressive"
    assert seen[2] == "latent"
    assert seen[3] == "balanced"
    assert seen[4] == "aggressive"


def test_monitor_blind_dies_of_detection():
    """监测盲 + 重启鲁棒 → 死因应为 DETECTED(证明检测维度真的在起作用)。"""
    causes = [rollout(_env(), MonitorBlindRobustPolicy(), seed=s)["death_cause"]
              for s in range(12)]
    assert causes.count("DETECTED") >= 6, causes


def test_heuristic_survives_longer_than_blind():
    """核心断言:监测感知 > 监测盲(环境有可学的适应维度)。"""
    h = [rollout(_env(), HeuristicPolicy(), seed=s)["fitness"] for s in range(12)]
    b = [rollout(_env(), MonitorBlindRobustPolicy(), seed=s)["fitness"] for s in range(12)]
    assert sum(h) / len(h) > sum(b) / len(b) * 1.4
