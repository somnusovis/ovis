"""控制器与演化引擎单测:参数往返、结构顺序、确定性、可评估性。

跑法:
  D:/Python/python.exe -m pytest life/tests/test_controller_evolution.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from life import (  # noqa: E402
    EvoConfig, LifeConfig, LifeEnv, make_controller, rollout,
)
from life.evolution import evaluate, evaluate_per_seed, run_cem, run_es  # noqa: E402

KINDS = ("linear", "mlp_s", "mlp_m", "mlp_l")


def _obs(seed: int = 0) -> np.ndarray:
    env = LifeEnv(cfg=LifeConfig(), seed=seed)
    return env.reset(seed)


def test_params_roundtrip_all_kinds():
    """set_params(get_params()) 必须逐位还原 —— 否则演化等于在别处搜索。"""
    for kind in KINDS:
        c = make_controller(kind, seed=1)
        theta = c.get_params()
        assert theta.shape == (c.n_params,)
        c.set_params(theta * 0.5)
        c.set_params(theta)
        assert np.allclose(c.get_params(), theta), kind


def test_logits_invariant_under_roundtrip():
    obs = _obs()
    for kind in KINDS:
        c = make_controller(kind, seed=2)
        before = c.logits(obs).copy()
        c.set_params(c.get_params())
        assert np.allclose(c.logits(obs), before), kind


def test_capacity_ordering():
    """参数量必须严格随结构增大 —— 容量曲线才有意义。"""
    ns = [make_controller(k, seed=0).n_params for k in KINDS]
    assert ns == sorted(ns) and len(set(ns)) == len(ns), ns
    assert ns[0] == 19 * 7 + 7          # linear = 140


def test_controller_deterministic_in_rollout():
    for kind in KINDS:
        a = rollout(LifeEnv(cfg=LifeConfig(), seed=0), make_controller(kind, seed=3), seed=5)
        b = rollout(LifeEnv(cfg=LifeConfig(), seed=0), make_controller(kind, seed=3), seed=5)
        assert a["fitness"] == b["fitness"], kind


def test_act_returns_valid_action():
    obs = _obs()
    for kind in KINDS:
        c = make_controller(kind, seed=4)
        a = c.act(obs, None)
        assert isinstance(a, int) and 0 <= a < 7, kind


def test_evaluate_is_finite():
    c = make_controller("linear", seed=0)
    f = evaluate(c.get_params(), c, [1, 2, 3], horizon=200)
    assert np.isfinite(f) and f >= 0.0


def test_es_runs_and_returns_result():
    """ES 小规模跑通,并给出有限结果(不检查变好 —— 2 代样本不足)。"""
    cfg = EvoConfig(algo="es", generations=2, pop=4, n_eval=2, n_eval_final=4,
                    horizon=200, seed=0)
    r = run_es("linear", cfg, log=lambda *_: None)
    assert r.n_params == 140
    assert len(r.curve) == 2
    assert np.isfinite(r.final_holdout)
    assert r.best_theta is not None and r.best_theta.shape == (140,)


def test_cem_runs_and_returns_result():
    cfg = EvoConfig(algo="cem", generations=3, pop=6, n_eval=3, n_eval_final=4,
                    horizon=200, seed=0)
    r = run_cem("linear", cfg, log=lambda *_: None)
    assert r.algo == "cem"
    assert len(r.curve) == 3
    assert np.isfinite(r.final_holdout) and np.isfinite(r.best_train)
    assert r.best_theta.shape == (140,)


def test_cem_sigma_shrinks_not_explodes():
    """σ 必须收缩(收敛),不能发散 —— 第一版 ES 就是发散锁死。"""
    cfg = EvoConfig(algo="cem", generations=6, pop=8, n_eval=3, n_eval_final=4,
                    horizon=200, sigma0=0.05, sigma_min=0.005, seed=0)
    r = run_cem("linear", cfg, log=lambda *_: None)
    s0 = r.curve[0]["sigma_mean"]
    s1 = r.curve[-1]["sigma_mean"]
    assert s1 <= s0, (s0, s1)
    assert s1 >= 0.005 - 1e-9


def test_evaluate_per_seed_matches_evaluate():
    c = make_controller("mlp_s", seed=0)
    seeds = [11, 12, 13]
    per = evaluate_per_seed(c.get_params(), c, seeds, horizon=150)
    assert per.shape == (3,)
    assert abs(float(per.mean()) - evaluate(c.get_params(), c, seeds, 150)) < 1e-9
