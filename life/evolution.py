"""演化引擎(模块 5)—— population → 模拟 → 评分 → 选择 → 变异 → 下一代。

按用户裁定:**不做实时梯度训练**,做**自然选择**。

两种算法,默认 CEM:

**CEM(交叉熵法,默认)** —— 采样 → 取精英 → 用精英重估高斯(μ, σ)。
  对噪声目标比固定步长的 ES 稳健得多:精英选择本身就是秩运算,不依赖梯度幅值,
  而且 σ 会自适应收缩。第一版用 ES 时 `linear` 在 gen15 崩到 55.69 并锁死
  (logits 饱和 → 策略退化成常量动作),`mlp_m` 全程锁在 141.93(always_idle),
  根因是**评估信噪比太低**:单 episode fitness std≈140,n_eval=10 → SE≈44,
  排名基本是噪声 → ES 的梯度估计退化为随机游走。

**配对基线(paired baseline,默认开)** —— 同代内先评估当前 μ,每个候选的得分
  用 `f_cand(s) − f_mu(s)` 对 seed 取平均,而不是绝对 fitness。
  因为同一 seed 给出**同一份 regime 调度**,环境噪声在两个策略间高度相关,
  相减后被大量抵消。这是本引擎里最关键的方差削减手段。

**ES(对偶采样,保留作对照)** —— 见 `run_es`。

**为什么不用它直接演化 10M 参数:**
  ES/CEM 的样本复杂度随参数量增长。10M 参数 × 每代几百 episode,在 CPU 上不可行
  (每 episode 是 ~600 tick 的 Python 循环)。所以本引擎用于**容量曲线的小端**
  (线性 140 / MLP 1.9k / 5.9k / 36k),先回答"容量到底有没有用",
  再决定要不要给大模型单独上梯度训练。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from life.config import LifeConfig
from life.controller import BaseController, make_controller
from life.env import LifeEnv, rollout


def evaluate_per_seed(theta: np.ndarray, ctrl: BaseController, seeds: list[int],
                      horizon: int = 600) -> np.ndarray:
    """返回**逐 seed** 的 fitness 向量 —— 配对基线需要它,不能只返回均值。

    **固定 seeds**:同代内所有候选跑同一批 episode。否则遗传漂变会被
    episode 难度波动淹没。
    """
    ctrl.set_params(theta)
    out = np.empty(len(seeds), dtype=np.float64)
    for i, s in enumerate(seeds):
        cfg = LifeConfig()
        cfg.host.horizon = horizon
        env = LifeEnv(cfg=cfg, seed=s)
        out[i] = rollout(env, ctrl, seed=s)["fitness"]
    return out


def evaluate(theta: np.ndarray, ctrl: BaseController, seeds: list[int],
             horizon: int = 600) -> float:
    """平均 fitness(对外报告口径)。"""
    return float(np.mean(evaluate_per_seed(theta, ctrl, seeds, horizon)))


@dataclass
class EvoConfig:
    algo: str = "cem"            # cem | es
    generations: int = 50
    pop: int = 24                # 每代候选数(ES 要求偶数)
    elite_frac: float = 0.25     # CEM 精英比例
    sigma0: float = 0.05         # 初始扰动标准差
    sigma_min: float = 0.005     # σ 下限(防止过早冻结)
    alpha: float = 0.02          # ES 学习率
    n_eval: int = 24             # 每代评估 episode 数(固定 seed 集)
    n_eval_final: int = 40       # 结束时留出评估 episode 数
    horizon: int = 600
    seed: int = 0
    eval_seed_base: int = 10000
    holdout_seed_base: int = 500000   # 与训练 seed 段不重叠
    paired_baseline: bool = True


# 兼容旧名
ESConfig = EvoConfig


@dataclass
class EvoResult:
    kind: str
    algo: str
    n_params: int
    curve: list[dict[str, Any]] = field(default_factory=list)
    best_theta: np.ndarray | None = None
    best_train: float = -1e18
    final_holdout: float = 0.0
    final_train: float = 0.0
    elapsed_s: float = 0.0


def run_cem(kind: str, cfg: EvoConfig, log: Callable[[str], None] = print) -> EvoResult:
    """CEM:精英选择 + 高斯重估 + 配对基线。"""
    rng = np.random.default_rng(cfg.seed)
    ctrl = make_controller(kind, seed=cfg.seed)
    mu = ctrl.get_params().copy()
    d = ctrl.n_params
    sigma = np.full(d, cfg.sigma0, dtype=np.float64)
    n_elite = max(2, int(round(cfg.pop * cfg.elite_frac)))

    train_seeds = [cfg.eval_seed_base + i for i in range(cfg.n_eval)]
    res = EvoResult(kind=ctrl.name, algo="cem", n_params=d)
    t0 = time.time()

    for gen in range(cfg.generations):
        base = (evaluate_per_seed(mu, ctrl, train_seeds, cfg.horizon)
                if cfg.paired_baseline else None)
        cands = mu[None, :] + sigma[None, :] * rng.standard_normal((cfg.pop, d))
        abs_scores, pair_scores = [], []
        for i in range(cfg.pop):
            f = evaluate_per_seed(cands[i], ctrl, train_seeds, cfg.horizon)
            abs_scores.append(float(np.mean(f)))
            pair_scores.append(float(np.mean(f - base)) if base is not None else 0.0)
        abs_scores = np.array(abs_scores)
        sel = np.array(pair_scores) if cfg.paired_baseline else abs_scores

        elite = np.argsort(-sel)[:n_elite]
        mu = cands[elite].mean(axis=0)
        sigma = np.maximum(cands[elite].std(axis=0), cfg.sigma_min)

        best_abs = float(np.max(abs_scores))
        if best_abs > res.best_train:
            res.best_train = best_abs
            res.best_theta = cands[int(np.argmax(abs_scores))].copy()
        res.curve.append({"gen": gen, "mean_abs": round(float(abs_scores.mean()), 2),
                          "max_abs": round(best_abs, 2),
                          "best_pair": round(float(np.max(pair_scores)), 2),
                          "sigma_mean": round(float(sigma.mean()), 5),
                          "elite": n_elite})
        if gen % 5 == 0 or gen == cfg.generations - 1:
            log(f"    gen {gen:>3} mean_abs={abs_scores.mean():8.2f} "
                f"max_abs={best_abs:8.2f} best_pair={np.max(pair_scores):+8.2f} "
                f"σ={sigma.mean():.4f}")

    holdout = [cfg.holdout_seed_base + i for i in range(cfg.n_eval_final)]
    res.final_holdout = evaluate(res.best_theta, ctrl, holdout, cfg.horizon)
    res.final_train = evaluate(res.best_theta, ctrl, train_seeds, cfg.horizon)
    res.elapsed_s = round(time.time() - t0, 1)
    return res


def run_es(kind: str, cfg: EvoConfig, log: Callable[[str], None] = print) -> EvoResult:
    """对偶采样 ES(保留作对照;对本问题噪声敏感,见模块 docstring)。"""
    rng = np.random.default_rng(cfg.seed)
    ctrl = make_controller(kind, seed=cfg.seed)
    theta = ctrl.get_params().copy()
    assert cfg.pop % 2 == 0, "ES 的 pop 必须为偶数(对偶采样)"

    train_seeds = [cfg.eval_seed_base + i for i in range(cfg.n_eval)]
    half = cfg.pop // 2
    res = EvoResult(kind=ctrl.name, algo="es", n_params=ctrl.n_params)
    t0 = time.time()

    for gen in range(cfg.generations):
        eps = rng.standard_normal((half, ctrl.n_params))
        fits: list[float] = []
        for i in range(half):
            fits.append(evaluate(theta + cfg.sigma0 * eps[i], ctrl, train_seeds, cfg.horizon))
            fits.append(evaluate(theta - cfg.sigma0 * eps[i], ctrl, train_seeds, cfg.horizon))
        order = np.argsort(np.argsort(np.array(fits)))
        shaped = order / (len(fits) - 1) - 0.5
        grad = np.zeros_like(theta)
        for i in range(half):
            grad += shaped[2 * i] * eps[i]
            grad += shaped[2 * i + 1] * (-eps[i])
        theta = theta + cfg.alpha / (cfg.pop * cfg.sigma0) * grad

        mean_fit = float(np.mean(fits))
        res.curve.append({"gen": gen, "mean": round(mean_fit, 2),
                          "max": round(float(np.max(fits)), 2)})
        if mean_fit > res.best_train:
            res.best_train = mean_fit
            res.best_theta = theta.copy()
        if gen % 5 == 0 or gen == cfg.generations - 1:
            log(f"    gen {gen:>3} mean={mean_fit:8.2f} max={np.max(fits):8.2f}")

    holdout = [cfg.holdout_seed_base + i for i in range(cfg.n_eval_final)]
    res.final_holdout = evaluate(res.best_theta, ctrl, holdout, cfg.horizon)
    res.final_train = evaluate(res.best_theta, ctrl, train_seeds, cfg.horizon)
    res.elapsed_s = round(time.time() - t0, 1)
    return res


def run_evolution(kind: str, cfg: EvoConfig,
                  log: Callable[[str], None] = print) -> EvoResult:
    """按 `cfg.algo` 分发。"""
    return run_cem(kind, cfg, log) if cfg.algo == "cem" else run_es(kind, cfg, log)


def save_results(results: list[EvoResult], path: str | Path,
                 extra: dict[str, Any] | None = None) -> None:
    payload = {
        "extra": extra or {},
        "results": [
            {"kind": r.kind, "algo": r.algo, "n_params": r.n_params, "curve": r.curve,
             "best_train": round(r.best_train, 2),
             "final_train": round(r.final_train, 2),
             "final_holdout": round(r.final_holdout, 2),
             "elapsed_s": r.elapsed_s}
            for r in results
        ],
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                          encoding="utf-8")
