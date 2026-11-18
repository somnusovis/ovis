"""神经控制器(模块 3)—— 参数化、可演化。

设计要点:
  - 控制器只吃**观测向量**,输出 7 个行为的 logits。
  - 参数以**一维向量**暴露(`get_params` / `set_params`),这样演化引擎(模块 5)
    可以完全不关心网络结构 —— 换结构不用改演化代码。
  - 支持 Markovian(线性/MLP:只看当前观测)与 temporal(未来:看观测历史序列)。

为什么先做线性 / MLP 而不是直接上 10M:
  要回答的问题是"10M 小模型有没有必要"。如果 MLP 就能逼近脚本上界,
  那 10M 的必要性就被证伪了 —— 这个否定结论比"我们训了个大模型"更有价值。
  另外 ES 直接演化 10M 参数在 CPU 上不可行(见 evolution.py 注释),
  所以容量曲线要从小的往上爬,爬到哪一层收益消失,结论就出在哪一层。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from life.env import LifeEnv


class BaseController:
    """控制器接口。`act(obs, env)` 与 `LifeEnv` 的 rollout 协议对齐。"""

    name: str = "base"
    n_params: int = 0
    uses_history: bool = False

    def get_params(self) -> np.ndarray:
        raise NotImplementedError

    def set_params(self, theta: np.ndarray) -> None:
        raise NotImplementedError

    def logits(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def act(self, obs: np.ndarray, env: LifeEnv) -> int:
        return int(np.argmax(self.logits(obs)))

    def reset(self) -> None:      # 有历史缓冲的控制器覆写
        return None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "n_params": self.n_params,
                "uses_history": self.uses_history}


# --------------------------------------------------------------------------
@dataclass
class LinearController(BaseController):
    """线性策略:logits = W·obs + b。参数量 = 7×19 + 7 = 140。"""

    obs_dim: int = 19
    n_actions: int = 7
    seed: int = 0
    W: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)
    name: str = "linear"
    n_params: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        # 小随机初始化:全零会让 argmax 恒取 action 0(退化成"永远 idle"),
        # 且对称起点对 ES 不利。尺度取 0.1,与 Xavier 同量级。
        rng = np.random.default_rng(self.seed)
        self.W = rng.standard_normal((self.n_actions, self.obs_dim)) * 0.1
        self.b = np.zeros(self.n_actions, dtype=np.float64)
        self.n_params = self.n_actions * self.obs_dim + self.n_actions

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b])

    def set_params(self, theta: np.ndarray) -> None:
        k = self.n_actions * self.obs_dim
        self.W = theta[:k].reshape(self.n_actions, self.obs_dim)
        self.b = theta[k:k + self.n_actions]

    def logits(self, obs: np.ndarray) -> np.ndarray:
        return self.W @ obs.astype(np.float64) + self.b


# --------------------------------------------------------------------------
@dataclass
class MLPController(BaseController):
    """小 MLP:tanh 隐层堆叠。参数量随 hidden/layers 增长。"""

    obs_dim: int = 19
    n_actions: int = 7
    hidden: int = 64
    layers: int = 2
    seed: int = 0
    name: str = "mlp"
    n_params: int = field(init=False, default=0)
    _shapes: list[tuple[int, int]] = field(init=False, default_factory=list)
    _W: list[np.ndarray] = field(init=False, default_factory=list)
    _b: list[np.ndarray] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        dims = [self.obs_dim] + [self.hidden] * self.layers + [self.n_actions]
        self._shapes = [(dims[i + 1], dims[i]) for i in range(len(dims) - 1)]
        self._W, self._b = [], []
        total = 0
        for out_d, in_d in self._shapes:
            # Xavier 初始化:演化算法从随机起点出发,起点尺度很重要
            scale = np.sqrt(2.0 / (in_d + out_d))
            self._W.append(rng.standard_normal((out_d, in_d)) * scale)
            self._b.append(np.zeros(out_d))
            total += out_d * in_d + out_d
        self.n_params = total
        self.name = f"mlp(h{self.hidden}×{self.layers})"

    def get_params(self) -> np.ndarray:
        return np.concatenate([a.ravel() for a in self._W]
                              + [a.ravel() for a in self._b])

    def set_params(self, theta: np.ndarray) -> None:
        i = 0
        for j, (out_d, in_d) in enumerate(self._shapes):
            k = out_d * in_d
            self._W[j] = theta[i:i + k].reshape(out_d, in_d)
            i += k
        for j, (out_d, _) in enumerate(self._shapes):
            self._b[j] = theta[i:i + out_d]
            i += out_d

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float64)
        for j in range(len(self._W)):
            x = self._W[j] @ x + self._b[j]
            if j < len(self._W) - 1:
                x = np.tanh(x)
        return x


def make_controller(kind: str, obs_dim: int = 19, n_actions: int = 7,
                    seed: int = 0) -> BaseController:
    """工厂:按名字建控制器(演化引擎只依赖这个接口)。"""
    kind = kind.lower()
    if kind == "linear":
        return LinearController(obs_dim=obs_dim, n_actions=n_actions, seed=seed)
    if kind in ("mlp", "mlp_s"):
        return MLPController(obs_dim=obs_dim, n_actions=n_actions, hidden=32,
                             layers=2, seed=seed)
    if kind == "mlp_m":
        return MLPController(obs_dim=obs_dim, n_actions=n_actions, hidden=64,
                             layers=2, seed=seed)
    if kind == "mlp_l":
        return MLPController(obs_dim=obs_dim, n_actions=n_actions, hidden=128,
                             layers=3, seed=seed)
    raise ValueError(f"未知控制器: {kind}")
