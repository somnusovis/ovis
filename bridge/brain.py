"""Phase 4-A：把 LDM 的 `DecisionModel` 适配成 bridge 的 `Policy`。

**这一层就是"唯一适配层"该做的事。**

```
bridge/loop.py      Policy = Callable[[dict[str, Any]], dict[str, Any]]   ← 收 context，回**原始 dict**
ldm/.../model_interface.py
                    DecisionModel.decide(context) -> Decision            ← 收 context，回 **Decision 对象**
```

两边协议只差这一层薄适配（Phase 4 Step 1 侦察结论）。

## Policy 返回值的**精确契约**（照 `bridge/loop.py::_step_organism` 抄，别猜）

| 键 | 用途 | 本适配器怎么给 |
|---|---|---|
| `action_type` | 进 `Decision`，默认 `"tool_call"` | 原样透传 |
| `tool_id` | 进 `Validator` / `Executor` | 原样透传，**并做 organism 动作集白名单校验** |
| `target_id` | 进 `Validator` | 原样透传 |
| `posture` | 进 `Decision.posture`（裁定 B：状态转移，不是工具） | `self.posture`（固定姿态）优先，否则用模型给的 |
| `brain_cost` | §3 C5「计算也有代谢成本」 | `self.brain_cost`，**默认 0.0** |
| `reason` | 仅 `finish/invalid` 用 | 原样透传 |
| `arguments` | ⚠️ **`_step_organism` 会丢弃并重建**（`act.instantiate_arguments`） | 不产出 |

**`brain_cost` 默认 0.0 是刻意的**：规则策略也报 0.0，而这个项目里没有任何
"LDM 推理成本"的实测标定 —— **不在这里编一个数**。要启用就先做标定实验。

## posture（裁定 B / 裁定 1）

⚠️ **这不是"冻结 posture"。** posture 机制**保留并继续参与生物状态** ——
`Decision` 携带它、`commit_posture` 在动作成功后提交它、四路调制通道仍在代码里。
**只是 Phase 4-A 暂不把 posture 作为主要监督学习目标**，因为现有信号不干净：

```
activity     ✅ 活
stress       ✅ 活
suspicion    ⚠️ 单向归零
energy gain  ❌ 被 C5 的 EAT 口径绕过
fitness      ❌ 尚未接入主循环
```

正确说法：**「posture 机制保留并继续参与生物状态，但 Phase 4-A 暂不把 posture 作为
主要监督学习目标」** —— 这与"posture 不重要"完全是两回事。

适配器提供两种来源：

```
posture=None        → 用模型 Decision 里的 posture（当前训练数据里恒为 None → 不改姿态）
posture="balanced"  → 强制固定姿态（"由后续规则/固定策略提供"）
```

## 响亮失败

模型若输出 organism 动作集**之外**的工具，默认**直接抛错**（`strict=True`）。
理由：`apply_action` 对非 organism 工具会抛 `ToolError`，循环再回退 `idle`
—— 那是一条**静默饿死**路径。宁可当场炸，也不要"跑完了但生物什么都没做"。

`strict=False` 留给"想看退化到什么程度"的对照实验，此时计数进 `invalid_outputs`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from . import actions as act

__all__ = ["BrainPolicy", "decision_model_policy"]


@dataclass
class BrainPolicy:
    """`DecisionModel` → `Policy` 的薄适配（可调用，且自带统计）。"""

    model: Any
    posture: str | None = None
    brain_cost: float = 0.0
    strict: bool = True
    # `finish` 对生物**不是合法动作**：`_step_organism` 会把它当"没走工具"
    # → `apply_fallback` → `life` 的 idle。一个"总输出 finish"的 Brain 会
    # **安静地饿死** —— 这不是假设：旧 ckpt 在 organism context 上实测
    # 59/60 输出 finish（logit margin 18.94）。
    # 想表达"这一 tick 什么都不做"请用 `organism.rest`（→ `life.idle`）。
    allow_finish: bool = False
    # 统计（验收要断言 invalid_outputs == 0，别只看"跑完了"）
    calls: int = 0
    invalid_outputs: int = 0
    action_histogram: dict[str, int] = field(default_factory=dict)
    last_decision: dict[str, Any] | None = None

    # -- 内部 -----------------------------------------------------------------
    @staticmethod
    def _field(decision: Any, name: str, default: Any = None) -> Any:
        """从 `Decision` **对象** 或裸 **dict** 取字段（Stage 4.2）。

        ⚠️ **这不是防御性编程，是修一个真实的静默失败。**

        LDM 有两条返回路径，返回类型不同：

        ```text
        model.decide(ctx)      -> Decision 对象   （有 .tool_id 属性）
        model.decode_batch(cs) -> list[dict]      （只有 ["tool_id"] 键）
        ```

        `_to_raw` 原本只用 `getattr(decision, "tool_id", None)`。在
        `__call__`（走 `decide`）时正确；一旦 `decide_batch` 把
        `decode_batch` 的**裸 dict** 交给 `_to_raw`，`getattr` 对 dict
        取属性**不抛错、静默返回 default** —— 于是**每个决策的 tool_id
        都变成 None**，全部退化成 `finish` → `apply_fallback` → `life.idle`。

        症状是"跑了 N tick 生物什么都没做"，而**没有任何异常**。
        （实测：population=4 跑 12 tick，48 次决策全部 tool_id=None，
        action_histogram 空 —— 见 `runs/stage4.2-*.md`。）

        所以这里显式分流：是 Mapping 就按键取，否则按属性取。
        """
        if isinstance(decision, Mapping):
            return decision.get(name, default)
        return getattr(decision, name, default)

    def _to_raw(self, decision: Any) -> dict[str, Any]:
        posture = self.posture if self.posture is not None else self._field(decision, "posture")
        return {
            "action_type": self._field(decision, "action_type", "tool_call"),
            "tool_id": self._field(decision, "tool_id"),
            "target_id": self._field(decision, "target_id"),
            "posture": posture,
            "brain_cost": self.brain_cost,
            "reason": self._field(decision, "reason"),
        }

    # -- 校验 / 记账（**两条路径共用**，Stage 4.2）-----------------------------
    def _accept(self, decision: Any) -> dict[str, Any]:
        """`Decision`(或 raw dict) → 校验过的 raw，并累计统计。

        ⚠️ **`__call__` 与 `decide_batch` 必须共用本方法**（Stage 4.2 硬要求）。

        理由：serial 路径每 tick 调 `policy(ctx)`，batch 路径每 tick 调
        `policy.decide_batch(ctxs)`。若两处各自实现一遍校验/统计，
        它们迟早漂 —— 而漂的表现是 `invalid_outputs` 计数不一致、
        或某条路径漏掉 `finish` 拦截，症状是"一边正常一边静默饿死"。
        所以校验只有一处实现，两条路径都从这里过。
        """
        raw = self._to_raw(decision)

        self.calls += 1
        tool_id = raw["tool_id"]
        if tool_id is not None:
            self.action_histogram[tool_id] = self.action_histogram.get(tool_id, 0) + 1
        self.last_decision = raw

        if raw["action_type"] == "invalid":
            self.invalid_outputs += 1
            raise ValueError(f"Brain 输出 action_type=invalid：{raw.get('reason')!r}")

        if raw["action_type"] == "finish" and not self.allow_finish:
            self.invalid_outputs += 1
            if self.strict:
                raise ValueError(
                    "Brain 输出了 finish；对生物这不是合法动作 —— bridge 会把它当"
                    "「没走工具」，回退到 life.idle，于是一个总输出 finish 的 Brain"
                    "会安静饿死。要表达「这一 tick 不做动作」请用 organism.rest"
                    "（映射到 life.idle）。确实需要 finish 时显式传 allow_finish=True。"
                )

        if tool_id is not None and tool_id not in act.ORGANISM_TOOLS:
            self.invalid_outputs += 1
            if self.strict:
                raise ValueError(
                    f"Brain 输出了非 organism 工具 {tool_id!r}；"
                    f"合法集合 = {list(act.ORGANISM_TOOLS)}。"
                    "（这通常意味着模型配置的 `tool_ids` 不是 organism 动作表，"
                    "或加载 ckpt 后 `cfg` 被覆盖 —— 见 ldm/tests/test_phase4_tripwires.py）"
                )
        return raw

    # -- Policy 协议 ----------------------------------------------------------
    def __call__(self, context: dict[str, Any]) -> dict[str, Any]:
        """**单条路径**：一次 `model.decide(context)`。

        ## ⚠️ 为什么这里**不**写 `self.decide_batch([context])[0]`（Stage 4.2 踩过）

        第一版把 `__call__` 实现成 `return self.decide_batch([context])[0]`，
        想让"两条路径走同一段代码"。**这是错的**，实测直接崩：

        ```text
        _batch_decide() 用 getattr(policy, "decide_batch", None) 探测，
        把"没有 decide_batch"当成**合法状态**（→ 退化分支，逐个调 __call__）。
        但 __call__ 若依赖 decide_batch，则"没有它"就从"降级"变成 AttributeError。
        ```

        即：`decide_batch` 在 `_batch_decide` 眼里是**可选能力**，
        在 `__call__` 眼里不能是**必需依赖**。两者矛盾 →
        `test_fallback_path_is_detectable` 直接抓到
        `AttributeError: 'BrainPolicy' object has no attribute 'decide_batch'`。

        ## 真正的等价保证在哪里

        不在"共享推理代码"，而在**共享 `_accept`**：

        ```text
        __call__      : model.decide(ctx)          → _accept
        decide_batch  : model.decode_batch(ctxs)[i] → _accept
                         ↑ 两条路径的唯一出口，校验/统计/raw 形态全在这一处
        ```

        `model.decide(ctx)` 本身就是 `Decision(**decode_batch([ctx])[0])`
        （`decision_model.py:502`），所以两条推理路径**在 LDM 内已经同源**；
        bridge 侧只需保证"进来的东西被同一套规矩处理"。
        """
        decision = self.model.decide(context)
        return self._accept(decision)

    def decide_batch(self, contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """**批量路径（Stage 4.2）**：一次前向服务 N 个 context。

        ## 存在的意义

        `Population + Shared Brain` 要求：一个 tick 内 N 个 organism 的
        context 交给**同一个共享模型**，做**一次** `decode_batch(N)` ——
        而不是 `N × model.decide()`。

        `SimulationEngine._batch_decide()` 正是靠**探测本方法是否存在**
        来区分"真批量"与"退化"：

        ```text
        有 decide_batch   → batch_capable=True,  batch_fallback=False
        只有 __call__     → batch_capable=False, batch_fallback=True（逐个调）
        ```

        本方法存在之前，`BrainPolicy` 只会走退化分支 —— 也就是
        "population 里有 4 个生物，但每个各自前向 4 次"。
        加上它之后，`batch_brain=True` 才是名副其实的一次前向。

        ## 与 `decode_batch` 返回值的差异（**必须走 `_accept`**）

        `model.decode_batch()` 返回的是**裸 dict**：
        `{action_type, tool_id, target_id, arguments}`。
        而 `_to_raw()` 要补 `posture` / `brain_cost` / `reason`
        —— 这三个键是 bridge 侧契约（`posture` 进 `Decision.posture`、
        `brain_cost` 进代谢记账）。所以**不能直接把裸 dict 当 raw 返回**，
        必须过 `_accept` 把它变成与 `__call__` 同形态的 raw。

        ## `arguments` 的归宿

        `decode_batch` 产的 `arguments` 在这里**被 `_to_raw` 丢弃** ——
        这是刻意的：`_commit_one` 会调 `act.instantiate_arguments` 重建。
        （`BrainPolicy` 模块 docstring 的契约表已写明。）
        """
        decisions = self.model.decode_batch(contexts)
        return [self._accept(d) for d in decisions]


def decision_model_policy(model: Any, *, posture: str | None = None,
                          brain_cost: float = 0.0, strict: bool = True,
                          allow_finish: bool = False) -> BrainPolicy:
    """便捷工厂：`DecisionModel` → `Policy`。"""
    return BrainPolicy(model=model, posture=posture, brain_cost=brain_cost,
                       strict=strict, allow_finish=allow_finish)


def load_brain_policy(ckpt_path: str, *, posture: str | None = None,
                      brain_cost: float = 0.0, strict: bool = True,
                      allow_finish: bool = False,
                      model_factory: Callable[[], Any] | None = None) -> BrainPolicy:
    """从 checkpoint 装一个 Brain，并**保证 `cfg.tool_ids` 是 organism 动作表**。

    ⚠️ **顺序是硬要求**：`load_state_dict()` 会用 ckpt 里的 `config` 覆盖 `self.cfg`
    （`ldm/tests/test_phase4_tripwires.py` 已锁），所以任何"加载后再改配置"
    的调整都必须发生在 `load_state_dict()` **之后**。

    ⚠️ **构造也必须用 ckpt 的 `config`**，不能用 `ModelConfig()` 默认值 ——
    否则 `hidden_size` / `hash_buckets` 对不上，`load_state_dict` 直接
    shape mismatch（实测踩过）。

    Phase 4-A 的 ckpt 本身就是用 organism `tool_ids` 训的，所以正常情况下
    load 完就是对的；这里仍然**显式复核一遍**，因为一旦不对，
    症状是"生物静默饿死"而不是报错。
    """
    import torch

    from ldm.model.decision_model import ModelConfig, TorchDecisionModel
    from dataclasses import fields, replace

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if model_factory is None:
        # ⚠️ **必须用 ckpt 自带的 config 构造**，不能用 `ModelConfig()` 默认值：
        # ckpt 的 `config` 里有 `hidden_size / hash_buckets / layers ...`，
        # 默认值(hidden 256 / buckets 4096)与 organism 的小模型(32 / 512)
        # 对不上 → `load_state_dict` 直接 shape mismatch 抛错。
        # 实测踩过：`RuntimeError: size mismatch for emb_type.weight`。
        raw_config = ckpt.get("config") or {}
        known = {f.name for f in fields(ModelConfig)}
        model = TorchDecisionModel(ModelConfig(
            **{k: v for k, v in raw_config.items() if k in known}))
    else:  # pragma: no cover - 留给测试注入
        model = model_factory()
    model.load_state_dict(ckpt)

    # ---- load 之后再校正（tripwire 锁死的顺序）----
    if tuple(model.cfg.tool_ids) != tuple(act.ORGANISM_TOOLS):
        model.cfg = replace(model.cfg, tool_ids=act.ORGANISM_TOOLS)

    if tuple(model.cfg.tool_ids) != tuple(act.ORGANISM_TOOLS):  # pragma: no cover
        raise RuntimeError("无法把 cfg.tool_ids 校正为 organism 动作表")

    return decision_model_policy(model, posture=posture, brain_cost=brain_cost,
                                 strict=strict, allow_finish=allow_finish)
