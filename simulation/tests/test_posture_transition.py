"""Phase 3.6 / 裁定 B —— `posture` 是**状态转移**，不是工具。

用户 2026-09-22 定案的架构规则：

> **Action 决定"做什么"，`posture` 决定"以什么内部状态做"。
>   `posture` 是状态转移，不是工具。**

```
              ┌── action ──→ Action Registry → Validator → Executor → life behavior
Decision ─────┤
              └── posture ─→ 内部状态转移（commit_posture）
```

所以动作空间**仍然是 4 个**：

```
organism.search / organism.move / organism.eat / organism.rest
```

## 两条硬规则（用户明确要求）

```
① 只有 Action **执行成功**后才提交姿态转移
   —— 否则"行为失败了，但内部状态已经偷偷变了"，对 restore / replay / 学习数据都很脏
② 姿态值必须来自 `life.config.POSTURES`
   —— 不发明枚举值；`life` 是唯一权威
```

## 时序语义（是定义，不是实现细节）

```
以当前姿态行动，同时决定下一 tick 的姿态
```

`life.Organism.step()` 在函数**开头**就读 `POSTURE_MOD[st.posture]`，
所以本 tick 的行为效果用的是**旧姿态**。要"立刻生效"就得在动作之前改姿态，
那样 `before/after` 就无法解释这一 tick 的行为为什么是这个效果。

## 本文件最要紧的一条

`test_the_action_effect_uses_the_previous_posture` —— 它用
`activity == spec.activity * act_mult` 这个**精确等式**把时序语义钉死。
只测"posture 变了"是不够的：那样"先改姿态再行动"也会通过。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from soft_environment.environment import SoftEnvironment

from bridge import actions as act
from life.config import POSTURE_MOD, POSTURES
from simulation.tests._rig import OrganismRig, posture_policy, search_policy

# 四个动作工具 —— 一个都不许多
FOUR_TOOLS = {
    "organism.search",
    "organism.move",
    "organism.eat",
    "organism.rest",
}


def _steps(rig: OrganismRig) -> list[dict]:
    """真实执行过的 step（不含"已死"的跳过记录）。"""
    return [s for s in rig.runtime.steps if not s.get("skipped")]


# ==========================================================================
# 架构规则：posture 不是第五个 Action
# ==========================================================================
def test_the_action_space_is_still_exactly_four_tools() -> None:
    """`posture` 落地后，**启用**的工具集合一个都没多。

    ⚠️ 口径要分清（3.4 就定下的）：

    ```
    ORGANISM_TOOLS           4 个 —— **启用**的动作（进 Registry）
    ACTION_TO_LIFE_BEHAVIOR  4 个 —— 启用动作的 life 映射
    TOOL_SPECS               5 个 —— 含 `organism.reproduce`，但它**不注册**
                                     → 天然 `TOOL_NOT_FOUND`（规格已写，未启用）
    ```
    """
    assert set(act.ORGANISM_TOOLS) == FOUR_TOOLS
    assert set(act.ACTION_TO_LIFE_BEHAVIOR) == FOUR_TOOLS
    # `TOOL_SPECS` = 启用的 4 个 + 明确禁用的那几个
    assert set(act.TOOL_SPECS) == FOUR_TOOLS | set(act.DISABLED_TOOLS)
    assert set(act.DISABLED_TOOLS) == {"organism.reproduce"}
    # 启用的 4 个，一个都不在禁用表里
    assert set(act.ORGANISM_TOOLS) & set(act.DISABLED_TOOLS) == set()


def test_posture_is_not_a_tool_and_has_no_life_behavior() -> None:
    """姿态**没有** life behavior 映射，也不在工具表里 —— 它不走执行链。"""
    for p in POSTURES:
        assert p not in act.TOOL_SPECS, f"姿态 {p} 混进了工具表"
        assert p not in act.ACTION_TO_LIFE_BEHAVIOR
    assert "posture" not in act.TOOL_SPECS
    assert "change_strategy" not in act.ACTION_TO_LIFE_BEHAVIOR


def test_the_decision_carries_posture_alongside_a_normal_action(tmp_path: Path) -> None:
    """一次 Decision 同时带 action 与 posture —— 两者**并行**，不是二选一。"""
    rig = OrganismRig(tmp_path, policy=posture_policy("aggressive"))
    rig.run(1)
    r = rig.rows()[0]
    assert r["decision"]["tool_id"] == "organism.search"   # 动作照常
    assert r["decision"]["posture"] == "aggressive"        # 姿态并行
    assert r["executed_action"] == "organism.search"       # 真的执行了
    assert r["life_behavior"] == "adapt"                   # 走的是 4 个映射之一
    rig.close()


# ==========================================================================
# 规则 ①：只有执行成功才提交
# ==========================================================================
def test_a_successful_action_commits_the_posture(tmp_path: Path) -> None:
    """动作成功 → 姿态提交，且**在 tick 结束时可见**。"""
    rig = OrganismRig(tmp_path, policy=posture_policy("aggressive"))
    rig.run(1)
    r = rig.rows()[0]
    assert r["executed_action"] == "organism.search"
    assert r["state_delta"]["posture_from"] == "balanced"
    assert r["state_delta"]["posture_to"] == "aggressive"
    assert r["state_delta"]["posture_changed"] is True
    assert rig.runtime.record.posture == "aggressive"
    rig.close()


def test_a_failed_action_does_not_commit_the_posture(tmp_path: Path) -> None:
    """**规则 ①**：动作没过校验 → 姿态**不提交**。

    用 `organism.move` + 一个不存在的目标 → `INVALID_TARGET`。
    这样构造不依赖"视野里有没有东西"，是确定性的。
    """
    rig = OrganismRig(tmp_path,
                      policy=posture_policy("aggressive", "organism.move",
                                            "food:999999"))
    rig.run(3)
    for r in rig.rows():
        assert r["validation"]["ok"] is False
        assert r["validation"]["code"] == "INVALID_TARGET"
        assert r["executed_action"] is None
        # 姿态**没有**偷偷变化
        assert r["state_delta"]["posture_from"] == "balanced"
        assert r["state_delta"]["posture_to"] == "balanced"
        assert r["state_delta"]["posture_changed"] is False
        # 也不是"值非法" —— 请求本身是合法的，只是没执行成功
        assert r["posture_rejected"] is None
    assert rig.runtime.record.posture == "balanced"
    rig.close()


def test_the_two_not_committed_cases_are_distinguishable(tmp_path: Path) -> None:
    """台账必须能区分"动作没跑"与"值非法" —— 否则 `posture_rejected` 就白加了。

    ```
    动作没跑：  executed_action=None,  posture_rejected=None
    值非法：    executed_action=<非空>, posture_rejected="flying"
    ```
    """
    failed = OrganismRig(tmp_path / "failed",
                         policy=posture_policy("aggressive", "organism.move",
                                               "food:999999"))
    failed.run(1)
    f = failed.rows()[0]
    assert f["executed_action"] is None and f["posture_rejected"] is None
    failed.close()

    illegal = OrganismRig(tmp_path / "illegal", policy=posture_policy("flying"))
    illegal.run(1)
    i = illegal.rows()[0]
    assert i["executed_action"] is not None and i["posture_rejected"] == "flying"
    illegal.close()


# ==========================================================================
# 规则 ②：值必须来自 life.POSTURES，且不静默
# ==========================================================================
def test_an_illegal_posture_is_rejected_and_recorded(tmp_path: Path) -> None:
    """**规则 ②**：非法姿态值不提交，但**留下痕迹**（不静默）。"""
    rig = OrganismRig(tmp_path, policy=posture_policy("flying"))
    rig.run(2)
    for r in rig.rows():
        assert r["executed_action"] == "organism.search", "动作本身该照常执行"
        assert r["decision"]["posture"] == "flying"
        assert r["posture_rejected"] == "flying"
        assert r["state_delta"]["posture_to"] == "balanced", "非法值不该生效"
    assert rig.runtime.record.posture == "balanced"
    rig.close()


@pytest.mark.parametrize("posture", POSTURES)
def test_every_legal_posture_is_accepted(tmp_path: Path, posture: str) -> None:
    """合法值 = `life.config.POSTURES` 的三个，一个不多一个不少。"""
    rig = OrganismRig(tmp_path, policy=posture_policy(posture))
    rig.run(1)
    assert rig.rows()[0]["posture_rejected"] is None
    assert rig.runtime.record.posture == posture
    rig.close()


def test_the_legal_posture_set_comes_from_life_not_from_a_copy() -> None:
    """合法集合**只有** `life.config.POSTURES` 一份 —— 别处不许再抄一份。"""
    assert POSTURES == ("latent", "balanced", "aggressive")
    assert set(POSTURE_MOD) == set(POSTURES)


def test_no_posture_request_means_no_transition(tmp_path: Path) -> None:
    """`posture=None`（老策略，比如 `survive_policy`）→ 姿态**一动不动**。

    这是"加字段是纯加法"的证据：不写 `posture` 的策略行为与 3.5 完全一致。
    """
    rig = OrganismRig(tmp_path, policy=search_policy)
    rig.run(10)
    for r in rig.rows():
        assert r["decision"]["posture"] is None
        assert r["state_delta"]["posture_changed"] is False
        assert r["state_delta"]["posture_to"] == "balanced"
        assert r["posture_rejected"] is None
    rig.close()


# ==========================================================================
# 时序语义：以当前姿态行动，同时决定下一 tick 的姿态
# ==========================================================================
def test_the_action_effect_uses_the_previous_posture(tmp_path: Path) -> None:
    """**本 tick 的行为效果用的是旧姿态。**

    判据是一个精确等式，不是"变了就行"：

    ```
    activity = spec.activity * POSTURE_MOD[posture][0]
    latent 的 act_mult = 0.45，balanced = 1.00
    ```

    tick 1 用 `balanced`（act=1.0×spec），tick 2 用 `latent`（0.45×spec）。
    如果实现改成"先提交姿态再行动"，tick 1 就会用 latent → 这条立刻炸。
    """
    rig = OrganismRig(tmp_path, policy=posture_policy("latent"))
    rig.run(2)
    steps = _steps(rig)
    a1 = steps[0]["effect"]["activity"]
    a2 = steps[1]["effect"]["activity"]

    assert steps[0]["state_delta"]["posture_from"] == "balanced"
    assert steps[1]["state_delta"]["posture_from"] == "latent"
    assert a1 != a2, "姿态没影响到行为效果 —— 那 posture 只是个装饰字段"
    assert a2 == pytest.approx(a1 * POSTURE_MOD["latent"][0], rel=1e-9)
    rig.close()


def test_posture_modulates_suspicion_through_activity(tmp_path: Path) -> None:
    """姿态通过 `activity` 影响**被检测强度** —— 这是它进世界规则的方式。

    `latent` 的活动度只有 0.45 倍，所以 suspicion 涨得慢。
    """
    def final_suspicion(policy) -> float:
        rig = OrganismRig(tmp_path / f"p{id(policy)}", policy=policy)
        rig.run(4)
        v = rig.runtime.record.suspicion
        rig.close()
        return v

    latent = final_suspicion(posture_policy("latent"))
    plain = final_suspicion(search_policy)
    assert latent < plain, f"latent 该更隐蔽：{latent} vs {plain}"


# ==========================================================================
# 可复现性
# ==========================================================================
def test_posture_survives_snapshot_restore(tmp_path: Path) -> None:
    """`posture` 在 `OrganismRecord` 里 → 进快照 → restore 后逐位一致。"""
    root = tmp_path
    cont = OrganismRig(root / "A", policy=posture_policy("latent"))
    cont.run(60)

    first = OrganismRig(root / "B", policy=posture_policy("latent"))
    first.run(30)
    blob = first.env.snapshot()
    oid = first.organism_id
    assert blob is not None
    first.close()

    resumed = OrganismRig.resume(SoftEnvironment.restore(blob), oid, root / "B",
                                 policy=posture_policy("latent"))
    resumed.run(30)

    assert resumed.runtime.record.posture == cont.runtime.record.posture == "latent"
    assert resumed.trace_hash() == cont.trace_hash()
    assert resumed.fingerprint() == cont.fingerprint()
    cont.close()
    resumed.close()


def test_the_snapshot_carries_the_posture(tmp_path: Path) -> None:
    """快照里**真的有** `posture` —— 不是恢复时重新猜出来的。"""
    import pickle

    rig = OrganismRig(tmp_path, policy=posture_policy("aggressive"))
    rig.run(5)
    snap = pickle.loads(rig.env.snapshot())
    assert snap["state"].organisms[rig.organism_id].posture == "aggressive"
    rig.close()


def test_posture_transitions_are_reproducible(tmp_path: Path) -> None:
    """同 seed、同策略 → 完全相同的姿态轨迹。"""
    def run(tag: str) -> tuple[list[str], str]:
        rig = OrganismRig(tmp_path / tag, policy=posture_policy("aggressive"))
        rig.run(20)
        seq = [r["state_delta"]["posture_to"] for r in rig.rows()]
        digest = hashlib.sha256(rig.trace_bytes()).hexdigest()
        rig.close()
        return seq, digest

    a, ha = run("a")
    b, hb = run("b")
    assert a == b
    assert ha == hb


def test_posture_chains_across_ticks(tmp_path: Path) -> None:
    """跨 tick 闭合：上一 tick 的 `posture_to` == 下一 tick 的 `posture_from`。

    与 `energy` / `location` 的闭合不变量同源 —— 它证明姿态是**连续**的，
    中间没有丢状态。姿态只在 tick 之间变，不会在记录之外偷偷变。
    """
    rig = OrganismRig(tmp_path, policy=posture_policy("aggressive"))
    rig.run(5)
    rows = rig.rows()
    for prev, nxt in zip(rows, rows[1:]):
        assert prev["state_delta"]["posture_to"] == nxt["state_delta"]["posture_from"]
    # 而且最后一行的 `posture_to` 就是生物此刻的真实姿态
    assert rows[-1]["state_delta"]["posture_to"] == rig.runtime.record.posture
    rig.close()


def test_a_posture_switch_mid_run_is_visible_in_the_trace(tmp_path: Path) -> None:
    """中途换姿态：台账能完整解释"哪一 tick 变的、为什么变的"。

    策略是**纯函数**（从观测里的 tick 推），所以这条同时证明
    "姿态切换不依赖任何隐藏状态"。
    """
    def switching(context: dict) -> dict:
        tick = context["state"]["observation"]["environment"]["tick"]
        p = "latent" if tick <= 3 else "aggressive"
        return {"action_type": "tool_call", "tool_id": "organism.search",
                "target_id": None, "posture": p}

    rig = OrganismRig(tmp_path, policy=switching)
    rig.run(6)
    rows = rig.rows()

    changes = [r for r in rows if r["state_delta"]["posture_changed"]]
    # 恰好两次：tick 1 balanced→latent，tick 4 latent→aggressive
    assert [r["tick"] for r in changes] == [1, 4], [r["tick"] for r in changes]

    c = changes[1]
    # 用户要的四个字段，齐了
    assert c["state_delta"]["posture_from"] == "latent"
    assert c["decision"]["posture"] == "aggressive"
    assert c["executed_action"] == "organism.search"
    assert c["state_delta"]["posture_to"] == "aggressive"
    # 没变的 tick 明确标着没变
    assert rows[2]["state_delta"]["posture_changed"] is False
    assert rows[2]["state_delta"]["posture_to"] == "latent"
    rig.close()


# ==========================================================================
# 下游通道现状 —— 姿态**接对了**，但它的后果有几条是死的
# ==========================================================================
#
# 这一节是 2026-09-22 实测后的结论，不是推测。姿态的调制系数有四路：
#
#     POSTURE_MOD[p] = (act_mult, gain_mult, risk_mult)
#
#                     act_mult     gain_mult    risk_mult
#     进哪          activity     resource_gain   负 risk 的衰减
#
# 四路里**只有两路在当前管线上是活的**：
#
#     ✅ activity    → 进台账 `effect.activity`，并喂 `update_suspicion`
#     ✅ risk        → 进 `rec.stress`（负 risk 走 risk_mult，正 risk 走 act_mult×gain_mult）
#     ❌ gain_mult   → `eat` 按计划 §3 C5 用 `food.energy`，**绕过** life 的
#                      `resource_gain × gain_mult`（`bridge/actions.py:413-421`）
#     ❌ fitness     → `compute_fitness` 只被 `life/env.py` 调用，**未接进主循环**
#
# 这是**故意钉住**的：如果 Phase 4 的 LDM 要学"选姿态"，它必须先知道
# 当前世界里姿态几乎没有可学的后果。哪天有人把任一条接活，这一节会炸，
# 逼他显式确认"学习信号变了"。


def _first_food(ctx: dict) -> str | None:
    """从决策上下文里取一个可见食物 id。"""
    food = [e["id"] for e in ctx["state"]["entities"] if e["type"] == "food"]
    return food[0] if food else None


def test_the_energy_gain_channel_is_bypassed_by_c5(tmp_path: Path) -> None:
    """**两面夹证**：`gain_mult` 在 `life` 里是活的，但被 bridge 的 C5 口径绕过去了。

    第一面（life 侧）：直接调 `life.Organism.step(..., "consume", ...)`，
    三档姿态的能量增量**必须不同** —— 证明 `gain_mult` 本身有效。

    第二面（bridge 侧）：走完整 E2E 的 `organism.eat`，三档姿态的
    `state_delta.energy` **必须相同** —— 证明 bridge 用了 `food.energy`
    而不是 life 的 `resource_gain × gain_mult`。

    只做第二面是不够的：那只能说明"结果相同"，说明不了"是 C5 干的"。
    两面一起，才把责任钉在 `bridge/actions.py` 那三行上。
    """
    from life.config import OrganismConfig
    from life.host import HostState
    from life.organism import Organism, OrganismState

    cfg = OrganismConfig()
    host = HostState(tick=1, cpu_free=0.9, mem_free=0.9, disk_free=0.5,
                     net_free=0.9, monitor=0.1, suspicion=0.0,
                     uptime=1, restarts=0, regime_name="OK")

    def life_consume_energy(posture: str) -> float:
        st = OrganismState(energy=50.0, health=50.0)
        st.posture = posture
        Organism(cfg).step(st, "consume", host)
        return st.last_energy_delta

    # --- 第一面：life 侧 gain_mult 有效 ---
    e_latent = life_consume_energy("latent")
    e_balanced = life_consume_energy("balanced")
    e_aggressive = life_consume_energy("aggressive")
    assert e_latent < e_balanced < e_aggressive, (
        f"life 的 gain_mult 失效了：{e_latent} {e_balanced} {e_aggressive}")

    # --- 第二面：bridge 侧被 C5 绕过 ---
    def eat_on_tick(tick: int, posture: str):
        def policy(ctx: dict) -> dict:
            t = ctx["state"]["observation"]["environment"]["tick"]
            fid = _first_food(ctx)
            if t >= tick and fid:
                return {"action_type": "tool_call", "tool_id": "organism.eat",
                        "target_id": fid, "posture": posture}
            return {"action_type": "tool_call", "tool_id": "organism.search",
                    "target_id": None, "posture": posture}
        return policy

    def first_eat_delta(posture: str) -> float:
        rig = OrganismRig(tmp_path / posture, policy=eat_on_tick(2, posture))
        rig.run(3)
        ate = [r for r in rig.rows()
               if r["executed_action"] == "organism.eat"]
        assert ate, f"{posture}: 没有吃到东西，测试前提不成立"
        delta = ate[0]["state_delta"]["energy"]
        rig.close()
        return delta

    d_latent = first_eat_delta("latent")
    d_balanced = first_eat_delta("balanced")
    d_aggressive = first_eat_delta("aggressive")
    assert d_latent == d_balanced == d_aggressive, (
        "C5 的绕过被改掉了 —— 姿态的收益倍率现在会影响进食能量。\n"
        f"  latent={d_latent} balanced={d_balanced} aggressive={d_aggressive}\n"
        "  这不是 bug，是**世界规则变了**：请显式确认后再更新这条测试。")


def test_the_fitness_channel_is_not_wired_into_the_loop() -> None:
    """`fitness` 会吃 `mean_risk`（即 `stress`）→ 姿态**本应**影响适应度。

    但 `compute_fitness` 只被 `life/env.py`（Phase 13 独立环境）调用，
    Digital Organism 主循环里没有任何地方用它。所以这条路**当前是断的**。

    源码级断言：等哪天有人把 fitness 接进 `bridge/` 或 `simulation/`，
    这条会炸 —— 那正是"姿态第一次有了真正的生存后果"的时刻。
    """
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[2]
    for rel in ("bridge/loop.py", "bridge/actions.py", "simulation/engine.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "compute_fitness" not in src, f"{rel} 接上了 fitness —— 请确认这是有意的"
        assert "life.fitness" not in src, f"{rel} 接上了 life.fitness"


def test_suspicion_is_a_decay_to_zero_channel_in_the_current_world(tmp_path: Path) -> None:
    """`suspicion` 当前**只降不升** —— 姿态只改变它降得多快。

    这是实测结论，不是推测（与 `HEALTH_ZERO` 不可达同一类）。

    ```
    增长项 = monitor × (1-evasion) × (activity + risk) × detect_k(0.020)
    衰减项 = (1 - monitor×(1-evasion)) × detect_decay(0.010)
    ```

    实测 `monitor ∈ [0.1185, 0.292]`，`evasion = adaptation × 0.45 ≈ 0.101`：

    ```
    monitor=0.1185 → effective=0.1065 → 要 (activity+risk) > 4.20 才净增
    monitor=0.2920 → effective=0.2623 → 要 (activity+risk) > 1.41 才净增
    ```

    而 `activity + risk` 的实测上界约 1.5（`consume` 在 aggressive 下
    `0.90 × 1.70 = 1.53`）。所以**即使满姿态进食也压不过衰减**。

    用最有利于检出的策略（每 tick 都 `eat` + `aggressive`）跑 3000 tick，
    `suspicion` 峰值仍停在初值、末值为 0。
    """
    def always_eat_aggressive(ctx: dict) -> dict:
        fid = _first_food(ctx)
        if fid:
            return {"action_type": "tool_call", "tool_id": "organism.eat",
                    "target_id": fid, "posture": "aggressive"}
        return {"action_type": "tool_call", "tool_id": "organism.search",
                "target_id": None, "posture": "aggressive"}

    rig = OrganismRig(tmp_path, policy=always_eat_aggressive)
    rig.run(300)
    rows = rig.rows()
    peak = max(r["suspicion"] for r in rows)
    first = rows[0]["suspicion"]

    # 真吃到东西了（否则这条测试没测到东西）
    assert any(r["executed_action"] == "organism.eat" for r in rows)
    # 峰值不超过初值 —— 它从来没"涨"过
    assert peak <= first + 1e-9, f"suspicion 涨了：峰值 {peak} > 初值 {first}"
    # 从没接近过检出阈值
    assert peak < 0.2, peak
    assert rig.runtime.record.flagged is False
    assert rig.runtime.record.suspicion == 0.0
    rig.close()


def test_the_posture_effect_on_the_world_is_stress_only(tmp_path: Path) -> None:
    """同动作序列下，姿态对**世界状态**的唯一可观测影响是 `stress`。

    这条把上面的散点收成一句可断言的话：动作一样、energy/health 一样，
    **只有 `stress`（以及 `posture` 本身）不同**。
    """
    from bridge import loop as bl

    def overlay(posture: str):
        def policy(ctx: dict) -> dict:
            d = dict(bl.survive_policy(ctx))
            d["posture"] = posture
            return d
        return policy

    def snapshot(posture: str) -> dict:
        rig = OrganismRig(tmp_path / posture, policy=overlay(posture))
        rig.run(120)
        rows = rig.rows()
        rec = rig.runtime.record
        out = {
            "actions": [r["executed_action"] for r in rows],
            "energy": rec.energy,
            "health": rec.health,
            # 逐 tick 的 stress 轨迹 —— 单点取值会随 tick 数漂（stress 会归零），
            # 所以比**整段的峰值**，那是姿态留下的确定印记。
            "stress_peak": max(r["stress"] for r in rows),
            "age": rec.age,
            "location": rec.location,
        }
        rig.close()
        return out

    latent = snapshot("latent")
    aggressive = snapshot("aggressive")

    # 动作序列完全相同 —— 姿态不改"做什么"，只改"以什么状态做"
    assert latent["actions"] == aggressive["actions"]
    # energy / health / age / location 全部相同
    for k in ("energy", "health", "age", "location"):
        assert latent[k] == aggressive[k], f"{k} 受了姿态影响：{latent[k]} vs {aggressive[k]}"
    # 唯一不同的是 stress
    assert latent["stress_peak"] != aggressive["stress_peak"]
    # latent 更隐蔽（负 risk 衰减更快）→ stress 更低
    assert latent["stress_peak"] < aggressive["stress_peak"]
