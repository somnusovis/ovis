"""上下文 → 位置特征序列(Dataset Loader 与模型编码之间的适配层)。

两种输入格式都归一化为同一位置序列:
- 数据集格式(Phase 9 训练主路径):context = {"task": {...}, "state": {"entities":
  [...], "relations": [...]}, "tools": [...], "history": [{step, action, observation}]};
- 运行时格式(测试/Agent Loop):context = {"task", "state": {"cwd","files",
  "processes","ports"}, "tools", "history": [{step, decision, observation}]}。

位置序列布局:[task] + [self?] + [hist × k] + [entity × n]。
- `self` 位置只在 `state.observation.self` 存在时插入 —— 即 **bridge 产出的
  运行时 context**(`bridge/sensor.py::to_decision_context`);旧数据集
  (`data_v2`)的 `state` 只有 `{entities, relations}`,因此**编码逐字节不变**;
- TargetHead 只对 entity 位置打分(entity_mask),`self` 位置属于上下文位置;
- task 位置携带 goal + 参数值 token,与实体属性 token 共享哈希桶,
  注意力借此完成"任务条件 ↔ 实体"绑定;
- hist 位置携带已调用工具/成败/target,用于"不重复调用、答案已就绪则 finish"。

★ `num` 通道契约(④-1 定案):它是唯一能表达**连续量比较**的通道
("哪块食物能量更高" —— 而这正是教师 target 的唯一判据)。
契约 = **已归一化的定长浮点向量**,归一化由**生产者**负责,统一走
`embeddings.numeric_features`(取前 8 个数值属性,`log1p(abs(v))`)。
`hist` 位置放的是有界小整数 `step`,本身已是有界量,故不额外 log1p。
"""

from __future__ import annotations

from typing import Any

from ldm.model.embeddings import (
    attribute_tokens,
    numeric_features,
    relation_digest_tokens,
    value_tokens,
)

MAX_HISTORY_TOKENS = 32


def entities_from_state(state: dict[str, Any], max_entities: int) -> list[dict[str, Any]]:
    """从 context.state 提取实体列表(数据集格式优先,运行时格式回退)。"""
    if isinstance(state.get("entities"), list):
        entities = [e for e in state["entities"] if isinstance(e, dict) and e.get("id")]
        return entities[:max_entities]
    # 运行时格式:files/processes/ports → 实体(与旧 _entities_from_context 一致)
    entities: list[dict[str, Any]] = []
    cwd = str(state.get("cwd", "") or "")
    import os

    for name in state.get("files", [])[:max_entities]:
        if not isinstance(name, str):
            continue
        is_dir = name.endswith("/")
        path = os.path.abspath(os.path.join(cwd, name.rstrip("/"))) if cwd else name.rstrip("/")
        entities.append(
            {"id": ("dir:" if is_dir else "file:") + path, "type": "directory" if is_dir else "file",
             "attributes": {"name": name}}
        )
    for pid in state.get("processes", [])[:max_entities]:
        entities.append({"id": f"proc:{pid}", "type": "process", "attributes": {"pid": pid}})
    for port in state.get("ports", []):
        if isinstance(port, dict):
            entities.append({"id": str(port.get("id", "port:?")), "type": "port", "attributes": port})
    if not entities:
        entities = [{"id": "machine:local", "type": "machine", "attributes": {}}]
    return entities[:max_entities]


def _task_position(task: dict[str, Any]) -> dict[str, Any]:
    task = task or {}
    params = task.get("parameters") or {}
    goal = str(task.get("goal", "unknown"))
    attr: dict[str, Any] = {"goal": goal}
    attr.update(params)
    tokens = attribute_tokens(attr, cap=32)
    tokens = [f"goal:{goal}"] + tokens
    return {
        "kind": "task",
        "type": ["type:task"],
        "id": [f"task:{goal}", "goal"],
        "attr": tokens[:MAX_HISTORY_TOKENS * 2],
        "rel": ["rel:none"],
        "num": [],
    }


def _hist_positions(history: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    positions = []
    for entry in history[-limit:]:
        action = entry.get("action") or entry.get("decision") or {}
        obs = entry.get("observation") or {}
        tool = action.get("tool_id") or obs.get("tool_id") or "none"
        success = obs.get("success")
        err = obs.get("error_type")
        if err is None and isinstance(obs.get("error"), str):
            err = obs["error"]
        target = action.get("target_id")
        step = entry.get("step", len(positions))
        tokens = [f"act:{action.get('action_type', 'tool_call')}", f"tool:{tool}",
                  f"ok:{'true' if success else 'false'}"]
        if err:
            tokens.append(f"err:{err}")
        if target:
            tokens.append(f"tgt:{target}")
            for t in value_tokens(target)[:3]:
                tokens.append(t)
        positions.append({
            "kind": "hist",
            "type": ["type:hist"],
            "id": [f"hist:{step}"] + tokens[:MAX_HISTORY_TOKENS],
            "attr": [],
            "rel": ["rel:none"],
            "num": [float(step) if isinstance(step, (int, float)) else 0.0],
        })
    return positions


def _entity_relation_index(entities: list[dict[str, Any]], relations: list) -> tuple[dict[str, list], dict[str, dict[str, Any]]]:
    """实体 id -> 相连三元组;实体 id -> 实体 dict。"""
    ids = {e["id"] for e in entities}
    rel_index: dict[str, list] = {e["id"]: [] for e in entities}
    neighbor_of: dict[str, dict[str, Any]] = {}
    for triple in relations or []:
        try:
            s, r, t = triple
        except (TypeError, ValueError):
            continue
        if s in ids and t in ids:
            rel_index[s].append((s, r, t))
            rel_index[t].append((s, r, t))
    by_id = {e["id"]: e for e in entities}
    # 邻居可能在视图外(关系只连视图内实体,防御性处理)
    for triple in relations or []:
        try:
            s, _r, t = triple
        except (TypeError, ValueError):
            continue
        for nid in (s, t):
            if nid not in neighbor_of:
                neighbor_of[nid] = by_id.get(nid) or {"id": nid, "type": nid.split(":", 1)[0] if ":" in nid else "?", "attributes": {}}
    return rel_index, neighbor_of


def _entity_position(entity: dict[str, Any], rels: list, neighbor_of: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """实体 → 位置。

    ★ ④-1 修复:`num` 通道原先恒为 `[]`,而 `encode_batched` 对空 `num` 一律
    `torch.zeros(...)` 补零再喂 `numeric_proj = nn.Linear(8, d4)` —— 该层**有 bias**
    → `numeric_proj(0) ≡ bias` 是个**常量**。实测:1032 个实体位置在该通道上
    **100% 逐位相同、逐列 std = 0**。于是「哪块食物能量更高」这个**教师 target 的
    唯一判据**在模型输入里根本不存在 → `TargetHead` 只能瞎猜
    (实测 exact target 0.1649,**低于**随机候选基线 0.1761)。

    `attr` 一律 `discretize=True`:实测 2,260,609 个实体、10 个 (type,key) 组合,
    去重/出现 全部 ≤ 0.0043(最高 `food.energy` 5115/1,197,439),
    **没有任何数值型标识属性** → 离散化不破坏可分性(标识由 `id` 通道承载),
    只把「相近的值」并到同一桶,让桶嵌入拿得到第二个样本。
    """
    attributes = entity.get("attributes") or {}
    return {
        "kind": "entity",
        "type": [f"type:{entity.get('type', 'unknown')}"],
        "id": [f"ent:{entity['id']}", str(entity["id"]), f"prefix:{str(entity['id']).split(':', 1)[0]}"],
        "attr": attribute_tokens(attributes, cap=24, discretize=True),
        "rel": relation_digest_tokens(str(entity["id"]), rels, neighbor_of, cap=48) or ["rel:none"],
        "num": numeric_features(attributes),
    }


def _observation_position(observation: dict[str, Any] | None) -> dict[str, Any] | None:
    """`state.observation.self` → 位置。没有观测时返回 `None`(**旧数据集走这条**)。

    **为什么必须编码它**:规则教师(`bridge/loop.py::survive_policy`)的决策树
    **只依赖自身状态** —— `hunger` / `health` / `stress` / `location`,加上视野
    实体列表。若自身状态不进输入,教师的行为在模型输入里就**不可见**,
    BC 在数学上不可能学会它(实测:动作准确率全程钉在多数类基线 0.622,
    `eat` 召回 0.000)。

    只编码 `self`,不编码 `environment` / `nearby`:教师不读它们,
    加进来只有稀释没有信号(先测再加,不猜)。

    数值走 `discretize=True` 粗网格:观测量是连续标量,
    原始 float 每个取值一个哈希桶 → 桶嵌入拿不到第二个样本。
    """
    self_view = (observation or {}).get("self")
    if not isinstance(self_view, dict) or not self_view:
        return None
    location = self_view.get("location")
    return {
        "kind": "self",
        "type": ["type:self"],
        "id": ["self", "self:organism"] + ([f"self:loc:{location}"] if location else []),
        "attr": attribute_tokens(dict(self_view), cap=48, discretize=True),
        "rel": ["rel:none"],
        "num": [],
    }


def build_sample_features(context: dict[str, Any], max_entities: int = 64, max_history: int = 8) -> dict[str, Any]:
    """context → {"positions": [...], "entity_positions": [...], "entity_ids": [...]}。"""
    task = context.get("task") or {}
    state = context.get("state") or {}
    history = context.get("history") or []
    entities = entities_from_state(state, max_entities)
    relations = state.get("relations") or [] if isinstance(state.get("relations"), list) else []
    rel_index, neighbor_of = _entity_relation_index(entities, relations)

    positions = [_task_position(task)]
    observation_position = _observation_position(state.get("observation"))
    if observation_position is not None:
        positions.append(observation_position)
    positions += _hist_positions(history, max_history)
    # entity_positions 由**运行时长度**推出,所以插入 self 位置后索引自动正确 ——
    # 不需要任何手工位移。
    entity_positions: list[int] = []
    entity_ids: list[str] = []
    for entity in entities:
        entity_positions.append(len(positions))
        entity_ids.append(entity["id"])
        positions.append(_entity_position(entity, rel_index.get(entity["id"], []), neighbor_of))
    return {"positions": positions, "entity_positions": entity_positions, "entity_ids": entity_ids}
