"""一致性校验(规范 21 节 #7-#11):关系引用、状态连续性、观察-环境一致、循环。"""

from __future__ import annotations

from typing import Any

from dataset_generator.schema import INVERSE_RELATIONS


def check_state_relations(state: dict[str, Any]) -> list[str]:
    """规范 21 节 #7:relation 是否引用真实 entity + 互逆关系一致。"""
    problems: list[str] = []
    ids = {e["id"] for e in state.get("entities", [])}
    seen: set[tuple[str, str, str]] = set()
    for rel in state.get("relations", []):
        s, r, t = rel
        if s not in ids:
            problems.append(f"relation source not in entities: {s} -{r}-> {t}")
        if t not in ids:
            problems.append(f"relation target not in entities: {s} -{r}-> {t}")
        if (s, r, t) in seen:
            problems.append(f"duplicate relation: {s} -{r}-> {t}")
        seen.add((s, r, t))
    inv_name = INVERSE_RELATIONS.get
    for (s, r, t) in seen:
        inv = inv_name(r)
        if inv and (t, inv, s) not in seen:
            problems.append(f"missing inverse relation: {s} -{r}-> {t} needs {t} -{inv}-> {s}")
    return problems


def apply_delta(state: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """把 next_state 增量应用到 state,得到期望的下一个 state。"""
    entities = {e["id"]: e for e in state.get("entities", [])}
    for e in delta.get("added_entities", []):
        cur = entities.get(e["id"])
        if cur is None:
            entities[e["id"]] = {"id": e["id"], "type": e["type"], "attributes": dict(e.get("attributes", {}))}
        else:
            merged = dict(cur["attributes"])
            merged.update(e.get("attributes", {}))
            entities[e["id"]] = {"id": e["id"], "type": e["type"], "attributes": merged}
    relations = {tuple(r) for r in state.get("relations", [])}
    relations |= {tuple(r) for r in delta.get("added_relations", [])}
    return {
        "entities": sorted(entities.values(), key=lambda x: x["id"]),
        "relations": sorted([list(r) for r in relations]),
    }


def check_state_continuity(rec: dict[str, Any], next_rec: dict[str, Any] | None) -> list[str]:
    """规范 21 节 #9:next_state 是否正确(下一行的 state == 当前行 state + 增量)。"""
    problems: list[str] = []
    expected = apply_delta(rec["state"], rec["next_state"])
    if next_rec is None:
        if not rec.get("done"):
            problems.append("episode does not end with done=true")
        return problems
    actual = next_rec["state"]
    exp_ents = {e["id"]: e for e in expected["entities"]}
    act_ents = {e["id"]: e for e in actual.get("entities", [])}
    for eid, e in act_ents.items():
        if eid not in exp_ents:
            problems.append(f"step {next_rec['step']}: entity appeared without reveal: {eid}")
        elif e["attributes"] != exp_ents[eid]["attributes"]:
            problems.append(f"step {next_rec['step']}: entity attrs drift: {eid}")
    for eid in exp_ents:
        if eid not in act_ents:
            problems.append(f"step {next_rec['step']}: entity lost: {eid}")
    exp_rels = {tuple(r) for r in expected["relations"]}
    act_rels = {tuple(r) for r in actual.get("relations", [])}
    if act_rels - exp_rels:
        problems.append(f"step {next_rec['step']}: relations appeared without reveal")
    if exp_rels - act_rels:
        problems.append(f"step {next_rec['step']}: relations lost")
    return problems


def check_observation_consistency(rec: dict[str, Any]) -> list[str]:
    """规范 21 节 #8(文件级近似):观察与 next_state 一致;失败观察不产生状态更新。"""
    problems: list[str] = []
    obs = rec["observation"]
    delta = rec["next_state"]
    if obs.get("success") is False:
        if delta.get("added_entities") or delta.get("added_relations"):
            problems.append(f"step {rec['step']}: failed observation produced state update")
        return problems
    # 成功观察揭示的实体应出现在增量中
    data = obs.get("data") or {}
    revealed: set[str] = set()
    for entry in data.get("entries", []):
        if entry.get("entity_id"):
            revealed.add(entry["entity_id"])
    for row in data.get("processes", []) + data.get("sockets", []) + data.get("services", []):
        if row.get("entity_id"):
            revealed.add(row["entity_id"])
        if row.get("process_entity_id"):
            revealed.add(row["process_entity_id"])
        if row.get("port_entity_id"):
            revealed.add(row["port_entity_id"])
    for row in data.get("runtimes", []) + data.get("interfaces", []):
        if row.get("entity_id"):
            revealed.add(row["entity_id"])
        for ip in row.get("ip_addresses", []) or []:
            if isinstance(ip, dict) and ip.get("entity_id"):
                revealed.add(ip["entity_id"])
    if data.get("entity_id"):
        revealed.add(data["entity_id"])
    delta_ids = {e["id"] for e in delta.get("added_entities", [])}
    state_ids = {e["id"] for e in rec["state"].get("entities", [])}
    for eid in revealed:
        if eid not in delta_ids and eid not in state_ids:
            problems.append(f"step {rec['step']}: observation reveals unknown entity {eid}")
    return problems


def check_loops(records: list[dict[str, Any]], max_steps: int = 8) -> list[str]:
    """规范 21 节 #11:是否存在无限循环(超长/重复调用)。"""
    problems: list[str] = []
    if len(records) > max_steps:
        problems.append(f"episode too long: {len(records)} steps")
    seen: dict[tuple, int] = {}
    for rec in records:
        d = rec["decision"]
        key = (d.get("tool_id"), d.get("target_id"), str(sorted((d.get("arguments") or {}).items())))
        seen[key] = seen.get(key, 0) + 1
    for key, count in seen.items():
        if count > 2:
            problems.append(f"repeated identical call {count}x: {key}")
    return problems


def check_finish_semantics(records: list[dict[str, Any]]) -> list[str]:
    """规范 21 节 #10:finish 是否真的可以结束。"""
    problems: list[str] = []
    if not records:
        return ["empty episode"]
    last = records[-1]
    if not last.get("done"):
        problems.append("last step not done")
    if last["decision"].get("action_type") != "finish":
        problems.append("episode does not end with finish decision")
    for rec in records[:-1]:
        if rec.get("done") or rec["decision"].get("action_type") == "finish":
            problems.append(f"finish before last step at step {rec['step']}")
    steps = [r["step"] for r in records]
    if steps != list(range(len(records))):
        problems.append("step numbering not contiguous from 0")
    return problems
