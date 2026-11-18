"""Rule Teacher(规范 13/16/20 节):把 Ground Truth 参考链转换成可执行的 Agent Trajectory。

纪律(教师不猜答案):
- 每一步的 target_id 必须已被先前的 Observation 揭示(存在于 KnownView);
- 关键答案步骤的 target 从最近的 Observation 数据中"按任务条件重新推导",
  并断言与 Ground Truth 链一致 —— 不一致说明世界/任务/GT 出现矛盾,整个 episode 废弃;
- 故障(规范 16 节)由教师按计划注入:先发出会失败的调用,记录失败,再执行恢复动作;
- 每一步同时枚举"看起来合理但错误"的候选(规范 20 节 hard negative)。

接口(规范 13 节):generate(task, world, tools) —— 签名携带任务、世界与工具注册表;
未来接入 LLM Teacher 时复用同一 EpisodeResult 结构,不改动 World/Tool/Trajectory/Schema。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Optional

from ldm.core.schemas.task import Task

from dataset_generator.generator.ground_truth import GroundTruth
from dataset_generator.tools.registry import build_default_registry, execute, spec_list
from dataset_generator.world.state import KnownView, SyntheticWorld

GLOBAL_TOOLS = ["process.list", "network.sockets", "network.interfaces", "runtime.list", "service.list"]
SIBLING_TOOLS = {"file": ["filesystem.stat", "filesystem.read"],
                 "directory": ["filesystem.list", "filesystem.stat"]}
MAX_STEPS = 8


class EpisodeDropped(Exception):
    """教师断言失败:轨迹不可信,整集废弃。"""


@dataclass
class EpisodeResult:
    episode_id: str
    task: Task
    goal: str
    difficulty: str
    fault: Optional[dict[str, Any]]
    gt: GroundTruth
    records: list[dict[str, Any]] = field(default_factory=list)
    negatives: list[dict[str, Any]] = field(default_factory=list)
    final_view: Optional[KnownView] = None
    history: list[dict[str, Any]] = field(default_factory=list)
    world: Optional[SyntheticWorld] = None


class RuleTeacher:
    """规则教师:确定性、可大批量生成示范轨迹。"""

    name = "rule"

    def __init__(self, rng: random.Random, registry: dict | None = None, max_steps: int = MAX_STEPS):
        self.rng = rng
        self.registry = registry or build_default_registry()
        self.max_steps = max_steps

    # -- 主入口 ---------------------------------------------------------------
    def generate(self, episode_id: str, task: Task, world: SyntheticWorld,
                 gt: GroundTruth, difficulty: str, fault: Optional[dict[str, Any]]) -> EpisodeResult:
        view = KnownView.bootstrap(world)
        machine = next(iter(world.by_type("machine")))
        agent_user = str(machine.attributes.get("user", "root"))
        result = EpisodeResult(episode_id=episode_id, task=task, goal=task.goal,
                               difficulty=difficulty, fault=fault, gt=gt)
        st = _ExecState(episode_id=episode_id, task=task, world=world, view=view,
                        agent_user=agent_user, registry=self.registry,
                        tools_json=spec_list(self.registry), rng=self.rng,
                        difficulty=difficulty, max_steps=self.max_steps)

        injected_invalid = bool((fault or {}).get("kind") == "invalid_target_inject")
        injected_deadend = bool((fault or {}).get("kind") == "dead_end_inspect")
        injected_perm_read = bool((fault or {}).get("kind") == "permission_denied_read")

        for step in gt.chain:
            if st.finished:
                break
            if len(st.records) >= self.max_steps:
                raise EpisodeDropped("chain exceeds max steps")
            note = step.get("note", "")

            if step["action_type"] == "finish":
                st.emit({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}},
                        note="finish")
                continue

            tool_id = step["tool_id"]
            target_id = self._derive_target(st, tool_id, note, step)
            decision = {"action_type": "tool_call", "tool_id": tool_id,
                        "target_id": target_id, "arguments": dict(step.get("arguments") or {})}

            # ---- 教师注入的错误调用(规范 16 节) ----
            if injected_perm_read and note == "check_perm":
                perm_target = st.derive_file_by_name_last_listing(st.task.parameters.get("filename"))
                if perm_target is None:
                    raise EpisodeDropped("cannot derive protected file for injected read")
                st.emit({"action_type": "tool_call", "tool_id": "filesystem.read",
                         "target_id": perm_target, "arguments": {"offset": 0, "limit": 4096}},
                        note="injected_read_expect_deny")
            if injected_deadend and tool_id == "process.inspect" and note == "answer":
                for decoy in st.derive_same_name_other_procs(target_id):
                    if len(st.records) >= self.max_steps - 1:
                        break
                    st.emit({"action_type": "tool_call", "tool_id": "process.inspect",
                             "target_id": decoy, "arguments": {}},
                            note="injected_dead_end")
            if injected_invalid and note == "answer":
                wrong = st.derive_plausible_wrong_target(tool_id, target_id)
                if wrong is not None and len(st.records) < self.max_steps - 1:
                    # stat 答案的典型失误是想读文件却对目录 read;其余保持同工具错目标
                    wrong_tool = "filesystem.read" if tool_id == "filesystem.stat" else tool_id
                    st.emit({"action_type": "tool_call", "tool_id": wrong_tool,
                             "target_id": wrong, "arguments": {}},
                            note="injected_invalid_target")

            st.emit(decision, note=note)

        if not st.finished:
            raise EpisodeDropped("chain ended without finish")
        result.records = st.records
        result.negatives = st.collect_negatives()
        result.final_view = view
        result.history = st.history
        result.world = world
        return result

    # -- target 推导(教师不猜答案:从 Observation/视图推导 + GT 断言) ----------
    def _derive_target(self, st: "_ExecState", tool_id: str, note: str, step: dict[str, Any]) -> Optional[str]:
        expected = step.get("target_id")
        if tool_id in GLOBAL_TOOLS:
            if expected is not None:
                raise EpisodeDropped("global tool with target in GT chain")
            return None
        if tool_id == "filesystem.list":
            path = self._list_path_for_note(st, note)
            target = st.view_path_lookup(path)
            if target is None or not st.view.has(target):
                raise EpisodeDropped(f"list target not revealed: {path}")
            st.assert_matches(expected, target, f"list {path}")
            return target
        if tool_id in ("filesystem.stat", "filesystem.read"):
            target = self._derive_file_target(st, note)
            st.assert_matches(expected, target, f"{tool_id} {note}")
            return target
        if tool_id == "process.inspect":
            target = self._derive_inspect_target(st, note)
            st.assert_matches(expected, target, f"inspect {note}")
            return target
        raise EpisodeDropped(f"unknown chain tool: {tool_id}")

    def _list_path_for_note(self, st: "_ExecState", note: str) -> str:
        if note.startswith("walk:") or note.startswith("search:"):
            return note.split(":", 1)[1]
        if note == "list:task_dir":
            return str(st.task.parameters.get("directory", ""))
        if note == "list:answer":
            # LIST_DIRECTORY:目标目录即任务给定目录
            return str(st.task.parameters.get("directory", ""))
        if note == "trace_cwd":
            data = (st.last_obs or {}).get("data") or {}
            cwd_path = data.get("cwd")
            if not cwd_path:
                raise EpisodeDropped("trace_cwd without prior inspect cwd")
            return str(cwd_path)
        raise EpisodeDropped(f"cannot resolve list path from note: {note}")

    def _derive_file_target(self, st: "_ExecState", note: str) -> str:
        if note == "answer_continue" or note == "answer_file_content":
            data = (st.last_obs or {}).get("data") or {}
            if (st.last_obs or {}).get("tool_id") not in ("filesystem.read", "filesystem.stat")                     or not data.get("entity_id"):
                raise EpisodeDropped("content continuation without prior file observation")
            return str(data["entity_id"])
        if note == "answer_file":
            # TRACE_PROCESS:stat 进程的一个打开文件;从 inspect 的 open_files + cwd 列表推导
            insp = st.last_inspect_obs
            listing = (st.last_obs or {}).get("data") or {}
            if not insp:
                raise EpisodeDropped("answer_file without prior inspect")
            open_paths = [f.get("path") for f in ((insp.get("data") or {}).get("open_files") or []) if f.get("path")]
            for entry in listing.get("entries", []):
                for p in open_paths:
                    if str(p).rsplit("/", 1)[-1] == entry.get("name") and entry.get("type") == "file":
                        return entry["entity_id"]
            raise EpisodeDropped("open file not found in cwd listing")
        if note in ("answer", "answer_extra") and st.task.parameters.get("suffix") is not None:
            # Phase 10 §十二:suffix 变体 —— 从最近一次 list 结果按名序取第 k 个同后缀文件
            ids = st.derive_files_by_suffix_last_listing(str(st.task.parameters.get("suffix")))
            idx = st.suffix_cursor
            st.suffix_cursor += 1
            if idx >= len(ids):
                raise EpisodeDropped(f"suffix cursor {idx} out of range ({len(ids)} matches)")
            return ids[idx]
        filename = st.task.parameters.get("filename")
        target = st.derive_file_by_name_last_listing(filename)
        if target is None:
            raise EpisodeDropped(f"file {filename} not found in last listing")
        return target

    def _derive_inspect_target(self, st: "_ExecState", note: str) -> str:
        task = st.task
        params = task.parameters
        last_tool = (st.last_obs or {}).get("tool_id")
        data = (st.last_obs or {}).get("data") or {}

        if task.goal == "FIND_PORT_OWNER" and note == "answer":
            if last_tool != "network.sockets":
                raise EpisodeDropped("port owner derivation needs sockets observation")
            for row in data.get("sockets", []):
                if row.get("local_port") == params.get("port") and row.get("state") == "listen":
                    owner = row.get("process_entity_id")
                    if owner:
                        return owner
            raise EpisodeDropped(f"no socket row for port {params.get('port')}")

        if task.goal == "TRACE_PROCESS" and note == "confirm":
            if last_tool != "service.list":
                raise EpisodeDropped("service proc derivation needs service.list observation")
            for row in data.get("services", []):
                if row.get("name") == params.get("service"):
                    proc_id = row.get("process_entity_id")
                    if proc_id:
                        return proc_id
            raise EpisodeDropped(f"no service row for {params.get('service')}")

        if task.goal in ("FIND_PROCESS", "FIND_PROCESS_PORT"):
            rows_raw = st.last_proc_rows
            if not rows_raw:
                raise EpisodeDropped("process derivation needs process.list observation")
            rows = [r for r in rows_raw
                    if params.get("name") is None or r.get("name") == params.get("name")]
            if task.goal == "FIND_PROCESS_PORT":
                for row in rows:
                    if row.get("pid") == params.get("pid"):
                        return row["entity_id"]
                raise EpisodeDropped(f"no process row for pid {params.get('pid')}")
            if params.get("cwd") is not None:
                # cwd 判别:按 PID 序逐个检查;GT 链顺序 = 行顺序
                idx = st.inspect_cursor
                st.inspect_cursor += 1
                if idx >= len(rows):
                    raise EpisodeDropped("inspect cursor out of range")
                return rows[idx]["entity_id"]
            if params.get("user") is not None:
                matching = [r for r in rows if r.get("user") == params.get("user")]
                if len(matching) != 1:
                    raise EpisodeDropped(f"user filter matches {len(matching)} rows")
                return matching[0]["entity_id"]
            if len(rows) == 1:
                return rows[0]["entity_id"]
            raise EpisodeDropped(f"ambiguous process rows: {len(rows)}")
        raise EpisodeDropped(f"cannot derive inspect target for {task.goal} note={note}")


class _ExecState:
    """一次 episode 执行的可变状态(记录、视图、历史、干扰收集)。"""

    def __init__(self, episode_id: str, task: Task, world: SyntheticWorld, view: KnownView,
                 agent_user: str, registry: dict, tools_json: list[dict[str, Any]],
                 rng: random.Random, difficulty: str, max_steps: int):
        self.episode_id = episode_id
        self.task = task
        self.world = world
        self.view = view
        self.agent_user = agent_user
        self.registry = registry
        self.tools_json = tools_json
        self.rng = rng
        self.difficulty = difficulty
        self.max_steps = max_steps
        self.records: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.negatives_pool: list[tuple[int, dict[str, Any]]] = []
        self.last_obs: Optional[dict[str, Any]] = None
        self.last_inspect_obs: Optional[dict[str, Any]] = None
        self.last_proc_rows: Optional[list[dict[str, Any]]] = None
        self.last_list_entries: Optional[list[dict[str, Any]]] = None
        self.last_decision: Optional[dict[str, Any]] = None
        self.last_note = ""
        self.finished = False
        self.inspect_cursor = 0
        self.suffix_cursor = 0

    # -- 视图工具 -------------------------------------------------------------
    def view_path_lookup(self, path: str) -> Optional[str]:
        """从视图按 path 属性解析实体 id(教师只依赖已揭示的信息)。"""
        for e in self.view.entities.values():
            if e["attributes"].get("path") == path and e["type"] in ("file", "directory"):
                return e["id"]
        return None

    def derive_file_by_name_last_listing(self, filename: Optional[str]) -> Optional[str]:
        """从最近一次 filesystem.list 的 entries 中按精确名取文件实体 id。"""
        for entry in self.last_list_entries or []:
            if entry.get("name") == filename and entry.get("type") == "file":
                return entry.get("entity_id")
        return None

    def derive_files_by_suffix_last_listing(self, suffix: str) -> list[str]:
        """Phase 10 §十二:从最近一次 filesystem.list 结果取所有以 suffix 结尾的文件实体 id(按名排序)。

        与 GT 的候选顺序一致(两者都按文件名升序),保证逐步对齐。
        使用缓存的最近一次 list entries(而非 last_obs),以便连续多个 stat 步骤都能推导。
        """
        matched = [e for e in (self.last_list_entries or [])
                   if e.get("type") == "file" and str(e.get("name", "")).endswith(suffix)]
        matched.sort(key=lambda e: str(e.get("name", "")))
        return [str(e["entity_id"]) for e in matched]

    def derive_same_name_other_procs(self, exclude_id: Optional[str]) -> list[str]:
        name = None
        if exclude_id and exclude_id in self.view.entities:
            name = self.view.entities[exclude_id]["attributes"].get("name")
        if not name:
            return []
        return [e["id"] for e in self.view.entities.values()
                if e["type"] == "process" and e["attributes"].get("name") == name and e["id"] != exclude_id]

    def derive_plausible_wrong_target(self, tool_id: str, correct_target: Optional[str]) -> Optional[str]:
        """invalid_target 注入:同工具、类型不匹配的视图内实体。"""
        if tool_id in ("filesystem.stat", "filesystem.read"):
            task_dir = self.view_path_lookup(str(self.task.parameters.get("directory", "")))
            if task_dir and task_dir != correct_target:
                return task_dir
            return None
        if tool_id == "process.inspect":
            socks = [e["id"] for e in self.view.entities.values() if e["type"] == "socket"]
            return self.rng.choice(socks) if socks else None
        return None

    def assert_matches(self, expected: Optional[str], derived: Optional[str], what: str) -> None:
        if expected != derived:
            raise EpisodeDropped(f"GT/teacher mismatch at {what}: gt={expected} derived={derived}")

    # -- 决策执行与记录 ---------------------------------------------------------
    def emit(self, decision: dict[str, Any], note: str = "") -> None:
        if len(self.records) >= self.max_steps:
            raise EpisodeDropped("max steps exceeded")
        is_finish = decision.get("action_type") == "finish"
        state_snapshot = self.view.serialize()
        obs = execute(self.registry, self.world, self.view, decision, self.agent_user)
        obs_dict = obs.model_dump()
        delta = self.view.update_from_observation(obs_dict, self.world)

        prev_obs = self.last_obs
        role = self._role_for(decision, obs_dict, prev_obs, note)
        record = {
            "episode_id": self.episode_id,
            "step": len(self.records),
            "task": {"goal": self.task.goal, "parameters": dict(self.task.parameters)},
            "state": state_snapshot,
            "context": {
                "difficulty": self.difficulty,
                "train_role": role,
                "history": [dict(h) for h in self.history],
            },
            "available_tools": self.tools_json,
            "decision": {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")},
            "observation": obs_dict,
            "next_state": delta,
            "done": is_finish,
        }
        self._collect_step_negatives(record, decision, obs_dict, note)

        self.records.append(record)
        self.history.append({
            "step": record["step"],
            "action": record["decision"],
            "observation": {"tool_id": obs_dict["tool_id"], "success": obs_dict["success"],
                            "error_type": (obs_dict.get("error") or {}).get("type") if obs_dict.get("error") else None},
        })
        if obs_dict.get("tool_id") == "process.inspect" and obs_dict.get("success"):
            self.last_inspect_obs = obs_dict
        if obs_dict.get("tool_id") == "process.list" and obs_dict.get("success"):
            self.last_proc_rows = (obs_dict.get("data") or {}).get("processes", [])
        if obs_dict.get("tool_id") == "filesystem.list" and obs_dict.get("success"):
            self.last_list_entries = (obs_dict.get("data") or {}).get("entries", [])
        self.last_obs = obs_dict
        self.last_decision = record["decision"]
        self.last_note = note
        if is_finish:
            if not obs_dict.get("success"):
                raise EpisodeDropped("finish failed")
            self.finished = True

    # -- 角色标注(规范 18 节分布统计口径) --------------------------------------
    def _role_for(self, decision: dict[str, Any], obs: dict[str, Any],
                  prev_obs: Optional[dict[str, Any]], note: str) -> str:
        prev_failed = prev_obs is not None and not prev_obs.get("success")
        prev_empty_search = (prev_obs is not None and prev_obs.get("tool_id") == "filesystem.list"
                             and (prev_obs.get("data") or {}).get("count") == 0
                             and self.last_note.startswith("search"))
        this_failed = not obs.get("success")
        dead_end = note.startswith("injected_dead_end") or self.last_note.startswith("injected_dead_end")
        if prev_failed or this_failed or prev_empty_search or dead_end:
            return "error_recovery"
        if decision.get("action_type") == "finish":
            return "finish"
        if decision.get("tool_id") == "filesystem.read":
            # read 调用始终携带 offset/limit 参数,是参数生成的主要训练面
            return "arguments"
        if decision.get("target_id") and self._target_has_alternatives(decision["target_id"]):
            return "target_selection"
        if not self.history:
            return "tool_selection"
        return "multi_step"

    def _target_has_alternatives(self, target_id: str) -> bool:
        e = self.view.entities.get(target_id)
        if e is None:
            return False
        peers = [x for x in self.view.entities.values()
                 if x["type"] == e["type"] and x["attributes"].get("name") == e["attributes"].get("name")]
        return len(peers) > 1

    # -- Hard negative 收集(规范 20 节) ----------------------------------------
    def _collect_step_negatives(self, record: dict[str, Any], decision: dict[str, Any],
                                obs: dict[str, Any], note: str) -> None:
        negs: list[dict[str, Any]] = []
        is_finish = decision.get("action_type") == "finish"
        tool_id = decision.get("tool_id")
        target_id = decision.get("target_id")

        if not is_finish and tool_id in GLOBAL_TOOLS:
            others = [t for t in GLOBAL_TOOLS if t != tool_id]
            for other in self.rng.sample(others, k=min(2, len(others))):
                negs.append({"decision": {"action_type": "tool_call", "tool_id": other,
                                          "target_id": None, "arguments": {}},
                             "kind": "wrong_tool"})
        if target_id:
            entity = self.view.entities.get(target_id)
            if entity is not None:
                etype = entity["type"]
                name = entity["attributes"].get("name")
                if etype in ("file", "process") and isinstance(name, str):
                    peers = [x["id"] for x in self.view.entities.values()
                             if x["type"] == etype and x["attributes"].get("name") == name
                             and x["id"] != target_id]
                    for p in peers[:2]:
                        negs.append({"decision": self._with_target(decision, p),
                                     "kind": "same_name_other_entity"})
                    stem = name.split(".")[0]
                    similar = [x["id"] for x in self.view.entities.values()
                               if x["type"] == etype and x["id"] not in (target_id, *peers)
                               and isinstance(x["attributes"].get("name"), str)
                               and stem and stem in str(x["attributes"].get("name"))]
                    for p in similar[:1]:
                        negs.append({"decision": self._with_target(decision, p), "kind": "similar_name"})
                for sibling in SIBLING_TOOLS.get(etype, []):
                    if sibling != tool_id:
                        negs.append({"decision": self._with_tool(decision, sibling), "kind": "wrong_tool"})
                        break
        if not is_finish:
            negs.append({"decision": {"action_type": "finish", "tool_id": None, "target_id": None,
                                      "arguments": {}}, "kind": "finish_early"})
        elif self.last_decision is not None:
            negs.append({"decision": dict(self.last_decision), "kind": "repeat_last"})

        negs = [n for n in negs if n["decision"] != record["decision"]]
        uniq: dict[str, dict[str, Any]] = {}
        for n in negs:
            key = (n["decision"].get("action_type"), n["decision"].get("tool_id"),
                   n["decision"].get("target_id"), n["kind"]).__str__()
            uniq.setdefault(key, n)
        negs = list(uniq.values())[:4]
        if negs:
            priority = 0 if note == "answer" else (1 if not obs.get("success") else 2)
            self.negatives_pool.append((priority, {
                "episode_id": self.episode_id,
                "step": record["step"],
                "task": record["task"],
                "goal": self.task.goal,
                "state": record["state"],
                "correct_decision": record["decision"],
                "negatives": negs,
            }))

    @staticmethod
    def _with_target(decision: dict[str, Any], target_id: str) -> dict[str, Any]:
        d = {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")}
        d["target_id"] = target_id
        return d

    @staticmethod
    def _with_tool(decision: dict[str, Any], tool_id: str) -> dict[str, Any]:
        d = {k: decision.get(k) for k in ("action_type", "tool_id", "target_id", "arguments")}
        d["tool_id"] = tool_id
        return d

    def collect_negatives(self, cap: int = 2) -> list[dict[str, Any]]:
        self.negatives_pool.sort(key=lambda t: t[0])
        return [n for _p, n in self.negatives_pool[:cap]]
