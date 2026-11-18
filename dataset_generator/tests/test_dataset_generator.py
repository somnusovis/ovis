"""dataset_generator 测试套件:世界一致性 / 工具语义 / GT / 教师 / 校验器 / 采样。"""

from __future__ import annotations

import json
import random

import pytest

from dataset_generator.generator.ground_truth import GroundTruthEngine, InfeasibleTask
from dataset_generator.generator.scenario import BuildRequest, ScenarioBuilder, UNIVERSES
from dataset_generator.generator.sampler import Sampler
from dataset_generator.generator.task import TaskGenerator
from dataset_generator.generator.teacher import RuleTeacher
from dataset_generator.generator.trajectory import EpisodeBuilder, replay_episode
from dataset_generator.tools.registry import build_default_registry, execute
from dataset_generator.validation.dataset_validator import DatasetValidator
from dataset_generator.world.state import KnownView


def make_builder(seed: int = 42, universe: str = "train") -> EpisodeBuilder:
    return EpisodeBuilder(random.Random(seed), universe, (100, 4999))


# -- 世界一致性 ---------------------------------------------------------------

def test_world_relations_reference_real_entities():
    rng = random.Random(1)
    for _ in range(5):
        world, _ = ScenarioBuilder(rng, UNIVERSES["train"], (100, 4999)).build(BuildRequest())
        for (s, r, t) in world.relations:
            assert s in world.entities and t in world.entities


def test_port_owner_chain_is_coherent():
    """规范 5/15 节:port -> socket -> process 的链必须自洽。"""
    world, _ = ScenarioBuilder(random.Random(2), UNIVERSES["train"], (100, 4999)).build(
        BuildRequest(target_process={"name": "python3", "cwd_path": "/app/x", "port": 8080}))
    socks = world.sockets_listening_on(8080)
    assert len(socks) == 1
    owner = world.socket_owner(socks[0].id)
    assert owner is not None and owner.attributes["name"] == "python3"
    assert world.process_ports(owner.id) == [8080]


def test_file_content_matches_size():
    world, _ = ScenarioBuilder(random.Random(3), UNIVERSES["train"], (100, 4999)).build(
        BuildRequest(target_files=[{"path": "/data/a.yaml", "mode": 0o644}]))
    f = world.by_path("/data/a.yaml")
    assert f is not None
    assert f.attributes["size"] == len(f.attributes["content"])


def test_id_allocator_unique_per_type():
    from dataset_generator.world.entities import IdAllocator
    alloc = IdAllocator(random.Random(4))
    ids = {alloc.alloc("file") for _ in range(50)}
    assert len(ids) == 50


# -- 工具语义 -------------------------------------------------------------------

def _mini_world():
    from ldm.world.entity import Entity
    w = ScenarioBuilder(random.Random(5), UNIVERSES["train"], (100, 4999))
    world = w.world
    world.add(Entity(id="machine:1", type="machine", attributes={"os": "linux", "cwd": "/app", "user": "deploy"}))
    world.add(Entity(id="dir:2", type="directory", attributes={"path": "/app", "name": "app", "mode": 0o755, "owner": "deploy"}))
    world.add(Entity(id="file:3", type="file", attributes={"path": "/app/a.txt", "name": "a.txt", "size": 5,
                                                           "mode": 0o644, "owner": "deploy", "content": "hello"}))
    world.add(Entity(id="file:4", type="file", attributes={"path": "/app/secret", "name": "secret", "size": 4,
                                                           "mode": 0o600, "owner": "root", "content": "hush"}))
    world.link("dir:2", "contains", "file:3")
    world.link("file:3", "located_in", "dir:2")
    return world, KnownView.bootstrap(world), build_default_registry()


def test_tool_read_permission_denied():
    world, view, reg = _mini_world()
    obs = execute(reg, world, view, {"action_type": "tool_call", "tool_id": "filesystem.read",
                                     "target_id": "file:4", "arguments": {"offset": 0, "limit": 10}}, "deploy")
    assert obs.success is False and obs.error["type"] == "permission_denied"


def test_tool_invalid_target_type():
    world, view, reg = _mini_world()
    obs = execute(reg, world, view, {"action_type": "tool_call", "tool_id": "filesystem.read",
                                     "target_id": "dir:2", "arguments": {}}, "deploy")
    assert obs.error["type"] == "invalid_target"


def test_tool_read_offset_window():
    world, view, reg = _mini_world()
    obs = execute(reg, world, view, {"action_type": "tool_call", "tool_id": "filesystem.read",
                                     "target_id": "file:3", "arguments": {"offset": 1, "limit": 2}}, "deploy")
    assert obs.success and obs.data["content"] == "el" and obs.data["truncated"] is True


def test_tool_bad_arguments_rejected():
    world, view, reg = _mini_world()
    obs = execute(reg, world, view, {"action_type": "tool_call", "tool_id": "filesystem.read",
                                     "target_id": "file:3", "arguments": {"offset": -1}}, "deploy")
    assert obs.error["type"] == "invalid_arguments"


# -- GroundTruth ----------------------------------------------------------------

def test_ground_truth_finds_port_owner():
    world, _ = ScenarioBuilder(random.Random(6), UNIVERSES["train"], (100, 4999)).build(
        BuildRequest(target_process={"name": "gunicorn", "cwd_path": "/app/x", "port": 8080}))
    task = TaskGenerator(random.Random(7), UNIVERSES["train"]).make_plan("FIND_PORT_OWNER", "easy", None)
    # 直接构造任务(端口取自世界)
    from ldm.core.schemas.task import Task
    target = [p for p in world.by_type("process") if p.attributes["name"] == "gunicorn"][0]
    port = world.process_ports(target.id)[0]
    gt = GroundTruthEngine().solve(Task(goal="FIND_PORT_OWNER", parameters={"port": port}), world)
    owner = world.sockets_listening_on(port) and world.socket_owner(world.sockets_listening_on(port)[0].id)
    assert gt.answer["target"] == owner.id


def test_ground_truth_rejects_ambiguous_process():
    world, _ = ScenarioBuilder(random.Random(8), UNIVERSES["train"], (100, 4999)).build(
        BuildRequest(target_process={"name": "python3", "cwd_path": "/app/x", "port": 8080},
                     decoy_processes=[{"name": "python3", "cwd_path": "/app/y", "port": 9999}]))
    from ldm.core.schemas.task import Task
    with pytest.raises(InfeasibleTask):
        GroundTruthEngine().solve(Task(goal="FIND_PROCESS", parameters={"name": "python3"}), world)


# -- 端到端:计划 -> 世界 -> GT -> 教师 -------------------------------------------

def test_episode_builder_all_goals():
    goals = ["LIST_DIRECTORY", "FIND_FILE", "READ_FILE", "FIND_PROCESS", "FIND_PORT_OWNER",
             "FIND_PROCESS_PORT", "FIND_CONFIG", "INSPECT_RUNTIME", "TRACE_PROCESS"]
    faults = ["invalid_target_inject", None, "timeout_list", "stale_dir_hint", "permission_denied_read",
              "empty_dir_decoy", "permission_denied_list", "dead_end_inspect", "invalid_target_inject"]
    rng = random.Random(9)
    for i, goal in enumerate(goals):
        b = make_builder(seed=100 + i)
        result = b.build(f"E{i:06d}", goal, "hard", faults[i])
        assert result.records and result.records[-1]["done"] is True
        assert result.records[-1]["decision"]["action_type"] == "finish"
        # 每一步 target 必须已在该步 state 中揭示
        for rec in result.records:
            target = rec["decision"].get("target_id")
            if target:
                state_ids = {e["id"] for e in rec["state"]["entities"]}
                assert target in state_ids, f"step {rec['step']} targets unrevealed {target}"


def test_teacher_targets_always_revealed():
    b = make_builder(seed=77)
    result = b.build("E000001", "FIND_PORT_OWNER", "medium", "dead_end_inspect")
    for rec in result.records:
        target = rec["decision"].get("target_id")
        if target:
            assert target in {e["id"] for e in rec["state"]["entities"]}


def test_replay_matches_recorded_observations():
    b = make_builder(seed=88)
    result = b.build("E000001", "READ_FILE", "hard", "permission_denied_read")
    assert replay_episode(result.world, result.records) == []


# -- 校验器 ---------------------------------------------------------------------

def test_validator_accepts_good_and_flags_bad():
    b = make_builder(seed=99)
    result = b.build("E000001", "FIND_PORT_OWNER", "medium", None)
    v = DatasetValidator()
    assert v.validate_episode(result.records) == []
    # 破坏:target 指向状态中不存在的实体 -> 必须被抓到
    bad = json.loads(json.dumps(result.records))
    bad[0]["decision"]["target_id"] = "dir:999999" if bad[0]["decision"].get("target_id") else "dir:999999"
    if bad[0]["decision"]["action_type"] == "tool_call" and bad[0]["decision"].get("target_id"):
        assert "target not present" in " | ".join(v.validate_episode(bad)) or v.validate_episode(bad)
    # 破坏:未知工具
    bad2 = json.loads(json.dumps(result.records))
    for rec in bad2:
        if rec["decision"]["action_type"] == "tool_call":
            rec["decision"]["tool_id"] = "filesystem.delete"
            rec["observation"]["tool_id"] = "filesystem.delete"
            break
    problems = v.validate_episode(bad2)
    assert any("unknown tool_id" in p or "tool not in available_tools" in p for p in problems)


def test_validator_flags_loop():
    b = make_builder(seed=101)
    result = b.build("E000001", "FIND_FILE", "easy", None)
    bad = json.loads(json.dumps(result.records))
    clone = dict(bad[0])
    clone["step"] = len(bad)
    bad.append(clone)
    problems = DatasetValidator().validate_episode(bad)
    assert problems  # finish 语义/步号/循环至少一项被抓到


# -- 采样与切片 -----------------------------------------------------------------

def test_sampler_produces_known_goals():
    s = Sampler(random.Random(10))
    for _ in range(50):
        goal, diff, fault = s.sample()
        assert goal in ("LIST_DIRECTORY", "FIND_FILE", "READ_FILE", "FIND_PROCESS", "FIND_PORT_OWNER",
                        "FIND_PROCESS_PORT", "FIND_CONFIG", "INSPECT_RUNTIME", "TRACE_PROCESS")
        assert diff in ("easy", "medium", "hard")
        assert fault is None or isinstance(fault, str)


def test_find_file_suffix_variant_generates_valid_episode():
    """Phase 10 §十二:FIND_FILE 的 suffix 变体必须能产出合法轨迹,且参数含 suffix、不含 filename。"""
    seen_suffix = False
    for i in range(30):
        b = make_builder(seed=2000 + i)
        try:
            result = b.build(f"S{i:06d}", "FIND_FILE", "medium", None)
        except Exception:  # noqa: BLE001 - 随机变体可能命中不可行世界,允许重采样
            continue
        params = result.task.parameters
        if params.get("suffix") is not None:
            seen_suffix = True
            assert params.get("filename") is None
            assert result.records[-1]["done"] is True
            assert result.records[-1]["decision"]["action_type"] == "finish"
            for rec in result.records:
                target = rec["decision"].get("target_id")
                if target:
                    assert target in {e["id"] for e in rec["state"]["entities"]}
    assert seen_suffix, "no suffix-variant FIND_FILE produced in 30 attempts"


def test_list_directory_episode_basics():
    """Phase 10 §十二:LIST_DIRECTORY 轨迹 = list(目录) + finish,答案目录在 state 中可见。"""
    b = make_builder(seed=4242)
    result = b.build("L000001", "LIST_DIRECTORY", "medium", None)
    assert result.task.goal == "LIST_DIRECTORY"
    tools = [r["decision"]["tool_id"] for r in result.records if r["decision"]["action_type"] == "tool_call"]
    assert tools[-1] == "filesystem.list"
    assert result.records[-1]["decision"]["action_type"] == "finish"
    target_dir = result.gt.answer["target"]
    assert any(e["id"] == target_dir for e in result.records[-2]["state"]["entities"])


def test_finish_slice_is_single_step_finish():
    b = make_builder(seed=111)
    result = b.build("E000001", "FIND_PORT_OWNER", "medium", None)
    sl = EpisodeBuilder.finish_slice("E000002", result)
    assert sl is not None
    assert sl["step"] == 0 and sl["done"] is True
    assert sl["decision"] == {"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}}
    # 切片历史包含基 episode 的全部已执行动作(含其收尾 finish)
    assert len(sl["context"]["history"]) == len(result.records)


# -- JSONL 结构 -----------------------------------------------------------------

def test_record_matches_spec_schema():
    b = make_builder(seed=121)
    result = b.build("E000001", "FIND_FILE", "medium", "stale_dir_hint")
    from dataset_generator.schema import TrajectoryRecord
    for rec in result.records:
        TrajectoryRecord.model_validate(rec)
        # 规范 9 节:Observation 结构
        obs = rec["observation"]
        assert set(obs.keys()) == {"tool_id", "success", "data", "error"}
        if obs["success"] is False:
            assert set(obs["error"].keys()) >= {"type", "target_id"}
        # 规范 8 节:Decision 只含四个字段
        assert set(rec["decision"].keys()) == {"action_type", "tool_id", "target_id", "arguments"}
        # 规范 10 节:十字段轨迹
        assert set(rec.keys()) == {"episode_id", "step", "task", "state", "context",
                                   "available_tools", "decision", "observation", "next_state", "done"}


# -- Phase 10.7 挖矿宇宙:互斥性(整个 hard-example 协议的立足点) --------------

def test_mine_universe_exists_and_is_disjoint():
    """`mine` 宇宙必须与 train/test/unseen 完全不相交。

    这是 Phase 10.7 协议的前提:模型只在**没见过的世界**上暴露"提前 finish",
    所以要单开一个宇宙专门挖矿,才能让 U1-test / U2-test 保持干净。
    若哪天有人往 `mine` 里复制了别的宇宙的词汇表,这条会立刻失败。
    """
    # 通用系统目录是**故意**共享的(规范 19 节:宇宙间仅共享通用系统目录结构),
    # 只有"宇宙特有"的词汇表才要求不相交。
    generic = {"/etc", "/opt", "/tmp", "/var", "/usr", "/exports"}

    assert "mine" in UNIVERSES
    mine = UNIVERSES["mine"]
    for other in ("train", "test", "unseen"):
        o = UNIVERSES[other]
        for key in ("hostnames", "users", "groups", "apps", "dbs",
                    "py_versions", "node_versions"):
            assert not (set(mine[key]) & set(o[key])), f"mine 与 {other} 的 {key} 相交"
        for key in ("top_dirs", "decoy_dirs"):
            assert not ((set(mine[key]) - generic) & (set(o[key]) - generic)), \
                f"mine 与 {other} 的 {key} 有非通用目录相交"
        assert not (set(mine["web_ports"]) & set(o["web_ports"])), f"mine 与 {other} 的 web_ports 相交"
        assert not (set(mine["db_ports"].values()) & set(o["db_ports"].values())), \
            f"mine 与 {other} 的 db_ports 相交"
        for key in ("home_root", "backup_dir", "app_root", "data_dir", "node_root"):
            assert mine[key] != o[key], f"mine 与 {other} 的 {key} 相同"


def test_mine_universe_episode_builds_and_validates():
    """用 mine 宇宙能正常产出合法 episode(词汇表改了也要保证生成链路不崩)。"""
    b = EpisodeBuilder(random.Random(2026), "mine", (30000, 39999))
    result = b.build("M000001", "FIND_PROCESS", "medium", None)
    from dataset_generator.schema import TrajectoryRecord
    for rec in result.records:
        TrajectoryRecord.model_validate(rec)
    assert result.records, "mine 宇宙应当能产出轨迹"
