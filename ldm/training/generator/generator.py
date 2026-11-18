"""场景生成器:按课程难度(L1-L8)随机合成 ScenarioSpec。

课程分级(可按需扩充模板):
  L1 单步工具选择(LIST_DIRECTORY)
  L2 工具+目标(READ_FILE 指定路径)
  L3 工具+目标+参数(多配置文件中按 filename 参数选对)
  L4 两步任务(嵌套目录中的配置)
  L5 多步任务(跨子目录查找文件)
  L6 错误恢复(工具首次调用失败后重试)
  L7 复杂 World State(大量干扰文件)
  L8 工具组合(端口→归属进程→进程详情)
"""

from __future__ import annotations

import random
from typing import Iterable

from ldm.context.task_types import (
    GOAL_FIND_FILE,
    GOAL_IDENTIFY_PORT_OWNER,
    GOAL_LIST_DIRECTORY,
    GOAL_PORT_OWNER_DETAILS,
    GOAL_READ_CONFIG,
    GOAL_READ_FILE,
)
from ldm.core.schemas.task import Task
from ldm.training.generator.scenario import (
    FileSpec,
    ScenarioSpec,
    SimulatedConnection,
    SimulatedProcess,
)

_RANDOM_FILES = (
    "notes.md", "README.md", "app.log", "data.csv", "image.png",
    "index.html", "style.css", "main.c", "utils.h", "output.txt",
)
_RANDOM_DIRS = ("build", "docs", "assets", "cache", "tmp")
_APP_NAMES = ("app", "web", "api", "worker", "service", "daemon")
_PROC_NAMES = ("python.exe", "nginx", "node", "java", "redis-server")


class ScenarioGenerator:
    """可复现(种子固定则场景固定)的合成环境工厂。"""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._rng = random.Random(seed)
        self._counter = 0

    # -- 对外 API -------------------------------------------------------------
    def generate(self, n: int, levels: Iterable[int] | None = None) -> list[ScenarioSpec]:
        """生成 n 个场景,难度从 levels 中轮转采样(默认 L1-L8)。"""
        level_pool = list(levels) if levels else list(range(1, 9))
        if not level_pool:
            raise ValueError("levels 不能为空")
        specs: list[ScenarioSpec] = []
        for _ in range(n):
            level = level_pool[self._counter % len(level_pool)]
            specs.append(self._by_level(level))
        return specs

    # -- 各级模板 ---------------------------------------------------------------
    def _by_level(self, level: int) -> ScenarioSpec:
        builders = {
            1: self._l1_list_directory,
            2: self._l2_read_file,
            3: self._l3_read_config_args,
            4: self._l4_read_config_nested,
            5: self._l5_find_file_nested,
            6: self._l6_error_recovery,
            7: self._l7_distractor_world,
            8: self._l8_port_owner_details,
        }
        builder = builders.get(level)
        if builder is None:
            raise ValueError(f"未知课程级别: {level}")
        return builder()

    def _new_spec(self, level: int, task: Task, files: list[FileSpec], **extra) -> ScenarioSpec:
        self._counter += 1
        return ScenarioSpec(
            scenario_id=f"S{self.seed:04d}_{self._counter:04d}_L{level}",
            level=level,
            task=task,
            files=files,
            seed=self.seed,
            **extra,
        )

    def _filler_files(self, count: int) -> list[FileSpec]:
        rng = self._rng
        files: list[FileSpec] = []
        for i in range(count):
            if rng.random() < 0.4:
                dir_name = rng.choice(_RANDOM_DIRS)
                files.append(FileSpec(path=f"{dir_name}/file_{i}.dat", content="x\n"))
            else:
                files.append(FileSpec(path=rng.choice(_RANDOM_FILES), content="filler\n"))
        return files

    def _l1_list_directory(self) -> ScenarioSpec:
        return self._new_spec(
            1,
            Task(goal=GOAL_LIST_DIRECTORY),
            files=[FileSpec(path="config.yaml", content="a: 1\n")] + self._filler_files(self._rng.randint(3, 8)),
            expected={"dir": "."},
        )

    def _l2_read_file(self) -> ScenarioSpec:
        name = self._rng.choice(("README.md", "notes.md", "main.py"))
        return self._new_spec(
            2,
            Task(goal=GOAL_READ_FILE, parameters={"path": name}),
            files=[FileSpec(path=name, content=f"content of {name}\n")] + self._filler_files(4),
            expected={"file": name},
        )

    def _l3_read_config_args(self) -> ScenarioSpec:
        target = f"{self._rng.choice(_APP_NAMES)}.yaml"
        others = [f"{n}.yaml" for n in _APP_NAMES if f"{n}.yaml" != target][: self._rng.randint(2, 4)]
        files = [FileSpec(path=target, content=f"# target: {target}\n")]
        files += [FileSpec(path=p, content="# distractor\n") for p in others]
        return self._new_spec(
            3,
            Task(goal=GOAL_READ_CONFIG, parameters={"filename": target}),
            files=files + self._filler_files(3),
            expected={"file": target},
        )

    def _l4_read_config_nested(self) -> ScenarioSpec:
        subdir = self._rng.choice(("conf", "etc", "settings"))
        target = f"{subdir}/app.yaml"
        return self._new_spec(
            4,
            Task(goal=GOAL_READ_CONFIG),
            files=[FileSpec(path=target, content=f"# nested target {target}\n")] + self._filler_files(6),
            expected={"file": target},
        )

    def _l5_find_file_nested(self) -> ScenarioSpec:
        depth_dir = self._rng.choice(("src", "lib", "scripts"))
        target = f"{depth_dir}/main.py"
        return self._new_spec(
            5,
            Task(goal=GOAL_FIND_FILE, parameters={"suffix": ".py"}),
            files=[FileSpec(path=target, content="print('x')\n"), FileSpec(path=f"{depth_dir}/util.py", content="")],
            expected={"found": target},
        )

    def _l6_error_recovery(self) -> ScenarioSpec:
        """瞬时故障:network.sockets 首次调用失败,教师应重试后作答。"""
        port = self._rng.randint(3000, 9000)
        pid = self._rng.randint(100, 9000)
        return self._new_spec(
            6,
            Task(goal=GOAL_IDENTIFY_PORT_OWNER, parameters={"port": port}),
            files=[FileSpec(path="config.yaml", content="a: 1\n")],
            fake_connections=[SimulatedConnection(laddr_port=port, status="LISTEN", pid=pid)],
            fail_first={"network.sockets": 1},
            expected={"port": port, "pid": pid},
        )

    def _l7_distractor_world(self) -> ScenarioSpec:
        target = f"{self._rng.choice(_APP_NAMES)}.yaml"
        return self._new_spec(
            7,
            Task(goal=GOAL_READ_CONFIG, parameters={"filename": target}),
            files=[FileSpec(path=target, content=f"# real target {target}\n")] + self._filler_files(40),
            expected={"file": target},
        )

    def _l8_port_owner_details(self) -> ScenarioSpec:
        port = self._rng.randint(3000, 9000)
        pid = self._rng.randint(100, 9000)
        name = self._rng.choice(_PROC_NAMES)
        procs = [
            SimulatedProcess(pid=pid, name=name, cmdline=f"{name} -p {port}"),
            SimulatedProcess(pid=pid + 1, name=self._rng.choice(_PROC_NAMES)),
        ]
        conns = [SimulatedConnection(laddr_port=port, status="LISTEN", pid=pid)]
        return self._new_spec(
            8,
            Task(goal=GOAL_PORT_OWNER_DETAILS, parameters={"port": port}),
            files=[FileSpec(path="config.yaml", content="a: 1\n")],
            fake_processes=procs,
            fake_connections=conns,
            expected={"port": port, "pid": pid, "name": name},
        )
