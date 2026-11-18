"""Task Generator(规范 7/14/15/16/17 节)。

按 goal + difficulty 采样任务计划:
- 构造 BuildRequest(世界需要包含的目标、干扰、故障配置);
- 世界建成后,依据世界事实落地最终 Task 参数;
- 记录 teach 提示(目标 id、干扰 id、故障执行参数),供 Rule Teacher 使用。
答案永远以 GroundTruthEngine 对世界的计算为准,teach 仅用于交叉校验与教师执行。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Optional

from ldm.core.schemas.task import Task

from dataset_generator.generator.scenario import BuildRequest, ScenarioBuilder

GOALS = (
    "LIST_DIRECTORY",   # Phase 10 §十二:补真实机器词表(原合成词表缺失)
    "FIND_FILE",
    "READ_FILE",
    "FIND_PROCESS",
    "FIND_PORT_OWNER",
    "FIND_PROCESS_PORT",
    "FIND_CONFIG",
    "INSPECT_RUNTIME",
    "TRACE_PROCESS",
)

FILENAMES = [
    "config.yaml", "config.json", "app.conf", "settings.ini", "database.yml",
    "logging.yaml", "auth.json", "service.env", "deploy.cfg", "routes.json",
]
CONFIG_NAMES = ["config.yaml", "config.json", "app.conf", "settings.ini", "database.yml"]
# 提示失效(全盘搜索)任务用这些文件名:背景应用栈不会生成同名文件,保证全盘唯一
SEARCHABLE_FILENAMES = ["settings.ini", "database.yml", "logging.yaml", "auth.json", "service.env",
                        "deploy.cfg", "routes.json", "runbook.txt"]
# Phase 10 §十二:按后缀查找(真实机器常见表述"找 .py 文件")。
# 后缀 -> 该后缀下的候选文件名;目标目录专用(见 _plan_find_file_suffix),不与背景栈冲突。
SUFFIXES = [".py", ".json", ".yaml", ".conf", ".log", ".txt", ".md", ".js"]
SUFFIX_FILENAMES = {
    ".py": ["main.py", "app.py", "server.py", "worker.py", "cli.py"],
    ".json": ["config.json", "routes.json", "manifest.json", "auth.json"],
    ".yaml": ["config.yaml", "logging.yaml", "deploy.yaml"],
    ".conf": ["app.conf", "service.conf", "listener.conf"],
    ".log": ["app.log", "access.log", "error.log"],
    ".txt": ["notes.txt", "requirements.txt", "readme.txt"],
    ".md": ["README.md", "CHANGELOG.md", "handover.md"],
    ".js": ["server.js", "index.js", "worker.js"],
}
# FIND_PROCESS 用唯一名(背景栈不会产生这些进程名),保证 easy 难度答案唯一
UNIQUE_PROC_NAMES = ["worker", "agent", "exporter", "relay", "scheduler", "indexer"]
# FIND_PORT_OWNER / FIND_PROCESS_PORT 用常见名(答案由端口/PID 决定,同名干扰正是训练点)
COMMON_PROC_NAMES = ["python3", "gunicorn", "node", "nginx", "worker", "agent"]
RUNTIME_NAMES = ["python", "node", "java", "go"]

FAULT_KINDS = (
    "permission_denied_read",   # 读保护文件 -> 找可读镜像
    "permission_denied_list",   # 目录不可列 -> 转向备份目录
    "timeout_list",             # 目录过大列目录超时 -> 换子目录/其他目录
    "empty_dir_decoy",          # 搜索路径上有空目录 -> 继续搜索
    "stale_pid",                # 任务给的 PID 提示已失效 -> 重新发现
    "stale_dir_hint",           # 任务给的目录提示已失效 -> 搜索其他目录
    "invalid_target_inject",    # 教师注入一次类型错误调用 -> 纠正
    "dead_end_inspect",         # 逐个检查同名候选进程(先错后对)
)


@dataclass
class EpisodePlan:
    """一个 episode 的完整生成计划。"""

    goal: str
    difficulty: str
    fault: Optional[dict[str, Any]]
    request: BuildRequest
    task: Optional[Task] = None
    teach: dict[str, Any] = field(default_factory=dict)


class TaskGenerator:
    """采样任务计划并(在建世界后)落地任务参数。"""

    def __init__(self, rng: random.Random, universe: dict[str, Any]):
        self.rng = rng
        self.u = universe
        self.large_file_prob = 0.55  # READ_FILE 使用大文件(分块读取,训练 arguments)的概率

    # -- 入口 -----------------------------------------------------------------
    def make_plan(self, goal: str, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        builder = {
            "LIST_DIRECTORY": self._plan_list_directory,
            "FIND_FILE": self._plan_find_file,
            "READ_FILE": self._plan_read_file,
            "FIND_PROCESS": self._plan_find_process,
            "FIND_PORT_OWNER": self._plan_find_port_owner,
            "FIND_PROCESS_PORT": self._plan_find_process_port,
            "FIND_CONFIG": self._plan_find_config,
            "INSPECT_RUNTIME": self._plan_inspect_runtime,
            "TRACE_PROCESS": self._plan_trace_process,
        }[goal]
        return builder(difficulty, fault_kind)

    def finalize(self, plan: EpisodePlan, world: Any, facts: dict[str, Any]) -> Task:
        """世界建成后,把任务参数落地(参数值取自世界事实,而非凭空指定)。"""
        params: dict[str, Any] = {}
        if plan.goal in ("FIND_FILE", "READ_FILE", "FIND_CONFIG"):
            if plan.teach.get("suffix") is not None:
                # Phase 10 §十二:suffix 变体(不含 filename)
                params = {
                    "directory": plan.teach["task_directory"],
                    "suffix": plan.teach["suffix"],
                }
            else:
                params = {
                    "filename": plan.teach["filename"],
                    "directory": plan.teach["task_directory"],
                }
        elif plan.goal == "LIST_DIRECTORY":
            params = {"directory": plan.teach["target_directory"]}
        elif plan.goal == "FIND_PROCESS":
            params = {"name": plan.teach["proc_name"]}
            if plan.teach.get("discriminator") == "user":
                params["user"] = plan.teach["discriminator_value"]
            elif plan.teach.get("discriminator") == "cwd":
                params["cwd"] = plan.teach["discriminator_value"]
        elif plan.goal == "FIND_PORT_OWNER":
            params = {"port": facts["target_process_port"]}
            plan.teach["port"] = facts["target_process_port"]
        elif plan.goal == "FIND_PROCESS_PORT":
            params = {"pid": facts["target_process_pid"]}
            plan.teach["pid"] = facts["target_process_pid"]
        elif plan.goal == "INSPECT_RUNTIME":
            params = {"name": plan.teach["runtime_name"]}
            if plan.teach.get("runtime_version"):
                params["version"] = plan.teach["runtime_version"]
        elif plan.goal == "TRACE_PROCESS":
            params = {"service": plan.teach["service_name"]}
            if plan.teach.get("deep"):
                params["include_file_content"] = True
        task = Task(goal=plan.goal, parameters=params)
        plan.task = task
        return task

    # -- 各 goal 的计划 --------------------------------------------------------
    def _pick_app_dir(self, depth: int) -> str:
        """挑一个存在可达父链的应用目录(depth=1 顶层,2 嵌套一层)。"""
        rng = self.rng
        app = rng.choice(self.u["apps"])
        root = rng.choice([self.u["app_root"], self.u["node_root"], "/opt"])
        if depth <= 1:
            return f"{root}/{app}"
        return f"{root}/{app}/{rng.choice(['conf', 'config', 'etc', 'settings'])}"

    def _pick_top_dir(self, exclude: tuple[str, ...] = ()) -> str:
        """挑一个顶层目录(bootstrap 可见,教师可直接列出)。"""
        cands = [d for d in self.u["top_dirs"] if d not in exclude]
        return self.rng.choice(cands)

    def _searchable_target_dirs(self) -> list[str]:
        """提示失效任务的候选存放目录(与 GT 搜索偏好列表一致,全部顶层)。"""
        u = self.u
        return [u["backup_dir"], u["app_root"], u["data_dir"]]

    def _plan_find_file(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        # Phase 10 §十二:35% 的 FIND_FILE 走 suffix 变体(真实机器"找 .py 文件"的表述)
        if rng.random() < 0.35:
            return self._plan_find_file_suffix(difficulty, fault_kind)
        req = BuildRequest(stack_kinds=["web-python", "database"])
        fault = self._fault_or_none(rng, difficulty, fault_kind,
                                    allowed={"timeout_list", "empty_dir_decoy", "stale_dir_hint",
                                             "permission_denied_list", "invalid_target_inject"})
        backup = self.u["backup_dir"]
        teach: dict[str, Any] = {}
        hint_failure = fault is not None and fault["kind"] in (
            "timeout_list", "empty_dir_decoy", "stale_dir_hint", "permission_denied_list")

        if hint_failure:
            # 提示目录失效家族:目标文件全局唯一,位于某个顶层目录;教师按规范顺序搜索
            filename = rng.choice(SEARCHABLE_FILENAMES)
            real_dir = rng.choice(self._searchable_target_dirs())
            self._add_file(req, f"{real_dir}/{filename}", owner="deploy")
            req.apps.append({"kind": "web-python"})
            if fault["kind"] == "timeout_list":
                hint_dir = self._pick_top_dir(exclude=(real_dir, backup))
                req.target_dirs.append({"path": hint_dir, "huge": True})
            elif fault["kind"] == "permission_denied_list":
                hint_dir = self._pick_top_dir(exclude=(real_dir, backup))
                req.target_dirs.append({"path": hint_dir, "mode": 0o700, "owner": "root"})
            elif fault["kind"] == "empty_dir_decoy":
                hint_dir = rng.choice(self.u["decoy_dirs"])
                req.empty_dirs.append(hint_dir)
            else:  # stale_dir_hint:提示目录里有其他文件但没有目标
                hint_dir = rng.choice(self.u["decoy_dirs"])
                for filler in ("notes.txt", "handover.md"):
                    self._add_file(req, f"{hint_dir}/{filler}", owner="deploy")
            teach.update({"filename": filename, "task_directory": hint_dir,
                          "target_path": f"{real_dir}/{filename}", "hint_failure": fault["kind"]})
        else:
            filename = rng.choice(FILENAMES)
            teach["filename"] = filename
            if difficulty == "easy":
                target_dir = self._pick_top_dir(exclude=(backup,))
            else:
                target_dir = self._pick_app_dir(2 if difficulty in ("medium", "hard") else 1)
            self._add_file(req, f"{target_dir}/{filename}", owner="deploy")
            req.apps.append({"kind": "web-python"})
            teach.update({"task_directory": target_dir, "target_path": f"{target_dir}/{filename}"})
            if fault and fault["kind"] == "invalid_target_inject":
                teach["inject_invalid_target"] = True
            # 同名/近似名干扰(规范 14 节):目标在提示目录内可精确定位
            n_same = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
            for path in rng.sample(self.u["decoy_dirs"] + [backup], k=min(n_same, 4)):
                self._add_file(req, f"{path}/{filename}", owner="deploy")
            if difficulty in ("medium", "hard"):
                base_name, dot, ext = filename.rpartition(".")
                variant = f"{base_name}.old.{ext}" if dot else f"{filename}.bak"
                self._add_file(req, f"{target_dir}/{variant}", owner="deploy")
        if difficulty == "easy":
            req.cwd = rng.choice([teach["task_directory"],
                                  self.u["top_dirs"][0],
                                  self.u["home_root"] + "/" + rng.choice(self.u["users"])])
        else:
            req.cwd = rng.choice([self.u["top_dirs"][0],
                                  self.u["home_root"] + "/" + rng.choice(self.u["users"]),
                                  self.u["backup_dir"]])
        teach["decoy_paths"] = [f["path"] for f in req.target_files
                                if f["path"] != teach.get("target_path")]
        return EpisodePlan(goal="FIND_FILE", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_find_file_suffix(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        """Phase 10 §十二:按后缀查找(FIND_FILE 的 suffix 变体)。

        目标目录选在 data_dir 下的专用子目录 —— 背景应用栈不写入此处,
        因此目录内同后缀文件集合只由本计划决定,GT 与教师可确定性对齐。
        """
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        # suffix 变体只注入 invalid_target 故障(其余故障家族的搜索语义不适用)
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed={"invalid_target_inject"})
        suffix = rng.choice(SUFFIXES)
        data_dir = self.u["data_dir"]
        if difficulty == "easy":
            target_dir = data_dir
        elif difficulty == "medium":
            target_dir = f"{data_dir}/reports"
        else:
            target_dir = f"{data_dir}/archive/2026"
        pool = SUFFIX_FILENAMES[suffix]
        n_target = 1 if difficulty == "easy" else rng.randint(1, 2)
        picked = rng.sample(pool, k=min(n_target, len(pool)))
        for fname in picked:
            self._add_file(req, f"{target_dir}/{fname}", owner="deploy")
        req.apps.append({"kind": "web-python"})
        teach: dict[str, Any] = {"suffix": suffix, "task_directory": target_dir,
                                 "target_path": f"{target_dir}/{sorted(picked)[0]}"}
        if fault and fault["kind"] == "invalid_target_inject":
            teach["inject_invalid_target"] = True
        # 其他目录放同后缀干扰(目录过滤后不影响答案,但让 list 结果更真实)
        n_decoy = {"easy": 1, "medium": 2, "hard": 3}[difficulty]
        decoy_pool = [d for d in self.u["decoy_dirs"] if d != target_dir]
        for path in rng.sample(decoy_pool, k=min(n_decoy, len(decoy_pool))):
            self._add_file(req, f"{path}/{rng.choice(pool)}", owner="deploy")
        # cwd 与目标目录不同,强制模型先导航再列目录
        req.cwd = self._pick_top_dir(exclude=(target_dir,))
        teach["decoy_paths"] = [f["path"] for f in req.target_files
                                if not f["path"].startswith(target_dir + "/")]
        return EpisodePlan(goal="FIND_FILE", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_list_directory(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        """Phase 10 §十二:LIST_DIRECTORY(真实机器最基础的只读任务)。

        目标是一个目录;easy 用顶层目录,medium/hard 用应用目录(需先列父目录揭示)。
        """
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed={"invalid_target_inject"})
        if difficulty == "easy":
            target_dir = self._pick_top_dir()
        else:
            target_dir = self._pick_app_dir(2 if difficulty == "hard" else 1)
        # 放若干文件进去,保证列目录有内容(与背景栈同名时复用)
        for fname in rng.sample(FILENAMES, k=rng.randint(2, 4)):
            self._add_file(req, f"{target_dir}/{fname}", owner="deploy")
        req.apps.append({"kind": "web-python"})
        teach: dict[str, Any] = {"target_directory": target_dir}
        if fault and fault["kind"] == "invalid_target_inject":
            teach["inject_invalid_target"] = True
        # cwd 与目标目录不同(easy 除外),让"列出指定目录"与"列出 cwd"区分开
        req.cwd = target_dir if difficulty == "easy" else self._pick_top_dir(exclude=(target_dir,))
        return EpisodePlan(goal="LIST_DIRECTORY", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_read_file(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        allowed = {"permission_denied_read", "timeout_list", "stale_dir_hint", "invalid_target_inject"}
        if difficulty == "hard" and fault_kind is None:
            fault_kind = "permission_denied_read"  # 硬 READ_FILE 默认带恢复链
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed=allowed)
        backup = self.u["backup_dir"]
        teach: dict[str, Any] = {}
        hint_failure = fault is not None and fault["kind"] in ("timeout_list", "stale_dir_hint")

        if fault and fault["kind"] == "permission_denied_read":
            filename = rng.choice(FILENAMES)
            target_dir = self._pick_app_dir(1)
            self._add_file(req, f"{target_dir}/{filename}", owner="root", mode=0o600)
            self._add_file(req, f"{backup}/{filename}", owner="deploy")  # 可读镜像(内容一致)
            req.apps.append({"kind": "web-python"})
            req.agent_user = rng.choice([u for u in self.u["users"] if u != "root"])
            teach.update({"filename": filename, "task_directory": target_dir,
                          "target_path": f"{target_dir}/{filename}",
                          "mirror_path": f"{backup}/{filename}", "answer_path": f"{backup}/{filename}"})
        elif hint_failure:
            filename = rng.choice(SEARCHABLE_FILENAMES)
            real_dir = rng.choice(self._searchable_target_dirs())
            self._add_file(req, f"{real_dir}/{filename}", owner="deploy")
            req.apps.append({"kind": "web-python"})
            if fault["kind"] == "timeout_list":
                hint_dir = self._pick_top_dir(exclude=(real_dir, backup))
                req.target_dirs.append({"path": hint_dir, "huge": True})
            else:
                hint_dir = rng.choice(self.u["decoy_dirs"])
                for filler in ("notes.txt", "handover.md"):
                    self._add_file(req, f"{hint_dir}/{filler}", owner="deploy")
            teach.update({"filename": filename, "task_directory": hint_dir,
                          "target_path": f"{real_dir}/{filename}", "hint_failure": fault["kind"]})
        else:
            filename = rng.choice(FILENAMES)
            large = difficulty in ("medium", "hard") and rng.random() < self.large_file_prob
            if difficulty == "easy":
                target_dir = self._pick_top_dir(exclude=(backup,))
            else:
                target_dir = self._pick_app_dir(2)
            self._add_file(req, f"{target_dir}/{filename}", owner="deploy", large=large)
            req.apps.append({"kind": "web-python"})
            teach.update({"filename": filename, "task_directory": target_dir,
                          "target_path": f"{target_dir}/{filename}", "large": large})
            if fault and fault["kind"] == "invalid_target_inject":
                teach["inject_invalid_target"] = True
            n_same = 0 if difficulty == "easy" else 2
            for path in rng.sample(self.u["decoy_dirs"], k=min(n_same, 3)):
                self._add_file(req, f"{path}/{filename}", owner="deploy")
        if difficulty == "easy":
            req.cwd = teach["task_directory"]
        else:
            req.cwd = rng.choice([self.u["top_dirs"][0],
                                  self.u["home_root"] + "/" + rng.choice(self.u["users"])])
        return EpisodePlan(goal="READ_FILE", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_find_process(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python", "database"])
        fault = self._fault_or_none(rng, difficulty, fault_kind,
                                    allowed={"dead_end_inspect", "invalid_target_inject"})
        name = rng.choice(UNIQUE_PROC_NAMES)
        teach: dict[str, Any] = {"proc_name": name}

        cwd = self._pick_app_dir(1)
        if difficulty == "easy":
            discriminator, value = None, None
        elif difficulty == "medium":
            discriminator, value = "user", rng.choice([u for u in self.u["users"] if u != "root"])
        else:
            discriminator, value = "cwd", cwd

        req.target_process = {
            "name": name, "user": value if discriminator == "user" else None,
            "cwd_path": cwd, "port": None, "runtime": "python" if name in ("python3", "gunicorn") else None,
        }
        n_decoys = {"easy": 0, "medium": 2, "hard": 3}[difficulty]
        for i in range(n_decoys):
            req.decoy_processes.append({
                "name": name,
                "user": value if discriminator == "user" and i > 0 else rng.choice(self.u["users"]),
                "cwd_path": self._pick_app_dir(1) if discriminator == "cwd" else self._pick_app_dir(1),
                "port": None,
            })
        if discriminator == "cwd":
            # 保证干扰进程 cwd 与目标不同
            for dp in req.decoy_processes:
                while dp["cwd_path"] == cwd:
                    dp["cwd_path"] = self._pick_app_dir(1)
        if discriminator == "user":
            # 干扰进程用其他用户,保证判别唯一
            others = [u for u in self.u["users"] if u != value]
            for dp in req.decoy_processes:
                dp["user"] = rng.choice(others)
        req.cwd = cwd
        teach.update({"discriminator": discriminator, "discriminator_value": value,
                      "dead_end": bool(fault and fault["kind"] == "dead_end_inspect")})
        return EpisodePlan(goal="FIND_PROCESS", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_find_port_owner(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python", "database", "nginx"])
        if difficulty == "hard" and fault_kind is None:
            fault_kind = "dead_end_inspect"  # 硬任务默认含同名进程死端检查
        fault = self._fault_or_none(rng, difficulty, fault_kind,
                                    allowed={"invalid_target_inject", "dead_end_inspect"})
        name = rng.choice(COMMON_PROC_NAMES)
        cwd = self._pick_app_dir(1)
        req.target_process = {"name": name, "cwd_path": cwd, "port": None, "runtime": "python" if name != "node" else "node"}
        teach: dict[str, Any] = {"owner_name": name}
        n_decoys = {"easy": 0, "medium": 2, "hard": 3}[difficulty]
        for _ in range(n_decoys):
            req.decoy_processes.append({"name": name, "cwd_path": self._pick_app_dir(1), "port": None})
        req.cwd = cwd
        return EpisodePlan(goal="FIND_PORT_OWNER", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_find_process_port(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python", "database"])
        if difficulty == "hard" and fault_kind is None:
            fault_kind = "dead_end_inspect"
        fault = self._fault_or_none(rng, difficulty, fault_kind,
                                    allowed={"invalid_target_inject", "dead_end_inspect"})
        name = rng.choice(["python3", "gunicorn", "node"])
        cwd = self._pick_app_dir(1)
        req.target_process = {"name": name, "cwd_path": cwd, "port": None, "runtime": "python" if name != "node" else "node"}
        n_decoys = {"easy": 0, "medium": 2, "hard": 3}[difficulty]
        for _ in range(n_decoys):
            req.decoy_processes.append({"name": name, "cwd_path": self._pick_app_dir(1), "port": None})
        req.cwd = cwd
        return EpisodePlan(goal="FIND_PROCESS_PORT", difficulty=difficulty, fault=fault, request=req, teach={})

    def _plan_find_config(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed={"invalid_target_inject"})
        filename = rng.choice(CONFIG_NAMES)
        backup = self.u["backup_dir"]
        target_dir = self._pick_app_dir(2 if difficulty in ("medium", "hard") else 1)
        teach: dict[str, Any] = {"filename": filename}

        req.target_files.append({"path": f"{target_dir}/{filename}", "owner": "deploy"})
        teach.update({"task_directory": target_dir, "target_path": f"{target_dir}/{filename}"})

        # 规范 14 节:强混淆配置家族
        base_name, dot, ext = filename.rpartition(".")
        variants = [f"{base_name}.old.{ext}", f"{base_name}.bak.{ext}", f"{base_name}.dist.{ext}"]
        for v in rng.sample(variants, k=2 if difficulty == "easy" else 3):
            self._add_file(req, f"{target_dir}/{v}", owner="deploy")
        for path in rng.sample(self.u["decoy_dirs"] + [backup, "/etc"], k=3):
            if self.world_has(req, path):
                continue
            self._add_file(req, f"{path}/{filename}", owner="deploy")
        wrong_ext = f"{base_name}.json" if ext != "json" else f"{base_name}.yaml"
        self._add_file(req, f"{target_dir}/{wrong_ext}", owner="deploy")
        req.cwd = target_dir
        return EpisodePlan(goal="FIND_CONFIG", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_inspect_runtime(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed={"invalid_target_inject"})
        name = rng.choice(["python", "node"])
        versions = list(self.u.get("py_versions", ["3.11.0"])) if name == "python" else list(self.u["node_versions"])
        version = rng.choice(versions)
        teach: dict[str, Any] = {"runtime_name": name, "runtime_version": None}
        if difficulty in ("medium", "hard"):
            teach["runtime_version"] = version
            # 同名不同版本干扰
            others = [v for v in versions if v != version][: 2 if difficulty == "hard" else 1]
            for v in others:
                req.decoy_runtimes.append({"name": name, "version": v, "path": f"/opt/{name}-{v}/bin/{name}"})
        else:
            req.target_runtime = None  # easy:任意同名运行时即可,取 runtime.list 结果中的第一个
        if difficulty == "hard":
            # 进程中介:先找使用该运行时的进程
            cwd = self._pick_app_dir(1)
            req.target_process = {"name": "python3" if name == "python" else "node",
                                  "cwd_path": cwd, "port": None, "runtime": name}
            req.cwd = cwd
            teach["via_process"] = True
        if teach["runtime_version"]:
            req.target_runtime = {"name": name, "version": version}
        return EpisodePlan(goal="INSPECT_RUNTIME", difficulty=difficulty, fault=fault, request=req, teach=teach)

    def _plan_trace_process(self, difficulty: str, fault_kind: Optional[str]) -> EpisodePlan:
        rng = self.rng
        req = BuildRequest(stack_kinds=["web-python"])
        fault = self._fault_or_none(rng, difficulty, fault_kind, allowed={"invalid_target_inject"})
        app = rng.choice(self.u["apps"])
        svc_name = app
        cwd = self._pick_app_dir(1)
        proc_name = "python3" if rng.random() < 0.6 else "gunicorn"
        open_file = f"{cwd}/{rng.choice(['config.yaml', 'app.conf', 'logging.yaml'])}"
        req.target_process = {"name": proc_name, "cwd_path": cwd, "port": None, "open_file": open_file,
                              "runtime": "python"}
        req.target_service = {"name": svc_name, "process_name": proc_name}
        n_decoys = 1 if difficulty == "easy" else 2
        for suffix in ["-worker", "-exporter", "-monitor"]:
            if len(req.decoy_services) >= n_decoys:
                break
            req.decoy_services.append({"name": app + suffix, "status": rng.choice(["running", "stopped"]),
                                       "process_name": None})
        teach = {"service_name": svc_name, "deep": difficulty != "easy"}
        req.cwd = cwd
        return EpisodePlan(goal="TRACE_PROCESS", difficulty=difficulty, fault=fault, request=req, teach=teach)

    # -- 工具 -----------------------------------------------------------------
    def _add_file(self, req: BuildRequest, path: str, **kw: Any) -> None:
        """追加文件请求(路径去重;默认 0o644 保证 agent 可读,保护文件显式覆盖)。"""
        if any(f["path"] == path for f in req.target_files):
            return
        kw.setdefault("mode", 0o644)
        req.target_files.append({"path": path, **kw})

    def _fault_or_none(
        self, rng: random.Random, difficulty: str, fault_kind: Optional[str], allowed: set[str]
    ) -> Optional[dict[str, Any]]:
        if fault_kind is None:
            return None
        if fault_kind not in allowed:
            return None
        return {"kind": fault_kind}

    @staticmethod
    def world_has(req: BuildRequest, path: str) -> bool:
        return any(f["path"] == path for f in req.target_files)
