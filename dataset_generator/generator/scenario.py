"""Scenario Generator(规范 3/11 节):构造逻辑自洽的合成机器世界。

所有实体/关系随机生成但满足一致性:
- 进程 listens_on 的端口 ⟺ 该进程 opens 的 socket listens_on 该端口;
- 文件/目录 located_in 其父目录,父目录 contains 子项;
- 进程 cwd 指向真实目录;python/node 进程 uses_runtime 对应运行时;
- 文件 content 长度 == size;mode/owner 决定 agent(非 root 时)能否读/列。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from ldm.world.entity import Entity

from dataset_generator.world import entities as ent
from dataset_generator.world.relations import rel
from dataset_generator.world.state import SyntheticWorld

# ---------------------------------------------------------------------------
# 实体宇宙(train/valid 与 test 使用不同词汇表,防模板记忆;规范 19 节)
# ---------------------------------------------------------------------------

UNIVERSES: dict[str, dict[str, Any]] = {
    "train": {
        "hostnames": ["web-01", "app-node-2", "core-7", "edge-12", "lab-box", "prod-3", "staging-1"],
        "users": ["deploy", "alice", "www-data", "svc-account", "ops", "build"],
        "groups": ["staff", "deployers", "operators", "webadmin"],
        "apps": ["orders-api", "billing-web", "inventory", "search-svc", "reporting", "notify"],
        "dbs": ["postgres", "redis", "mysql", "mongo"],
        "web_ports": [8000, 8080, 8001, 8888, 5000, 3000, 4000, 9000],
        "db_ports": {"postgres": 5432, "redis": 6379, "mysql": 3306, "mongo": 27017},
        "top_dirs": ["/app", "/etc", "/home", "/opt", "/tmp", "/var", "/usr", "/backup", "/data", "/srv"],
        "home_root": "/home",
        "backup_dir": "/backup",
        "app_root": "/app",
        "data_dir": "/data",
        "node_root": "/srv",
        "decoy_dirs": ["/tmp", "/exports", "/old", "/scratch", "/staging"],
        "py_versions": ["3.9.18", "3.10.12", "3.11.7", "3.12.3"],
        "node_versions": ["18.19.0", "20.11.1", "22.2.0"],
    },
    "test": {
        "hostnames": ["kite-9", "harbor-4", "atlas-2", "beacon-6", "cedar-1", "delta-8"],
        "users": ["jenkins", "maria", "tomcat", "service-ci", "netops", "runner"],
        "groups": ["ci-build", "release", "net-team", "appowners"],
        "apps": ["cargo-portal", "ledger-sync", "image-store", "queue-worker", "metrics-hub", "gateway"],
        "dbs": ["postgres", "redis", "mariadb", "etcd"],
        "web_ports": [8100, 8181, 5050, 3200, 9101, 7070, 6100, 4200],
        "db_ports": {"postgres": 5544, "redis": 6479, "mariadb": 3406, "etcd": 2799},
        "top_dirs": ["/apps", "/etc", "/users", "/opt", "/tmp", "/var", "/usr", "/backups", "/store", "/service"],
        "home_root": "/users",
        "backup_dir": "/backups",
        "app_root": "/apps",
        "data_dir": "/store",
        "node_root": "/service",
        "decoy_dirs": ["/tmp", "/exports", "/legacy", "/outbox", "/spool"],
        "py_versions": ["3.9.5", "3.10.4", "3.11.1", "3.12.0"],
        "node_versions": ["18.16.1", "20.5.0", "21.7.3"],
    },
    # Phase 9 Test B 用:与 train/test 完全不相交的全新宇宙
    # (新主机名/用户/应用/路径根/端口段/版本;universe 名称 "unseen")
    "unseen": {
        "hostnames": ["zephyr-3", "quasar-8", "onyx-5", "lumen-2", "vanta-7", "cobalt-4"],
        "users": ["priya", "dkou", "sysrel", "octo-ci", "nightops", "helios"],
        "groups": ["platform", "sre-core", "release-eng", "observers"],
        "apps": ["aurora-web", "tokenforge", "vaultkeeper", "signal-relay", "orbit-sched", "pinewood"],
        "dbs": ["pgbouncer", "tarantool", "scylla", "neo4j"],
        "web_ports": [7300, 7455, 6880, 5590, 9210, 6060, 4470, 3550],
        "db_ports": {"pgbouncer": 6688, "tarantool": 3312, "scylla": 9160, "neo4j": 7687},
        "top_dirs": ["/platform", "/etc", "/people", "/opt", "/tmp", "/var", "/usr", "/snapshots", "/vault", "/stack"],
        "home_root": "/people",
        "backup_dir": "/snapshots",
        "app_root": "/platform",
        "data_dir": "/vault",
        "node_root": "/stack",
        "decoy_dirs": ["/tmp", "/exports", "/attic", "/drafts", "/coldstore"],
        "py_versions": ["3.8.19", "3.10.14", "3.11.9", "3.13.1"],
        "node_versions": ["18.20.4", "20.17.0", "22.9.1"],
    },
    # Phase 10.7 专用:错题挖掘宇宙(硬题回灌的矿场)。
    # 存在的理由:模型的失败模式("提前 finish"、"同类型错实体")只在**没见过的世界**上暴露 ——
    # 同世界的 valid 上它几乎不犯错,挖不到东西。而现有异世界集合(U1 的 test、U2 的 unseen)
    # 都还要留作评测集,拿它们挖矿 = 用测试集训练。
    # 所以单开一个宇宙专门挖矿,让 U1-test 与 U2-test 都保持纯净。
    # 与 train / test / unseen 的主机名、用户、应用、路径根、端口段、版本全部不相交。
    "mine": {
        "hostnames": ["sierra-5", "marble-9", "indigo-1", "falcon-7", "prism-2", "tundra-4"],
        "users": ["nadia", "ci-runner", "jdoe", "svc-mesh", "argo", "watchtower"],
        "groups": ["mesh-ops", "core-infra", "app-team", "dataops"],
        "apps": ["hydra-gateway", "bramble-api", "cinder-store", "mosaic-svc", "tessera-auth", "zenith-queue"],
        "dbs": ["cockroach", "keydb", "vitess", "dgraph"],
        "web_ports": [8600, 8742, 6310, 5120, 9455, 6620, 7180, 3905],
        "db_ports": {"cockroach": 26257, "keydb": 6329, "vitess": 3351, "dgraph": 9080},
        "top_dirs": ["/workloads", "/etc", "/accounts", "/opt", "/tmp", "/var", "/usr", "/archives", "/reservoir", "/cluster"],
        "home_root": "/accounts",
        "backup_dir": "/archives",
        "app_root": "/workloads",
        "data_dir": "/reservoir",
        "node_root": "/cluster",
        "decoy_dirs": ["/tmp", "/exports", "/dormant", "/intake", "/coldspill"],
        "py_versions": ["3.9.13", "3.10.8", "3.11.5", "3.12.6"],
        "node_versions": ["18.18.2", "20.9.0", "21.6.1"],
    },
}

_OS_POOL = [("linux", "Ubuntu 22.04"), ("linux", "Debian 12"), ("linux", "Rocky Linux 9.3")]
_ARCH_POOL = ["x86_64", "x86_64", "aarch64"]


def _iso_time(rng: random.Random) -> str:
    base = datetime(2026, 8, 1, tzinfo=timezone.utc) + timedelta(
        days=rng.randint(0, 40), minutes=rng.randint(0, 1440)
    )
    return base.strftime("%Y-%m-%dT%H:%M:%SZ")


def _rand_mode_file(rng: random.Random) -> int:
    return rng.choice([0o644, 0o644, 0o664, 0o600, 0o640])


def _rand_mode_dir(rng: random.Random) -> int:
    return rng.choice([0o755, 0o755, 0o775])


def file_content(name: str, app: str | None, port: int | None, rng: random.Random) -> str:
    """按扩展名生成短小、结构化的文件内容。"""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    app = app or "service"
    if ext == "yaml" or ext == "yml":
        return (
            f"application: {app}\nport: {port if port is not None else 8080}\n"
            f"log_level: {rng.choice(['info', 'warning', 'debug'])}\nworkers: {rng.randint(1, 8)}\n"
        )
    if ext == "json":
        return (
            f'{{"application": "{app}", "port": {port if port is not None else 8080}, '
            f'"debug": {str(rng.random() < 0.3).lower()}}}\n'
        )
    if ext in ("conf", "ini", "cfg"):
        return f"[server]\napplication = {app}\nport = {port if port is not None else 8080}\ntimeout = 30\n"
    if ext == "env":
        return f"APP_NAME={app}\nPORT={port if port is not None else 8080}\nLOG_LEVEL=info\n"
    if ext == "py":
        return f"# {app} entrypoint\nPORT = {port if port is not None else 8080}\n\ndef main():\n    ...\n"
    if ext == "js":
        return f"// {app}\nconst port = {port if port is not None else 8080};\nmodule.exports = {{ port }};\n"
    if ext == "log":
        lines = []
        for i in range(rng.randint(3, 8)):
            ts = _iso_time(rng)
            lines.append(f"{ts} INFO {app} request handled seq={i}")
        return "\n".join(lines) + "\n"
    if ext == "md":
        return f"# {app}\n\nInternal service. Default port: {port if port is not None else 8080}.\n"
    if ext == "txt":
        return f"{app} notes:\n- config lives next to the binary\n- restart after changes\n"
    if ext == "service":
        return f"[Unit]\nDescription={app} service\n\n[Service]\nExecStart=/usr/bin/python3 /app/{app}/main.py\n"
    if name == "requirements.txt":
        return "flask==2.3.2\ngunicorn==21.2.0\nrequests==2.31.0\n"
    if name == "package.json":
        return f'{{"name": "{app}", "version": "1.{rng.randint(0, 9)}.{rng.randint(0, 9)}", "private": true}}\n'
    return f"{app} data blob #{rng.randint(1000, 9999)}\n"


def large_content(name: str, app: str | None, rng: random.Random, target_size: int = 6000) -> str:
    """生成约 target_size 字节的日志型内容,用于训练 offset/limit 分块读取。"""
    app = app or "service"
    parts = []
    total = 0
    i = 0
    while total < target_size:
        line = f"2026-09-{(i % 28) + 1:02d}T10:{i % 60:02d}:00Z INFO {app} event seq={i} status=ok\n"
        parts.append(line)
        total += len(line)
        i += 1
    return "".join(parts)


@dataclass
class BuildRequest:
    """世界构建请求(由 TaskGenerator 依任务需要拼装;字段全部可选)。"""

    agent_user: Optional[str] = None
    cwd: Optional[str] = None
    apps: list[dict[str, Any]] = field(default_factory=list)          # 背景应用栈
    target_files: list[dict[str, Any]] = field(default_factory=list)  # 目标/镜像/干扰文件
    target_dirs: list[dict[str, Any]] = field(default_factory=list)   # 特殊目录(huge 等)
    empty_dirs: list[str] = field(default_factory=list)
    target_process: Optional[dict[str, Any]] = None                   # 目标进程(name/user/cwd/port/open_file)
    decoy_processes: list[dict[str, Any]] = field(default_factory=list)
    target_service: Optional[dict[str, Any]] = None                   # 目标服务(name/process_name)
    decoy_services: list[dict[str, Any]] = field(default_factory=list)
    target_runtime: Optional[dict[str, Any]] = None                   # 目标运行时(name/version)
    decoy_runtimes: list[dict[str, Any]] = field(default_factory=list)
    stale_pid: Optional[int] = None                                    # 陈旧 PID 提示(进程已不存在)
    stack_kinds: list[str] = field(default_factory=lambda: ["web-python", "database", "nginx"])


class ScenarioBuilder:
    """按 BuildRequest 构建一个 SyntheticWorld。"""

    def __init__(self, rng: random.Random, universe: dict[str, Any], id_range: tuple[int, int]):
        self.rng = rng
        self.u = universe
        self.allocator = ent.IdAllocator(rng, base_range=id_range)
        self.world = SyntheticWorld()
        self.used_ports: set[int] = set()
        self.used_pids: set[int] = set()
        self.used_service_names: set[str] = {"ssh"}
        self.facts: dict[str, Any] = {}

    # -- 基础分配 -----------------------------------------------------------
    def _alloc_port(self, preferred: int | None = None, pool: list[int] | None = None) -> int:
        rng = self.rng
        if preferred is not None and preferred not in self.used_ports:
            self.used_ports.add(preferred)
            return preferred
        candidates = [p for p in (pool or self.u["web_ports"]) if p not in self.used_ports]
        if not candidates:
            candidates = [p for p in range(20000, 40000) if p not in self.used_ports]
        port = rng.choice(candidates)
        self.used_ports.add(port)
        return port

    def _alloc_pid(self) -> int:
        while True:
            pid = self.rng.randint(300, 9800)
            if pid not in self.used_pids:
                self.used_pids.add(pid)
                return pid

    def _pick_user(self, preferred: str | None = None) -> str:
        if preferred:
            return preferred
        return self.rng.choice(self.u["users"])

    def _dir(self, path: str, mode: int | None = None, owner: str | None = None) -> Entity:
        e = self.world.by_path(path)
        if e is not None:
            return e
        # 递归补齐祖先目录(创建文件/目录前其父链必须存在)
        if path != "/":
            parent_path = path.rstrip("/").rsplit("/", 1)[0] or "/"
            if self.world.by_path(parent_path) is None:
                self._dir(parent_path)
        mode = mode if mode is not None else _rand_mode_dir(self.rng)
        owner = owner if owner is not None else self._pick_user()
        parent = self.world.parent_dir_of(path)
        d = ent.make_directory(self.allocator, path, {"mode": mode, "owner": owner, "modified": _iso_time(self.rng)})
        self.world.add(d)
        if parent is not None:
            self.world.link(d.id, "located_in", parent.id)
            self.world.link(parent.id, "contains", d.id)
        return d

    def _file(
        self,
        path: str,
        owner: str | None = None,
        mode: int | None = None,
        content: str | None = None,
        large: bool = False,
        app: str | None = None,
        port: int | None = None,
    ) -> Entity:
        if self.world.by_path(path) is not None:
            raise ValueError(f"path already exists: {path}")
        parent_path = path.rstrip("/").rsplit("/", 1)[0] or "/"
        if self.world.by_path(parent_path) is None:
            self._dir(parent_path)
        owner = owner if owner is not None else self._pick_user()
        mode = mode if mode is not None else _rand_mode_file(self.rng)
        name = path.rstrip("/").rsplit("/", 1)[-1]
        if content is None:
            content = large_content(name, app, self.rng) if large else file_content(name, app, port, self.rng)
        f = ent.make_file(
            self.allocator,
            path,
            {
                "size": len(content),
                "mode": mode,
                "owner": owner,
                "content": content,
                "modified": _iso_time(self.rng),
            },
        )
        self.world.add(f)
        parent = self.world.parent_dir_of(path)
        if parent is not None:
            self.world.link(f.id, "located_in", parent.id)
            self.world.link(parent.id, "contains", f.id)
        return f

    def _process(
        self,
        name: str,
        user: str,
        cwd_path: str,
        exe: str | None = None,
        parent: Entity | None = None,
        open_file_ids: list[str] | None = None,
    ) -> Entity:
        pid = self._alloc_pid()
        exe = exe or f"/usr/bin/{name}"
        p = ent.make_process(
            self.allocator,
            {
                "pid": pid,
                "name": name,
                "user": user,
                "state": self.rng.choice(["running", "running", "sleeping"]),
                "ppid": parent.attributes.get("pid") if parent is not None else None,
                "cmdline": f"{exe} {' '.join(self.rng.sample(['--config', '/etc/defaults', '--verbose'], self.rng.randint(0, 2)))}".strip(),
                "exe": exe,
                "cwd": cwd_path,
                "open_files": open_file_ids or [],
                "started": _iso_time(self.rng),
            },
        )
        self.world.add(p)
        self.world.link("machine:1", "runs", p.id)
        if parent is not None:
            self.world.link(p.id, "child_of", parent.id)
            self.world.link(parent.id, "parent_of", p.id)
        cwd_dir = self.world.by_path(cwd_path)
        if cwd_dir is not None:
            self.world.link(p.id, "located_in", cwd_dir.id)
            self.world.link(cwd_dir.id, "contains", p.id)
        return p

    def _listen(self, proc: Entity, port_number: int, protocol: str = "tcp") -> Entity:
        port_e = ent.make_port(self.allocator, port_number, protocol)
        self.world.add(port_e)
        local_addr = self.rng.choice(["0.0.0.0", "127.0.0.1", "::"])
        sock = ent.make_socket(
            self.allocator,
            {
                "protocol": protocol,
                "local_addr": local_addr,
                "local_port": port_number,
                "remote_addr": None,
                "remote_port": None,
                "state": "listen",
            },
        )
        self.world.add(sock)
        self.world.link(proc.id, "opens", sock.id)
        self.world.link(sock.id, "listens_on", port_e.id)
        self.world.link(proc.id, "listens_on", port_e.id)
        return sock

    def _connect_out(self, proc: Entity, remote_ip: str, remote_port: int) -> Entity:
        sock = ent.make_socket(
            self.allocator,
            {
                "protocol": "tcp",
                "local_addr": "10.0.0.5",
                "local_port": self.rng.randint(40000, 60000),
                "remote_addr": remote_ip,
                "remote_port": remote_port,
                "state": "established",
            },
        )
        self.world.add(sock)
        self.world.link(proc.id, "opens", sock.id)
        ip_e = None
        for ip in self.world.by_type("ip_address"):
            if ip.attributes.get("address") == remote_ip:
                ip_e = ip
                break
        if ip_e is None:
            ip_e = ent.make_ip(self.allocator, remote_ip)
            self.world.add(ip_e)
        self.world.link(sock.id, "connected_to", ip_e.id)
        return sock


    def _file_or_existing(self, path: str, **kw: Any) -> Entity:
        """栈文件:已存在则复用(目标文件可能就是栈的一部分),否则创建。"""
        existing = self.world.by_path(path)
        if existing is not None:
            return existing
        return self._file(path, **kw)

    # -- 主构建流程 -----------------------------------------------------------
    def build(self, req: BuildRequest) -> tuple[SyntheticWorld, dict[str, Any]]:
        rng = self.rng
        u = self.u
        agent_user = req.agent_user or self._pick_user()

        os_name, os_version = rng.choice(_OS_POOL)
        cwd = req.cwd
        machine_attrs = {
            "os": os_name,
            "os_version": os_version,
            "arch": rng.choice(_ARCH_POOL),
            "hostname": rng.choice(u["hostnames"]),
            "cpu_count": rng.choice([2, 4, 8, 16, 32]),
            "memory_gb": rng.choice([4, 8, 16, 32, 64]),
            "user": agent_user,
            "cwd": cwd or "/",
        }
        machine = ent.make_machine(self.allocator, machine_attrs)
        self.world.add(machine)  # id 固定 machine:1

        # 用户与组
        sampled_users = dict.fromkeys(rng.sample(u["users"], k=min(3, len(u["users"]))))
        usernames = list(dict.fromkeys(["root", agent_user, *sampled_users]))
        user_entities: dict[str, Entity] = {}
        for uname in usernames:
            uid = 0 if uname == "root" else rng.randint(1000, 64000)
            ue = ent.make_user(
                self.allocator,
                {"username": uname, "uid": uid, "home": f"{u['home_root']}/{uname}" if uname != "root" else "/root",
                 "shell": "/bin/bash" if uname != "www-data" else "/usr/sbin/nologin"},
            )
            self.world.add(ue)
            user_entities[uname] = ue
        group_entities: dict[str, Entity] = {}
        for gname in dict.fromkeys([rng.choice(u["groups"]), rng.choice(u["groups"])]):
            ge = ent.make_group(self.allocator, {"groupname": gname, "gid": rng.randint(100, 60000)})
            self.world.add(ge)
            group_entities[gname] = ge
        for uname, ue in user_entities.items():
            g = rng.choice(list(group_entities.values()))
            self.world.link(ue.id, "belongs_to", g.id)

        # 目录骨架:根 + 顶层目录(+ 家目录)
        self._dir("/", mode=0o755, owner="root")
        for top in u["top_dirs"]:
            self._dir(top)
        for uname in usernames:
            if uname not in ("root",):
                self._dir(f"{u['home_root']}/{uname}", owner=uname, mode=0o750 if uname == agent_user else 0o755)
        for extra in u["decoy_dirs"]:
            self._dir(extra)
        if cwd and cwd != "/":
            self._dir(cwd)
        self.facts["backup_dir"] = u["backup_dir"]

        # 网卡与 IP
        iface_defs = [("lo", "127.0.0.1/8", "00:00:00:00:00:00", "up", "loopback")]
        mac = ":".join(f"{rng.randint(0, 255):02x}" for _ in range(6))
        ip_main = f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(2, 250)}"
        iface_defs.append((rng.choice(["eth0", "ens3", "enp0s3"]), f"{ip_main}/24", mac, "up", "ether"))
        if rng.random() < 0.4:
            iface_defs.append(("eth1", f"172.{rng.randint(16, 31)}.0.{rng.randint(2, 250)}/16",
                               ":".join(f"{rng.randint(0, 255):02x}" for _ in range(6)), "up", "ether"))
        for name, cidr, mac_addr, state, kind in iface_defs:
            ie = ent.make_interface(self.allocator, {"name": name, "mac": mac_addr, "state": state, "type": kind})
            self.world.add(ie)
            self.world.link("machine:1", "has_interface", ie.id)
            addr = cidr.split("/")[0]
            ip_e = ent.make_ip(self.allocator, addr, family="inet")
            self.world.add(ip_e)
            self.world.link(ie.id, "has_ip", ip_e.id)
        self.facts["main_ip"] = ip_main

        # 运行时(目标 + 干扰)
        runtime_version_pool = {
            "python": [f"3.{rng.randint(9, 12)}.{rng.randint(0, 9)}" for _ in range(2)] + u["py_versions"],
            "node": u["node_versions"],
            "java": ["17.0.9", "21.0.1"],
            "go": ["1.21.5", "1.22.0"],
        }
        runtime_names = ["python", "node"] + rng.sample(["java", "go", "ruby", "perl"], k=rng.randint(1, 2))
        seen_rt: set[tuple[str, str]] = set()
        for rt_name in runtime_names:
            version = rng.choice(runtime_version_pool.get(rt_name, ["1.0.0"]))
            if (rt_name, version) in seen_rt:
                continue
            seen_rt.add((rt_name, version))
            path = f"/usr/bin/{rt_name}{'' if rt_name != 'python' else '3'}"
            rt_e = ent.make_runtime(self.allocator, {"name": rt_name, "version": version, "path": path,
                                                     "vendor": "oss"})
            self.world.add(rt_e)
            rt_dir = self._dir(f"/usr/lib/{rt_name}{'.x' if rt_name != 'python' else ''}-{version.rsplit('.', 1)[0]}")
            self.world.link(rt_e.id, "installed_at", rt_dir.id)
        for deco in req.decoy_runtimes:
            if (deco["name"], deco["version"]) in seen_rt:
                continue
            seen_rt.add((deco["name"], deco["version"]))
            rt_e = ent.make_runtime(self.allocator, {"name": deco["name"], "version": deco["version"],
                                                     "path": deco.get("path", f"/usr/local/bin/{deco['name']}"),
                                                     "vendor": "oss"})
            self.world.add(rt_e)

        # PID 1 systemd + 系统进程
        systemd = ent.make_process(
            self.allocator,
            {"pid": 1, "name": "systemd", "user": "root", "state": "running", "ppid": None,
             "cmdline": "/sbin/init", "exe": "/usr/lib/systemd/systemd", "cwd": "/",
             "open_files": [], "started": _iso_time(rng)},
        )
        self.world.add(systemd)
        self.world.link("machine:1", "runs", systemd.id)
        sshd_dir = self._dir("/etc/ssh")
        sshd = self._process("sshd", "root", "/etc/ssh", parent=systemd)
        ssh_port = self._alloc_port(preferred=22, pool=[22])
        self._listen(sshd, ssh_port)
        ssh_svc = ent.make_service(self.allocator, {"name": "ssh", "status": "running",
                                                    "description": "OpenSSH server", "enabled": True})
        self.world.add(ssh_svc)
        self.world.link(ssh_svc.id, "runs", sshd.id)
        cron = self._process("cron", "root", "/etc/cron.d" if self.world.by_path("/etc/cron.d") else "/etc", parent=systemd)
        journald = self._process("journald", "root", "/var/log", parent=systemd)
        _ = (sshd_dir, cron, journald)

        # 补足背景应用栈(凑够世界规模;进程/端口不与任务目标冲突由唯一名保证)
        kinds = ["web-python", "web-node", "database", "nginx"]
        used_apps: set[str] = set()
        present_kinds = {a.get("kind") for a in req.apps}
        avail = [k for k in kinds if k not in present_kinds]
        while len(req.apps) < 2 + rng.randint(0, 2) and avail:
            kind = avail.pop(self.rng.randrange(len(avail)))
            req.apps.append({"kind": kind})

        # 请求指定的目标/干扰内容
        self._apply_request(req, agent_user)

        # 背景应用栈
        for app_spec in req.apps:
            self._build_stack(app_spec, systemd, agent_user, used_apps)

        # 陈旧 PID 提示(不存在的进程;仅占用 PID 号)
        if req.stale_pid is not None:
            self.facts["stale_pid"] = req.stale_pid
            self.used_pids.add(req.stale_pid)

        self.facts["agent_user"] = agent_user
        self.facts["cwd"] = machine_attrs["cwd"]
        return self.world, self.facts

    # -- 请求内容落地 ---------------------------------------------------------
    def _apply_request(self, req: BuildRequest, agent_user: str) -> None:
        rng = self.rng
        # 特殊目录(huge / 权限)
        for d in req.target_dirs:
            self._dir(d["path"], mode=d.get("mode"), owner=d.get("owner"))
            if d.get("huge"):
                self.world.by_path(d["path"]).attributes["huge"] = True
        for path in req.empty_dirs:
            self._dir(path)

        # 文件(目标 / 干扰 / 镜像)
        for f in req.target_files:
            self._file(
                f["path"],
                owner=f.get("owner"),
                mode=f.get("mode"),
                content=f.get("content"),
                large=f.get("large", False),
                app=f.get("app"),
                port=f.get("port"),
            )

        # 目标运行时(先于进程创建,进程 needs_runtime 链接用)
        if req.target_runtime is not None:
            tr = req.target_runtime
            existing = None
            for rt in self.world.runtimes_named(tr["name"]):
                if rt.attributes.get("version") == tr["version"]:
                    existing = rt
                    break
            if existing is not None:
                rt_e = existing
            else:
                rt_e = ent.make_runtime(self.allocator, {"name": tr["name"], "version": tr["version"],
                                                         "path": tr.get("path", f"/usr/local/bin/{tr['name']}"),
                                                         "vendor": tr.get("vendor", "oss")})
                self.world.add(rt_e)
            self.facts["target_runtime_id"] = rt_e.id
        for deco in req.decoy_runtimes:
            dup = any(rt.attributes.get("version") == deco["version"]
                      for rt in self.world.runtimes_named(deco["name"]))
            if dup:
                continue
            rt_e = ent.make_runtime(self.allocator, {"name": deco["name"], "version": deco["version"],
                                                     "path": deco.get("path", f"/usr/local/bin/{deco['name']}"),
                                                     "vendor": "oss"})
            self.world.add(rt_e)

        # 目标进程(+ socket/port)
        if req.target_process is not None:
            tp = req.target_process
            self._dir(tp["cwd_path"])
            open_ids: list[str] = []
            if tp.get("open_file"):
                fe = self._file(tp["open_file"], app=tp.get("app"), port=tp.get("port"))
                open_ids.append(fe.id)
            parent = next(iter(self.world.processes_named("systemd")), None)
            proc = self._process(tp["name"], self._pick_user(tp.get("user")), tp["cwd_path"],
                                 exe=tp.get("exe"), parent=parent, open_file_ids=open_ids)
            port = self._alloc_port(preferred=tp.get("port"))
            self._listen(proc, port)
            rt_name = tp.get("runtime")
            if rt_name:
                target_rt = self.world.get(str(self.facts.get("target_runtime_id", "")))
                chosen = target_rt if (target_rt is not None and target_rt.attributes.get("name") == rt_name) else next(
                    iter(self.world.runtimes_named(rt_name)), None
                )
                if chosen is not None:
                    self.world.link(proc.id, "uses_runtime", chosen.id)
                    proc.attributes["exe"] = chosen.attributes["path"]
            self.facts["target_process_id"] = proc.id
            self.facts["target_process_pid"] = proc.attributes["pid"]
            self.facts["target_process_port"] = port

        # 干扰进程(同名不同 PID、各自端口;规范 15 节)
        for dp in req.decoy_processes:
            self._dir(dp["cwd_path"])
            parent = next(iter(self.world.processes_named("systemd")), None)
            proc = self._process(dp["name"], self._pick_user(dp.get("user")), dp["cwd_path"], parent=parent)
            port = self._alloc_port(preferred=dp.get("port"))
            self._listen(proc, port)
            self.facts.setdefault("decoy_process_ids", []).append(proc.id)

        # 目标服务 / 干扰服务
        if req.target_service is not None:
            ts = req.target_service
            self.used_service_names.add(ts["name"])
            svc = ent.make_service(self.allocator, {"name": ts["name"], "status": ts.get("status", "running"),
                                                    "description": ts.get("description", f"{ts['name']} service"),
                                                    "enabled": True})
            self.world.add(svc)
            target_pid = self.facts.get("target_process_id")
            target_proc = self.world.get(target_pid) if target_pid else None
            if ts.get("process_name") and target_proc is not None and target_proc.attributes.get("name") == ts["process_name"]:
                self.world.link(svc.id, "runs", target_proc.id)
            elif ts.get("process_name"):
                cands = self.world.processes_named(ts["process_name"])
                if cands:
                    self.world.link(svc.id, "runs", cands[0].id)
            self.facts["target_service_id"] = svc.id
        for ds in req.decoy_services:
            self.used_service_names.add(ds["name"])
            svc = ent.make_service(self.allocator, {"name": ds["name"], "status": ds.get("status", "running"),
                                                    "description": ds.get("description", f"{ds['name']} service"),
                                                    "enabled": ds.get("status", "running") == "running"})
            self.world.add(svc)
            if ds.get("process_name"):
                cands = self.world.processes_named(ds["process_name"])
                if cands:
                    self.world.link(svc.id, "runs", cands[0].id)
            self.facts.setdefault("decoy_service_ids", []).append(svc.id)

    # -- 背景应用栈 -----------------------------------------------------------
    def _build_stack(self, app_spec: dict[str, Any], systemd: Entity, agent_user: str,
                     used_apps: set[str] | None = None) -> None:
        rng = self.rng
        u = self.u
        kind = app_spec.get("kind", rng.choice(["web-python", "web-node", "database", "nginx"]))
        used_apps = used_apps if used_apps is not None else set()

        def pick_name(candidates: list[str]) -> str:
            free = [c for c in candidates if c not in used_apps and c not in self.used_service_names]
            return rng.choice(free or candidates)

        if kind == "web-python":
            name = app_spec.get("name") or pick_name(u["apps"])
            used_apps.add(name)
            dirname = app_spec.get("dirname") or f"{u['node_root'] if False else u['app_root']}/{name}"
            self._dir(dirname)
            port = self._alloc_port(preferred=app_spec.get("port"))
            user = app_spec.get("user") or self._pick_user()
            files = ["main.py", "config.yaml", "requirements.txt", "README.md"]
            if rng.random() < 0.5:
                files.append("config.json")
            created = []
            for fname in files:
                created.append(self._file_or_existing(f"{dirname}/{fname}", owner=user, app=name, port=port))
            proc = self._process(rng.choice(["python3", "gunicorn"]), user, dirname,
                                 exe="/usr/bin/python3", parent=systemd,
                                 open_file_ids=[created[1].id, created[0].id])
            chosen_rt = next(iter(self.world.runtimes_named("python")), None)
            if chosen_rt is not None:
                self.world.link(proc.id, "uses_runtime", chosen_rt.id)
                proc.attributes["exe"] = chosen_rt.attributes["path"]
            self._listen(proc, port)
            self.used_service_names.add(name)
            svc = ent.make_service(self.allocator, {"name": name, "status": "running",
                                                    "description": f"{name} web application", "enabled": True})
            self.world.add(svc)
            self.world.link(svc.id, "runs", proc.id)
            pkg = ent.make_package(self.allocator, {"name": "python3", "version": rng.choice(u["py_versions"]),
                                                    "size": rng.randint(5_000_000, 60_000_000), "arch": "amd64"})
            self.world.add(pkg)
            self.world.link(pkg.id, "installed_at", self.world.by_path("/usr").id)
            if rng.random() < 0.5:
                self._connect_out(proc, self.facts.get("main_ip", "10.0.0.5"), rng.choice([53, 123, 443]))

        elif kind == "web-node":
            name = app_spec.get("name") or pick_name(u["apps"])
            used_apps.add(name)
            dirname = app_spec.get("dirname") or f"{u['node_root']}/{name}"
            self._dir(dirname)
            port = self._alloc_port(preferred=app_spec.get("port"))
            user = app_spec.get("user") or self._pick_user()
            created = [
                self._file_or_existing(f"{dirname}/server.js", owner=user, app=name, port=port),
                self._file_or_existing(f"{dirname}/package.json", owner=user, app=name, port=port),
                self._file_or_existing(f"{dirname}/.env", owner=user, app=name, port=port),
                self._file_or_existing(f"{dirname}/config.json", owner=user, app=name, port=port),
            ]
            proc = self._process("node", user, dirname, exe="/usr/bin/node", parent=systemd,
                                 open_file_ids=[created[3].id])
            chosen_rt = next(iter(self.world.runtimes_named("node")), None)
            if chosen_rt is not None:
                self.world.link(proc.id, "uses_runtime", chosen_rt.id)
                proc.attributes["exe"] = chosen_rt.attributes["path"]
            self._listen(proc, port)
            self.used_service_names.add(name)
            svc = ent.make_service(self.allocator, {"name": name, "status": "running",
                                                    "description": f"{name} node service", "enabled": True})
            self.world.add(svc)
            self.world.link(svc.id, "runs", proc.id)

        elif kind == "database":
            db = app_spec.get("name") or pick_name(u["dbs"])
            used_apps.add(db)
            port = self._alloc_port(preferred=app_spec.get("port") or u["db_ports"].get(db))
            db_user = self._pick_user(app_spec.get("user"))
            conf_dir = self._dir(f"/etc/{db}")
            data_dir = self._dir(f"/var/lib/{db}", owner=db_user)
            conf = self._file(f"{conf_dir.attributes['path']}/{db}.conf", owner="root", app=db, port=port)
            data = self._file(f"{data_dir.attributes['path']}/data.bin", owner=db_user, mode=0o600,
                              content=f"{db} data segment {rng.randint(10 ** 6, 10 ** 9)}\n" * rng.randint(2, 6))
            proc = self._process(db, db_user, str(data_dir.attributes['path']), parent=systemd,
                                 open_file_ids=[conf.id, data.id])
            self._listen(proc, port)
            self.used_service_names.add(db)
            svc = ent.make_service(self.allocator, {"name": db, "status": "running",
                                                    "description": f"{db} database", "enabled": True})
            self.world.add(svc)
            self.world.link(svc.id, "runs", proc.id)
            pkg = ent.make_package(self.allocator, {"name": db, "version": f"{rng.randint(8, 16)}.{rng.randint(0, 9)}",
                                                    "size": rng.randint(10_000_000, 200_000_000), "arch": "amd64"})
            self.world.add(pkg)
            self.world.link(pkg.id, "installed_at", self.world.by_path("/usr").id)

        elif kind == "nginx":
            used_apps.add("nginx")
            conf_dir = self._dir("/etc/nginx")
            self._dir(f"{conf_dir.attributes['path']}/conf.d")
            port = self._alloc_port(preferred=app_spec.get("port") or rng.choice([80, 443, 8081]))
            name = app_spec.get("name") or pick_name(u["apps"])
            conf = self._file(f"{conf_dir.attributes['path']}/nginx.conf", owner="root", app="nginx", port=port)
            vhost = self._file(f"{conf_dir.attributes['path']}/conf.d/default.conf", owner="root", app=name, port=port)
            proc = self._process("nginx", "root", str(conf_dir.attributes['path']), parent=systemd,
                                 open_file_ids=[conf.id, vhost.id])
            self._listen(proc, port)
            self.used_service_names.add("nginx")
            svc = ent.make_service(self.allocator, {"name": "nginx", "status": "running",
                                                    "description": "high performance web server", "enabled": True})
            self.world.add(svc)
            self.world.link(svc.id, "runs", proc.id)
