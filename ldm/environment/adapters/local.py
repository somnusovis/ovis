"""真实本机适配器(Phase 10 §二/§三/§四):把当前机器采集为统一实体-关系图。

只读采集(READ/QUERY);不执行、不写、不杀进程、不发网络包。
产出与 Synthetic World 同构的实体-关系图(复用 dataset_generator 的
SyntheticWorld / KnownView —— 观察与状态格式与训练分布一致,这是
迁移的表示层桥梁;依赖方向为 ldm → dataset_generator,属 Phase 10
过渡期决策,记录于 transfer report)。

采集边界(防失控):
- 文件树:scan_roots 内、深度/数量受限;内容仅采文本类小文件前 4KB;
- 进程 ≤ 150;socket ≤ 300(LISTEN 优先);服务 ≤ 100;包 ≤ 80。
"""

from __future__ import annotations

import os
import sys
from typing import Any

from ldm.environment.adapters.base import EnvironmentAdapter

# 与 Synthetic World 同构的世界/视图(过渡期复用,见模块 docstring)
from dataset_generator.world.state import KnownView, SyntheticWorld
from ldm.world.entity import Entity

TEXT_EXTS = {".py", ".yaml", ".yml", ".json", ".md", ".txt", ".toml", ".cfg", ".ini", ".log", ".xml", ".html"}
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".venv", "venv", "$Recycle.Bin", "System Volume Information"}
CONTENT_CAP = 4096
FILE_CAP = 400
DEPTH_CAP = 4
PROC_CAP = 150
SOCK_CAP = 300
SVC_CAP = 100
PKG_CAP = 80


class LocalMachineAdapter(EnvironmentAdapter):
    """本机适配器:collect() 采集真实机器 → 实体-关系图 + bootstrap 视图。"""

    def __init__(self, scan_roots: list[str] | None = None):
        self.scan_roots = [os.path.abspath(p) for p in (scan_roots or [os.getcwd()])]
        self.world: SyntheticWorld | None = None
        self.view: KnownView | None = None
        self._path_index: dict[str, str] = {}
        self._counter = 0
        self.collection_stats: dict[str, int] = {}

    # -- EnvironmentAdapter ----------------------------------------------------
    def collect(self) -> SyntheticWorld:
        """全量采集真实机器(只读)。"""
        self.world = SyntheticWorld()
        self._path_index = {}
        self._counter = 0
        self._collect_machine()
        self._collect_filesystem()
        self._collect_processes()
        self._collect_network()
        self._collect_runtimes()
        self._collect_services()
        self._collect_packages()
        self.view = KnownView.bootstrap(self.world)
        return self.world

    def refresh(self, events: Any = None) -> SyntheticWorld:
        """刷新 = 重新全量采集(真实机器没有廉价增量)。"""
        return self.collect()

    def bootstrap_view(self) -> KnownView:
        return KnownView.bootstrap(self.world)

    # -- 内部:实体/关系构建 ----------------------------------------------------
    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}:{self._counter}"

    def _add(self, prefix: str, etype: str, **attrs: Any) -> Entity:
        eid = attrs.pop("id", None) or self._next_id(prefix)
        e = Entity(id=eid, type=etype, attributes=attrs)
        try:
            self.world.add(e)
        except ValueError:
            e = self.world.entities[eid]
        return e

    def _link(self, s: str, r: str, t: str) -> None:
        if s in self.world.entities and t in self.world.entities:
            self.world.link(s, r, t)
            inv = {"located_in": "contains", "contains": "located_in",
                   "child_of": "parent_of", "parent_of": "child_of"}.get(r)
            if inv:
                self.world.link(t, inv, s)

    def _index_file(self, e: Entity) -> None:
        path = e.attributes.get("path")
        if isinstance(path, str) and e.type in ("file", "directory"):
            self._path_index[path] = e.id

    def _collect_machine(self) -> None:
        import getpass
        import platform

        user = getpass.getuser()
        self._add("machine", "machine", id="machine:1", hostname=platform.node(),
                  user=user, cwd=os.getcwd(), os=platform.system(), os_version=platform.version(),
                  arch=platform.machine())
        self.agent_user = user
        self._collect_user(user)

    def _collect_user(self, username: str) -> str | None:
        if not username:
            return None
        existing = self.world.user_by_name(username)
        if existing is not None:
            return existing.id
        e = self._add("user", "user", username=username)
        try:
            import os as _os

            gid = _os.getgroups()[0] if hasattr(_os, "getgroups") and _os.getgroups() else None
            if gid is not None:
                g = self._add("group", "group", name=f"group-{gid}", gid=gid)
                self._link(e.id, "belongs_to", g.id)
        except (AttributeError, OSError, ImportError):
            pass
        return e.id

    def _collect_filesystem(self) -> None:
        stats = self.collection_stats
        stats["files_scanned"] = 0
        for root in self.scan_roots:
            self._scan_tree(root)
            # 根目录顶层也放入世界(bootstrap 会揭示 depth<=1 目录)
            drive = os.path.splitdrive(root)[0] or "/"
            top = drive + "\\" if drive and not drive.endswith("\\") else drive
            if top not in self._path_index:
                de = self._add("dir", "directory", id=f"dir:{top}", path=top, name=top, size=None)
                self._index_file(de)
        # scan_roots 链上的祖先目录
        for root in self.scan_roots:
            cur = root
            chain = []
            for _ in range(DEPTH_CAP + 4):
                chain.append(cur)
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
            for path in reversed(chain):
                if path not in self._path_index:
                    de = self._add("dir", "directory", id=f"dir:{path}", path=path,
                                   name=os.path.basename(path) or path, size=None)
                    self._index_file(de)

    def _scan_tree(self, root: str) -> None:
        stats = self.collection_stats
        root_e = self._ensure_dir(root)
        stack = [(root, root_e, 0)]
        files_done = 0
        while stack and len(self._path_index) < FILE_CAP:
            path, pe, depth = stack.pop(0)
            try:
                entries = sorted(os.listdir(path))
            except (PermissionError, OSError):
                continue
            for name in entries:
                if len(self._path_index) >= FILE_CAP or files_done >= FILE_CAP:
                    break
                full = os.path.join(path, name)
                if os.path.isdir(full):
                    if name in SKIP_DIRS or depth >= DEPTH_CAP:
                        continue
                    de = self._ensure_dir(full)
                    self._link(de.id, "located_in", pe.id)
                    stack.append((full, de, depth + 1))
                else:
                    files_done += 1
                    stats["files_scanned"] += 1
                    fe = self._ensure_file(full)
                    if fe is not None:
                        self._link(fe.id, "located_in", pe.id)

    def _ensure_dir(self, path: str) -> Entity:
        path = os.path.abspath(path)
        eid = self._path_index.get(path)
        if eid:
            return self.world.entities[eid]
        # 运行时协议 id 形态:dir:<abs path>(Validator 的路径沙箱检查依赖它)
        e = self._add("dir", "directory", id=f"dir:{path}", path=path,
                      name=os.path.basename(path) or path, size=None)
        self._index_file(e)
        return e

    def _ensure_file(self, path: str) -> Entity | None:
        path = os.path.abspath(path)
        eid = self._path_index.get(path)
        if eid:
            return self.world.entities[eid]
        try:
            st = os.stat(path)
        except (PermissionError, OSError):
            return None
        ext = os.path.splitext(path)[1].lower()
        content = None
        if ext in TEXT_EXTS and st.st_size <= 256_000:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read(CONTENT_CAP)
            except (PermissionError, OSError):
                content = None
        e = self._add("file", "file", id=f"file:{path}", path=path, name=os.path.basename(path),
                      size=st.st_size, mode=oct(st.st_mode & 0o777), owner=self._file_owner(st),
                      modified=st.st_mtime, content=content)
        self._index_file(e)
        return e

    @staticmethod
    def _file_owner(st: Any) -> str | None:
        try:
            import pwd  # POSIX

            return pwd.getpwuid(st.st_uid).pw_name
        except (ImportError, KeyError, OSError):
            return None  # Windows: owner 需 win32security,快照中省略

    def _collect_processes(self) -> None:
        import psutil

        machine = self.world.entities.get("machine:1")
        stats = self.collection_stats
        stats["processes"] = 0
        for p in psutil.process_iter(["pid", "name", "username", "status", "ppid", "exe", "cwd"]):
            if stats["processes"] >= PROC_CAP:
                break
            try:
                info = p.info
                uid = self._collect_user(info.get("username"))
                e = self._add("proc", "process", pid=info["pid"], name=info.get("name") or "unknown",
                              user=info.get("username"), state=(info.get("status") or "unknown").lower(),
                              ppid=info.get("ppid"), exe=info.get("exe"), cwd=info.get("cwd"))
                self._link(e.id, "owned_by", uid) if uid else None
                if machine is not None:
                    self._link(machine.id, "runs", e.id)
                cwd = info.get("cwd")
                if isinstance(cwd, str) and cwd in self._path_index:
                    self._link(e.id, "located_in", self._path_index[cwd])
                stats["processes"] += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

    def _collect_network(self) -> None:
        import psutil

        machine = self.world.entities.get("machine:1")
        stats = self.collection_stats
        # 接口 + IP
        try:
            addrs = psutil.net_if_addrs()
        except (OSError, PermissionError):
            addrs = {}
        stats["interfaces"] = 0
        for name, addr_list in list(addrs.items())[:20]:
            itf = self._add("netif", "network_interface", name=name)
            self._link(machine.id, "has_interface", itf.id) if machine else None
            for a in addr_list:
                if str(a.family).startswith("AddressFamily.AF_INET") and a.address:
                    ip = self._add("ip", "ip_address", address=a.address)
                    self._link(itf.id, "has_ip", ip.id)
            stats["interfaces"] += 1
        # socket + port
        try:
            conns = psutil.net_connections(kind="inet")
        except (OSError, PermissionError, psutil.AccessDenied):
            conns = []
        listen = [c for c in conns if str(c.status) == "listen"]
        if not listen:
            # 非管理员时 psutil 看不到系统级 LISTEN;netstat -ano 只读回退(真实数据)
            listen = self._netstat_listen()
        others = [c for c in conns if str(c.status) != "listen"]
        stats["sockets"] = 0
        for c in (listen + others)[:SOCK_CAP]:
            lport = int(c.laddr.port) if c.laddr else None
            if lport is None:
                continue
            port_ent = self._port_entity(lport, str(c.status) == "listen")
            sock = self._add("sock", "socket", protocol="tcp", local_addr=str(c.laddr.ip) if c.laddr else None,
                             local_port=lport, remote_addr=str(c.raddr.ip) if c.raddr else None,
                             remote_port=int(c.raddr.port) if c.raddr else None, state=str(c.status).lower())
            pid = c.pid
            proc_id = None
            if pid is not None:
                for e in self.world.by_type("process"):
                    if e.attributes.get("pid") == pid:
                        proc_id = e.id
                        break
            if proc_id:
                self._link(proc_id, "opens", sock.id)
                if str(c.status) == "listen":
                    self._link(proc_id, "listens_on", port_ent.id)
            self._link(sock.id, "listens_on", port_ent.id)
            if c.raddr:
                rip = self.world.entities.get(f"ip:{c.raddr.ip}") or self._add(
                    "ip", "ip_address", id=f"ip:{c.raddr.ip}", address=str(c.raddr.ip))
                self._link(sock.id, "connected_to", rip.id)
            stats["sockets"] += 1

    def _port_entity(self, number: int, listening: bool) -> Entity:
        for e in self.world.by_type("port"):
            if e.attributes.get("number") == number:
                if listening:
                    e.attributes["state"] = "listen"
                return e
        return self._add("port", "port", number=number, protocol="tcp",
                         state="listen" if listening else "active")

    @staticmethod
    def _netstat_listen() -> list:
        """netstat -ano 解析 LISTEN 连接(psutil 不可见时的真实回退)。

        返回与 psutil 连接项兼容的简易命名元组 (laddr, raddr, status, pid)。
        """
        import subprocess
        from collections import namedtuple

        conn = namedtuple("Conn", "laddr raddr status pid")
        addr = namedtuple("Addr", "ip port")
        out = []
        try:
            proc = subprocess.run(["netstat", "-ano", "-p", "tcp"], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=15)
            raw = proc.stdout or ""
        except (OSError, subprocess.SubprocessError):
            return out
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3].lower() == "listening":
                local, pid = parts[1], parts[-1]
                if ":" not in local or not pid.isdigit():
                    continue
                ip, _, port = local.rpartition(":")
                out.append(conn(addr(ip or "0.0.0.0", int(port)), None, "listen", int(pid)))
        return out

    def _collect_runtimes(self) -> None:
        stats = self.collection_stats
        stats["runtimes"] = 0
        found: list[tuple[str, str | None, str]] = [("python", sys.version.split()[0], sys.executable)]
        for name in ("python3", "node", "java", "git"):
            path = self._which(name)
            if path and not any(r[2] == path for r in found):
                found.append((name, None, path))
        for name, version, path in found:
            e = self._add("rt", "runtime", name=name, version=version, path=path, vendor="system")
            stats["runtimes"] += 1
            try:
                bin_entity = self._ensure_file(path)
            except (OSError, ValueError):
                bin_entity = None
            if bin_entity is not None:
                self._link(e.id, "installed_at", bin_entity.id)

    @staticmethod
    def _which(name: str) -> str | None:
        exts = [".exe", ".cmd", ".bat", ""] if os.name == "nt" else [""]
        for d in os.environ.get("PATH", "").split(os.pathsep):
            for ext in exts:
                p = os.path.join(d, name + ext)
                if os.path.isfile(p):
                    return os.path.abspath(p)
        return None

    def _collect_services(self) -> None:
        import psutil

        stats = self.collection_stats
        stats["services"] = 0
        try:
            iterator = psutil.win_service_iter() if hasattr(psutil, "win_service_iter") else []
            for svc in iterator:
                if stats["services"] >= SVC_CAP:
                    break
                info = svc.as_dict()
                e = self._add("svc", "service", name=info.get("name"), status=info.get("status"),
                              description=info.get("display_name"))
                pid = info.get("pid")
                if pid:
                    for p in self.world.by_type("process"):
                        if p.attributes.get("pid") == pid:
                            self._link(e.id, "runs", p.id)
                            break
                stats["services"] += 1
        except (psutil.AccessDenied, OSError, AttributeError):
            pass

    def _collect_packages(self) -> None:
        stats = self.collection_stats
        stats["packages"] = 0
        try:
            from importlib import metadata

            for dist in metadata.distributions():
                if stats["packages"] >= PKG_CAP:
                    break
                name = dist.metadata.get("Name")
                if name:
                    self._add("pkg", "package", name=name, version=dist.metadata.get("Version"))
                    stats["packages"] += 1
        except (ImportError, TypeError):
            pass
