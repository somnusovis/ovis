"""轻量、只读的 OVIS 电子生命 v2.4 ANSI 终端观察器。

观察器只读取已经提交到 ``world-v24.sqlite3`` 的检查点。交互控制通过
SQLite 请求队列交给唯一的世界写进程，因此附加观察器退出不会推进或改变世界。
本模块只使用 Python 标准库，适合 80x24 SSH 终端。
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import sqlite3
import sys
import time
import unicodedata

from . import RULE_VERSION, SCHEMA_VERSION, STORE_FORMAT
from .core import Op, decode
from .phenotype import MODULE, morphology_id, phenotype


OP_ZH = {
    Op.NOP: "空操作", Op.LIT: "常量", Op.LOAD: "读私带", Op.STORE: "写私带",
    Op.SEEK: "移带头", Op.SWAP: "交换", Op.INC: "自增", Op.DEC: "自减",
    Op.XOR: "异或", Op.ADD: "加法", Op.NAND: "与非", Op.SENSE: "感知任务",
    Op.TASK_NEXT: "任务下一步", Op.EMIT: "提交", Op.JZ: "零跳转",
    Op.JNZ: "非零跳转", Op.JMP: "跳转", Op.RECV: "收包",
    Op.ABSORB: "吸收额度", Op.PACKET_XOR: "包异或", Op.SEND_DATA: "发数据",
    Op.FORWARD: "转发", Op.SEND_FRAGMENT: "发片段",
    Op.SET_COPY_START: "设复制起点", Op.SET_COPY_END: "设复制终点",
    Op.SET_COPY_TARGET: "设写入位置", Op.RESERVE: "预留子体",
    Op.COPY: "复制一字", Op.COPY_LOOP: "复制循环", Op.EXCHANGE: "片段交换",
    Op.DIVIDE: "分裂", Op.HOP: "迁移", Op.RESTART: "重启程序",
}

STATUS_ZH = {
    "running": "运行中", "paused": "已暂停", "guarded": "资源保护暂停",
    "extinct": "已灭绝", "error": "错误", "stopped": "已停止", "offline": "离线",
}
BIRTH_MODE_ZH = {"engineered": "奠基", "basal": "基础", "programmed": "指令"}
TASK_ZH = {
    "XOR": "异或", "ADD": "加法", "NAND": "与非", "FOLD3": "三段折叠",
    "DELAY_XOR": "延时异或", "TAPE_XOR": "跨期存取异或",
}
EVENT_ZH = {
    "BIRTH": "出生", "DEATH": "终止", "WORLD_CREATED": "世界创建",
    "DEMAND_SHIFT": "需求换季", "EXTINCTION": "灭绝", "TASK_OPEN": "任务开启",
    "TASK_SUCCESS": "任务成功", "TASK_FAILURE": "任务失败", "TASK_EXPIRED": "任务过期",
    "MEMORY_STAGE": "带存储达标",
    "PACKET_SENT": "发送包", "PACKET_RECEIVED": "接收包",
    "PACKET_EXPIRED": "包过期", "PACKET_STAGE": "包变换达标",
    "PACKET_SERVICE": "包服务",
    "FRAGMENT_SENT": "发送片段", "FRAGMENT_EXCHANGED": "交换片段",
    "INNOVATION": "创新候选",
}
PACKET_ZH = {"data": "数据", "genome": "基因片段"}


def display_width(text) -> int:
    """Return terminal cells used by Chinese/ASCII text."""

    return sum(
        0 if unicodedata.combining(ch) else
        2 if unicodedata.east_asian_width(ch) in "WF" else 1
        for ch in str(text)
    )


def fit_line(text, width: int) -> str:
    result: list[str] = []
    used = 0
    for ch in str(text):
        cells = (0 if unicodedata.combining(ch) else
                 2 if unicodedata.east_asian_width(ch) in "WF" else 1)
        if used + cells > width:
            break
        result.append(ch)
        used += cells
    return "".join(result) + " " * max(0, width - used)


def instruction(word: int) -> str:
    op, arg = decode(word)
    return f"{OP_ZH.get(op, op.name)} {arg:+d}"


def genotype(code: list[int]) -> str:
    raw = b"".join((int(word) & 0xFFFF).to_bytes(2, "big") for word in code)
    return hashlib.sha256(raw).hexdigest()[:12]


def request(directory: Path, action: str, value=None) -> int:
    """Queue one local control request; this is the only write made by the TUI."""

    path = directory.resolve() / "world-v24.sqlite3"
    if not path.exists():
        raise ValueError("v2.4 世界数据库不存在")
    with closing(sqlite3.connect(path, timeout=5)) as db:
        identity = dict(db.execute(
            "SELECT key,value FROM metadata "
            "WHERE key IN ('format','schema','rules','runtime')"
        ))
        if (identity.get("format") != STORE_FORMAT
                or identity.get("schema") != str(SCHEMA_VERSION)
                or identity.get("rules") != RULE_VERSION):
            raise ValueError("数据库不是 OVIS 电子生命 v2.4 格式")
        runtime = json.loads(identity.get("runtime", "{}"))
        stale = time.time() - float(runtime.get("heartbeat", 0)) > 10
        if stale or runtime.get("status") in (None, "stopped"):
            raise ValueError("v2.4 世界服务离线；请先启动常驻服务或 tui")
        with db:
            queued = db.execute(
                "SELECT count(*) FROM requests WHERE status='pending'"
            ).fetchone()[0]
            if queued >= 32:
                raise ValueError("控制队列已满")
            cursor = db.execute(
                "INSERT INTO requests(action,value) VALUES (?,?)",
                (action, json.dumps(value, ensure_ascii=False)),
            )
            return int(cursor.lastrowid)


def _json(text, fallback=None):
    try:
        return json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {} if fallback is None else fallback


class Reader:
    """Read a transactionally consistent committed view without advancing RNG/tick."""

    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        path = self.directory / "world-v24.sqlite3"
        if not path.exists():
            raise ValueError(f"v2.4 世界数据库不存在：{path}")
        self.db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
        self.db.execute("PRAGMA query_only=ON")
        meta = dict(self.db.execute(
            "SELECT key,value FROM metadata WHERE key IN ('format','schema','rules')"
        ))
        expected = {
            "format": STORE_FORMAT,
            "schema": str(SCHEMA_VERSION),
            "rules": RULE_VERSION,
        }
        mismatch = [
            f"{key}={meta.get(key)!r}（应为 {value!r}）"
            for key, value in expected.items() if meta.get(key) != value
        ]
        if mismatch:
            self.db.close()
            raise ValueError("v2.4 数据库身份不匹配：" + "；".join(mismatch))

    def ancestor(self, organism_id: int) -> dict | None:
        row = self.db.execute(
            """SELECT id,parent,donor,birth_mode,generation,born,died,genotype,code,tape,
                      changes,offspring,inserted_at FROM ancestry WHERE id=?""",
            (organism_id,),
        ).fetchone()
        if row is None:
            return None
        keys = ("id", "parent", "donor", "birth_mode", "generation", "born", "died", "genotype",
                "code", "tape", "changes", "offspring", "inserted_at")
        result = dict(zip(keys, row))
        result["code"] = _json(result["code"], [])
        result["tape"] = _json(result["tape"], [])
        result["sources"] = [
            {"source": item[0], "kind": item[1], "detail": _json(item[2])}
            for item in self.db.execute(
                "SELECT source,kind,detail FROM inheritance_edges WHERE child=?",
                (organism_id,),
            )
        ]
        return result

    def _communication(self) -> dict:
        events = []
        kinds = (
            "PACKET_SENT", "PACKET_RECEIVED", "PACKET_EXPIRED", "PACKET_STAGE",
            "PACKET_SERVICE",
            "FRAGMENT_SENT", "FRAGMENT_EXCHANGED",
        )
        placeholders = ",".join("?" for _ in kinds)
        for tick, kind, organism, detail in self.db.execute(
            f"""SELECT tick,kind,organism,detail FROM events
                WHERE kind IN ({placeholders}) ORDER BY seq DESC LIMIT 96""",
            kinds,
        ):
            events.append({"tick": tick, "kind": kind, "organism": organism,
                           "detail": _json(detail)})
        return {"events": events}

    def _heredity(self, tick: int) -> dict:
        rows = self.db.execute(
            """SELECT c.id,c.parent,c.donor,c.code,c.tape,c.changes,c.offspring,c.died,c.born,
                      p.code,p.tape
               FROM ancestry c LEFT JOIN ancestry p ON p.id=c.parent
               ORDER BY c.id DESC LIMIT 2048"""
        ).fetchall()
        changed = []
        code_changed = tape_changed = 0
        for row in rows:
            if row[1] is None:
                continue
            child_code, child_tape = _json(row[3], []), _json(row[4], [])
            parent_code, parent_tape = _json(row[9], []), _json(row[10], [])
            code_diff = child_code != parent_code
            tape_diff = child_tape != parent_tape
            if code_diff or tape_diff:
                code_changed += int(code_diff)
                tape_changed += int(tape_diff)
                changed.append(row)
        reproducing = [row for row in changed if row[6] > 0]
        retained = []
        for row in reproducing:
            same = self.db.execute(
                """SELECT id FROM ancestry WHERE parent=? AND code=? AND tape=?
                   ORDER BY id LIMIT 1""",
                (row[0], row[3], row[4]),
            ).fetchone()
            if same:
                retained.append((row[0], same[0]))
        return {
            "size": len(rows), "first_tick": min((r[8] for r in rows), default=tick),
            "last_tick": tick, "changed": len(changed), "code_changed": code_changed,
            "tape_changed": tape_changed, "recombined": sum(r[2] is not None for r in rows),
            "reproducing": len(reproducing), "retained": len(retained),
            "alive_without_children": sum(r[7] is None and r[6] == 0 for r in changed),
            "examples": retained[:8],
        }

    def _ecology(self, snapshot: dict) -> dict:
        floor = max(0, int(snapshot.get("next_id", 0)) - 4097)
        rows = self.db.execute(
            """SELECT genotype,count(*),sum(died IS NOT NULL),sum(died IS NULL),
                      sum(CASE WHEN died IS NOT NULL AND offspring>0 THEN 1 ELSE 0 END),
                      avg(CASE WHEN died IS NOT NULL THEN offspring END),max(generation)
               FROM ancestry WHERE id>? GROUP BY genotype
               ORDER BY sum(died IS NOT NULL) DESC,genotype LIMIT 12""",
            (floor,),
        ).fetchall()
        cohort = [{
            "genotype": r[0], "born": r[1], "completed": r[2] or 0, "alive": r[3] or 0,
            "reproduced": r[4] or 0, "mean_offspring": r[5] or 0.0,
            "max_generation": r[6] or 0,
        } for r in rows]
        edges: Counter[tuple[int, int, str]] = Counter()
        for kind, organism, raw in self.db.execute(
            """SELECT kind,organism,detail FROM events
               WHERE kind IN ('PACKET_RECEIVED','PACKET_SERVICE','FRAGMENT_EXCHANGED')
               ORDER BY seq DESC LIMIT 4096"""
        ):
            detail = _json(raw)
            origin = detail.get("origin")
            if organism is not None and origin is not None and organism != origin:
                edge_kind = "片段" if kind == "FRAGMENT_EXCHANGED" else (
                    "服务" if kind == "PACKET_SERVICE" else "包流")
                edges[(int(origin), int(organism), edge_kind)] += 1
        return {
            "floor": floor, "cohort": cohort,
            "edges": [(*edge, count) for edge, count in edges.most_common(12)],
        }

    def _morphology(self, snapshot: dict) -> dict:
        floor = max(0, int(snapshot.get("next_id", 0)) - 4097)
        transitions: Counter[tuple[str, str]] = Counter()
        changed = retained = 0
        for child, parent in self.db.execute(
            """SELECT c.code,p.code FROM ancestry c JOIN ancestry p ON p.id=c.parent
               WHERE c.id>? AND c.changes>0""",
            (floor,),
        ):
            before = morphology_id(_json(parent, []))
            after = morphology_id(_json(child, []))
            transitions[(before, after)] += 1
            if before == after:
                retained += 1
            else:
                changed += 1
        innovations = [{"signature": row[0], "tick": row[1], "organism": row[2],
                        "detail": _json(row[3])}
                       for row in self.db.execute(
                           """SELECT signature,first_tick,organism,detail FROM innovations
                              ORDER BY first_tick DESC LIMIT 12""")]
        return {
            "floor": floor, "changed": changed, "retained": retained,
            "transitions": [(*pair, count) for pair, count in transitions.most_common(8)],
            "innovations": innovations,
        }

    def read(self, *, page: int = 1, selected: int = 0) -> dict:
        self.db.execute("BEGIN")
        try:
            row = self.db.execute(
                "SELECT tick,payload,fingerprint FROM checkpoints ORDER BY tick DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise ValueError("v2.4 数据库没有已提交检查点")
            snapshot = _json(row[1])
            metrics_row = self.db.execute(
                "SELECT payload FROM metrics WHERE tick=?", (row[0],)
            ).fetchone()
            metrics = _json(metrics_row[0]) if metrics_row else {"tick": row[0]}
            runtime_row = self.db.execute(
                "SELECT value FROM metadata WHERE key='runtime'"
            ).fetchone()
            runtime = _json(runtime_row[0]) if runtime_row else {}
            history = [_json(item[0]) for item in self.db.execute(
                "SELECT payload FROM metrics ORDER BY tick DESC LIMIT 100"
            )][::-1]
            flow_history = [_json(item[0]) for item in self.db.execute(
                "SELECT payload FROM flow_samples ORDER BY tick DESC LIMIT 64"
            )][::-1]
            keys = ("id", "parent", "donor", "birth_mode", "generation", "born", "died",
                    "genotype", "changes", "offspring", "inserted_at")
            lineage = [dict(zip(keys, item)) for item in self.db.execute(
                """SELECT id,parent,donor,birth_mode,generation,born,died,genotype,changes,offspring,inserted_at
                   FROM ancestry ORDER BY id DESC LIMIT 120""")]
            latest_request = self.db.execute(
                "SELECT id,action,status,result FROM requests ORDER BY id DESC LIMIT 1"
            ).fetchone()
            programs = snapshot.get("programs", [])
            program = next((p for p in programs if p.get("id") == selected),
                           programs[0] if programs else None)
            detail: dict = {}
            if page == 2 and program and program.get("parent") is not None:
                detail["ancestor"] = self.ancestor(program["parent"])
                detail["selected_birth"] = self.ancestor(program["id"])
            if page == 3 and program:
                path, seen, organism_id = [], set(), program["id"]
                while organism_id is not None and organism_id not in seen and len(path) < 24:
                    seen.add(organism_id)
                    item = self.ancestor(organism_id)
                    if item is None:
                        break
                    path.append(item)
                    organism_id = item["parent"]
                detail["ancestor_path"] = path
                detail["path_truncated"] = organism_id is not None
            if page == 5:
                detail["communication"] = self._communication()
            elif page == 6:
                detail["heredity"] = self._heredity(int(row[0]))
            elif page == 7:
                detail["ecology"] = self._ecology(snapshot)
            elif page == 8:
                detail["controls"] = [
                    {"at": item[0], "tick": item[1], "action": item[2], "detail": item[3]}
                    for item in self.db.execute(
                        "SELECT at,tick,action,detail FROM controls ORDER BY id DESC LIMIT 16"
                    )
                ]
            elif page == 9:
                detail["morphology"] = self._morphology(snapshot)
            return {
                "snapshot": snapshot, "metrics": metrics, "runtime": runtime,
                "history": history, "flow_history": flow_history, "lineage": lineage,
                "fingerprint": row[2], "request": latest_request, **detail,
            }
        finally:
            self.db.rollback()

    def close(self) -> None:
        self.db.close()


def trend(values: list[float], width: int = 60) -> str:
    if not values:
        return "（等待已提交样本）"
    width = max(1, width)
    chars = " .:-=+*#%@"
    high, low = max(values), min(values)
    sampled = [values[min(len(values) - 1, int(i * len(values) / width))]
               for i in range(width)]
    return "".join(chars[round((value - low) / max(high - low, 1e-9) * 9)]
                   for value in sampled)


def aligned_changes(parent: list[int], child: list[int]) -> list[str]:
    """Show a sequence alignment, not an invented mutation history."""

    result = []
    for tag, a, b, c, d in SequenceMatcher(None, parent, child, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        before = " ".join(instruction(word) for word in parent[a:b]) or "（空）"
        after = " ".join(instruction(word) for word in child[c:d]) or "（空）"
        label = {"replace": "替换", "delete": "删除", "insert": "插入"}[tag]
        result.append(f"{label} 亲代[{a}:{b}] {before} → 子代[{c}:{d}] {after}")
    return result


def _challenge_text(challenge) -> str:
    if not challenge:
        return "无"
    name = TASK_ZH.get(challenge.get("kind", ""), challenge.get("kind", "?"))
    return (f"{name} 阶段{challenge.get('phase', 0)} "
            f"到期T{challenge.get('due', '?')}/截止T{challenge.get('deadline', '?')}")


def _actual_phenotype(program: dict) -> dict:
    code = program.get("code", [])
    counts = list(program.get("ip_counts") or [])
    if len(counts) < len(code):
        counts += [0] * (len(code) - len(counts))
    active = [index for index, count in enumerate(counts[:len(code)]) if count]
    executed_ops = [decode(code[index])[0] for index in active]
    architecture = "-".join(MODULE.get(op, "?") for op in executed_ops) or "（尚无提交执行证据）"
    hottest = max(active, key=lambda index: counts[index]) if active else None
    return {
        "architecture": architecture,
        "sites": len(active), "fraction": len(active) / max(1, len(code)),
        "executions": sum(counts), "hottest": hottest,
        "private_accesses": sum(counts[i] for i in active
                                if decode(code[i])[0] in (Op.LOAD, Op.STORE, Op.SEEK)),
        "conditional_runs": sum(counts[i] for i in active
                                if decode(code[i])[0] in (Op.JZ, Op.JNZ, Op.JMP)),
        "edges": len(program.get("edge_counts") or {}),
        "sent": program.get("packets_sent", 0), "received": program.get("packets_received", 0),
        "transformed": program.get("packets_transformed", 0),
        "forwarded": program.get("packets_forwarded", 0),
        "packet_services": program.get("packet_services", 0),
        "fragments_sent": program.get("fragments_sent", 0),
        "fragments_received": program.get("fragments_received", 0),
        "services": program.get("successes", 0), "offspring": program.get("offspring", 0),
    }


def _packet_line(packet: dict, location: str) -> str:
    return (
        f"{location} 包#{packet.get('id')} {PACKET_ZH.get(packet.get('kind'), packet.get('kind'))} "
        f"源#{packet.get('origin')} 发送#{packet.get('sender')} TTL={packet.get('ttl')} "
        f"跳={packet.get('hops', 0)} 段={packet.get('stage', 0)} 字={len(packet.get('payload', []))}"
    )


def render(data: dict, *, width: int = 112, height: int = 38, page: int = 1,
           selected: int = 0, ancestor: dict | None = None, notice: str = "",
           owned: bool = False, offset: int = 0) -> str:
    """Render one pure-text frame; this function has no I/O or world side effects."""

    width, height = max(40, min(width, 180)), max(12, min(height, 70))
    page = max(1, min(9, int(page)))
    world, metrics, runtime = data["snapshot"], data["metrics"], data["runtime"]
    heartbeat = float(runtime.get("heartbeat", 0) or 0)
    online = time.time() - heartbeat < 10 and runtime.get("status") != "stopped"
    raw_status = runtime.get("status", "offline") if online else "offline"
    status = STATUS_ZH.get(raw_status, raw_status)
    programs = world.get("programs", [])
    program = next((p for p in programs if p.get("id") == selected),
                   programs[0] if programs else None)
    ancestor = ancestor or data.get("ancestor")
    tick = int(metrics.get("tick", world.get("tick", 0)))
    total = world.get("totals", {})
    line = "─" * width
    rows = [
        f"OVIS｜电子生命 v2.4｜{status}｜{'世界进程' if owned else '只读观察器'}｜第 {page}/9 页",
        (f"T {tick:,} 已提交｜存活 {metrics.get('alive', len(programs))}/"
         f"{world.get('config', {}).get('max_population', '?')}｜最深 G{metrics.get('max_generation', 0)}｜"
         f"代码型 {metrics.get('genotypes', '?')}｜遗传型 {metrics.get('heredity_types', '?')}"),
        (f"出生 {metrics.get('births', total.get('total_births', 0)):,}｜"
         f"终止 {metrics.get('deaths', total.get('total_deaths', 0)):,}｜"
         f"任务 {metrics.get('services', total.get('total_services', 0)):,}｜"
         f"包 {metrics.get('packets_sent', total.get('total_packets_sent', 0)):,}"),
        line,
        "[1]世界 [2]个体 [3]谱系 [4]资源 [5]通信 [6]遗传 [7]生态 [8]续跑 [9]体态/创新",
        line,
    ]

    if page == 1:
        open_tasks = metrics.get("open_tasks", {})
        rows += [
            "世界概览（逻辑基质额度不是每个个体的操作系统资源）",
            (f"出生途径：人工种子 {world.get('config', {}).get('founders', '?')}｜"
             f"基质基础复制 {metrics.get('basal_births', 0)}｜"
             f"程序分裂 {max(0, metrics.get('births', 0) - metrics.get('basal_births', 0) - world.get('config', {}).get('founders', 0))}"
             f"｜结构扩长后代 {metrics.get('structural_births', 0)}"),
            (f"时序挑战：" + (" ".join(
                f"{TASK_ZH.get(name, name)}={count}" for name, count in open_tasks.items()
            ) or "无待处理挑战")),
            (f"内存字 {metrics.get('memory_used', '?')}/{metrics.get('memory_limit', '?')}｜"
             f"本tick指令 {metrics.get('cpu_used', '?')}/{metrics.get('cpu_limit', '?')}｜"
             f"排队包 {metrics.get('queued_packets', 0)}｜平均代码长 {metrics.get('mean_length', '?')}"),
            "", "分区   活体   资源池       排队包   本tick发送",
        ]
        queues = world.get("packet_queues", [])
        sends = world.get("packet_sends", [])
        for zone, bank in enumerate(world.get("banks", [])):
            rows.append(
                f" {zone + 1:02}   {sum(p.get('zone') == zone for p in programs):5}   "
                f"{bank:9.3f}   {len(queues[zone]) if zone < len(queues) else 0:6}   "
                f"{sends[zone] if zone < len(sends) else 0:10}"
            )
        history = data.get("history", [])
        rows += [
            "", f"种群数量  {trend([r.get('alive', 0) for r in history], max(12, width - 30))}",
            f"代码多样性 {trend([r.get('diversity', 0) for r in history], max(12, width - 30))}",
            "现存遗传体态（代码结构）                 数量   角色",
        ]
        groups: Counter[str] = Counter(morphology_id(p.get("code", [])) for p in programs)
        for form, count in groups.most_common(7):
            example = next(p for p in programs if morphology_id(p.get("code", [])) == form)
            shape = phenotype(example.get("code", []))
            rows.append(f" {form}                               {count:4}   {shape['role']}")
        rows += ["", "人工提供了指令、种子、任务和资源规则；本页显示已提交的运行结果。"]

    elif page == 2:
        if program is None:
            rows += ["没有存活电子生命。世界不会自动补种；谱系记录仍可查看。"]
        else:
            challenge = _challenge_text(program.get("challenge"))
            inbox = program.get("inbox")
            buffer = program.get("child_buffer")
            written = program.get("copy_written") or []
            rows += [
                (f"个体 #{program['id']}｜主亲代={program.get('parent')}｜"
                 f"G{program.get('generation')}｜分区={program.get('zone', 0) + 1}｜"
                 f"供体={','.join(map(str, program.get('donor_ids', []))) or '无'}"),
                (f"额度 {program.get('credit', 0):.3f}｜年龄 {tick-program.get('born', tick)} tick｜"
                 f"子代 {program.get('offspring', 0)}｜成功/失败 "
                 f"{program.get('successes', 0)}/{program.get('failures', 0)}"),
                (f"IP={program.get('ip')} ACC={program.get('acc')} AUX={program.get('aux')} "
                 f"带头={program.get('data_head')}｜上一指令={program.get('last_op')}"),
                f"挑战：{challenge}｜收件箱：{'包#'+str(inbox.get('id')) if inbox else '空'}",
                (f"复制区间 [{program.get('copy_start', 0)}:{program.get('copy_end', 0) or len(program.get('code', []))}] "
                 f"→ 子体位置 {program.get('copy_target', 0)}｜缓冲 "
                 f"{sum(bool(x) for x in written)}/{len(buffer) if buffer is not None else 0}"),
                "私有可遗传数据带（^ 为带头）",
            ]
            tape = program.get("tape", [])
            rows.append(" ".join(
                f"{'^' if i == program.get('data_head') else ' '}{i:02}:{value:02x}"
                for i, value in enumerate(tape)
            ))
            rows += ["", " > 下一条；* 与主亲代同地址不同；次数为实际执行证据",
                     " 地址  16位字  带参指令             次数       亲代"]
            selected_birth = data.get("selected_birth") or {}
            if selected_birth.get("inserted_at") is not None:
                rows.insert(-2, f"基础复制插字实录：地址 {selected_birth['inserted_at']}；"
                                 "同地址差异不等于逐字突变。")
            parent_code = ancestor.get("code", []) if ancestor else program.get("code", [])
            counts = list(program.get("ip_counts") or [])
            for index, word in enumerate(program.get("code", [])):
                previous = parent_code[index] if index < len(parent_code) else None
                count = counts[index] if index < len(counts) else 0
                rows.append(
                    f" {'>' if program.get('ip') == index else ' '} {index:02}  {word:04x}  "
                    f"{instruction(word):<20} {count:8}   "
                    f"{'*' if previous != word else ' '} {instruction(previous) if previous is not None else '（插入）'}"
                )
            if ancestor:
                rows += ["", "与主亲代的序列对齐（不是随机变异历史重建）："]
                rows += aligned_changes(parent_code, program.get("code", [])) or ["可执行代码与主亲代相同。"]
            rows += ["j/k 选择存活个体；[/] 滚动查看全部代码。"]

    elif page == 3:
        path = data.get("ancestor_path", [])
        if path:
            rows += [f"所选 #{path[0]['id']} 的主亲代路径（供体边另列）",
                     "     ID   主亲代  供体   世代   子代   方式  插字 状态   代码型"]
            for item in path:
                rows.append(
                    f" {item['id']:6} {str(item['parent'] or '种子'):>8} "
                    f"{str(item.get('donor') or '-'):>5} G{item['generation']:<4} "
                    f"{item['offspring']:6} {BIRTH_MODE_ZH.get(item.get('birth_mode'), '?'):4} "
                    f"{str(item.get('inserted_at') if item.get('inserted_at') is not None else '-'):>4} "
                    f"{'存活' if item['died'] is None else '终止':4} {item['genotype']}"
                )
            rows.append("更早祖先已省略。" if data.get("path_truncated") else "已追溯到人工奠基程序。")
            donor_sources = path[0].get("sources", [])
            rows += ["", "所选个体的实际继承边："]
            rows += [f" {edge['kind']}：来源 #{edge['source']} {edge['detail']}"
                     for edge in donor_sources] or [" （记录中无继承边）"]
        rows += ["", "近期谱系（完整记录在数据库）",
                 "     ID   主亲代  供体 世代   出生   终止   变化 子代 插字 代码型"]
        for item in data.get("lineage", []):
            rows.append(
                f" {item['id']:6} {str(item['parent'] or '种子'):>8} "
                f"{str(item.get('donor') or '-'):>5} {item['generation']:4} "
                f"{item['born']:6} {str(item['died'] if item['died'] is not None else '存活'):>7} "
                f"{item['changes']:5} {item['offspring']:4} "
                f"{str(item.get('inserted_at') if item.get('inserted_at') is not None else '-'):>4} "
                f"{item['genotype']}"
            )

    elif page == 4:
        initial = float(metrics.get("initial_credits", total.get("initial_credits", 0)))
        issued = float(metrics.get("credits_issued", total.get("credits_issued", 0)))
        held = float(metrics.get("credits", 0))
        packet_credit = float(metrics.get("packet_credits", 0))
        spent = float(metrics.get("credits_spent", total.get("credits_spent", 0)))
        lost = float(metrics.get("credits_lost", total.get("credits_lost", 0)))
        error = initial + issued - held - packet_credit - spent - lost
        rows += [
            "逻辑资源账本（内部额度与宿主 CPU/RAM 分开）",
            f"初始 {initial:.6f} + 环境发放 {issued:.6f}",
            f"活体持有 {held:.6f} + 包携带 {packet_credit:.6f}",
            f"执行消费 {spent:.6f} + 终止/过期损耗 {lost:.6f}",
            f"守恒差 {error:.9f}（应仅有浮点累积误差）", "",
            "分区   环境池/上限       活体额度       队列额度   排队包",
        ]
        queues = world.get("packet_queues", [])
        cap = world.get("config", {}).get("bank_capacity", "?")
        for zone, bank in enumerate(world.get("banks", [])):
            zone_programs = [p for p in programs if p.get("zone") == zone]
            queue = queues[zone] if zone < len(queues) else []
            rows.append(
                f" {zone+1:02}   {bank:9.3f}/{cap}   "
                f"{sum(p.get('credit', 0) for p in zone_programs):11.3f}   "
                f"{sum(p.get('credit', 0) for p in queue):9.3f}   {len(queue):6}"
            )
        rows += [
            "", f"内存 {metrics.get('memory_used', '?')}/{metrics.get('memory_limit', '?')} 字"
            f"｜执行槽 {metrics.get('cpu_used', '?')}/{metrics.get('cpu_limit', '?')}",
            (f"任务成功/失败 {metrics.get('services', 0)}/{metrics.get('task_failures', 0)}"
             f"｜带预存 {metrics.get('memory_stages', 0)}"
             f"｜真实跨期带存取 {metrics.get('memory_services', 0)}"),
            "资源增长来自人工定义的分区供给；包转移和分裂本身不应凭空增发额度。",
        ]

    elif page == 5:
        queues = world.get("packet_queues", [])
        held_packets = [(p["id"], p.get("inbox")) for p in programs if p.get("inbox")]
        rows += [
            "通信与片段流（仅列实际存在或已提交的包活动）",
            (f"累计发送 {metrics.get('packets_sent', 0)}｜接收 {metrics.get('packets_received', 0)}｜"
             f"过期 {metrics.get('packets_expired', 0)}｜包服务 {metrics.get('packet_services', 0)}｜"
             f"片段交换 {metrics.get('fragments_exchanged', 0)}"),
            (f"正确变换 {metrics.get('packet_stages', 0)}｜转发 {metrics.get('packet_forwards', 0)}"
             f"｜片段交付 {metrics.get('fragment_deliveries', 0)}"
             f"｜重组出生 {metrics.get('recombined_births', 0)}"),
            ("当前种类：" + (" ".join(
                f"{PACKET_ZH.get(k, k)}={v}" for k, v in metrics.get("packet_kinds", {}).items()
            ) or "队列为空")), "",
        ]
        for zone, queue in enumerate(queues):
            rows.append(f"分区 {zone+1} 队列 {len(queue)}/{world.get('config', {}).get('packet_capacity', '?')}")
            rows += ["  " + _packet_line(packet, "排队") for packet in queue[:5]]
        rows += ["", f"个体收件箱 {len(held_packets)} 个"]
        rows += ["  " + _packet_line(packet, f"个体#{organism}")
                 for organism, packet in held_packets[:8]] or ["  （空）"]
        rows += ["", "近期通信事件（最新在前）"]
        for event in data.get("communication", {}).get("events", [])[:16]:
            detail = event["detail"]
            rows.append(
                f" T{event['tick']:<7} {EVENT_ZH.get(event['kind'], event['kind']):<8} "
                f"个体#{event['organism']} 包#{detail.get('packet', '-')} "
                f"源#{detail.get('origin', '-')} 字={detail.get('words', '-')}"
            )
        rows += ["", "代码里含发送指令只表示潜在能力；本页计数和包对象才是执行证据。"]

    elif page == 6:
        evidence = data.get("heredity")
        if not evidence:
            rows += ["遗传证据尚未加载。"]
        else:
            rows += [
                "已观察遗传（代码与私有数据带都属于可遗传状态）",
                (f"群组：最近 {evidence['size']} 次出生（上限2048），"
                 f"T{evidence['first_tick']} → T{evidence['last_tick']}"),
                f"相对主亲代发生变化                {evidence['changed']}",
                f"  代码变化 / 数据带变化           {evidence['code_changed']} / {evidence['tape_changed']}",
                f"含基因片段供体的出生              {evidence['recombined']}",
                f"变化个体后来产生过子代            {evidence['reproducing']}",
                f"变化个体具有同代码且同带直接子代  {evidence['retained']}",
                f"仍存活且暂时无子代                {evidence['alive_without_children']}", "",
                "同遗传结构延续实例：变化亲代 → 同代码/同数据带子代",
            ]
            rows += [f" #{parent} → #{child}" for parent, child in evidence["examples"]] or [" （窗口内没有）"]
            rows += [
                "", "存活样本存在右删失；暂时无子代不等于不育。",
                "这能证明观察到的结构被继承，不能单独证明适应性或开放式进化。",
            ]

    elif page == 7:
        ecology = data.get("ecology", {})
        rows += [
            "生态关系（由实际包流/片段流汇总；角色名称不参与奖励）",
            "来源 → 接收者   关系   已观察次数",
        ]
        rows += [f" #{source} → #{target}   {kind:<4}   {count:8}"
                 for source, target, kind, count in ecology.get("edges", [])] or [" （尚无跨个体资源或片段边）"]
        rows += ["", "近期谱系繁殖表现（仅已结束生命周期进入均值）",
                 "代码型         出生 已结束 存活 已繁殖 结束者平均子代 最深"]
        for item in ecology.get("cohort", []):
            rows.append(
                f" {item['genotype']} {item['born']:4} {item['completed']:6} {item['alive']:4} "
                f"{item['reproduced']:6} {item['mean_offspring']:14.3f} G{item['max_generation']}"
            )
        rows += [
            "", f"窗口起点：个体 ID > {ecology.get('floor', 0)}。",
            "包流是依赖候选；可重复干预和共同基质复测才是更强的功能证据。",
            "有限种子中的分化、遗传或生态边均不等于开放式进化。",
        ]

    elif page == 8:
        host = runtime.get("host", {})
        started_tick = runtime.get("started_tick")
        progressed = tick - started_tick if isinstance(started_tick, int) else "?"
        wall = max(0, time.time() - float(runtime.get("started_at", time.time())))
        rows += [
            "间歇运行、检查点与恢复",
            f"本会话起点 T{started_tick}｜已提交推进 {progressed} tick｜会话墙钟 {wall/3600:.2f} h",
            f"boot_id {runtime.get('boot_id', '?')}｜恢复既有世界={runtime.get('resumed', '?')}",
            f"服务提交 T{runtime.get('committed_tick', '?')}｜数据库检查点 T{tick}",
            f"检查点 SHA256 {data.get('fingerprint', '?')}", "",
            "实测宿主资源",
            (f"PID {runtime.get('pid', '?')}｜CPU累计 {host.get('cpu_seconds', '?')} s｜"
             f"采样CPU {host.get('cpu_percent', '?')}%"),
            f"RSS {host.get('rss_mb', '?')}/{host.get('rss_limit_mb', '?')} MB",
            (f"世界目录 {host.get('disk_mb', '?')}/{host.get('disk_limit_mb', '?')} MB｜"
             f"磁盘可用 {host.get('free_mb', '?')} MB"),
            f"速度 {runtime.get('rate', '?')} tick/s｜规则 {runtime.get('rules', world.get('rules', '?'))}", "",
            "近期会话/控制记录（最新在前）",
        ]
        rows += [f" T{item['tick']:<8} {item['action']:<16} {item['detail']}"
                 for item in data.get("controls", [])] or [" （尚无控制记录）"]
        rows += ["", "关机/休眠期间不推进是预期行为；恢复依据检查点，而非墙钟连续性。"]

    else:  # page 9
        evidence = data.get("morphology", {})
        rows += ["体态与创新候选：遗传结构、实际执行和生态关系分层显示"]
        if program is None:
            rows += ["没有存活个体；可滚动查看历史体态跃迁与创新记录。"]
        else:
            inherited = phenotype(program.get("code", []))
            actual = _actual_phenotype(program)
            rows += [
                f"所选 #{program['id']}｜遗传体态 {inherited['id']}｜{inherited['role']}",
                f"遗传模块（代码中具备）：{inherited['collapsed_architecture']}",
                (f"实际执行表型：{actual['architecture']}｜执行地址 {actual['sites']}/{len(program.get('code', []))} "
                 f"({actual['fraction']:.0%})｜最热IP {actual['hottest']}"),
                (f"实际行为计数：私带访问 {actual['private_accesses']}｜控制 {actual['conditional_runs']} "
                 f"/边 {actual['edges']}｜任务成功 {actual['services']}｜子代 {actual['offspring']}"),
                (f"实际通信：发送/接收 {actual['sent']}/{actual['received']}｜"
                 f"变换/转发/服务 {actual['transformed']}/{actual['forwarded']}/{actual['packet_services']}｜"
                 f"片段发送/接收 {actual['fragments_sent']}/{actual['fragments_received']}"), "",
                "近期遗传体态跃迁（变化出生）",
            ]
        rows += [f" {before} → {after}  {count} 次"
                 for before, after, count in evidence.get("transitions", [])] or [" （当前窗口无体态跃迁）"]
        rows += [
            f"体态改变 {evidence.get('changed', 0)}｜体态未变但字/参数/带变化 {evidence.get('retained', 0)}",
            "", "已登记创新候选（首次满足预定义观察条件，不表示更先进）",
        ]
        rows += [f" T{item['tick']} #{item['organism']} {item['signature']} {item['detail']}"
                 for item in evidence.get("innovations", [])] or [" （尚无登记候选）"]
        rows += [
            "", "遗传体态来自代码结构；执行表型只来自 ip_counts/流量等已提交计数。",
            "出现、保持和繁殖是不同证据层级；持续创新仍不等于开放式进化。",
        ]

    footer = [
        line,
        notice or runtime.get("error") or "空格 暂停/继续｜+/- 速度｜s 保存｜e 导出｜j/k 选个体｜[/] 滚动",
        "q：" + ("保存并停止世界进程" if owned else "退出观察（世界继续）") + "｜人工基质；结论以长期对照为准。",
    ]
    room = max(1, height - 6 - len(footer))
    body = rows[6:]
    offset = max(0, min(offset, max(0, len(body) - room)))
    visible = rows[:6] + body[offset:offset + room]
    blanks = [""] * max(0, height - len(footer) - len(visible))
    return "\n".join(fit_line(item, width) for item in visible + blanks + footer)


class Terminal:
    def __enter__(self):
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise RuntimeError("交互终端不可用；非交互检查请用 watch --once")
        self.saved = None
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            handle = kernel.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
                self.saved = (handle, mode.value)
                kernel.SetConsoleMode(handle, mode.value | 0x0004)
        else:
            import termios
            import tty
            self.saved = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        sys.stdout.write("\x1b[?1049h\x1b[?25l")
        sys.stdout.flush()
        return self

    def key(self, timeout: float = 0.2) -> str:
        if os.name == "nt":
            import msvcrt
            until = time.monotonic() + timeout
            while time.monotonic() < until:
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ("\x00", "\xe0"):
                        msvcrt.getwch()
                        return ""
                    return key
                time.sleep(0.025)
            return ""
        if select.select([sys.stdin], [], [], timeout)[0]:
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", errors="ignore")
        return ""

    def draw(self, text: str) -> None:
        sys.stdout.write("\x1b[H" + text.replace("\n", "\x1b[K\r\n") + "\x1b[J")
        sys.stdout.flush()

    def __exit__(self, *_):
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        if os.name == "nt" and self.saved is not None:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(*self.saved)
        elif os.name != "nt" and self.saved is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.saved)


def watch(directory: Path, *, once: bool = False, page: int = 1, owner=None) -> None:
    """Print one committed frame or interactively follow a persistent world."""

    reader = Reader(directory)
    try:
        if once:
            print(render(reader.read(page=page), page=page))
            return
        with Terminal() as terminal:
            selected = 0
            notice = ""
            next_frame = 0.0
            offset = 0
            data = reader.read(page=page)
            ids: list[int] = []
            while owner is None or not owner.stop_event.is_set():
                if time.monotonic() >= next_frame:
                    data = reader.read(page=page, selected=selected)
                    programs = data["snapshot"].get("programs", [])
                    ids = sorted(p["id"] for p in programs)
                    if selected not in ids:
                        selected = ids[0] if ids else 0
                        data = reader.read(page=page, selected=selected)
                    size = shutil.get_terminal_size((112, 38))
                    terminal.draw(render(
                        data, width=max(40, size.columns - 1), height=max(12, size.lines - 1),
                        page=page, selected=selected, ancestor=data.get("ancestor"),
                        notice=notice, owned=owner is not None, offset=offset,
                    ))
                    next_frame = time.monotonic() + 1
                key = terminal.key()
                if key in ("q", "\x1b", "\x03"):
                    break
                if key in tuple("123456789"):
                    page = int(key)
                    offset = 0
                    next_frame = 0
                elif key in ("[", "]"):
                    offset = max(0, offset + (5 if key == "]" else -5))
                    next_frame = 0
                elif key in ("j", "k") and ids:
                    selected = ids[(ids.index(selected) + (1 if key == "j" else -1)) % len(ids)]
                    offset = 0
                    next_frame = 0
                elif key in (" ", "s", "e", "+", "-"):
                    status = data.get("runtime", {}).get("status")
                    action = {
                        " ": "pause" if status == "running" else "resume",
                        "s": "snapshot", "e": "export", "+": "speed", "-": "speed",
                    }[key]
                    rate = float(data.get("runtime", {}).get("rate", 8) or 8)
                    value = min(32, max(0.25, rate * (2 if key == "+" else 0.5))) \
                        if key in ("+", "-") else None
                    try:
                        if owner is not None:
                            result = owner.control(action, value)
                            notice = {
                                "pause": "已暂停并保存", "resume": "已继续",
                                "snapshot": "已保存", "export": "已导出 experiment-v24-export.zip",
                                "speed": f"速度已调整为 {value:g} tick/s",
                            }[action]
                            if result:
                                notice += f"（T{result.get('tick', '?')}）"
                        else:
                            request_id = request(directory, action, value)
                            notice = f"请求 #{request_id} 已排队，等待世界进程处理：{action}"
                        next_frame = 0
                    except Exception as exc:  # terminal should remain usable
                        notice = str(exc)
                latest = data.get("request")
                if (latest and notice.startswith(f"请求 #{latest[0]} ")
                        and latest[2] != "pending"):
                    notice = f"请求 #{latest[0]} {latest[1]}：{latest[2]} {latest[3]}"
    finally:
        reader.close()


__all__ = [
    "Reader", "Terminal", "request", "watch", "render", "display_width",
    "fit_line", "instruction", "aligned_changes",
]
