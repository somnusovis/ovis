"""ANSI terminal observatory; no browser, HTTP server, GUI toolkit or curses wheel.

The viewer reads only committed state. Controls use a small SQLite inbox that
the single world owner processes. Closing an attached viewer never ends a world.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import select
import shutil
import sqlite3
import sys
import time
import unicodedata

from .core import Op
from .phenotype import morphology_id, phenotype

OP_ZH = {
    Op.NOP: '空操作', Op.READ: '读取', Op.XOR: '异或', Op.ADD: '加法', Op.NAND: '与非',
    Op.EMIT: '提交', Op.RESERVE: '预留', Op.COPY: '复制', Op.COPY_LOOP: '复制循环',
    Op.DIVIDE: '分裂', Op.RESTART: '重启', Op.HOP: '迁移', Op.SWAP: '交换',
    Op.INC: '自增', Op.IFZERO: '零跳过',
}
STATUS_ZH = {'running': '运行中', 'paused': '已暂停', 'guarded': '资源保护暂停',
             'extinct': '已灭绝', 'error': '错误', 'stopped': '已停止', 'offline': '离线'}
TASK_ZH = {'XOR': '异或', 'ADD': '加法', 'NAND': '与非', '': '无'}
EVENT_ZH = {'BIRTH': '出生', 'DEATH': '终止', 'WORLD_CREATED': '世界创建',
            'DEMAND_SHIFT': '需求变化', 'EXTINCTION': '灭绝'}


def op_name(value):
    return OP_ZH[Op(value)]


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 0 if unicodedata.combining(ch) else 1
               for ch in str(text))


def fit_line(text, width):
    result, used = [], 0
    for ch in str(text):
        cells = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in 'WF' else 1
        if used + cells > width:
            break
        result.append(ch)
        used += cells
    return ''.join(result) + ' ' * (width-used)


def request(directory: Path, action: str, value=None) -> int:
    path = directory.resolve() / "world.sqlite3"
    if not path.exists():
        raise ValueError("世界数据库不存在")
    with closing(sqlite3.connect(path, timeout=5)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='runtime'").fetchone()
        runtime = json.loads(row[0]) if row else {}
        if time.time() - runtime.get("heartbeat", 0) > 8 or runtime.get("status") == "stopped":
            raise ValueError("世界服务离线；请先启动常驻服务或 tui")
        with db:
            count = db.execute("SELECT count(*) FROM requests WHERE status='pending'").fetchone()[0]
            if count >= 32:
                raise ValueError("控制队列已满")
            cursor = db.execute("INSERT INTO requests(action,value) VALUES (?,?)", (action, json.dumps(value)))
            return cursor.lastrowid


class Reader:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.db = sqlite3.connect((self.directory / "world.sqlite3").as_uri()+"?mode=ro", uri=True, timeout=5)

    def read(self, *, page=1, selected=0) -> dict:
        self.db.execute("BEGIN")
        try:
            row = self.db.execute("SELECT tick,payload,fingerprint FROM checkpoints ORDER BY tick DESC LIMIT 1").fetchone()
            if row is None:
                raise ValueError("no checkpoint")
            snapshot = json.loads(row[1])
            m = self.db.execute("SELECT payload FROM metrics WHERE tick=?", (row[0],)).fetchone()
            status = self.db.execute("SELECT value FROM metadata WHERE key='runtime'").fetchone()
            runtime = json.loads(status[0]) if status else {}
            history = [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM metrics ORDER BY tick DESC LIMIT 100")][::-1]
            lineage = [dict(zip(("id", "parent", "generation", "born", "died", "genotype", "changes", "offspring"), r)) for r in self.db.execute("SELECT id,parent,generation,born,died,genotype,changes,offspring FROM ancestry ORDER BY id DESC LIMIT 100")]
            latest_request = self.db.execute("SELECT id,action,status,result FROM requests ORDER BY id DESC LIMIT 1").fetchone()
            detail = {}
            programs = snapshot['programs']
            program = next((p for p in programs if p['id'] == selected), programs[0] if programs else None)
            if page == 2 and program and program['parent'] is not None:
                detail['ancestor'] = self.ancestor(program['parent'])
            if page == 3 and program:
                path, seen, oid = [], set(), program['id']
                while oid is not None and len(path) < 24 and oid not in seen:
                    seen.add(oid)
                    item = self.ancestor(oid)
                    if item is None:
                        break
                    path.append(item)
                    oid = item['parent']
                detail['ancestor_path'] = path
                detail['path_truncated'] = oid is not None
            if page == 6:
                # Bounded birth cohort plus indexed direct-child lookups. No scan
                # of the complete experiment on every terminal refresh.
                cohort = self.db.execute('''SELECT id,parent,code,changes,offspring,died,born
                    FROM ancestry ORDER BY id DESC LIMIT 2048''').fetchall()
                changed = [r for r in cohort if r[1] is not None and r[3] > 0]
                reproducing = [r for r in changed if r[4] > 0]
                retained = []
                for r in reproducing:
                    child = self.db.execute('''SELECT id FROM ancestry
                        WHERE parent=? AND code=? ORDER BY id LIMIT 1''', (r[0], r[2])).fetchone()
                    if child:
                        retained.append((r[0], child[0]))
                detail['evidence'] = {
                    'size': len(cohort), 'first_tick': min((r[6] for r in cohort), default=row[0]),
                    'last_tick': row[0], 'changed': len(changed),
                    'reproducing': len(reproducing), 'retained': len(retained),
                    'alive_without_children': sum(r[5] is None and r[4] == 0 for r in changed),
                    'examples': retained[-8:],
                }
            if page == 7:
                # Observational cohort evidence. Completed lifetimes avoid counting
                # still-living programs as sterile; alive counts expose censoring.
                floor = max(0, snapshot['next_id'] - 4097)
                rows = self.db.execute('''SELECT genotype,code,count(*),
                    sum(died IS NOT NULL),sum(died IS NULL),
                    sum(CASE WHEN died IS NOT NULL AND offspring>0 THEN 1 ELSE 0 END),
                    avg(CASE WHEN died IS NOT NULL THEN offspring END),
                    max(generation)
                    FROM ancestry WHERE id>? GROUP BY genotype,code
                    ORDER BY sum(died IS NOT NULL) DESC, genotype LIMIT 16''', (floor,)).fetchall()
                detail['selection_evidence'] = [{
                    'genotype': r[0], 'code': json.loads(r[1]), 'born': r[2],
                    'completed': r[3], 'alive': r[4], 'reproduced': r[5],
                    'mean_offspring': r[6] or 0.0, 'max_generation': r[7]
                } for r in rows]
                detail['selection_floor'] = floor
            if page == 9:
                floor = max(0, snapshot['next_id'] - 4097)
                transitions = Counter()
                changed_architecture = retained_architecture = 0
                for child, parent in self.db.execute('''SELECT c.code,p.code
                    FROM ancestry c JOIN ancestry p ON p.id=c.parent
                    WHERE c.id>? AND c.changes>0''', (floor,)):
                    child_code, parent_code = json.loads(child), json.loads(parent)
                    before, after = morphology_id(parent_code), morphology_id(child_code)
                    transitions[(before, after)] += 1
                    if before == after:
                        retained_architecture += 1
                    else:
                        changed_architecture += 1
                detail['morphology_evidence'] = {
                    'floor': floor, 'changed': changed_architecture,
                    'retained': retained_architecture,
                    'transitions': [(*pair, count) for pair, count in transitions.most_common(8)],
                }
            return {"snapshot": snapshot, "metrics": json.loads(m[0]),
                    "runtime": runtime, "history": history, "lineage": lineage,
                    "fingerprint": row[2], "request": latest_request, **detail}
        finally:
            self.db.rollback()

    def ancestor(self, oid: int) -> dict | None:
        r = self.db.execute("SELECT id,parent,generation,code,died,offspring FROM ancestry WHERE id=?", (oid,)).fetchone()
        if r is None:
            return None
        return {"id": r[0], "parent": r[1], "generation": r[2], "code": json.loads(r[3]), "died": r[4], "offspring": r[5]}

    def close(self):
        self.db.close()


def trend(values: list[float], width=60) -> str:
    if not values:
        return "（等待已提交样本）"
    chars = " .:-=+*#%@"
    hi, lo = max(values), min(values)
    sampled = [values[min(len(values)-1, int(i*len(values)/width))] for i in range(width)]
    return "".join(chars[round((v-lo)/max(hi-lo, 1e-9)*9)] for v in sampled)


def genotype(code: list[int]) -> str:
    import hashlib
    return hashlib.sha256(bytes(code)).hexdigest()[:12]


def aligned_changes(parent: list[int], child: list[int]) -> list[str]:
    """One sequence alignment, not a reconstruction of random mutation events."""
    result = []
    for tag, a, b, c, d in SequenceMatcher(None, parent, child, autojunk=False).get_opcodes():
        if tag != 'equal':
            before = ' '.join(op_name(op) for op in parent[a:b]) or '（空）'
            after = ' '.join(op_name(op) for op in child[c:d]) or '（空）'
            label = {'replace':'替换', 'delete':'删除', 'insert':'插入'}[tag]
            result.append(f'{label} 亲代[{a}:{b}] {before} → 子代[{c}:{d}] {after}')
    return result


def render(data: dict, *, width=112, height=38, page=1, selected=0,
           ancestor: dict | None = None, notice="", owned=False, offset=0) -> str:
    width, height = max(40, min(width, 180)), max(12, min(height, 70))
    w, m, rt = data["snapshot"], data["metrics"], data["runtime"]
    online = time.time()-rt.get("heartbeat", 0) < 8 and rt.get("status") != "stopped"
    status = STATUS_ZH.get(rt.get("status", "offline"), rt.get("status", "离线")) if online else "离线／已保存状态"
    programs = w["programs"]
    p = next((p for p in programs if p["id"] == selected), programs[0] if programs else None)
    ancestor = ancestor or data.get('ancestor')
    line = "-" * width
    rows = [f"OVIS｜电子生命｜{status}｜{'世界进程' if owned else '只读观察器'}",
            f"T {m['tick']:,} 已提交｜存活 {m['alive']}/{w['config']['max_population']}｜历史最深 G{m['max_generation']}｜类型 {m['genotypes']}｜变异出生 {m['mutated_births']}",
            f"出生 {m['births']:,}｜终止 {m['deaths']:,}｜执行指令 {m['instructions']:,}｜有效输出 {m['services']:,}",
            line, "[1]世界 [2]程序 [3]谱系 [4]事件 [5]资源 [6]遗传 [7]选择 [8]续跑 [9]体态", line]
    if page == 1:
        rows += ["执行分区（逻辑资源池，不是生物身体）", "分区   程序数   可用额度        需求：异或／加法／与非"]
        for z, bank in enumerate(w["banks"]):
            weights = ([8,1,1], [5,4,1], [5,1,4])[(m['tick']//w['config']['season_ticks']+z)%3]
            count = sum(p["zone"] == z for p in programs)
            rows.append(f" {z+1:02}    {count:6}       {bank:8.2f}            {weights[0]*10:2}% / {weights[1]*10:2}% / {weights[2]*10:2}%")
        rows += ["", f"种群数量  {trend([r['alive'] for r in data['history']], max(12,width-30))}",
                 f"类型多样性 {trend([r['diversity'] for r in data['history']], max(12,width-30))}",
                 f"样本窗口：T{data['history'][0]['tick']} → T{m['tick']}；两条曲线分别按自身范围缩放。", "",
                 "现存程序类型          数量   世代范围       指令"]
        groups = Counter(genotype(p["code"]) for p in programs)
        for code_id, count in groups.most_common(8):
            group = [p for p in programs if genotype(p["code"]) == code_id]
            code = " ".join(op_name(op) for op in group[0]["code"])
            rows.append(f" {code_id}            {count:3}      G{min(p['generation'] for p in group):<3}-G{max(p['generation'] for p in group):<3}     {code}")
        rows += ["", "初始复制程序由人工设计；这里观察到变异和后代，",
                 "但这本身不证明开放式进化或适应性提高。"]
    elif page == 2:
        if p is None:
            rows += ["没有存活程序。可检查谱系与事件；世界不会自动补种。"]
        else:
            rows += [f"程序 #{p['id']}｜亲代={p['parent']}｜G{p['generation']}｜分区={p['zone']+1}",
                     f"额度 {p['credit']:.3f}｜年龄 {m['tick']-p['born']} tick｜子代 {p['offspring']}｜有效输出 {p['successes']}",
                     f"IP={p['ip']}  A={p['a']} B={p['b']} R={p['register']}｜上一指令={OP_ZH.get(Op[p['last_op']], p['last_op']) if p['last_op'] in Op.__members__ else p['last_op']}｜请求={TASK_ZH.get(p['task'], p['task'])}",
                     f"复制头 {p['copy_head']}/{len(p['code'])}｜预留={p['reserved']}｜缓冲={p['buffer']}",
                     "", " > 表示下一条指令；* 表示与亲代同地址不同", " 地址  指令          亲代"]
            parent_code = ancestor["code"] if ancestor else p["code"]
            for i, op in enumerate(p["code"]):
                prev = parent_code[i] if i < len(parent_code) else None
                rows.append(f" {'>' if p['ip']==i else ' '} {i:02}  {op_name(op):<12} {'*' if op!=prev else ' '} {op_name(prev) if prev is not None else '（插入）'}")
            if ancestor:
                rows += [f"亲代 #{ancestor['id']}：{len(parent_code)} 条指令 → {len(p['code'])}；亲代子代数 {ancestor['offspring']}"]
                rows += ['序列对齐（只是一种对齐解释，不是变异历史重建）']
                rows += aligned_changes(parent_code, p['code']) or ['完整继承了相同的可执行代码。']
            rows += ["", "j/k：选择上一个／下一个存活程序。初始程序不是学习型大脑。"]
    elif page == 3:
        path = data.get('ancestor_path', [])
        if path:
            rows += [f"所选 #{path[0]['id']} 的祖先路径（j/k 选择存活程序）",
                     '     ID     亲代   世代   子代数   状态   程序类型']
            for item in path:
                rows.append(f" {item['id']:6} {str(item['parent'] or '种子'):>8} {item['generation']:5} {item['offspring']:8}  {'存活' if item['died'] is None else '终止':4}   {genotype(item['code'])}")
            rows += ['更早祖先省略；显示上限为24层。' if data.get('path_truncated') else '已追溯到奠基程序。', '']
        rows += ["近期谱系（数据库保留完整谱系）", "     ID     亲代   世代   出生   终止   变化   子代   类型"]
        for a in data["lineage"]:
            rows.append(f" {a['id']:6}   {str(a['parent'] or '种子'):>6}   {a['generation']:4} {a['born']:6} {str(a['died'] if a['died'] is not None else '存活'):>7}   {a['changes']:4}   {a['offspring']:4}   {a['genotype']}")
    elif page == 4:
        rows += ["世界事件（最新在前；无伪造活动）"]
        for e in reversed(w["recent"]):
            d = e["detail"]
            if e["kind"] == "BIRTH":
                text = f"#{e['organism']} ← #{d['parent'] or '种子'} G{d['generation']} 变化={d['changes']} 代码={d['genotype']}"
            elif e["kind"] == "DEATH":
                text = f"#{e['organism']} 执行额度耗尽；年龄={d['age']} 子代={d['offspring']}"
            else:
                text = json.dumps(d, separators=(",", ":"))
            rows.append(f" T{e['tick']:<7} {EVENT_ZH.get(e['kind'], e['kind']):<8} {text}")
    elif page == 6:
        e = data.get('evidence')
        if e is None:
            rows += ['遗传证据尚未加载。']
        else:
            rows += ['已观察到的遗传（出生记录，不是适应度分数）',
                     f"群组：最近 {e['size']} 次出生（上限2048），T{e['first_tick']} → T{e['last_tick']}",
                     f"代码发生变化的出生                 {e['changed']}",
                     f"产生过子代的变化程序               {e['reproducing']}",
                     f"具有同码直接子代                   {e['retained']}",
                     f"仍存活、暂时没有子代               {e['alive_without_children']}", '',
                     '代码保留实例：变化亲代 → 同码子代']
            rows += [f' #{parent} → #{child}' for parent, child in e['examples']] or ['（本群组内没有）']
            rows += ['', '计数对象是亲代；其后代可能已超出当前群组窗口。',
                     '存活程序的生命周期尚未结束；无子代不等于不育。',
                     '这里只证明代码继承，不证明适应性提高或开放式进化。',
                     '种子与执行规则由人工定义；观察器不选择幸存者。']
    elif page == 7:
        evidence = data.get('selection_evidence', [])
        rows += ['观察到的谱系繁殖表现（最近最多4096次出生）',
                 '类型          出生  已结束  存活  已繁殖  已结束者平均子代  最深世代',
                 '仍存活的生命周期被单列，不会被当作零子代。']
        for item in evidence:
            rows.append(f" {item['genotype']}  {item['born']:4}  {item['completed']:6}  "
                        f"{item['alive']:4}  {item['reproduced']:6}  "
                        f"{item['mean_offspring']:16.3f}  G{item['max_generation']}")
        if not evidence:
            rows.append('（尚无谱系样本）')
        rows += ['', f"窗口起点：程序ID > {data.get('selection_floor', 0)}。",
                 '这是同一运行历史中的观察关联，会受出生时刻、分区和竞争者影响。',
                 '共同基质配对复测由 scripts/electronic-assay.py 单独执行；',
                 '只有跨配对种子重复出现的差异，才构成更强的特定环境适应证据。',
                 '任何结果仍不等于开放式进化。']
    elif page == 8:
        host = rt.get('host', {})
        started_tick = rt.get('started_tick')
        tick_delta = m['tick']-started_tick if isinstance(started_tick, int) else None
        cpu_seconds = host.get('cpu_seconds')
        wall_span = max(0, time.time()-rt.get('started_at', time.time()))
        rows += ['间歇运行与恢复',
                 f" 当前已提交 tick          {m['tick']:,}",
                 f" 本进程启动 tick          {started_tick if started_tick is not None else '旧进程，重启后开始记录'}",
                 f" 本进程已推进 tick        {tick_delta if tick_delta is not None else '等待下次VM启动'}",
                 f" 本进程CPU累计            {f'{cpu_seconds:.1f} 秒' if isinstance(cpu_seconds, (int,float)) else '等待下次VM启动'}",
                 f" 本进程墙钟跨度           {wall_span/3600:.2f} 小时（包含宿主休眠，不是计算时长）",
                 f" VM启动标识               {str(rt.get('boot_id', '等待下次VM启动'))[:36]}",
                 f" 检查点                    T{rt.get('committed_tick', m['tick']):,}", '',
                 '关闭电脑或暂停VM时，电子世界不会偷偷推进，也不会因此受罚。',
                 '下次VM启动后，常驻服务从SQLite检查点、保存的RNG和程序状态继续。',
                 '研究进度以已提交tick、跨会话谱系和累计CPU下限衡量；',
                 '墙钟空档只作为审计记录，不再要求电脑连续开机24小时。',
                 '若世界服务未设为开机启动，需要人工启动systemd用户服务。']
    elif page == 9:
        forms = {}
        for program in programs:
            form = phenotype(program['code'])
            item = forms.setdefault(form['id'], {'form': form, 'count': 0,
                'genotypes': set(), 'min_generation': program['generation'],
                'max_generation': program['generation']})
            item['count'] += 1
            item['genotypes'].add(genotype(program['code']))
            item['min_generation'] = min(item['min_generation'], program['generation'])
            item['max_generation'] = max(item['max_generation'], program['generation'])
        rows += ['电子体态：可执行模块的有序结构，不是碳基外形',
                 '体态ID      数量 代码型 世代范围    功能角色／模块骨架']
        for fid, item in sorted(forms.items(), key=lambda pair: (-pair[1]['count'], pair[0]))[:14]:
            form = item['form']
            rows.append(f" {fid}  {item['count']:4} {len(item['genotypes']):5} "
                        f"G{item['min_generation']:<3}-G{item['max_generation']:<3}  "
                        f"{form['role']}｜{form['architecture']}")
        evidence = data.get('morphology_evidence', {})
        rows += ['', f"近期变化出生的体态改变 {evidence.get('changed', 0)}；"
                 f"代码变化但体态骨架保留 {evidence.get('retained', 0)}。",
                 '常见亲代体态 → 子代体态：']
        rows += [f" {before} → {after}  {count}次" for before, after, count
                 in evidence.get('transitions', [])] or ['（当前窗口内没有体态跃迁）']
        rows += ['', '“感/算/出/预/拷/环/分/控/迁”分别表示电子执行模块。',
                 '体态相同可以包含不同算术opcode；体态出现不保证其一定可繁殖。',
                 '共同基质复测和实际谱系延续才用于判断功能；体态丰富也不等于开放式进化。']
    else:
        host = rt.get("host", {})
        balance = m['initial_credits']+m['credits_issued']-m['credits_spent']-m['credits_lost']-m['credits']
        rows += ["逻辑基质", f" 本 tick 执行指令   {m['cpu_used']} / {m['cpu_limit']}",
                 f" 已分配内存字        {m['memory_used']} / {m['memory_limit']}（含复制缓冲）",
                 f" 执行额度            {m['credits']:.6f}",
                 f" 额度账本误差        {balance:.9f}（浮点累积）",
                 "", "实测宿主资源（与逻辑账本分开）",
                 f" 进程内存 RSS        {host.get('rss_mb', '?')} / {host.get('rss_limit_mb', '?')} MB",
                 f" 进程 CPU            {host.get('cpu_percent', '?')}%",
                 f" 实验目录            {host.get('disk_mb', '?')} / {host.get('disk_limit_mb', '?')} MB",
                 f" 宿主可用磁盘        {host.get('free_mb', '?')} MB", "",
                 "检查点／执行", f" 速度                {rt.get('rate', '?')} tick/s（无结束时刻）",
                 f" 运行进程 PID         {rt.get('pid', '?')}", f" 检查点 SHA256        {data['fingerprint']}",
                 " 每8 tick自动保存；异常终止最多丢失7个未提交tick。",
                 " 达到资源上限时暂停世界；灭绝后不会自动补种。"]
    footer = [line, notice or rt.get("error") or "空格 暂停/继续｜+/- 速度｜s 保存｜e 导出｜j/k 选择｜[/] 滚动",
              "q：" + ("保存并停止世界进程" if owned else "退出观察（世界继续）") + "｜人工种子；进化仍在研究中。"]
    room = max(1, height-6-len(footer))
    body = rows[6:]
    offset = max(0,min(offset,max(0,len(body)-room)))
    visible = rows[:6]+body[offset:offset+room]
    return "\n".join(fit_line(row, width) for row in visible + [""]*max(0,height-len(footer)-len(visible)) + footer)


class Terminal:
    def __enter__(self):
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise RuntimeError("interactive terminal required; use watch --once for plain-text output")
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

    def key(self, timeout=0.2):
        if os.name == "nt":
            import msvcrt
            until = time.monotonic()+timeout
            while time.monotonic() < until:
                if msvcrt.kbhit():
                    k = msvcrt.getwch()
                    if k in ('\x00','\xe0'):
                        msvcrt.getwch()
                        return ""
                    return k
                time.sleep(.025)
            return ""
        if select.select([sys.stdin], [], [], timeout)[0]:
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", errors="ignore")
        return ""

    def draw(self, text):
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


def watch(directory: Path, *, once=False, page=1, owner=None):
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
            data = reader.read()
            while owner is None or not owner.stop_event.is_set():
                if time.monotonic() >= next_frame:
                    data = reader.read(page=page, selected=selected)
                    programs = data["snapshot"]["programs"]
                    ids = [p["id"] for p in programs]
                    if selected not in ids:
                        selected = ids[0] if ids else 0
                    p = next((p for p in programs if p["id"] == selected), None)
                    ancestor = data.get('ancestor')
                    size = shutil.get_terminal_size((112, 38))
                    terminal.draw(render(data, width=size.columns-1, height=size.lines-1,
                                         page=page, selected=selected, ancestor=ancestor,
                                         notice=notice, owned=owner is not None, offset=offset))
                    next_frame = time.monotonic()+1  # observation rate independent of world speed
                key = terminal.key()
                if key in ('q', '\x1b', '\x03'):
                    break
                if key in ('1','2','3','4','5','6','7','8','9'):
                    page = int(key)
                    offset = 0
                    next_frame = 0
                elif key in ('[', ']'):
                    offset = max(0, offset + (5 if key == ']' else -5))
                    next_frame = 0
                elif key in ('j','k') and ids:
                    selected = ids[(ids.index(selected)+(1 if key=='j' else -1)) % len(ids)]
                    next_frame = 0
                elif key in (' ','s','e','+','-'):
                    status = data["runtime"].get("status")
                    action = {' ': 'pause' if status == 'running' else 'resume', 's':'snapshot', 'e':'export', '+':'speed','-':'speed'}[key]
                    value = min(32,max(.5,data["runtime"].get("rate",8)*(2 if key=='+' else .5))) if key in ('+','-') else None
                    try:
                        if owner is not None:
                            owner.control(action, value)
                            notice = {'pause':'已暂停', 'resume':'已继续', 'snapshot':'已保存',
                                      'export':'已导出：experiment-export.zip', 'speed':'速度已调整'}[action]
                        else:
                            rid = request(directory, action, value)
                            notice = f"请求 #{rid} 已排队，等待世界进程处理：{action}"
                        next_frame = 0
                    except Exception as exc:
                        notice = str(exc)
                req = data.get("request")
                if req and notice.startswith(f"Request #{req[0]} ") and req[2] != 'pending':
                    notice = f"请求 #{req[0]} {req[1]}：{req[2]} {req[3]}"
    finally:
        reader.close()
