"""Phase 10 §十八:Ablation 统一评测网格。

四组实验(同一模型架构、同一训练超参,只换数据):

| 实验 | 训练数据 | 关键差异 |
|---|---|---|
| EXP-A | `data/`(v1) | 词表**无** LIST_DIRECTORY,`FIND_FILE` 只有 filename 变体 —— 基线 |
| EXP-B | `data_v2/`(v2) | §十二 domain randomization:补 LIST_DIRECTORY + `FIND_FILE.suffix` |
| EXP-C | `data_v2/` + 错题回灌 | Phase 10.7:从**专用挖矿世界集 U3** 挖的 989 条错题 |
| EXP-D | `data_v2/` + LLM 示范 | 待 LLM 教师修好约定后加入(§十五 Metric C 达标才准入) |

**为什么必须有四组**:C 与 D 各自只动了一个变量 —— C 动"数据覆盖"、D 动"教师质量"。
只有 A/B/C 三组时分不清提升来自哪个变量。详见
`runs/phase10_hard_example_protocol.md` 与 `runs/phase10_teacher_alignment.md`。

**统一评测网格(本模块的核心纪律)**:
EXP-A 从未见过 LIST_DIRECTORY,若"各测各的"(EXP-A 只测 `data/test.jsonl`、
EXP-B 只测 `data_v2/test.jsonl`),两列数字**不可比** —— 任务数不同、
分布不同,任何 delta 都同时混了"数据变了"和"考卷变了"两个因素。
因此:每个 checkpoint 都在**同一组测试集**上各评一次,报告里显式标注
每个测试集的 goal 覆盖面,并单列 v2 新增 goal 的表现。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ldm.training.dataset.loader import load_split

OVERALL_FIELDS = (
    "steps",
    "action_accuracy",
    "target_accuracy",
    "argument_accuracy",
    "exact_decision_accuracy",
    "invalid_action_rate",
)


# -- 单格评测 -----------------------------------------------------------------

def evaluate_checkpoint(run_dir: str | Path, test_path: str | Path, batch_size: int = 128) -> dict[str, Any]:
    """在一个测试集上评测一个 checkpoint。返回 {overall, by_task, by_difficulty, error_counts}。"""
    from ldm.evaluation.exp_eval import _load_model
    from ldm.evaluation.offline import evaluate_split

    run_dir = Path(run_dir)
    model, ckpt_name = _load_model(run_dir)
    examples = load_split(test_path)
    result = evaluate_split(model, examples, batch_size=batch_size)
    metrics = result["metrics"]
    return {
        "checkpoint": ckpt_name,
        "test_file": str(test_path),
        "overall": metrics.get("overall", {}),
        "by_task": metrics.get("by_task", {}),
        "by_difficulty": metrics.get("by_difficulty", {}),
        "error_counts": metrics.get("error_counts", {}),
    }


def goals_in_test_set(test_path: str | Path) -> list[str]:
    """一个测试集覆盖了哪些 goal(用于在报告里标注可比性)。"""
    goals: set[str] = set()
    with open(Path(test_path), "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            task = (json.loads(line).get("task") or {})
            goals.add(str(task.get("goal", "")))
    return sorted(goals)


# -- 网格 ---------------------------------------------------------------------

def run_ablation(
    experiments: dict[str, str | Path],
    test_sets: dict[str, str | Path],
    progress: Any = print,
) -> dict[str, Any]:
    """experiments: {实验名: run_dir};test_sets: {测试集名: jsonl 路径}。

    返回 {"experiments", "test_sets", "grid": {exp: {test: cell}}}。
    """
    grid: dict[str, dict[str, Any]] = {}
    for exp_name, run_dir in experiments.items():
        grid[exp_name] = {}
        for test_name, test_path in test_sets.items():
            progress(f"[ablation] {exp_name} x {test_name} ...")
            grid[exp_name][test_name] = evaluate_checkpoint(run_dir, test_path)
    return {
        "experiments": {k: str(v) for k, v in experiments.items()},
        "test_sets": {k: str(v) for k, v in test_sets.items()},
        "test_set_goals": {k: goals_in_test_set(v) for k, v in test_sets.items()},
        "grid": grid,
    }


# -- 报告 ---------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmt_delta(v: float | None) -> str:
    """带符号的差值;None 表示缺一侧数据。"""
    if v is None:
        return "-"
    return f"{v:+.4f}"


def exclusive_goals(report: dict[str, Any]) -> dict[str, list[str]]:
    """哪些 goal 只出现在某一个测试集里。

    用途:统一评测网格下,这类 goal 的对比行是**新增覆盖**(基线从未训练过该目标),
    必须显式标出来,否则读者会把"基线为 0"误读成"基线退化了"。
    """
    per = report.get("test_set_goals", {}) or {}
    out: dict[str, list[str]] = {}
    if len(per) < 2:
        # 只有一个测试集时不存在"独有"概念 —— 否则会把该测试集的全部 goal
        # 都标成"新增覆盖",产生误导。
        return out
    for t, goals in per.items():
        others: set[str] = set()
        for other, gs in per.items():
            if other != t:
                others |= set(gs)
        only = sorted(set(goals) - others)
        if only:
            out[t] = only
    return out


def delta_vs_baseline(report: dict[str, Any], baseline: str | None = None) -> dict[str, Any]:
    """相对基线的差值(overall + 逐任务)。基线默认取 experiments 的第一个。

    回答两个问题:①v2 训练有没有补上新 goal 的缺口;②有没有伤害原有 goal。
    """
    exps = list(report["experiments"].keys())
    if not exps:
        return {}
    base = baseline or exps[0]
    grid = report["grid"]
    out: dict[str, Any] = {"baseline": base, "by_test": {}}
    for t in report["test_sets"]:
        base_cell = grid.get(base, {}).get(t) or {}
        base_ov = (base_cell.get("overall") or {}).get("exact_decision_accuracy")
        base_task = base_cell.get("by_task") or {}
        rows: dict[str, Any] = {}
        for e in exps:
            if e == base:
                continue
            cell = grid.get(e, {}).get(t) or {}
            ov = (cell.get("overall") or {}).get("exact_decision_accuracy")
            by_task = cell.get("by_task") or {}
            goals = sorted(set(base_task) | set(by_task))
            rows[e] = {
                "overall": ov,
                "overall_delta": (None if ov is None or base_ov is None else round(ov - base_ov, 4)),
                "by_task_delta": {
                    g: (None if (by_task.get(g) or {}).get("exact_decision_accuracy") is None
                        or (base_task.get(g) or {}).get("exact_decision_accuracy") is None
                        else round((by_task[g]["exact_decision_accuracy"]
                                    - base_task[g]["exact_decision_accuracy"]), 4))
                    for g in goals
                },
            }
        out["by_test"][t] = rows
    return out


def render_markdown(report: dict[str, Any]) -> str:
    """把网格渲染成可读的 markdown(纯函数,便于离线测试)。"""
    exps = list(report["experiments"].keys())
    tests = list(report["test_sets"].keys())
    grid = report["grid"]
    # 标题按实际实验名生成 —— 写死 "A/B/C" 会在加入 EXP-D 后说谎。
    lines: list[str] = [f"# Phase 10 §十八 Ablation:{' / '.join(exps)}", ""]

    # -- 实验定义 --
    lines += ["## 实验定义", "", "| 实验 | run 目录 |", "|---|---|"]
    for e in exps:
        lines.append(f"| {e} | `{report['experiments'][e]}` |")
    lines += ["", "## 评测网格(每个 checkpoint 在同一组测试集上各评一次)", "",
              "| 测试集 | 文件 | 覆盖 goal |", "|---|---|---|"]
    for t in tests:
        goals = report.get("test_set_goals", {}).get(t, [])
        lines.append(f"| {t} | `{report['test_sets'][t]}` | {', '.join(goals) if goals else '-'} |")
    lines.append("")
    excl = exclusive_goals(report)
    if excl:
        lines.append("> **新增覆盖提示**:统一网格下,下列 goal 只存在于对应测试集 —— "
                     "基线实验从未训练过该目标,该行的低分是**能力缺口**而不是退化。")
        for t, gs in excl.items():
            lines.append(f"> - 测试集 `{t}` 独有 goal:{', '.join(gs)}")
        lines.append("")

    # -- 总览 --
    lines += ["## 总览(exact_decision_accuracy / target_accuracy / action_accuracy)", ""]
    header = "| 实验 | " + " | ".join(tests) + " |"
    lines += [header, "|---" * (len(tests) + 1) + "|"]
    for e in exps:
        cells = []
        for t in tests:
            ov = (grid.get(e, {}).get(t) or {}).get("overall") or {}
            if not ov:
                cells.append("n/a")
            else:
                cells.append(f"{_fmt(ov.get('exact_decision_accuracy'))} / "
                             f"{_fmt(ov.get('target_accuracy'))} / "
                             f"{_fmt(ov.get('action_accuracy'))}")
        lines.append(f"| {e} | " + " | ".join(cells) + " |")
    lines.append("")

    # -- 逐任务 exact --
    for t in tests:
        goals = sorted({g for e in exps
                        for g in ((grid.get(e, {}).get(t) or {}).get("by_task") or {})})
        lines += [f"## 逐任务 exact_decision_accuracy — 测试集 `{t}`", "",
                  "| 实验 | " + " | ".join(goals) + " |",
                  "|---" * (1 + len(goals)) + "|"]
        for e in exps:
            by_task = (grid.get(e, {}).get(t) or {}).get("by_task") or {}
            row = [_fmt((by_task.get(g) or {}).get("exact_decision_accuracy")) for g in goals]
            lines.append(f"| {e} | " + " | ".join(row) + " |")
        lines.append("")

    # -- 相对基线的变化(直接回答"补上缺口了吗 / 伤害原有任务了吗") --
    delta = delta_vs_baseline(report)
    if delta and delta["by_test"]:
        base = delta["baseline"]
        lines += [f"## 相对基线 `{base}` 的变化(Δ exact_decision_accuracy)", "",
                  "> 同一测试集内可比(统一网格);**跨列不可比**(测试集不同)。", ""]
        for t, rows in delta["by_test"].items():
            goals = sorted({g for r in rows.values() for g in r["by_task_delta"]})
            lines += [f"### 测试集 `{t}`", "",
                      "| 实验 | overall Δ | " + " | ".join(goals) + " |",
                      "|---" * (2 + len(goals)) + "|"]
            for e, r in rows.items():
                cells = [_fmt_delta(r["by_task_delta"].get(g)) for g in goals]
                lines.append(f"| {e} | {_fmt_delta(r['overall_delta'])} | " + " | ".join(cells) + " |")
            lines.append("")

    # -- 错误构成 --
    ekeys = sorted({k for e in exps for t in tests
                    for k in ((grid.get(e, {}).get(t) or {}).get("error_counts") or {})})
    lines += ["## 错误构成(次数)", "",
              "| 实验 | 测试集 | " + " | ".join(ekeys) + " |",
              "|---" * (2 + len(ekeys)) + "|"]
    for e in exps:
        for t in tests:
            ec = (grid.get(e, {}).get(t) or {}).get("error_counts") or {}
            lines.append(f"| {e} | {t} | " + " | ".join(str(ec.get(k, 0)) for k in ekeys) + " |")
    lines.append("")
    return "\n".join(lines)


def write_ablation_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    """写出 ablation.json + ablation.md,返回两个路径。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "ablation.json"
    md_path = out / "ablation.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def parse_pairs(spec: Iterable[str], what: str) -> dict[str, str]:
    """解析 `name=path,name2=path2` 形式。"""
    out: dict[str, str] = {}
    for item in spec:
        if "=" not in item:
            raise SystemExit(f"{what} 需为 name=path 形式,收到: {item!r}")
        name, _, path = item.partition("=")
        out[name.strip()] = path.strip()
    return out
