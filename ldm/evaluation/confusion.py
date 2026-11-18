"""Phase 10.6 教师强制逐步混淆矩阵。

## 为什么单独做这一层

§十七 训练完只会给出一个 `exact_decision_accuracy`。但用户指出的最大风险不是
"不会",而是**状态表示有没有学到** —— 这两件事在单一准确率里分不开:

- `action_accuracy = 0.9955` 看着很好,但 `target_accuracy = 0.9293`,
  说明**"该不该调工具"学会了,"调哪个实体"没学会**;
- 而 target 错又有两种完全不同的成因:预测了一个**别的实体**(表示学错了),
  还是**没给 target**(head 没触发)。

所以要按维度拆混淆矩阵:**true × predicted**,逐层下钻。

## 层级(每一层只在其上层正确的样本上统计)

```
action_type(2×2)                finish vs tool_call —— 会不会提前收敛
  └─ tool_id(10×10)             9 个工具 + finish —— 工具选择
       └─ target_id(分类计数)    实体解析
            └─ arguments(分类计数) 参数取值(含 filesystem.read 的 offset)
```

这样"工具选对了但实体错了"不会被算成"工具选错",归因不串味。

## 与既有口径的关系

- `ldm.training.trainer.bc.decision_metrics` 的 `invalid` 是**上下文相对**校验
  (工具是否在 `context.tools` 里、target 是否在 `context.state.entities` 里);
- `ldm.evaluation.decision_canonical.contract_error` 是**工具契约**校验
  (参数名是否声明、全局工具是否多带 target)。

两者不同源,本模块**分别统计**,不混成一个数。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ldm.evaluation.decision_canonical import canonicalize, contract_error

FINISH = "finish"


def _tool_of(decision: dict[str, Any]) -> str:
    """归一成"工具槽位":tool_call 取 tool_id,finish 统一记 `finish`。

    这样提前 `finish` 与"多调了一次工具"都能落在同一张矩阵里,
    而不是被拆到两个互不可见的统计中。
    """
    if decision.get("action_type") != "tool_call":
        return FINISH
    return decision.get("tool_id") or "?"


def _matrix() -> dict[str, Counter[str]]:
    return defaultdict(Counter)


def _render_matrix(matrix: dict[str, Counter[str]], labels: list[str]) -> list[str]:
    """把混淆矩阵渲染成 markdown 表格(只列出非零行,避免大片空白)。"""
    lines = ["| true \\ pred | " + " | ".join(labels) + " | 合计 |",
             "|" + "---|" * (len(labels) + 2)]
    for t in labels:
        row = matrix.get(t)
        if not row:
            continue
        total = sum(row.values())
        cells = []
        for p in labels:
            n = row.get(p, 0)
            # 对角线(预测正确)加粗,便于一眼看出哪里塌了
            cells.append(f"**{n}**" if p == t and n else (str(n) if n else "·"))
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {total} |")
    return lines


def _top_confusions(matrix: dict[str, Counter[str]], top: int = 12) -> list[dict[str, Any]]:
    """最值得看的错误格:去掉对角线,按次数降序。"""
    cells: list[dict[str, Any]] = []
    for t, row in matrix.items():
        for p, n in row.items():
            if p == t or not n:
                continue
            cells.append({"true": t, "predicted": p, "count": n})
    cells.sort(key=lambda c: (-c["count"], c["true"], c["predicted"]))
    return cells[:top]


def _target_breakdown(steps: list[dict[str, Any]]) -> dict[str, int]:
    """在"工具选对"的步上,目标实体错在哪。

    键**固定存在**(无样本时为 0):报告与测试都需要稳定结构,不能因为
    "这一类没出现过"就少一个键 —— 那会让下游 KeyError 而不是读到 0。
    """
    c: Counter[str] = Counter({k: 0 for k in
                               ("correct", "wrong_entity", "predicted_none", "spurious_target")})
    for s in steps:
        exp, pred = s["expected"], s["predicted"]
        if exp.get("action_type") != "tool_call" or _tool_of(exp) != _tool_of(pred):
            continue
        et, pt = exp.get("target_id"), pred.get("target_id")
        if et == pt:
            c["correct"] += 1
        elif pt is None:
            c["predicted_none"] += 1          # 该指实体却没指 —— target head 未触发
        elif et is None:
            c["spurious_target"] += 1          # 不该指却指了
        else:
            c["wrong_entity"] += 1             # 指了另一个实体 —— 表示/关系学错
    return dict(c)


def _args_breakdown(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """在"工具+目标都对"的步上,参数错在哪。

    单列 `semantic_only`:两侧归一化后相同(如显式写出等于默认值的 offset/limit)。
    这类是**写法差异而非能力问题**,不能算错 —— 与 §十五 的 Metric C 同一套判据。
    """
    c: Counter[str] = Counter({k: 0 for k in ("correct", "semantic_only", "wrong")})
    read_offset = {"first_read": [0, 0], "continuation": [0, 0]}
    for s in steps:
        exp, pred = s["expected"], s["predicted"]
        if exp.get("action_type") != "tool_call" or _tool_of(exp) != _tool_of(pred):
            continue
        if (exp.get("target_id") or None) != (pred.get("target_id") or None):
            continue
        ea, pa = exp.get("arguments") or {}, pred.get("arguments") or {}
        if ea == pa:
            c["correct"] += 1
        elif canonicalize(exp)["arguments"] == canonicalize(pred)["arguments"]:
            c["semantic_only"] += 1
        else:
            c["wrong"] += 1
        if exp.get("tool_id") == "filesystem.read":
            key = "continuation" if (ea.get("offset") or 0) > 0 else "first_read"
            read_offset[key][0] += int(pa.get("offset") == ea.get("offset"))
            read_offset[key][1] += 1
    return {
        **dict(c),
        "read_offset": {k: {"correct_offset": v[0], "total": v[1],
                            "rate": round(v[0] / v[1], 4) if v[1] else None}
                        for k, v in read_offset.items()},
    }


def _finish_breakdown(steps: list[dict[str, Any]]) -> dict[str, int]:
    c: Counter[str] = Counter({k: 0 for k in ("both_finish", "premature_finish", "unnecessary_call")})
    for s in steps:
        exp_finish = s["expected"].get("action_type") != "tool_call"
        pred_finish = s["predicted"].get("action_type") != "tool_call"
        if exp_finish and pred_finish:
            c["both_finish"] += 1
        elif not exp_finish and pred_finish:
            c["premature_finish"] += 1     # 该继续却收工
        elif exp_finish and not pred_finish:
            c["unnecessary_call"] += 1     # 该收工却还在调工具
    return dict(c)


def _contract_breakdown(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """预测/标签各自有多少违反工具契约(合成环境口径)。"""
    pred_c: Counter[str] = Counter()
    label_c: Counter[str] = Counter()
    for s in steps:
        for side, d, bucket in (("pred", s["predicted"], pred_c), ("label", s["expected"], label_c)):
            err = contract_error(d)
            if err is not None:
                bucket[f"{side}:{err}"] += 1
    return {"predicted": dict(sorted(pred_c.items())), "label": dict(sorted(label_c.items()))}


def build_confusion(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """逐步预测 → 分层混淆矩阵。

    `steps` 为 `ldm.evaluation.offline.evaluate_split` 的输出项(需含
    `expected` / `predicted` / `task` / `exact_ok`)。
    """
    tool_labels = sorted({_tool_of(s["expected"]) for s in steps} |
                         {_tool_of(s["predicted"]) for s in steps})
    action_labels = ["tool_call", FINISH]

    action_m = _matrix()
    tool_m = _matrix()
    tool_by_task: dict[str, dict[str, Counter[str]]] = defaultdict(_matrix)
    for s in steps:
        exp, pred = s["expected"], s["predicted"]
        ea = exp.get("action_type") or "?"
        pa = pred.get("action_type") or "?"
        action_m[ea][pa] += 1
        et, pt = _tool_of(exp), _tool_of(pred)
        tool_m[et][pt] += 1
        tool_by_task[s.get("task") or "?"][et][pt] += 1

    def _diag_rate(m: dict[str, Counter[str]]) -> float | None:
        tot = sum(sum(r.values()) for r in m.values())
        if not tot:
            return None
        return round(sum(r.get(t, 0) for t, r in m.items()) / tot, 4)

    return {
        "n_steps": len(steps),
        "action": {
            "labels": action_labels,
            "matrix": {t: dict(action_m[t]) for t in action_labels if t in action_m},
            "accuracy": _diag_rate(action_m),
        },
        "tool": {
            "labels": tool_labels,
            "matrix": {t: dict(tool_m[t]) for t in tool_labels if t in tool_m},
            "accuracy": _diag_rate(tool_m),
            "top_confusions": _top_confusions(tool_m),
        },
        "tool_by_task": {
            t: {"accuracy": _diag_rate(m), "top_confusions": _top_confusions(m, top=6),
                "n_steps": sum(sum(r.values()) for r in m.values())}
            for t, m in sorted(tool_by_task.items())
        },
        "target": _target_breakdown(steps),
        "arguments": _args_breakdown(steps),
        "finish": _finish_breakdown(steps),
        "contract": _contract_breakdown(steps),
    }


def render_markdown(report: dict[str, Any], title: str = "教师强制逐步混淆矩阵") -> str:
    """把混淆报告渲染成 markdown。"""
    lines = [f"# {title}", "",
             f"样本步数:**{report['n_steps']}**", ""]

    act = report["action"]
    lines += ["## 1. action_type(会不会提前收敛)", "",
              f"准确率 **{act['accuracy']}**", ""]
    lines += _render_matrix(act["matrix"], act["labels"])
    lines.append("")

    tool = report["tool"]
    lines += ["## 2. tool_id(工具选择)", "",
              f"准确率 **{tool['accuracy']}**", ""]
    lines += _render_matrix(tool["matrix"], tool["labels"])
    lines.append("")
    if tool["top_confusions"]:
        lines += ["### 最值得看的错误格", "",
                  "| true | predicted | 次数 |", "|---|---|---|"]
        lines += [f"| {c['true']} | {c['predicted']} | {c['count']} |" for c in tool["top_confusions"]]
        lines.append("")

    lines += ["## 3. target_id(只在工具选对的步上统计)", "",
              "| 情形 | 步数 |", "|---|---|"]
    for k in ("correct", "wrong_entity", "predicted_none", "spurious_target"):
        lines.append(f"| {k} | {report['target'].get(k, 0)} |")
    lines.append("")

    args = report["arguments"]
    lines += ["## 4. arguments(只在工具+目标都对的步上统计)", "",
              "| 情形 | 步数 |", "|---|---|"]
    for k in ("correct", "semantic_only", "wrong"):
        lines.append(f"| {k} | {args.get(k, 0)} |")
    lines.append("")
    ro = args.get("read_offset") or {}
    if any(v.get("total") for v in ro.values()):
        lines += ["`filesystem.read` 的 offset 正确率(续读是难点):", "",
                  "| 分组 | 正确 | 合计 | 正确率 |", "|---|---|---|---|"]
        for k in ("first_read", "continuation"):
            v = ro.get(k) or {}
            lines.append(f"| {k} | {v.get('correct_offset', 0)} | {v.get('total', 0)} | {v.get('rate')} |")
        lines.append("")

    lines += ["## 5. finish 行为", "",
              "| 情形 | 步数 |", "|---|---|"]
    for k in ("both_finish", "premature_finish", "unnecessary_call"):
        lines.append(f"| {k} | {report['finish'].get(k, 0)} |")
    lines.append("")

    lines += ["## 6. 工具契约违规(合成环境口径)", "",
              "| 侧 | 违规 | 步数 |", "|---|---|---|"]
    for side in ("predicted", "label"):
        for k, v in (report["contract"].get(side) or {}).items():
            lines.append(f"| {side} | {k.split(':', 1)[1]} | {v} |")
    lines.append("")

    lines += ["## 7. 逐任务 tool 准确率", "",
              "| 任务 | 步数 | tool 准确率 | 主要混淆 |", "|---|---|---|---|"]
    for t, v in report["tool_by_task"].items():
        top = ", ".join(f"{c['true']}→{c['predicted']}({c['count']})" for c in v["top_confusions"][:3])
        lines.append(f"| {t} | {v['n_steps']} | {v['accuracy']} | {top} |")
    lines.append("")
    return "\n".join(lines)


def write_confusion_report(report: dict[str, Any], out_dir: str | Path,
                           title: str = "教师强制逐步混淆矩阵") -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "confusion.json"
    md_path = out / "confusion.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report, title), encoding="utf-8")
    return json_path, md_path
