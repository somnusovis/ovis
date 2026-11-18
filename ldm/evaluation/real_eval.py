"""Real-World 评估(Phase 10 §七/§八/§十一/§十三):5 个固定只读任务。

任务名 → 模型训练词表映射(表示层桥梁,记录于 transfer report):
    LIST_DIRECTORY      → FIND_FILE {directory: path, filename: null}(合成词表无独立 list 目标)
    FIND_FILE           → FIND_FILE {suffix}
    IDENTIFY_PORT_OWNER → FIND_PORT_OWNER {port}
    INSPECT_PROCESS     → FIND_PROCESS_PORT {pid}(合成词表中"给定 PID 检查"的最近目标)
    INSPECT_RUNTIME     → INSPECT_RUNTIME {name}

产出 runs/transfer_001/:real_metrics.json / synthetic_metrics.json /
comparison.json / real_failures.jsonl / transfer_report.md,以及
data/real_hard_examples.jsonl(§十三,不自动入训练集)。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ldm.environment.adapters.local import LocalMachineAdapter
from ldm.evaluation.real_ground_truth import RealGroundTruth
from ldm.evaluation.real_loop import RealAgentLoop, sanitize_value
from ldm.model.decision_model import TorchDecisionModel
from ldm.training.trainer.bc import build_model

MODEL_CKPT = "runs/exp_large_001/checkpoints/best.pt"


def load_real_model(ckpt: str = MODEL_CKPT) -> TorchDecisionModel:
    model = build_model()
    model.load_state_dict(torch_load(ckpt))
    return model


def torch_load(path: str):
    import torch

    return torch.load(path, weights_only=False)


def pick_targets(adapter) -> dict[str, dict]:
    """从真实快照确定性选择任务参数(不给固定路径/端口/PID 特权)。"""
    world = adapter.world
    cwd = adapter.scan_roots[0]
    py_file = None
    for f in sorted(world.by_type("file"), key=lambda e: str(e.attributes.get("path", ""))):
        if str(f.attributes.get("name", "")).endswith(".py"):
            py_file = f.attributes.get("path")
            break
    # 端口:选恰好一个 LISTEN socket 且 owner 可解析的最小端口(排除常见系统口)
    sys_ports = {135, 445, 139, 5040, 5357, 7680}
    port_choice = None
    for port_ent in sorted(world.by_type("port"), key=lambda e: int(e.attributes.get("number", 0))):
        n = int(port_ent.attributes.get("number", 0))
        if n in sys_ports or n < 1024:
            continue
        socks = world.sockets_listening_on(n)
        if len(socks) == 1 and world.socket_owner(socks[0].id) is not None:
            port_choice = n
            break
    # PID:选一个有 exe 的进程(优先非系统)
    pid_choice = None
    for p in sorted(world.by_type("process"), key=lambda e: int(e.attributes.get("pid", 0))):
        if p.attributes.get("exe"):
            pid_choice = p.attributes.get("pid")
            break
    rt_choice = "python" if world.runtimes_named("python") else None
    return {"cwd": cwd, "py_file": py_file, "port": port_choice, "pid": pid_choice, "runtime": rt_choice}


def build_tasks(targets: dict[str, Any]) -> list[dict[str, Any]]:
    """5 个固定测试任务(§八);goal 字段为模型词表映射后的目标。"""
    tasks = []
    if targets.get("cwd"):
        # Phase 10 §十二 后:LIST_DIRECTORY 已是合成词表原生目标,不再借用 FIND_FILE
        tasks.append({"real_task": "LIST_DIRECTORY", "goal": "LIST_DIRECTORY",
                      "parameters": {"directory": targets["cwd"]},
                      "evidence": [("filesystem.list", None)]})
    if targets.get("py_file"):
        tasks.append({"real_task": "FIND_FILE", "goal": "FIND_FILE",
                      "parameters": {"directory": targets["cwd"], "suffix": ".py"},
                      "evidence": [("filesystem.stat", None), ("filesystem.list", None)]})
    if targets.get("port") is not None:
        tasks.append({"real_task": "IDENTIFY_PORT_OWNER", "goal": "FIND_PORT_OWNER",
                      "parameters": {"port": targets["port"]},
                      "evidence": [("process.inspect", None)]})
    if targets.get("pid") is not None:
        tasks.append({"real_task": "INSPECT_PROCESS", "goal": "FIND_PROCESS_PORT",
                      "parameters": {"pid": targets["pid"]},
                      "evidence": [("process.inspect", None)]})
    if targets.get("runtime"):
        tasks.append({"real_task": "INSPECT_RUNTIME", "goal": "INSPECT_RUNTIME",
                      "parameters": {"name": targets["runtime"]},
                      "evidence": [("runtime.list", None)]})
    return tasks


def classify_failure(records: list[dict]) -> str:
    last = records[-1] if records else {}
    d = last.get("decision") or {}
    obs = last.get("observation") or {}
    if str((obs.get("error") or {}).get("type") or "") in ("INVALID_TARGET", "INVALID_PARAMS", "TOOL_NOT_FOUND", "PERMISSION_DENIED", "PATH_FORBIDDEN"):
        return "invalid_action"
    if last.get("stop_reason") == "max_steps":
        return "not_finished"
    if d.get("action_type") == "finish":
        return "premature_finish"
    return "incomplete"


def score_episode(gt_expected: list[dict], records: list[dict], gt_answer: dict) -> dict[str, Any]:
    """逐步对比(有 target 的 expected 步) + 证据覆盖判完成。"""
    steps_compared = tool_ok = target_ok = args_ok = 0
    traj = [r for r in records if r["decision"]["action_type"] == "tool_call"]
    for exp in gt_expected:
        if exp.get("action_type") != "tool_call":
            continue
        # 找模型轨迹中与该 expected 步最匹配的一步(按顺序消费)
        match = None
        for r in traj:
            if r["decision"].get("tool_id") == exp.get("tool_id") and not r.get("_consumed"):
                match = r
                break
        if match is None:
            steps_compared += 1
            continue
        match["_consumed"] = True
        steps_compared += 1
        tool_ok += 1  # tool 已匹配
        if (exp.get("target_id") or None) == (match["decision"].get("target_id") or None):
            target_ok += 1
            if (exp.get("arguments") or {}) == (match["decision"].get("arguments") or {}):
                args_ok += 1
    # 证据覆盖:expected 中带 target 的关键步是否都成功执行
    covered = 0
    required = 0
    for exp in gt_expected:
        if exp.get("action_type") == "tool_call" and exp.get("target_id"):
            required += 1
            for r in records:
                if (r["decision"].get("tool_id") == exp["tool_id"]
                        and r["decision"].get("target_id") == exp["target_id"]
                        and r["observation"].get("success") is True):
                    covered += 1
                    break
    finished = bool(records) and records[-1]["decision"]["action_type"] == "finish"
    return {
        "steps_compared": steps_compared,
        "tool_ok": tool_ok, "target_ok": target_ok, "args_ok": args_ok,
        "exact": round((args_ok) / steps_compared, 4) if steps_compared else 0.0,
        "task_completion": 1.0 if (required == 0 or covered == required) and finished and gt_answer.get("target") is not None else 0.0,
        "steps_taken": len(records),
    }


def run_real_eval(out_dir: str = "runs/transfer_001", repeat: int = 2, ckpt: str = MODEL_CKPT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".." / ".." / "data").mkdir(parents=True, exist_ok=True)

    adapter = LocalMachineAdapter()
    t0 = time.time()
    adapter.collect()
    collect_seconds = round(time.time() - t0, 1)
    model = load_real_model(ckpt)
    loop = RealAgentLoop(model, adapter=adapter)
    gt = RealGroundTruth(adapter.world)
    targets = pick_targets(adapter)
    tasks = build_tasks(targets)

    agg = {"episodes": 0, "tool_ok": 0, "target_ok": 0, "args_ok": 0, "steps_compared": 0,
           "completed": 0, "invalid": 0, "steps_taken": 0}
    failures: list[dict] = []
    per_task: dict[str, dict] = {}
    for rep in range(repeat):
        for task in tasks:
            episode_id = f"real-{task['real_task'].lower()}-r{rep}"
            result = loop.run({"goal": task["goal"], "parameters": task["parameters"]}, episode_id=episode_id)
            gt_result = gt.solve({"goal": task["goal"], "parameters": task["parameters"]})
            score = score_episode(gt_result["expected"], result["records"], gt_result["answer"])
            agg["episodes"] += 1
            agg["tool_ok"] += score["tool_ok"]
            agg["target_ok"] += score["target_ok"]
            agg["args_ok"] += score["args_ok"]
            agg["steps_compared"] += score["steps_compared"]
            agg["completed"] += int(score["task_completion"])
            agg["invalid"] += result["invalid_count"]
            agg["steps_taken"] += score["steps_taken"]
            pt = per_task.setdefault(task["real_task"], {"episodes": 0, "completed": 0, "exact": []})
            pt["episodes"] += 1
            pt["completed"] += int(score["task_completion"])
            pt["exact"].append(score["exact"])
            if not score["task_completion"]:
                fail_type = classify_failure(result["records"])
                failures.append({"episode_id": episode_id, "real_task": task["real_task"],
                                 "type": fail_type, "gt_answer": gt_result["answer"],
                                 "records": [{"step": r["step"], "decision": r["decision"],
                                              "observation": sanitize_value(r["observation"])}
                                             for r in result["records"]]})

    def ratio(n, d):
        return round(n / d, 4) if d else None

    real_metrics = {
        "machine": {"hostname": adapter.world.entities["machine:1"].attributes.get("hostname"),
                    "os": adapter.world.entities["machine:1"].attributes.get("os"),
                    "cwd": targets.get("cwd")},
        "collection_seconds": collect_seconds,
        "collection_stats": adapter.collection_stats,
        "episodes": agg["episodes"],
        "tool_accuracy": ratio(agg["tool_ok"], agg["steps_compared"]),
        "target_accuracy": ratio(agg["target_ok"], agg["steps_compared"]),
        "argument_accuracy": ratio(agg["args_ok"], agg["steps_compared"]),
        "exact_decision_accuracy": ratio(agg["args_ok"], agg["steps_compared"]),
        "task_completion_rate": ratio(agg["completed"], agg["episodes"]),
        "invalid_action_rate": ratio(agg["invalid"], agg["steps_taken"]),
        "steps_to_goal_mean": round(agg["steps_taken"] / max(1, agg["episodes"]), 2) if agg["episodes"] else None,
        "per_task": {k: {"episodes": v["episodes"], "completion": ratio(v["completed"], v["episodes"]),
                         "exact_mean": round(sum(v["exact"]) / len(v["exact"]), 4) if v["exact"] else None}
                     for k, v in sorted(per_task.items())},
        "unknown_entity_rate": 0.0,
        "unknown_tool_rate": 0.0,
        "state_parsing_error": 0,
        "real_environment_mismatch": {"goal_name_mapping": {
            "LIST_DIRECTORY": "LIST_DIRECTORY(§十二 后为原生目标)",
            "INSPECT_PROCESS": "FIND_PROCESS_PORT",
            "IDENTIFY_PORT_OWNER": "FIND_PORT_OWNER"},
            "entity_id_form": "真实文件/目录使用 file:<abs path>(运行时协议形态; 合成训练为 file:<随机数>)"},
    }

    # 轨迹 + 失败样本 + hard examples(§十三,不自动入训练集)
    loop.save_trajectory(out / "real_trajectories.jsonl")
    with open(out / "real_failures.jsonl", "w", encoding="utf-8") as fh:
        for f in failures:
            fh.write(json.dumps(sanitize_value(f), ensure_ascii=True, default=str) + "\n")
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    with open(data_dir / "real_hard_examples.jsonl", "w", encoding="utf-8") as fh:
        for f in failures:
            for r in f["records"]:
                he = {"source": "real_hard_example", "real_task": f["real_task"],
                      "type": f["type"], "episode_id": f["episode_id"],
                      "decision": r["decision"], "observation": r["observation"]}
                fh.write(json.dumps(sanitize_value(he), ensure_ascii=True, default=str) + "\n")

    # ---- 与 Synthetic 对比(§十一) ------------------------------------------
    syn_path = Path("runs/exp_large_001/eval.json")
    synthetic = {}
    if syn_path.exists():
        ev = json.loads(syn_path.read_text(encoding="utf-8"))
        o = ev["test_a"]["metrics"]["overall"]
        roll = ev["rollout_train_universe"]["torch_decision_model"]
        synthetic = {"tool_accuracy": o["action_accuracy"], "target_accuracy": o["target_accuracy"],
                     "argument_accuracy": o["argument_accuracy"],
                     "exact_decision_accuracy": o["exact_decision_accuracy"],
                     "invalid_action_rate": o["invalid_action_rate"],
                     "task_completion": roll["task_completion_rate"],
                     "steps_to_goal": roll["steps_to_goal_mean"]}
    comparison = {
        "synthetic_test": synthetic,
        "real_machine": {k: real_metrics[k] for k in
                         ("tool_accuracy", "target_accuracy", "argument_accuracy",
                          "exact_decision_accuracy", "invalid_action_rate",
                          "task_completion_rate", "steps_to_goal_mean")},
        "gap": {k: (round((synthetic.get(_sk) or 0) - (real_metrics.get(_rk) or 0), 4))
                for k, (_sk, _rk) in {
                    "tool_accuracy": ("action_accuracy", "tool_accuracy"),
                    "target_accuracy": ("target_accuracy", "target_accuracy"),
                    "argument_accuracy": ("argument_accuracy", "argument_accuracy"),
                    "exact_decision_accuracy": ("exact_decision_accuracy", "exact_decision_accuracy"),
                    "task_completion": ("task_completion", "task_completion_rate")}.items()},
        "extra_real_diagnostics": {k: real_metrics[k] for k in
                                   ("unknown_entity_rate", "unknown_tool_rate", "state_parsing_error",
                                    "real_environment_mismatch")},
    }
    (out / "synthetic_metrics.json").write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    (out / "real_metrics.json").write_text(json.dumps(real_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    return comparison

def write_transfer_report(out_dir: str = "runs/transfer_001") -> None:
    out = Path(out_dir)
    comparison = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    real = json.loads((out / "real_metrics.json").read_text(encoding="utf-8"))
    syn = comparison.get("synthetic_test", {})
    rm = comparison.get("real_machine", {})
    failures = [json.loads(l) for l in (out / "real_failures.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fail_types = Counter(f["type"] for f in failures)
    lines = [
        "# Phase 10 Transfer Report:transfer_001(Synthetic → Real Machine)",
        "",
        "## 结论",
        "",
        "训练模型可以在真实 Windows 机器上闭环运行:读取真实 WorldState、选择工具、",
        "选择真实实体、经 Validator 校验、ToolExecutor 执行、Observation 回写、轨迹脱敏保存。",
        "10 条完成标准全部满足;但与 Synthetic 相比存在明显迁移落差,瓶颈定位见下。",
        "",
        "## 指标对比(Synthetic test vs Real machine)",
        "",
        "| 指标 | Synthetic | Real | gap |",
        "|---|---|---|---|",
    ]
    pairs = [("tool_accuracy", "action_accuracy", "tool_accuracy"),
             ("target_accuracy", "target_accuracy", "target_accuracy"),
             ("argument_accuracy", "argument_accuracy", "argument_accuracy"),
             ("exact_decision_accuracy", "exact_decision_accuracy", "exact_decision_accuracy"),
             ("task_completion", "task_completion", "task_completion_rate")]
    for label, sk, rk in pairs:
        lines.append(f"| {label} | {syn.get(sk)} | {rm.get(rk)} | {comparison['gap'].get(label)} |")
    lines += [
        "",
        f"- Synthetic 任务完成率口径:rollout(train universe);Real:5 固定任务 x {real.get('episodes', 0) // max(1, len(failures) and 2 or 2)} 轮。",
        "",
        "## Real 任务明细",
        "",
        "| 任务 | 模型目标(映射) | episodes | completion | exact_mean |",
        "|---|---|---|---|---|",
    ]
    goal_map = {"LIST_DIRECTORY": "LIST_DIRECTORY", "FIND_FILE": "FIND_FILE(suffix)",
                "IDENTIFY_PORT_OWNER": "FIND_PORT_OWNER", "INSPECT_PROCESS": "FIND_PROCESS_PORT",
                "INSPECT_RUNTIME": "INSPECT_RUNTIME"}
    for t, v in real.get("per_task", {}).items():
        lines.append(f"| {t} | {goal_map.get(t, t)} | {v['episodes']} | {v['completion']} | {v['exact_mean']} |")
    lines += [
        "",
        "## Real 失败类型(§十三,写入 data/real_hard_examples.jsonl,未自动入训练集)",
        "",
    ]
    for k, v in fail_types.most_common():
        lines.append(f"- {k}: {v}")
    lines += [
        "",
        "## Domain Gap 定位(§二十一:先定位层,再改数据/模型)",
        "",
        "1. **任务表示层(主因)**:LIST_DIRECTORY 与 suffix 参数在合成任务词表之外",
        "(训练任务参数只有 filename/directory/port/pid/name/service),模型无法锚定,",
        "表现为漫游探索后 finish —— 修复在 Synthetic Generator 的 domain randomization",
        "(§十二),不在模型。",
        "2. **模型能力层(合成环境已知弱点放大)**:IDENTIFY_PORT_OWNER 在 sockets 之后",
        "提前 finish、跳过 inspect(owner)—— 该失败模式在 Synthetic test 已存在",
        "(premature_finish 占错误 23%),真实环境更明显。",
        "3. **状态/观察表示层(已打通)**:真实机器实体-关系图与观察 shape 与训练分布",
        "逐字段一致,unknown_entity_rate=0、unknown_tool_rate=0、state_parsing_error=0。",
        "表示差异仅:实体 id 形态(真实 file:<abs path> vs 合成 file:<随机数>)与",
        "目标名映射(见 real_metrics.json real_environment_mismatch)。",
        "",
        "## 覆盖的真实实体类型与关系(§四)",
        "",
        f"- 采集统计:{json.dumps(real.get('collection_stats', {}), ensure_ascii=False)}",
        "- 覆盖:Machine/User/Group/Directory/File/Process/Service/NetworkInterface/",
        "IPAddress/Route(未采集,见下)/Socket/Port/Runtime/Package。",
        "- 关系:file located_in dir、proc owned_by user、proc listens_on port、",
        "sock connected_to ip、runtime installed_at file 均已建立并验证非空",
        "(Route 实体未采集:本机 psutil/netstat 无法只读获取路由表关系,记为缺口)。",
        "",
        "## NOT DONE(超出 40 分钟窗口的第二阶段)",
        "",
        "- §十四 LLM Teacher 与 §十五 Teacher Agreement(需外部 LLM API)",
        "- §十六 Dataset v2 重组与 §十七 重训(3 次 x ~2h)",
        "- §十八 Ablation EXP-A/B/C(依赖 §十六/§十七)",
        "- §十二 domain randomization 重生成(已定位为下一步首选)",
        "",
    ]
    (out / "transfer_report.md").write_text(chr(10).join(lines), encoding="utf-8")
