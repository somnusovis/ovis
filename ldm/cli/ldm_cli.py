"""ldm CLI:inspect / tools / run / export(方案 3.1 节验收 `ldm inspect` 等)。

用法示例:
  python -m ldm.cli.ldm_cli inspect
  python -m ldm.cli.ldm_cli tools
  python -m ldm.cli.ldm_cli run --task read_config --path ./workspace
  python -m ldm.cli.ldm_cli run --task find_file --arg suffix=.py
  python -m ldm.cli.ldm_cli export --in trajectory.jsonl --out clean.jsonl --mask-ips
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ldm import __version__
from ldm.agent.loop import AgentLoop
from ldm.context.task_types import (
    GOAL_FIND_FILE,
    GOAL_IDENTIFY_PORT_OWNER,
    GOAL_INSPECT_PROCESS,
    GOAL_LIST_DIRECTORY,
    GOAL_READ_CONFIG,
    GOAL_READ_FILE,
    FULL_TOOLSET,
)
from ldm.core.schemas.task import Task
from ldm.data.exporter import export, load_jsonl
from ldm.data.trajectory import TrajectoryRecorder
from ldm.model.decision_model import RuleBasedModel

# 任务预设:CLI 短名 -> Task 构造
TASK_PRESETS = {
    "read_config": lambda p: Task(goal=GOAL_READ_CONFIG, parameters=p),
    "read_file": lambda p: Task(goal=GOAL_READ_FILE, parameters=p),
    "find_file": lambda p: Task(goal=GOAL_FIND_FILE, parameters=p),
    "list_dir": lambda p: Task(goal=GOAL_LIST_DIRECTORY, parameters=p),
    "check_port": lambda p: Task(goal=GOAL_IDENTIFY_PORT_OWNER, parameters=p),
    "inspect_process": lambda p: Task(goal=GOAL_INSPECT_PROCESS, parameters=p),
}


def _parse_arg_pairs(pairs: list[str] | None) -> dict[str, Any]:
    """解析 --arg key=value;自动转换 int/float/bool。"""
    params: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"invalid --arg (expected key=value): {pair}")
        key, _, raw = pair.partition("=")
        if raw.lower() in ("true", "false"):
            params[key] = raw.lower() == "true"
            continue
        try:
            params[key] = int(raw)
        except ValueError:
            try:
                params[key] = float(raw)
            except ValueError:
                params[key] = raw
    return params


def cmd_inspect(args: argparse.Namespace) -> int:
    from ldm.environment.manager import EnvironmentManager

    if args.path:
        import os

        os.chdir(args.path)
    state = EnvironmentManager().collect()
    print(json.dumps(state.model_dump(mode="json"), indent=2, ensure_ascii=True))
    return 0


def cmd_tools(_args: argparse.Namespace) -> int:
    from ldm.tools.registry import build_default_registry

    registry = build_default_registry()
    for spec in registry.list_tools():
        payload = {
            "tool_id": spec.tool_id,
            "description": spec.description,
            "permissions": spec.permissions,
            "risk_level": spec.risk_level,
            "parameters": [p.name for p in spec.parameters],
        }
        print(json.dumps(payload, ensure_ascii=True))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.task not in TASK_PRESETS:
        raise SystemExit(f"unknown task '{args.task}', choices: {', '.join(TASK_PRESETS)}")
    task = TASK_PRESETS[args.task](_parse_arg_pairs(args.arg))

    permissions = ["read", "query"]
    if args.allow_execute:
        permissions.append("execute")

    loop = AgentLoop(
        model=RuleBasedModel(),
        workspace=args.path,
        granted_permissions=permissions,
        max_steps=args.max_steps,
        fs_depth=args.depth,
        tools=FULL_TOOLSET,
        trajectory_path=args.trajectory_out,
    )
    try:
        result = loop.run_episode(task)
    finally:
        loop.recorder.close()
        loop.close()

    if args.json:
        print(json.dumps(result.summary(), indent=2, ensure_ascii=True))
    else:
        print(f"task:       {task.goal} {task.parameters}")
        print(f"episode:    {result.episode_id}")
        for i, decision in enumerate(result.decisions, start=1):
            line = f"  step {i}: {decision.action_type}"
            if decision.tool_id:
                line += f" {decision.tool_id} {json.dumps(decision.arguments, ensure_ascii=True)}"
            if decision.reason:
                line += f"  # {decision.reason}"
            print(line)
        print(f"stop:       {result.stop_reason}")
        print(f"success:    {result.success}")
        if args.trajectory_out:
            print(f"trajectory: {args.trajectory_out}")
    return 0 if result.success else 1


def cmd_export(args: argparse.Namespace) -> int:
    records = load_jsonl(args.input)
    count = export(
        records,
        args.output,
        mask_credentials=not args.no_mask,
        mask_ips=args.mask_ips,
        goal_filter=args.goal,
    )
    print(json.dumps({"exported": count, "output": str(Path(args.output))}, ensure_ascii=True))
    return 0



def _load_real_model(ckpt: str):
    from ldm.evaluation.real_eval import load_real_model

    return load_real_model(ckpt)


def cmd_run_real(args: argparse.Namespace) -> int:
    """ldm run-real --task list_dir --path . :真实机器只读闭环。"""
    params: dict = {}
    if getattr(args, "path", None):
        params["directory"] = args.path
        params["path"] = args.path
    if getattr(args, "port", None) is not None:
        params["port"] = args.port
    if getattr(args, "pid", None) is not None:
        params["pid"] = args.pid
    if getattr(args, "name", None):
        params["name"] = args.name
    if getattr(args, "suffix", None):
        params["suffix"] = args.suffix
    mapping = {"list_dir": "LIST_DIRECTORY", "find_file": "FIND_FILE",
               "inspect_process": "INSPECT_PROCESS", "port_owner": "IDENTIFY_PORT_OWNER",
               "inspect_runtime": "INSPECT_RUNTIME"}
    real_task = mapping.get(args.task)
    if real_task is None:
        print(json.dumps({"error": f"unknown task {args.task}; choose from {sorted(mapping)}"}))
        return 1
    from ldm.evaluation.real_loop import RealAgentLoop
    from ldm.evaluation.real_eval import build_tasks, pick_targets
    from ldm.environment.adapters.local import LocalMachineAdapter

    adapter = LocalMachineAdapter(scan_roots=[params.get("directory") or "."])
    adapter.collect()
    model = _load_real_model(args.ckpt)
    loop = RealAgentLoop(model, adapter=adapter)
    # 目标名映射到训练词表
    goal_map = {"LIST_DIRECTORY": "FIND_FILE", "FIND_FILE": "FIND_FILE",
                "INSPECT_PROCESS": "FIND_PROCESS_PORT", "IDENTIFY_PORT_OWNER": "FIND_PORT_OWNER",
                "INSPECT_RUNTIME": "INSPECT_RUNTIME"}
    params.setdefault("name", None)
    task = {"real_task": real_task, "goal": goal_map[real_task],
            "parameters": params, "evidence": []}
    if real_task == "FIND_FILE" and not params.get("suffix"):
        params["filename"] = params.get("filename")
    result = loop.run({"goal": task["goal"], "parameters": params}, episode_id=f"cli-{args.task}")
    if args.save_trajectory:
        n = loop.save_trajectory(args.save_trajectory)
        print(json.dumps({"trajectory_saved": n, "path": args.save_trajectory}))
    print(json.dumps({k: result[k] for k in ("episode_id", "steps", "stop_reason", "invalid_count")},
                     ensure_ascii=False, indent=2))
    for r in result["records"]:
        print(json.dumps(r["decision"], ensure_ascii=False))
    return 0


def cmd_real_eval(args: argparse.Namespace) -> int:
    from ldm.evaluation.real_eval import run_real_eval

    comparison = run_real_eval(out_dir=args.out, repeat=args.repeat, ckpt=args.ckpt)
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    return 0


def cmd_real_trajectory(_args: argparse.Namespace) -> int:
    from pathlib import Path

    path = Path("runs/transfer_001/real_trajectories.jsonl")
    if not path.exists():
        print(json.dumps({"error": "no real trajectory; run ldm real-eval or ldm run-real --save-trajectory first"}))
        return 1
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps({"path": str(path), "records": len(lines)}))
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ldm", description="Local Decision Model CLI")
    parser.add_argument("--version", action="version", version=f"ldm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="采集并打印 WorldState JSON(方案 3.1 验收)")
    p_inspect.add_argument("--path", help="目标工作目录(默认当前目录)")
    p_inspect.set_defaults(func=cmd_inspect)

    p_tools = sub.add_parser("tools", help="列出已注册工具")
    p_tools.set_defaults(func=cmd_tools)

    p_run = sub.add_parser("run", help="用规则模型运行一个完整任务")
    p_run.add_argument("--task", required=True, help=f"任务预设: {', '.join(TASK_PRESETS)}")
    p_run.add_argument("--arg", action="append", help="任务参数 key=value,可重复")
    p_run.add_argument("--path", help="工作目录(默认当前目录)")
    p_run.add_argument("--max-steps", type=int, default=20)
    p_run.add_argument("--depth", type=int, default=2, help="环境目录扫描深度")
    p_run.add_argument("--allow-execute", action="store_true", help="授予 execute 权限(默认关闭)")
    p_run.add_argument("--trajectory-out", help="轨迹 JSONL 输出路径")
    p_run.add_argument("--json", action="store_true", help="以 JSON 输出结果摘要")
    p_run.set_defaults(func=cmd_run)

    p_export = sub.add_parser("export", help="导出/脱敏轨迹 JSONL")
    p_export.add_argument("--input", required=True)
    p_export.add_argument("--output", required=True)
    p_export.add_argument("--mask-ips", action="store_true", help="把 IPv4 替换为 <IP>")
    p_export.add_argument("--no-mask", action="store_true", help="关闭凭证字段掩码")
    p_export.add_argument("--goal", help="只导出指定任务目标的记录")
    p_export.set_defaults(func=cmd_export)
    p_rr = sub.add_parser("run-real", help="真实机器只读闭环(Phase 10)")
    p_rr.add_argument("--task", required=True,
                      choices=["list_dir", "find_file", "inspect_process", "port_owner", "inspect_runtime"])
    p_rr.add_argument("--path", help="目录(list_dir/find_file)")
    p_rr.add_argument("--suffix", help="文件后缀(find_file)")
    p_rr.add_argument("--port", type=int, help="端口(port_owner)")
    p_rr.add_argument("--pid", type=int, help="进程 PID(inspect_process)")
    p_rr.add_argument("--name", help="运行时名(inspect_runtime)")
    p_rr.add_argument("--ckpt", default="runs/exp_large_001/checkpoints/best.pt")
    p_rr.add_argument("--save-trajectory", default=None)
    p_rr.set_defaults(func=cmd_run_real)

    p_re = sub.add_parser("real-eval", help="真实环境固定任务评估 + transfer 报告(Phase 10)")
    p_re.add_argument("--out", default="runs/transfer_001")
    p_re.add_argument("--repeat", type=int, default=2)
    p_re.add_argument("--ckpt", default="runs/exp_large_001/checkpoints/best.pt")
    p_re.set_defaults(func=cmd_real_eval)

    p_rt = sub.add_parser("real-trajectory", help="查看已保存的真实轨迹(脱敏)")
    p_rt.set_defaults(func=cmd_real_trajectory)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

if __name__ == "__main__":
    sys.exit(main())
