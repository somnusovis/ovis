"""决策模型实现(方案 3.5 / 4 节)。

- RuleBasedModel:规则策略(Dummy),无须训练即可驱动 Agent Loop,
  覆盖 READ_CONFIG / READ_FILE / FIND_FILE / LIST_DIRECTORY /
  IDENTIFY_PORT_OWNER / INSPECT_PROCESS 六类演示任务。
- TorchDecisionModel:结构化决策模型(实体编码器 + Relation-aware
  Transformer + Action/Target/Arguments 三头),参数规模可配置
  (configs/small_model.yaml 等)。

编码路径(Phase 9):两种 context 格式统一为 [task] + [hist×k] + [entity×n]
位置序列(见 ldm/model/encoding.py);属性值与任务参数共享哈希桶,
关系摘要把 port→socket→process 等关系注入实体向量,供注意力绑定。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Sequence

from ldm.core.protocols.model_interface import DecisionModel
from ldm.core.schemas.decision import Decision
from ldm.model.encoding import build_sample_features, entities_from_state

FINISH_TOKEN = "<finish>"

# 常用参数键(ArgumentsHead 词表)
ARG_KEYS = ("path", "pid", "port", "offset", "limit", "command", "suffix", "filename", "depth", "max_entries")

# 无 target、无参数的全局观察类工具
GLOBAL_TOOLS = ("process.list", "network.sockets", "network.interfaces", "runtime.list", "service.list")

# 数据集工具词表(dataset_generator/tools/registry.py 顺序)
DATASET_TOOL_IDS = (
    "filesystem.list", "filesystem.stat", "filesystem.read", "process.list",
    "process.inspect", "network.sockets", "network.interfaces", "runtime.list", "service.list",
)

# 各工具允许的 target 实体类型(dataset_generator/schema.py TOOL_TARGET_TYPES;
# 全局观察工具无 target,由 GLOBAL_TOOLS 表达)——解码时的类型合法掩码
TARGET_TYPE_BY_TOOL: dict[str, tuple[str, ...]] = {
    "filesystem.list": ("directory",),
    "filesystem.stat": ("file", "directory"),
    "filesystem.read": ("file",),
    "process.inspect": ("process",),
    # ---- Phase 3.4：Digital Organism 的 organism 动作（纯加法，不改旧条目）----
    # `organism.search` / `organism.rest` / `organism.reproduce` **刻意不列**：
    # `decode_batch` 里 `TARGET_TYPE_BY_TOOL.get(tool_id) is None` ⇒ target 掩成全空
    # ⇒ 模型永远不会给它们选目标。这正是想要的（它们无 target）。
    "organism.move": ("location",),
    "organism.eat": ("food",),
}


# ---------------------------------------------------------------------------
# 规则/Dummy 模型
# ---------------------------------------------------------------------------
class RuleBasedModel(DecisionModel):
    """基于任务目标与历史观察的规则决策,用于验收与集成测试。"""

    def decide(self, context: dict[str, Any]) -> Decision:
        task = context.get("task", {})
        goal = task.get("goal", "")
        params = task.get("parameters", {}) or {}
        state = context.get("state", {})
        history = context.get("history", [])
        tools = context.get("tools", [])

        if goal in ("READ_CONFIG", "READ_FILE"):
            return self._read_flow(state, history, tools)
        if goal == "FIND_FILE":
            return self._find_file_flow(state, params, history, tools)
        if goal == "LIST_DIRECTORY":
            return self._list_flow(state, history, tools)
        if goal == "IDENTIFY_PORT_OWNER":
            return self._port_flow(params, history, tools, state)
        if goal == "INSPECT_PROCESS":
            return self._process_flow(params, history, tools, state)
        if goal == "PORT_OWNER_DETAILS":
            return self._port_details_flow(params, history, tools, state)
        return self._finish("unknown_goal")

    # -- 各目标的策略 ---------------------------------------------------------

    def _read_flow(self, state: dict[str, Any], history: list[dict], tools: list[str]) -> Decision:
        candidates = [f for f in state.get("files", []) if isinstance(f, str) and not f.endswith("/")]
        if not candidates:
            if "filesystem.list" in tools and not _had_successful(history, "filesystem.list"):
                return self._tool("filesystem.list", arguments={"path": state.get("cwd", ".")})
            return self._finish("no_candidate_files")
        cwd = state.get("cwd", ".")
        read_paths = _attempted_read_paths(history)
        for name in candidates:
            path = _abspath(cwd, name)
            if path not in read_paths:
                return self._tool(
                    "filesystem.read",
                    arguments={"path": path},
                    target_id=f"file:{path}",
                )
        if _had_successful(history, "filesystem.read"):
            return self._finish("read_completed")
        return self._finish("read_failed")

    def _find_file_flow(
        self, state: dict[str, Any], params: dict[str, Any], history: list[dict], tools: list[str]
    ) -> Decision:
        entries = [f for f in state.get("files", []) if isinstance(f, str)]
        suffix = str(params.get("suffix", "") or "")
        filename = str(params.get("filename", "") or "")
        matched = [
            f for f in entries
            if not f.endswith("/") and (
                (filename and os.path.basename(f) == filename)
                or (suffix and f.endswith(suffix))
            )
        ]
        if matched:
            return self._finish(f"found:{matched[0]}")
        # 逐个探索未列出的子目录(深度优先,一次一步)
        cwd = state.get("cwd", ".")
        listed = _listed_dirs(history)
        for entry in entries:
            if entry.endswith("/"):
                dir_path = _abspath(cwd, entry.rstrip("/"))
                if dir_path not in listed and "filesystem.list" in tools:
                    return self._tool("filesystem.list", arguments={"path": dir_path})
        return self._finish("not_found")

    def _list_flow(self, state: dict[str, Any], history: list[dict], tools: list[str]) -> Decision:
        if "filesystem.list" not in tools:
            return self._finish("list_tool_unavailable")
        if not _had_successful(history, "filesystem.list"):
            return self._tool("filesystem.list", arguments={"path": state.get("cwd", ".")})
        return self._finish("listed")

    def _port_flow(self, params: dict[str, Any], history: list[dict], tools: list[str], state: dict[str, Any]) -> Decision:
        port = params.get("port")
        if "network.sockets" not in tools:
            return self._finish("network_tool_unavailable")
        if not _had_successful(history, "network.sockets"):
            return self._tool("network.sockets")
        # 优先从上下文状态(状态库回写的端口实体)作答
        for p in state.get("ports", []):
            if p.get("port") == port and p.get("status") == "LISTEN":
                pid = p.get("pid")
                return self._finish(f"port_{port}_owner_pid_{pid}" if pid is not None else f"port_{port}_owner_unknown")
        # 后备:历史观察中的连接数据(紧凑摘要)
        obs = _last_observation(history, "network.sockets") or {}
        for conn in (obs.get("data") or {}).get("connections", []):
            if conn.get("laddr_port") == port and conn.get("status") == "LISTEN":
                pid = conn.get("pid")
                return self._finish(f"port_{port}_owner_pid_{pid}" if pid is not None else f"port_{port}_owner_unknown")
        return self._finish(f"port_{port}_no_listener")

    def _process_flow(self, params: dict[str, Any], history: list[dict], tools: list[str], state: dict[str, Any]) -> Decision:
        if "process.inspect" not in tools:
            return self._finish("process_tool_unavailable")
        pid = params.get("pid")
        if not _had_successful(history, "process.inspect"):
            arguments = {"pid": int(pid)} if pid is not None else {}
            return self._tool("process.inspect", arguments=arguments)
        # 优先从上下文状态(状态库回写的进程实体)作答
        detail = None
        for proc in state.get("process_details", []):
            if pid is not None and str(proc.get("pid")) == str(pid):
                detail = proc
                break
            if pid is None:
                detail = proc
                break
        if detail is not None and detail.get("name"):
            return self._finish(f"proc_{detail.get('pid')}_is_{detail['name']}")
        # 后备:历史观察摘要
        obs = _last_observation(history, "process.inspect") or {}
        processes = (obs.get("data") or {}).get("processes", [])
        if pid is not None and processes:
            name = processes[0].get("name") or "unknown"
            return self._finish(f"proc_{pid}_is_{name}")
        return self._finish(f"procs_count_{len(processes)}")

    def _port_details_flow(
        self, params: dict[str, Any], history: list[dict], tools: list[str], state: dict[str, Any]
    ) -> Decision:
        """组合任务(L8):端口 → 归属 PID → 进程详情,三段式工具组合。"""
        port = params.get("port")
        if "network.sockets" not in tools or "process.inspect" not in tools:
            return self._finish("combo_tools_unavailable")

        pid = self._find_port_pid(port, history, state)
        if pid is None:
            if not _had_successful(history, "network.sockets"):
                return self._tool("network.sockets")
            return self._finish(f"port_{port}_no_listener")

        inspected = any(
            h.get("decision", {}).get("tool_id") == "process.inspect"
            and (h.get("decision", {}).get("arguments") or {}).get("pid") == pid
            and h.get("observation", {}).get("success") is True
            for h in history
        )
        if not inspected:
            return self._tool("process.inspect", arguments={"pid": int(pid)})

        for proc in state.get("process_details", []):
            if str(proc.get("pid")) == str(pid) and proc.get("name"):
                return self._finish(f"port_{port}_pid_{pid}_is_{proc['name']}")
        obs = _last_observation(history, "process.inspect") or {}
        processes = (obs.get("data") or {}).get("processes", [])
        name = processes[0].get("name") if processes else None
        return self._finish(f"port_{port}_pid_{pid}_is_{name or 'unknown'}")

    @staticmethod
    def _find_port_pid(port: Any, history: list[dict], state: dict[str, Any]) -> Any:
        """从上下文状态(优先)或历史观察中找端口归属 PID(统一为 int)。"""
        for p in state.get("ports", []):
            if p.get("port") == port and p.get("status") == "LISTEN" and p.get("pid") is not None:
                pid = p["pid"]
                return int(pid) if str(pid).isdigit() else pid
        obs = _last_observation(history, "network.sockets") or {}
        for conn in (obs.get("data") or {}).get("connections", []):
            if conn.get("laddr_port") == port and conn.get("status") == "LISTEN":
                pid = conn.get("pid")
                if pid is not None:
                    return int(pid) if str(pid).isdigit() else pid
        return None

    # -- 小工具 ---------------------------------------------------------------

    @staticmethod
    def _tool(tool_id: str, arguments: dict | None = None, target_id: str | None = None) -> Decision:
        return Decision(action_type="tool_call", tool_id=tool_id, target_id=target_id, arguments=arguments or {})

    @staticmethod
    def _finish(reason: str) -> Decision:
        return Decision(action_type="finish", reason=reason)

    def train_batch(self, context_batch: Sequence[dict], action_batch: Sequence[dict]) -> float:
        raise NotImplementedError("RuleBasedModel 是规则策略,无训练过程")


def _had_successful(history: list[dict], tool_id: str) -> bool:
    return any(
        h.get("decision", {}).get("tool_id") == tool_id
        and h.get("observation", {}).get("success") is True
        for h in history
    )


def _last_observation(history: list[dict], tool_id: str) -> dict | None:
    for h in reversed(history):
        if h.get("decision", {}).get("tool_id") == tool_id:
            return h.get("observation")
    return None


def _attempted_read_paths(history: list[dict]) -> set[str]:
    paths: set[str] = set()
    for h in history:
        decision = h.get("decision", {})
        if decision.get("tool_id") == "filesystem.read":
            path = (decision.get("arguments") or {}).get("path")
            if path:
                paths.add(os.path.abspath(str(path)))
            if decision.get("target_id", "").startswith("file:"):
                paths.add(os.path.abspath(decision["target_id"][len("file:"):]))
    return paths


def _listed_dirs(history: list[dict]) -> set[str]:
    paths: set[str] = set()
    for h in history:
        decision = h.get("decision", {})
        if decision.get("tool_id") == "filesystem.list":
            path = (decision.get("arguments") or {}).get("path", ".")
            paths.add(os.path.abspath(str(path)))
    return paths


def _abspath(cwd: str, name: str) -> str:
    return os.path.abspath(os.path.join(cwd, name))


# ---------------------------------------------------------------------------
# Torch 结构化决策模型
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """模型规模配置(对应方案 4 节参数规模表 / configs/*.yaml)。"""

    layers: int = 6
    hidden_size: int = 256
    num_heads: int = 4
    ffn_multiplier: int = 10  # FFN 宽度倍率(6 层 x 256 x FFN10 ≈ 10M 参数)
    hash_buckets: int = 4096
    max_actions: int = 16
    max_entities: int = 64
    dropout: float = 0.1
    learning_rate: float = 1e-3
    bc_target_weight: float = 0.5  # BC 联合损失权重:target 头
    bc_args_weight: float = 0.25  # BC 联合损失权重:参数键头
    tool_ids: tuple[str, ...] = field(default=DATASET_TOOL_IDS)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        data = dict(data)
        data["tool_ids"] = tuple(data.get("tool_ids", cls.tool_ids))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    # 与方案 4 节规模表的对应关系(供 configs 校验)
    PRESETS = {
        "tiny": {"layers": 6, "hidden_size": 256, "num_heads": 4},   # ~10M
        "small": {"layers": 8, "hidden_size": 512, "num_heads": 8},  # ~25M
        "medium": {"layers": 12, "hidden_size": 768, "num_heads": 12},  # ~50M
    }


class TorchDecisionModel(DecisionModel):
    """实体编码器 + Relation-aware Transformer + 三输出头。

    输入为 DecisionContext dict(数据集格式或运行时格式,见 encoding.py);
    输出经 argmax 解码为合法 Decision。
    三头联合损失:action CE + bc_target_weight × target CE + bc_args_weight × 参数键 CE。
    参数值由结构化解码从目标实体/历史/任务参数实例化(不经自由文本生成)。
    """

    def __init__(self, config: ModelConfig | None = None):
        import torch
        from ldm.model.embeddings import EntityEncoder
        from ldm.model.heads import ActionHead, ArgumentsHead, TargetHead
        from ldm.model.transformer import RelationAwareTransformer

        self.torch = torch
        self.cfg = config or ModelConfig()
        self.entity_encoder = EntityEncoder(self.cfg.hidden_size, self.cfg.hash_buckets)
        self.backbone = RelationAwareTransformer(
            dim=self.cfg.hidden_size,
            num_layers=self.cfg.layers,
            num_heads=self.cfg.num_heads,
            ffn_multiplier=self.cfg.ffn_multiplier,
            dropout=self.cfg.dropout,
        )
        self.action_head = ActionHead(self.cfg.hidden_size, self.cfg.max_actions)
        self.target_head = TargetHead(self.cfg.hidden_size)
        self.args_head = ArgumentsHead(self.cfg.hidden_size)
        import itertools

        self.optimizer = torch.optim.AdamW(
            itertools.chain(
                self.entity_encoder.parameters(),
                self.backbone.parameters(),
                self.action_head.parameters(),
                self.target_head.parameters(),
                self.args_head.parameters(),
            ),
            lr=self.cfg.learning_rate,
        )

    # -- 编码 -----------------------------------------------------------------
    # 推理纪律:评估必须关掉 dropout。全仓库此前从未调用 `.eval()`,模型一直停在
    # train 模式,dropout(默认 p=0.1)在评估时仍然激活 —— 同一 checkpoint、同一
    # 测试集两次评估会给出**不同**指标(实测 exact 0.7904 vs 0.7835),使消融实验
    # 的差值淹没在噪声里。
    _MODULE_ATTRS = ("entity_encoder", "backbone", "action_head", "target_head", "args_head")

    @contextmanager
    def inference_mode(self):
        """临时切到 eval(),退出时还原各子模块原有的训练态。"""
        mods = [getattr(self, a) for a in self._MODULE_ATTRS if hasattr(self, a)]
        prev = [m.training for m in mods]
        for m in mods:
            m.eval()
        try:
            yield
        finally:
            for m, was_training in zip(mods, prev):
                m.train(was_training)

    def _entities_from_context(self, context: dict[str, Any]) -> list[dict[str, Any]]:
        return entities_from_state(context.get("state") or {}, self.cfg.max_entities)

    def _features(self, context: dict[str, Any]) -> dict[str, Any]:
        return build_sample_features(context, max_entities=self.cfg.max_entities)

    def _forward_features(self, features: list[dict[str, Any]]):
        """features: build_sample_features 输出列表 → 各头 logits 与掩码。

        返回 (pooled, action_logits(B,A), target_logits(B,S), key_logits(B,K),
              pad_mask(B,S), entity_mask(B,S))。
        """
        torch = self.torch
        import torch.nn.functional as F

        all_groups: list[dict[str, list]] = []
        spans: list[tuple[int, int, int]] = []  # (start, n_task_hist, n_entities)
        for f in features:
            start = len(all_groups)
            n_th = len(f["positions"]) - len(f["entity_positions"])
            all_groups.extend(f["positions"])
            spans.append((start, n_th, len(f["entity_positions"])))
        x = self.entity_encoder.encode_batched(all_groups)  # (total, dim)
        dim = x.size(1)
        max_seq = max((th + n) for (_s, th, n) in spans)
        B = len(features)
        dense = torch.zeros(B, max_seq, dim)
        pad_mask = torch.ones(B, max_seq, dtype=torch.bool)
        entity_mask = torch.zeros(B, max_seq, dtype=torch.bool)
        for i, (start, n_th, n_ent) in enumerate(spans):
            total = n_th + n_ent
            dense[i, :total] = x[start:start + total]
            pad_mask[i, :total] = False
            if n_ent:
                entity_mask[i, n_th:total] = True
        encoded = self.backbone(dense, pad_mask)
        pooled = self.backbone.mean_pool(encoded, pad_mask)
        action_logits = self.action_head(pooled, self.cfg.max_actions - 1)  # 全宽,调用方按工具数切片/掩码
        target_logits = self.target_head(encoded, pad_mask)
        target_logits = target_logits.masked_fill(~entity_mask, float("-inf"))
        key_logits, _ = self.args_head(pooled)
        return pooled, action_logits, target_logits, key_logits, pad_mask, entity_mask

    def _context_tools(self, context: dict[str, Any]) -> list[str]:
        tools = [t for t in (context.get("tools") or []) if t in self.cfg.tool_ids]
        if not tools:
            tools = [t for t in self.cfg.tool_ids if t != "finish"]
        return list(tools)

    def _action_logits_for(self, action_logits: Any, n_tools: int) -> Any:
        return action_logits[..., : min(n_tools + 1, self.cfg.max_actions)]

    # -- 推理 -----------------------------------------------------------------
    def decode_batch(self, contexts: list[dict[str, Any]], bias: Any = None) -> list[dict[str, Any]]:
        """批量 argmax 解码为 Decision dict(action_type/tool_id/target_id/arguments)。

        `bias`(可选,默认 None):Phase 11 Experience Layer 的 `BiasPair`。
        只做 **logits 后处理** —— 模型权重全程冻结,因此不改变任何既有调用方行为。
        """
        torch = self.torch
        features = [self._features(c) for c in contexts]
        with self.inference_mode(), torch.no_grad():
            (_pooled, action_logits, target_logits, _key, _pad, _ent) = self._forward_features(features)
        results: list[dict[str, Any]] = []
        for i, context in enumerate(contexts):
            tools = self._context_tools(context)
            logits = self._action_logits_for(action_logits[i], len(tools)).clone()
            if bias is not None and bias.action_bias:
                finish_w = bias.action_bias.get("finish")
                if finish_w:
                    logits[..., 0] += finish_w
                for _j, _tool in enumerate(tools):
                    _w = bias.action_bias.get(_tool)
                    if _w:
                        logits[..., _j + 1] += _w
            action_idx = int(logits.argmax())
            if action_idx == 0 or action_idx - 1 >= len(tools):
                results.append({"action_type": "finish", "tool_id": None, "target_id": None, "arguments": {}})
                continue
            tool_id = tools[action_idx - 1]
            f = features[i]
            entity_positions = f["entity_positions"]
            target_id: str | None = None
            target_entity: dict[str, Any] | None = None
            if self._is_dataset_context(context):
                state_entities = (context.get("state") or {}).get("entities", [])
                allowed_types = TARGET_TYPE_BY_TOOL.get(tool_id)
                if allowed_types is None:  # 全局观察工具:无 target
                    allowed = []
                else:
                    allowed = [
                        (pos, ent) for pos, ent in zip(entity_positions, state_entities)
                        if ent.get("type") in allowed_types
                    ]
                if allowed:
                    tl = target_logits[i, [pos for pos, _ent in allowed]].clone()
                    if bias is not None:
                        _tb = bias.target_bias_for(context, [ent for _pos, ent in allowed])
                        if any(_tb):
                            tl = tl + torch.tensor(_tb, dtype=tl.dtype, device=tl.device)
                    if torch.isfinite(tl).any():
                        _pos, target_entity = allowed[int(tl.argmax())]
                        target_id = target_entity["id"]
            elif entity_positions:
                tl = target_logits[i, entity_positions]
                if torch.isfinite(tl).any():
                    pick = int(tl.argmax())
                    target_entity = self._entities_from_context(context)[pick]
                    if target_entity is not None:
                        target_id = target_entity["id"]
            arguments = self._instantiate_arguments(tool_id, target_entity, context)
            results.append({
                "action_type": "tool_call", "tool_id": tool_id,
                "target_id": target_id, "arguments": arguments,
            })
        return results

    @staticmethod
    def _is_dataset_context(context: dict[str, Any]) -> bool:
        return isinstance((context.get("state") or {}).get("entities"), list)

    def decide(self, context: dict[str, Any]) -> Decision:
        return Decision(**self.decode_batch([context])[0])

    @staticmethod
    def _instantiate_arguments(tool_id: str, target_entity: dict[str, Any] | None, context: dict[str, Any]) -> dict[str, Any]:
        """结构化解码:工具参数值由目标实体/历史/任务参数确定性实例化。

        数据集格式(state.entities):参数模式为"target 携带作用对象",
        - filesystem.read → {"offset": 续读偏移, "limit": 4096}(数据集唯一带参工具);
        - 其余工具(list/stat/inspect/全局)参数为空 —— registry 会拒绝未知参数。
        运行时格式(state.files 等):沿用 path/pid 实例化(与运行时 ToolSpec 一致)。
        """
        is_dataset = TorchDecisionModel._is_dataset_context(context)
        if is_dataset:
            if tool_id == "filesystem.read":
                return {"offset": TorchDecisionModel._continuation_offset(target_entity, context), "limit": 4096}
            return {}
        if tool_id in GLOBAL_TOOLS or tool_id == "filesystem.stat":
            return {}
        arguments: dict[str, Any] = {}
        attrs = (target_entity or {}).get("attributes") or {}
        if tool_id == "filesystem.list":
            path = attrs.get("path") or (target_entity or {}).get("id", "").split(":", 1)[-1]
            if path:
                arguments["path"] = path
        elif tool_id == "filesystem.read":
            path = attrs.get("path") or (target_entity or {}).get("id", "").split(":", 1)[-1]
            arguments["path"] = path
            arguments["offset"] = TorchDecisionModel._continuation_offset(target_entity, context)
            arguments["limit"] = 4096
        elif tool_id == "process.inspect":
            pid = attrs.get("pid")
            if pid is None and target_entity:
                eid = str(target_entity.get("id", ""))
                pid = int(eid[len("proc:"):]) if eid.startswith("proc:") and eid[len("proc:"):].isdigit() else None
            if pid is not None:
                arguments["pid"] = int(pid)
        if not arguments:
            params = (context.get("task") or {}).get("parameters") or {}
            for key in ("path", "pid", "filename", "suffix"):
                if key in params:
                    arguments[key] = params[key]
                    break
        return arguments

    @staticmethod
    def _continuation_offset(target_entity: dict[str, Any] | None, context: dict[str, Any]) -> int:
        """续读偏移:历史中对该目标最后一次成功 read 的 offset+limit;否则 0。"""
        if target_entity is None:
            return 0
        tid = target_entity.get("id")
        last = 0
        for entry in context.get("history") or []:
            action = entry.get("action") or entry.get("decision") or {}
            obs = entry.get("observation") or {}
            if (action.get("tool_id") == "filesystem.read" and action.get("target_id") == tid
                    and obs.get("success") is True):
                args = action.get("arguments") or {}
                try:
                    last = int(args.get("offset", 0)) + int(args.get("limit", 4096))
                except (TypeError, ValueError):
                    last = 0
        return last

    # -- 评分(hard negative / 探针用) -----------------------------------------
    def score_decision(self, context: dict[str, Any], decision: dict[str, Any]) -> dict[str, float]:
        """给定上下文对一个候选 Decision 打分(联合对数概率分量和)。

        total = action_lp + bc_target_weight × target_lp + bc_args_weight × args_key_lp。
        """
        torch = self.torch
        import torch.nn.functional as F

        tools = self._context_tools(context)
        features = self._features(context)
        with self.inference_mode(), torch.no_grad():
            (_pooled, action_logits, target_logits, key_logits, _pad, _ent) = self._forward_features([features])
        action_lp = float("-inf")
        if decision.get("action_type") == "finish":
            action_lp = F.log_softmax(self._action_logits_for(action_logits[0], len(tools)), dim=-1)[0].item()
        else:
            tool_id = decision.get("tool_id")
            if tool_id in tools:
                action_lp = F.log_softmax(self._action_logits_for(action_logits[0], len(tools)), dim=-1)[tools.index(tool_id) + 1].item()
        target_lp = 0.0
        target_id = decision.get("target_id")
        if target_id:
            entity_ids = features["entity_ids"]
            if target_id in entity_ids:
                idx = entity_ids.index(target_id)
                pos = features["entity_positions"][idx]
                target_lp = F.log_softmax(target_logits[0, features["entity_positions"]], dim=-1)[idx].item()
                _ = pos
        args_lp = 0.0
        arguments = decision.get("arguments") or {}
        known_keys = [k for k in arguments if k in ARG_KEYS]
        if known_keys:
            lps = F.log_softmax(key_logits[0], dim=-1)
            args_lp = sum(lps[ARG_KEYS.index(k)].item() for k in known_keys) / len(known_keys)
        total = action_lp + self.cfg.bc_target_weight * target_lp + self.cfg.bc_args_weight * args_lp
        return {"action_lp": action_lp, "target_lp": target_lp, "args_lp": args_lp, "total": total}

    # -- 训练(方案 4 节 train_batch 接口;BC 联合损失) ---------------------------
    def label_indices(self, context: dict[str, Any], action: dict[str, Any]) -> dict[str, Any]:
        """把标签转为训练索引:action 下标 / target 位置 / 参数键下标(供缓存复用)。"""
        features = self._features(context)
        tools = self._context_tools(context)
        if action.get("action_type") == "finish":
            action_idx = 0
        else:
            tool_id = action.get("tool_id")
            if tool_id not in tools:
                raise ValueError(f"unknown action tool_id: {tool_id}")
            action_idx = tools.index(tool_id) + 1
        target_id = action.get("target_id")
        target_pos: int | None = None
        if target_id and target_id in features["entity_ids"]:
            target_pos = features["entity_positions"][features["entity_ids"].index(target_id)]
        arg_keys = [ARG_KEYS.index(k) for k in (action.get("arguments") or {}) if k in ARG_KEYS]
        return {"features": features, "action_idx": action_idx, "target_pos": target_pos, "arg_keys": arg_keys,
                "n_tools": len(tools)}

    def train_prepared(self, prepared: list[dict[str, Any]]) -> float:
        """对一个已索引批次执行一步联合损失优化,返回标量 loss。"""
        torch = self.torch
        import torch.nn.functional as F

        feats = [p["features"] for p in prepared]
        (pooled, action_logits, target_logits, key_logits, _pad, _ent) = self._forward_features(feats)
        losses: list[Any] = []
        # action 损失(各样本工具数可能不同,逐样本切片对齐)
        rows = []
        for i, p in enumerate(prepared):
            lg = self._action_logits_for(action_logits[i], p["n_tools"])
            if lg.size(0) < self.cfg.max_actions:
                lg = torch.cat([lg, torch.full((self.cfg.max_actions - lg.size(0),), float("-inf"))])
            rows.append(lg)
        stacked = torch.stack(rows)
        action_idx = torch.tensor([p["action_idx"] for p in prepared], dtype=torch.long)
        losses.append(F.cross_entropy(stacked, action_idx))
        # target 损失
        with_target = [(i, p) for i, p in enumerate(prepared) if p["target_pos"] is not None]
        if with_target:
            loss_t = sum(
                F.cross_entropy(target_logits[i].unsqueeze(0), torch.tensor([p["target_pos"]]))
                for i, p in with_target
            ) / len(with_target)
            losses.append(self.cfg.bc_target_weight * loss_t)
        # 参数键损失(出现的每个键,平均 CE)
        with_args = [(i, p) for i, p in enumerate(prepared) if p["arg_keys"]]
        if with_args:
            loss_a = sum(
                sum(F.cross_entropy(key_logits[i].unsqueeze(0), torch.tensor([k])) for k in p["arg_keys"]) / len(p["arg_keys"])
                for i, p in with_args
            ) / len(with_args)
            losses.append(self.cfg.bc_args_weight * loss_a)
        loss = sum(losses)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def evaluate_loss(self, prepared: list[dict[str, Any]]) -> float:
        """无梯度联合损失(验证集损失口径与训练一致)。"""
        torch = self.torch
        import torch.nn.functional as F

        feats = [p["features"] for p in prepared]
        with torch.no_grad():
            (_pooled, action_logits, target_logits, key_logits, _pad, _ent) = self._forward_features(feats)
            rows = []
            for i, p in enumerate(prepared):
                lg = self._action_logits_for(action_logits[i], p["n_tools"])
                if lg.size(0) < self.cfg.max_actions:
                    lg = torch.cat([lg, torch.full((self.cfg.max_actions - lg.size(0),), float("-inf"))])
                rows.append(lg)
            stacked = torch.stack(rows)
            action_idx = torch.tensor([p["action_idx"] for p in prepared], dtype=torch.long)
            loss = F.cross_entropy(stacked, action_idx)
            with_target = [(i, p) for i, p in enumerate(prepared) if p["target_pos"] is not None]
            if with_target:
                loss = loss + self.cfg.bc_target_weight * sum(
                    F.cross_entropy(target_logits[i].unsqueeze(0), torch.tensor([p["target_pos"]]))
                    for i, p in with_target
                ) / len(with_target)
            with_args = [(i, p) for i, p in enumerate(prepared) if p["arg_keys"]]
            if with_args:
                loss = loss + self.cfg.bc_args_weight * sum(
                    sum(F.cross_entropy(key_logits[i].unsqueeze(0), torch.tensor([k])) for k in p["arg_keys"]) / len(p["arg_keys"])
                    for i, p in with_args
                ) / len(with_args)
        return float(loss.item())

    def train_batch(self, context_batch: Sequence[dict], action_batch: Sequence[dict]) -> float:
        """行为克隆训练步(兼容接口)。"""
        prepared = [
            self.label_indices(context, action)
            for context, action in zip(context_batch, action_batch)
        ]
        return self.train_prepared(prepared)

    # -- checkpoint -----------------------------------------------------------
    _MODULES = ("entity_encoder", "backbone", "action_head", "target_head", "args_head")

    def state_dict(self) -> dict[str, Any]:
        """导出可恢复的 checkpoint(配置 + 各子模块权重)。"""
        from dataclasses import asdict

        return {
            "config": asdict(self.cfg),
            "modules": {name: getattr(self, name).state_dict() for name in self._MODULES},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        from dataclasses import replace

        self.cfg = replace(self.cfg, **{k: v for k, v in state["config"].items() if k in self.cfg.__dataclass_fields__})
        for name in self._MODULES:
            getattr(self, name).load_state_dict(state["modules"][name])
