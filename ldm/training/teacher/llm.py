"""LLM Teacher(Phase 10 §十四):把 DecisionContext 交给 LLM,取回严格结构化的 Decision。

设计约束(与仓库既有纪律一致):
- **只接受合法 Decision**:LLM 输出必须是符合 `Decision` 协议的 JSON;
  解析/校验失败 -> 重试 -> 降级到 fallback teacher(并把该步标记 degraded),
  **绝不让自由文本进入轨迹**;
- **不绑定供应商**:`base_url` / `api_key` / `model` / `protocol` 全部可注入,
  默认读环境变量,便于替换;
- **可离线测试**:HTTP 传输层通过 `transport` 注入,单元测试用假传输即可覆盖
  解析、校验、重试、降级全路径,不依赖网络。

支持的协议:
- `anthropic`:POST `{base}/v1/messages`,头 `x-api-key` + `anthropic-version`,
  响应 `content: [{type:"thinking"|"text", ...}]` —— **只取 text 块**;
- `openai`:POST `{base}/chat/completions`,头 `Authorization: Bearer`,
  响应 `choices[0].message.content`。

端点能力因供应商/套餐而异:部分端点会返回 402 quota_exceeded 或频繁 429,
因此本实现内置**调用间隔节流 + 429 指数退避**。

凭证(不写进仓库):
    export LDM_LLM_PROTOCOL=anthropic
    export LDM_LLM_BASE_URL=https://api.stepfun.com/step_plan
    export LDM_LLM_API_KEY=<key>
    export LDM_LLM_MODEL=step-5-preview
"""

from __future__ import annotations

from ldm.privacy import redact_sensitive

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from ldm.core.schemas.decision import Decision
from dataset_generator.tools.registry import build_default_registry, spec_list

from .teacher import Teacher

DEFAULT_BASE_URL = "https://api.stepfun.com/step_plan"
DEFAULT_MODEL = "step-5-preview"
DEFAULT_PROTOCOL = "anthropic"
ANTHROPIC_VERSION = "2023-06-01"

# 工具契约的**权威视图**(tool_id -> spec),从注册表派生一次。
# 用途:把 context 里的裸 tool_id 展开成含 parameters / target_types 的完整声明 ——
# 见 build_prompt 的说明。
_TOOL_SPECS: dict[str, dict[str, Any]] = {
    s["tool_id"]: s for s in spec_list(build_default_registry())
}

_SYSTEM_PROMPT = (
    "You are a structured decision agent for a local machine. "
    "Given a JSON context (task, state, available_tools, history), choose exactly ONE next action. "
    "Reply with ONLY a JSON object, no prose, no markdown fences. "
    'Schema: {"action_type":"tool_call"|"finish","tool_id":<string|null>,'
    '"target_id":<string|null>,"arguments":<object>}. '
    "Rules: "
    "(1) action_type=tool_call requires tool_id to equal one of available_tools[i].tool_id. "
    "(2) TARGET: look up available_tools[i].target_types for the tool you chose. "
    "If target_types is NON-empty, target_id MUST be the id of an entity that already appears in "
    "state.entities AND whose type is listed in target_types. "
    "If target_types is EMPTY, target_id MUST be null - such tools take NO target. "
    "Never invent an entity id, and never put a file path where an entity id is required. "
    "(3) ARGUMENTS: arguments MUST be {} unless available_tools[i].parameters declares keys. "
    "Pass only declared keys, and never restate the target or the task parameters as arguments. "
    "(4) FINISH: use action_type=finish with tool_id=null and target_id=null once the goal is "
    "already satisfied by the observations so far; do not call further tools after it is satisfied."
)


class LLMTeacherError(RuntimeError):
    """LLM 调用或解析失败(调用方决定重试/降级)。"""


class LLMRateLimited(LLMTeacherError):
    """HTTP 429:需要退避重试(不降级,因为凭证与路径都是好的)。"""


class LLMTeacher(Teacher):
    """LLM 教师:Anthropic / OpenAI 双协议,严格 JSON 输出 + 校验 + 节流 + 退避 + 降级。"""

    name = "llm"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        protocol: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        temperature: float = 0.0,
        min_interval: float = 1.0,
        backoff: float = 3.0,
        max_tokens: int = 512,
        fallback: Optional[Teacher] = None,
        cache_path: Optional[str] = None,
        transport: Optional[Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]] = None,
    ):
        self.model = model or os.environ.get("LDM_LLM_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.environ.get("LDM_LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.api_key = api_key or os.environ.get("LDM_LLM_API_KEY", "")
        self.protocol = (protocol or os.environ.get("LDM_LLM_PROTOCOL", DEFAULT_PROTOCOL)).lower()
        if self.protocol not in ("anthropic", "openai"):
            raise ValueError(f"unsupported protocol: {self.protocol}")
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        # 同一实例两次调用之间的最小间隔(秒)。StepFun 的 /step_plan 限流很紧,
        # 实测 1.0s 仍频繁 429;可用 LDM_LLM_MIN_INTERVAL 调大以减少退避总耗时。
        self.min_interval = float(os.environ.get("LDM_LLM_MIN_INTERVAL", min_interval))
        self.backoff = float(os.environ.get("LDM_LLM_BACKOFF", backoff))  # 429 退避基数(线性递增)
        self.max_tokens = max_tokens
        self.fallback = fallback
        # 响应缓存(可选):同一 (protocol, model, prompt) 直接复用,不重复花额度。
        # 用途:①限流紧时避免重复调用;②日后**离线重算**归因/一致性,不必再打 API。
        self.cache_path = cache_path or os.environ.get("LDM_LLM_CACHE") or None
        self._cache: dict[str, str] = {}
        self._cache_loaded = False
        self.last_cache_hit = False
        self._transport = transport or _http_post_json
        self._last_call_ts = 0.0
        self.last_degraded: bool = False      # 上一步是否降级(供 §十五 统计)
        self.last_error: Optional[str] = None
        self.last_rate_limited: bool = False  # 上一步是否因 429 退避过

    # -- 提示词 ---------------------------------------------------------------
    @staticmethod
    def build_prompt(context: dict[str, Any]) -> str:
        """context -> 提示词 JSON。

        **关键修正(Phase 10.8)**:训练集里的 `context["tools"]` 是**裸 tool_id 字符串列表**
        (见 `ldm/training/dataset/loader.py::record_to_context`),里面既没有参数声明、
        也没有 target 契约。原实现直接把它当 `available_tools` 发出去,LLM 于是只能靠
        系统提示里硬编码的一份参数表猜约定 —— 而那份表猜错了(列出了 `path`/`pid`/`port`
        等**契约里根本不存在**的参数),直接导致 §十五 的 15 条 `invalid_arguments`。

        这里把裸 id **展开为注册表里的完整 spec**(含 `parameters` 与 `target_types`),
        让约定成为 payload 里的事实,而不是提示词里的猜测。若条目已是 dict 则原样透传。
        """
        tools = context.get("tools") or []
        expanded = [
            _TOOL_SPECS.get(t, {"tool_id": t}) if isinstance(t, str) else t
            for t in tools
        ]
        payload = {
            # Anything sent to a third-party model is sanitised: host/user
            # identifiers become pseudonyms and home paths are masked.
            "task": redact_sensitive(context.get("task") or {}),
            "state": redact_sensitive(context.get("state") or {}),
            "available_tools": expanded,
            "history": redact_sensitive(context.get("history") or []),
        }
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def parse_decision(text: str) -> Decision:
        """从 LLM 回复中抽取 JSON 并校验为 Decision(容忍 ```json 围栏)。"""
        raw = (text or "").strip()
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1] if raw.count("```") >= 2 else raw.lstrip("`")
            if raw.lstrip().lower().startswith("json"):
                raw = raw.lstrip()[4:]
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise LLMTeacherError(f"no JSON object in LLM reply: {text[:120]!r}")
        obj = json.loads(raw[start:end + 1])
        decision = Decision.model_validate(obj)
        if decision.action_type == "tool_call" and not decision.tool_id:
            raise LLMTeacherError("tool_call without tool_id")
        return decision

    # -- 传输 -----------------------------------------------------------------
    def _cache_key(self, prompt: str) -> str:
        h = hashlib.sha256()
        for part in (self.protocol, self.model, self.temperature.__repr__(), prompt):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def _load_cache(self) -> None:
        if self._cache_loaded or not self.cache_path:
            return
        self._cache_loaded = True
        path = Path(self.cache_path)
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("key") and rec.get("text") is not None:
                self._cache[str(rec["key"])] = str(rec["text"])

    def _cache_put(self, key: str, text: str) -> None:
        self._cache[key] = text
        if not self.cache_path:
            return
        path = Path(self.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "model": self.model, "text": text},
                                ensure_ascii=True) + "\n")

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        wait = self.min_interval - (time.time() - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_call_ts = time.time()

    def _chat(self, prompt: str) -> str:
        cache_key = self._cache_key(prompt) if self.cache_path else None
        if cache_key is not None:
            self._load_cache()
            hit = self._cache.get(cache_key)
            if hit is not None:
                self.last_cache_hit = True
                return hit
        self.last_cache_hit = False

        self._throttle()
        if self.protocol == "anthropic":
            url = f"{self.base_url}/v1/messages"
            headers = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
            if self.api_key:
                headers["x-api-key"] = self.api_key
            body: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": _SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            }
            data = self._transport(url, body, headers, self.timeout)
            text = _extract_anthropic_text(data)
        else:
            url = f"{self.base_url}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            body = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            }
            data = self._transport(url, body, headers, self.timeout)
            choices = data.get("choices") or []
            if not choices:
                raise LLMTeacherError(f"no choices in response: {json.dumps(data)[:200]}")
            text = str((choices[0].get("message") or {}).get("content") or "")
        if cache_key is not None:
            self._cache_put(cache_key, text)
        return text

    def decide(self, context: dict[str, Any]) -> Decision:
        self.last_degraded = False
        self.last_error = None
        self.last_rate_limited = False
        prompt = self.build_prompt(context)
        last_exc: Optional[Exception] = None
        for attempt in range(max(1, self.max_retries + 1)):
            try:
                return self.parse_decision(self._chat(prompt))
            except LLMRateLimited as exc:
                # 429:凭证与路径都正确,退避重试而不是降级
                last_exc = exc
                self.last_rate_limited = True
                if attempt < self.max_retries:
                    time.sleep(self.backoff * (attempt + 1))
            except Exception as exc:  # noqa: BLE001 - 网络/解析/校验失败统一重试
                last_exc = exc
        self.last_error = f"{type(last_exc).__name__}: {last_exc}"
        if self.fallback is not None:
            self.last_degraded = True
            return self.fallback.decide(context)
        raise LLMTeacherError(self.last_error)

    # -- 连通性自检 -------------------------------------------------------------
    def health_check(self) -> dict[str, Any]:
        """一次最小调用,返回 {ok, protocol, model, error}。供 CLI/CI 探测凭证可用性。"""
        try:
            text = self._chat('Return exactly {"action_type":"finish","tool_id":null,"target_id":null,"arguments":{}}')
            decision = self.parse_decision(text)
            return {"ok": True, "protocol": self.protocol, "model": self.model,
                    "decision": decision.model_dump()}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "protocol": self.protocol, "model": self.model,
                    "error": f"{type(exc).__name__}: {exc}"}


def _extract_anthropic_text(data: dict[str, Any]) -> str:
    """Anthropic Messages 响应:拼接所有 type=="text" 的内容块(忽略 thinking)。"""
    blocks = data.get("content") or []
    if isinstance(blocks, str):
        return blocks
    parts = [str(b.get("text") or "") for b in blocks
             if isinstance(b, dict) and b.get("type") == "text"]
    if not parts:
        # 兜底:有些转接把文本直接放 content 字符串或 text 字段
        if isinstance(data.get("content"), str):
            return data["content"]
        raise LLMTeacherError(f"no text block in response: {json.dumps(data)[:200]}")
    return "".join(parts)


def _http_post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    """stdlib 实现,避免引入额外依赖。429 抛 LLMRateLimited,其余 4xx/5xx 抛 LLMTeacherError。"""
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 固定 https 端点
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 4xx/5xx 带响应体时透出错误信息
        detail = exc.read().decode("utf-8", "replace")[:300]
        if exc.code == 429:
            raise LLMRateLimited(f"HTTP 429: {detail}") from exc
        raise LLMTeacherError(f"HTTP {exc.code}: {detail}") from exc
