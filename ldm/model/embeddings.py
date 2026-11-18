"""实体/关系编码器(方案 4 节):把结构化实体编码为向量。

使用固定桶数的哈希嵌入(hash embedding)处理类型/ID/属性/关系 token,
无需训练词表,适合小规模结构化决策模型。
torch 未安装时导入本模块不报错,实例化时才要求 torch。

编码特征分五组(拼接为 dim 维):
- type  (dim/4):实体类型 token("type:process");
- id    (dim/4):实体 id token(完整 id + 前缀,历史步骤借它绑定"对同一实体的调用");
- attr  (dim/8):属性键值 token("name=settings.ini" 及其子 token —— 与任务参数
          共享桶,是"任务条件 ↔ 实体属性"绑定的关键通道);
- rel   (dim/8):关系摘要 token("rel:listens_on:out:port"、"rel:listens_on:nval:8080"
          —— 邻居标识属性入桶,使 port→socket→process 关系可被注意力绑定);
- num   (dim/4):数值属性(`numeric_features` → log1p)线性层。
          ★ 契约:该通道装的是**已归一化的定长浮点向量**,归一化由**生产者**
          负责(`encoding._entity_position`)。历史上生产者传空列表,而
          `encode_batched` 对空 `num` 静默补零 → `numeric_proj` 只吃到一个
          常量(该层有 bias)→ 连续量比较能力整个丢失。
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Any, Iterable, Sequence

import torch  # noqa: F401  (延迟失败由 TorchDecisionModel 负责)
from torch import Tensor, nn

_SPLIT_RE = re.compile(r"[^a-zA-Z0-9_.]+")


def value_tokens(value: Any, cap: int = 6) -> list[str]:
    """字符串值 → token 序列(整串 + 子 token,小写)。数值/布尔/None 亦有稳定 token。"""
    if value is None:
        return ["null"]
    if value is True:
        return ["true"]
    if value is False:
        return ["false"]
    if isinstance(value, (int, float)):
        return [str(value)]
    text = str(value).strip().lower()
    if not text:
        return ["empty"]
    parts = [p for p in _SPLIT_RE.split(text) if p]
    out = [text] + parts[: max(0, cap - 1)]
    # 去重保序
    seen: set[str] = set()
    uniq = []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


_GRID_STEPS: tuple[tuple[float, float], ...] = (
    (1.0, 0.1), (10.0, 1.0), (100.0, 5.0), (1000.0, 10.0),
)
_GRID_FALLBACK_STEP = 50.0


def discretize_value(value: float) -> str:
    """连续量 → 粗网格 token(按量级选步长)。

    `value_tokens(float)` 取 `str(v)`,于是 0.68 与 0.69 落在**不同哈希桶**。
    对实体标识值(pid / 端口 / 路径)这是想要的 —— 每个值都该可分;
    对**观测量**(hunger / health / stress)则是灾难:每个取值只出现一次,
    桶嵌入拿不到第二个样本,学不到任何东西
    (实测:BC 的动作准确率全程钉在多数类基线)。这里按量级粗化,
    让"相近的值"共享桶。

    返回 `str` 而非 `float`:避免 `round(6.8) * 0.1` 这类浮点表示差异
    (0.7000000000000001)变成第二个 token。
    """
    v = float(value)
    step = _GRID_FALLBACK_STEP
    for bound, candidate in _GRID_STEPS:
        if abs(v) < bound:
            step = candidate
            break
    return f"{round(round(v / step) * step, 6):g}"


def attribute_tokens(attributes: dict[str, Any], cap: int = 24, *,
                     discretize: bool = False) -> list[str]:
    """属性 dict → token 包:"k=v" 整串 + "k" + 裸值 token + 值子 token。

    裸值 token(如 "8080"、"/opt/x")是任务参数 ↔ 实体属性 ↔ 关系邻居
    三方共享桶的关键;子 token(按非字母数字切分)提供片段级泛化。

    `discretize=True`:数值先经 `discretize_value` 粗网格量化再 token 化。
    **默认 False** —— 现有调用方(实体属性 / 任务参数)行为逐字节不变。
    只该用在**连续观测量**上,不要用在实体标识属性上。
    """
    tokens: list[str] = []
    for key, value in attributes.items():
        if isinstance(value, (list, dict)):
            tokens.append(f"{key}={type(value).__name__}:{len(value)}")
            continue
        if discretize and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = discretize_value(value)
        vt = value_tokens(value)
        if len(tokens) + 1 > cap:
            break
        tokens.append(f"{key}={vt[0]}")
        if len(tokens) < cap:
            tokens.append(str(key))
        for t in vt:
            if len(tokens) >= cap:
                break
            tokens.append(t)
    return tokens[:cap]


DEFAULT_MAX_NUMERIC = 8


def numeric_features(attributes: dict[str, Any] | None,
                     max_numeric: int = DEFAULT_MAX_NUMERIC) -> list[float]:
    """属性 dict → 定长数值向量(取前 `max_numeric` 个数值属性,`log1p(abs(v))`,不足补 0)。

    ★ 数值通道的**唯一抽取口径**。`EntityEncoder.forward` /
    `EntityEncoder.feature_group` / `encoding._entity_position` 都必须走它 ——
    历史上 `forward` 走 log1p、`encode_batched` 吃原值,而**真正跑训练的那条**
    (`encoding._entity_position`)干脆传空列表,于是 `numeric_proj` 只吃到一个常量。

    为什么 `log1p(abs(v))`:
    - **量级压缩**:`energy ∈ [5, 40]` 而 `expires_at ∈ [0, ~1000]`,不压则后者主导;
    - **保序单调** → 线性层能直接学「越大越好」(教师的 target 判据就是挑最大 energy);
    - `abs` 是防御性的(`log1p` 定义域,实测无负值)。

    **按插入序取前 N 个**(沿用历史口径,不改成按名排序 —— 排序会改变位置语义)。
    实测实体属性只有 7 种键,故「前 8 个」实践中等于「全部数值属性」。
    """
    values: list[float] = []
    for v in (attributes or {}).values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            values.append(math.log1p(abs(float(v))))
            if len(values) >= max_numeric:
                break
    values += [0.0] * (max_numeric - len(values))
    return values[:max_numeric]


def relation_digest_tokens(
    entity_id: str,
    relations: Iterable[Sequence[str]],
    neighbor_of: dict[str, dict[str, Any]],
    cap: int = 48,
) -> list[str]:
    """与实体相连的关系 → 摘要 token 包。

    relations: 该实体的 (source, relation, target) 三元组;
    neighbor_of: entity_id -> 实体 dict,用于提取邻居标识属性值入桶
    (例如进程经 listens_on 连到 number=8080 的端口 → token "rel:listens_on:nval:8080")。
    """
    tokens: list[str] = []
    for (s, r, t) in relations:
        out = s == entity_id
        nid = t if out else s
        neighbor = neighbor_of.get(nid) or {}
        ntype = str(neighbor.get("type", "?"))
        nval = _identity_value(neighbor)
        tokens.extend([f"rel:{r}", "out" if out else "in", f"rel:{r}:{'out' if out else 'in'}:{ntype}"])
        if nval is not None:
            tokens.append(f"rel:{r}:nval:{nval}")
            # 值子 token 入桶:邻居标识值(如端口 8080、路径片段)与任务参数、
            # 邻居自身属性共享桶,是实现"任务条件 ↔ 关系邻居"绑定的关键通道
            for t in value_tokens(nval)[:4]:
                tokens.append(f"nval:{t}")
                tokens.append(t)
        if len(tokens) >= cap:
            break
    return tokens[:cap]


_IDENTITY_KEY_BY_TYPE = {
    "file": "path", "directory": "path", "process": "pid", "port": "number",
    "socket": "local_port", "runtime": "name", "service": "name", "user": "username",
    "ip_address": "address", "network_interface": "name", "machine": "hostname",
    "package": "name", "group": "name",
}


def _identity_value(entity: dict[str, Any]) -> Any:
    """邻居实体的最具辨识度属性值(用于关系摘要的值绑定)。"""
    attrs = entity.get("attributes") or {}
    key = _IDENTITY_KEY_BY_TYPE.get(str(entity.get("type", "")))
    if key and key in attrs:
        value = attrs[key]
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return str(value).lower()
    return None


def bucket_of(token: str, num_buckets: int) -> int:
    return zlib.crc32(token.encode("utf-8", errors="ignore")) % num_buckets


class HashEmbedding(nn.Module):
    """token 序列 → 固定桶嵌入求和:每个 token hash(s) % num_buckets 后查表累加。"""

    def __init__(self, num_buckets: int = 4096, dim: int = 64):
        super().__init__()
        self.num_buckets = num_buckets
        self.dim = dim
        self.embedding = nn.Embedding(num_buckets, dim)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, value: str | Sequence[str]) -> Tensor:
        tokens = [value] if isinstance(value, str) else list(value)
        if not tokens:
            return torch.zeros(self.dim)
        indices = torch.tensor([bucket_of(t, self.num_buckets) for t in tokens], dtype=torch.long)
        return self.embedding(indices).sum(dim=0)  # (dim,)


class EntityEncoder(nn.Module):
    """实体 → 向量:type 嵌入 + ID token 嵌入 + 属性键值哈希 + 关系摘要哈希 + 数值特征线性层。

    **只有一条编码路径**:`encode_batched`。`forward(entity)` 只是单实体的语法糖,
    内部复用 `feature_group` + `encode_batched`,保证两个入口**逐位一致**。

    ⚠️ 历史上这里有**三处**不一致(`attr` 是否离散化 / `num` 是否 log1p /
    `num` 取值来源),而 `forward` 在真实流程里**从不被调用**
    (`decision_model._forward_features` 走 `encode_batched`)→ 不一致长期隐身。
    现在由 `test_entity_encoder_forward_matches_encode_batched` 锁住。
    """

    def __init__(self, dim: int = 64, num_buckets: int = 4096,
                 max_numeric: int = DEFAULT_MAX_NUMERIC):
        super().__init__()
        if dim % 8:
            raise ValueError(f"hidden dim {dim} must be divisible by 8")
        self.dim = dim
        self.num_buckets = num_buckets
        self.max_numeric = max_numeric
        d4, d8 = dim // 4, dim // 8
        self.d_type, self.d_id, self.d_attr, self.d_rel, self.d_num = d4, d4, d8, d8, d4
        self.emb_type = nn.Embedding(num_buckets, d4)
        self.emb_id = nn.Embedding(num_buckets, d4)
        self.emb_attr = nn.Embedding(num_buckets, d8)
        self.emb_rel = nn.Embedding(num_buckets, d8)
        self.numeric_proj = nn.Linear(max_numeric, d4)
        for emb in (self.emb_type, self.emb_id, self.emb_attr, self.emb_rel):
            nn.init.uniform_(emb.weight, -0.1, 0.1)

    # -- token 逻辑(单实体与批量共享) ----------------------------------------
    @staticmethod
    def type_tokens(entity: dict[str, Any]) -> list[str]:
        return [f"type:{entity.get('type', 'unknown')}"]

    @staticmethod
    def id_tokens(entity: dict[str, Any]) -> list[str]:
        eid = str(entity.get("id", ""))
        prefix = eid.split(":", 1)[0] if eid else "none"
        return [f"ent:{eid}", eid, f"prefix:{prefix}"]

    @staticmethod
    def rel_tokens_for(entity: dict[str, Any], relations: Sequence[Sequence[str]], neighbor_of: dict[str, dict[str, Any]]) -> list[str]:
        if not relations:
            return ["rel:none"]
        return relation_digest_tokens(str(entity.get("id", "")), relations, neighbor_of)

    def _numeric_features(self, entity: dict[str, Any]) -> Tensor:
        """单实体数值特征(与模块级 `numeric_features` 同口径,保留给外部调用方)。"""
        return torch.tensor(numeric_features(entity.get("attributes"), self.max_numeric),
                            dtype=torch.float32)

    def feature_group(self, entity: dict[str, Any], relations: Sequence[Sequence[str]] = (),
                      neighbor_of: dict[str, dict[str, Any]] | None = None) -> dict[str, list]:
        """实体 → 特征组 dict(键与 `encoding._entity_position` **完全一致**)。

        `attr` 走 `discretize=True`:实体属性全是连续量/时间量
        (实测 2,260,609 个实体、10 个 (type,key) 组合,去重/出现 全部 ≤ 0.0043,
        **无任何数值型标识属性**),精确浮点串会让每个取值独占一个哈希桶 →
        桶嵌入拿不到第二个样本。标识由 `id` 通道承载,不受影响。
        """
        attributes = entity.get("attributes") or {}
        return {
            "type": self.type_tokens(entity),
            "id": self.id_tokens(entity),
            "attr": attribute_tokens(attributes, discretize=True),
            "rel": self.rel_tokens_for(entity, relations, neighbor_of or {}),
            "num": numeric_features(attributes, self.max_numeric),
        }

    # -- 前向 -----------------------------------------------------------------
    def forward(self, entity: dict[str, Any], relations: Sequence[Sequence[str]] = (),
                neighbor_of: dict[str, dict[str, Any]] | None = None) -> Tensor:
        """单实体编码。relations: 与该实体相连的三元组;neighbor_of: id -> 实体。

        直接复用 `encode_batched` —— **不再有第二条实现**(历史上这里自己拼
        token 组,与批量路径三处不一致,且从不被调用)。
        """
        return self.encode_batched([self.feature_group(entity, relations, neighbor_of)])[0]

    def encode_batched(self, feature_groups: list[dict[str, list]]) -> Tensor:
        """批量编码全部位置。

        feature_groups: 每个位置 {"type": [...], "id": [...], "attr": [...],
        "rel": [...], "num": [float]*max_numeric}。

        ⚠️ `num` 必须是**已归一化**的定长向量(见 `numeric_features`)。
        不足 `max_numeric` 这里会补 0 —— **全空会被静默当成常量**,
        所以生产者不能省(④-1 的根因正是这个静默补零)。

        返回 (total_positions, dim)。
        """
        n_pos = len(feature_groups)
        if n_pos == 0:
            return torch.zeros(0, self.dim)
        flat: dict[str, list[int]] = {"type": [], "id": [], "attr": [], "rel": []}
        offsets: dict[str, list[int]] = {g: [0] for g in flat}
        nums = torch.zeros(n_pos, self.max_numeric)
        for i, groups in enumerate(feature_groups):
            for g in flat:
                tokens = groups.get(g) or []
                flat[g].extend(bucket_of(t, self.num_buckets) for t in tokens)
                offsets[g].append(offsets[g][-1] + len(tokens))
            num = list(groups.get("num") or [])[: self.max_numeric]
            nums[i] = torch.tensor(num + [0.0] * (self.max_numeric - len(num)), dtype=torch.float32)
        parts = []
        for g, (emb, dim_g) in {
            "type": (self.emb_type, self.d_type), "id": (self.emb_id, self.d_id),
            "attr": (self.emb_attr, self.d_attr), "rel": (self.emb_rel, self.d_rel),
        }.items():
            if flat[g]:
                bag = torch.nn.functional.embedding_bag(
                    torch.tensor(flat[g], dtype=torch.long), emb.weight,
                    torch.tensor(offsets[g][:-1], dtype=torch.long), mode="sum",
                )
            else:
                bag = torch.zeros(n_pos, dim_g)
            parts.append(bag)
        parts.append(self.numeric_proj(nums))
        return torch.cat(parts, dim=-1)  # (total_positions, dim)
