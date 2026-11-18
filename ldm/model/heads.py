"""输出头(方案 4 节):Action / Target / Arguments 三个头。

- ActionHead:softmax over [finish] + 工具列表(固定上限,运行时切片)。
- TargetHead:对实体 token 序列打分,选择作用目标实体。
- ArgumentsHead:参数键分类(小词表)+ 数值/索引值输出(架构验证用)。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

FINISH_TOKEN = "<finish>"  # action 0 固定为 finish


class ActionHead(nn.Module):
    def __init__(self, dim: int, max_actions: int = 16):
        super().__init__()
        self.max_actions = max_actions
        self.proj = nn.Linear(dim, max_actions)

    def forward(self, pooled: Tensor, n_tools: int) -> Tensor:
        """返回 [finish, tool_0, ..., tool_{n-1}] 的 logits,长度 n_tools+1。"""
        logits = self.proj(pooled)
        n = min(n_tools + 1, self.max_actions)
        return logits[..., :n]


class TargetHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, entity_states: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        """entity_states: (batch, seq, dim) → 每个实体的选择 logits (batch, seq)。"""
        logits = self.score(entity_states).squeeze(-1)
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask, float("-inf"))
        return logits


class ArgumentsHead(nn.Module):
    """参数键分类 + 值索引输出。训练后可替换为更复杂的参数解码器。"""

    ARG_KEYS = ("path", "pid", "port", "offset", "limit", "command", "suffix", "filename", "depth", "max_entries")

    def __init__(self, dim: int, max_arg_values: int = 64):
        super().__init__()
        self.key_proj = nn.Linear(dim, len(self.ARG_KEYS))
        self.value_proj = nn.Linear(dim, max_arg_values)

    def forward(self, pooled: Tensor) -> tuple[Tensor, Tensor]:
        return self.key_proj(pooled), self.value_proj(pooled)
