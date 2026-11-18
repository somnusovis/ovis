"""Relation-aware Transformer 骨干(方案 4 节)。

对实体 token 序列做自注意力编码;关系信息通过实体向量拼接的
关系哈希嵌入注入(Relation-enhanced)。层数/隐藏维度/头数可配置,
对应 small_model.yaml 等配置文件。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RelationAwareTransformer(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 4,
        ffn_multiplier: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"hidden dim {dim} not divisible by heads {num_heads}")
        self.dim = dim
        self.input_norm = nn.LayerNorm(dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 512, dim))  # 学到的位置嵌入(序列上限 512)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * ffn_multiplier,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        """x: (batch, seq, dim);pad_mask: (batch, seq),True 表示 padding 位。"""
        seq = x.size(1)
        x = self.input_norm(x) + self.pos_embed[:, :seq]
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.out_norm(x)

    @staticmethod
    def mean_pool(x: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        """(batch, seq, dim) → (batch, dim),忽略 padding 位。"""
        if pad_mask is None:
            return x.mean(dim=1)
        keep = (~pad_mask).unsqueeze(-1).float()
        summed = (x * keep).sum(dim=1)
        count = keep.sum(dim=1).clamp(min=1.0)
        return summed / count
