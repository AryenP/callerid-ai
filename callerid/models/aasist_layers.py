"""
AASIST building blocks: graph attention, heterogeneous graph attention, graph
pooling and the RawNet2-style residual block.

Ported from clovaai/aasist models/AASIST.py (the same classes appear verbatim
in TakHemlata/SSL_Anti-spoofing model.py).
Copyright (c) 2021-present NAVER Corp.
MIT license
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _xavier_param(*size: int) -> nn.Parameter:
    out = nn.Parameter(torch.empty(*size))
    nn.init.xavier_normal_(out)
    return out


def _pairwise_mul(x: Tensor) -> Tensor:
    """(B, N, D) -> (B, N, N, D) with out[b, i, j] = x[b, i] * x[b, j]."""
    n = x.size(1)
    xi = x.unsqueeze(2).expand(-1, -1, n, -1)
    return xi * xi.transpose(1, 2)


def _batch_norm_nodes(bn: nn.BatchNorm1d, x: Tensor) -> Tensor:
    return bn(x.reshape(-1, x.size(-1))).reshape(x.shape)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = _xavier_param(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU()
        self.temp = temperature

    def forward(self, x: Tensor) -> Tensor:
        x = self.input_drop(x)
        att = torch.tanh(self.att_proj(_pairwise_mul(x)))
        att = torch.matmul(att, self.att_weight) / self.temp
        att = F.softmax(att, dim=-2).squeeze(-1)
        x = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        return self.act(_batch_norm_nodes(self.bn, x))


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous stacking graph attention over two node types plus a master node."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = _xavier_param(out_dim, 1)
        self.att_weight22 = _xavier_param(out_dim, 1)
        self.att_weight12 = _xavier_param(out_dim, 1)
        self.att_weightM = _xavier_param(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU()
        self.temp = temperature

    def forward(self, x1: Tensor, x2: Tensor, master: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        n1 = x1.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = x.mean(dim=1, keepdim=True)
        x = self.input_drop(x)

        att = self._attention(x, n1)
        master = self._update_master(x, master)
        x = self.proj_with_att(torch.matmul(att, x)) + self.proj_without_att(x)
        x = self.act(_batch_norm_nodes(self.bn, x))
        return x[:, :n1], x[:, n1:], master

    def _attention(self, x: Tensor, n1: int) -> Tensor:
        att = torch.tanh(self.att_proj(_pairwise_mul(x)))
        a11 = torch.matmul(att[:, :n1, :n1], self.att_weight11)
        a22 = torch.matmul(att[:, n1:, n1:], self.att_weight22)
        a12 = torch.matmul(att[:, :n1, n1:], self.att_weight12)
        a21 = torch.matmul(att[:, n1:, :n1], self.att_weight12)
        board = torch.cat([torch.cat([a11, a12], dim=2), torch.cat([a21, a22], dim=2)], dim=1)
        return F.softmax(board / self.temp, dim=-2).squeeze(-1)

    def _update_master(self, x: Tensor, master: Tensor) -> Tensor:
        att = torch.tanh(self.att_projM(x * master))
        att = torch.matmul(att, self.att_weightM) / self.temp
        att = F.softmax(att, dim=-2).squeeze(-1).unsqueeze(1)
        return self.proj_with_attM(torch.matmul(att, x)) + self.proj_without_attM(master)


class GraphPool(nn.Module):
    """Keeps the int(k * N) highest-scoring nodes (learned sigmoid score) and scales them by that score."""

    def __init__(self, k: float, in_dim: int, p: float):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h: Tensor) -> Tensor:
        scores = torch.sigmoid(self.proj(self.drop(h)))
        n_keep = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n_keep, dim=1)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, h.size(2)))


class ResidualBlock(nn.Module):
    """RawNet2 residual block with (2, 3) kernels.

    The reference computes ``bn1`` + SELU on the input and then discards the
    result, feeding the raw input to ``conv1``. ``pre_activation=False``
    reproduces that (needed to load released weights, which still contain
    ``bn1``); ``pre_activation=True`` applies the pre-activation as intended.
    """

    def __init__(self, nb_filts: list[int], first: bool = False, pool: bool = False, pre_activation: bool = False):
        super().__init__()
        self.first = first
        self.pre_activation = pre_activation
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1))
        self.selu = nn.SELU()
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1))
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(1, 3), padding=(0, 1))
        self.mp = nn.MaxPool2d((1, 3)) if pool else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.selu(self.bn1(x)) if (self.pre_activation and not self.first) else x
        out = self.conv2(self.selu(self.bn2(self.conv1(out))))
        if self.downsample:
            identity = self.conv_downsample(identity)
        return self.mp(out + identity)
