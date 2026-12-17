"""
AASIST back end for SSL front ends: everything after the SSL feature
extractor in TakHemlata/SSL_Anti-spoofing model.py (``Model``), with the
1024-dim XLS-R projection generalised to ``in_dim``.

Ported from TakHemlata/SSL_Anti-spoofing model.py.
Copyright (c) 2022 Hemlata Tak; graph layers Copyright (c) 2021-present NAVER Corp.
MIT license
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from callerid.models.aasist_layers import (
    GraphAttentionLayer,
    GraphPool,
    HtrgGraphAttentionLayer,
    ResidualBlock,
)

# filts[0] is the SSL projection width; the spectral graph has filts[0] // 3 nodes after the (3, 3) max-pool.
BACKEND_DEFAULTS: dict = {
    "filts": [128, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.5, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
    # The reference residual block computes a bn1/SELU pre-activation and then discards it (see ResidualBlock).
    # False keeps the published recipe so results compare with the literature; True applies the pre-activation.
    "pre_activation": False,
}


class AASISTBackend(nn.Module):
    def __init__(self, in_dim: int, cfg: dict | None = None):
        super().__init__()
        c = {**BACKEND_DEFAULTS, **(cfg or {})}
        filts, gat_dims = c["filts"], c["gat_dims"]
        pool_ratios, temps = c["pool_ratios"], c["temperatures"]
        enc_dim = filts[-1][-1]

        self.LL = nn.Linear(in_dim, filts[0])
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(enc_dim)
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.selu = nn.SELU()

        blocks = [filts[1], filts[2], filts[3], filts[4], filts[4], filts[4]]
        self.encoder = nn.Sequential(
            *[
                nn.Sequential(ResidualBlock(nb, first=(i == 0), pre_activation=c["pre_activation"]))
                for i, nb in enumerate(blocks)
            ]
        )
        self.attention = nn.Sequential(
            nn.Conv2d(enc_dim, 128, kernel_size=1),
            nn.SELU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, enc_dim, kernel_size=1),
        )

        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, enc_dim))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.GAT_layer_S = GraphAttentionLayer(enc_dim, gat_dims[0], temperature=temps[0])
        self.GAT_layer_T = GraphAttentionLayer(enc_dim, gat_dims[0], temperature=temps[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temps[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temps[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temperature=temps[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temperature=temps[2])

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, feats: Tensor) -> Tensor:
        """feats: (B, T, in_dim) SSL frames -> (B, 2) logits, index 1 = bonafide."""
        x = self.LL(feats).transpose(1, 2).unsqueeze(1)  # (B, 1, filts[0], T)
        x = F.max_pool2d(x, (3, 3))
        x = self.selu(self.first_bn(x))
        x = self.selu(self.first_bn1(self.encoder(x)))  # (B, C, n_spec, n_time)

        w = self.attention(x)
        e_S = (x * F.softmax(w, dim=-1)).sum(dim=-1).transpose(1, 2) + self.pos_S
        e_T = (x * F.softmax(w, dim=-2)).sum(dim=-2).transpose(1, 2)
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        out_T = self.pool_T(self.GAT_layer_T(e_T))

        b = x.size(0)
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(out_T, out_S, master=self.master1.expand(b, -1, -1))
        out_S1, out_T1 = self.pool_hS1(out_S1), self.pool_hT1(out_T1)
        t_aug, s_aug, m_aug = self.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
        out_T1, out_S1, master1 = out_T1 + t_aug, out_S1 + s_aug, master1 + m_aug

        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(out_T, out_S, master=self.master2.expand(b, -1, -1))
        out_S2, out_T2 = self.pool_hS2(out_S2), self.pool_hT2(out_T2)
        t_aug, s_aug, m_aug = self.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
        out_T2, out_S2, master2 = out_T2 + t_aug, out_S2 + s_aug, master2 + m_aug

        out_T = torch.max(self.drop_way(out_T1), self.drop_way(out_T2))
        out_S = torch.max(self.drop_way(out_S1), self.drop_way(out_S2))
        master = torch.max(self.drop_way(master1), self.drop_way(master2))

        last_hidden = torch.cat(
            [
                torch.abs(out_T).amax(dim=1),
                out_T.mean(dim=1),
                torch.abs(out_S).amax(dim=1),
                out_S.mean(dim=1),
                master.squeeze(1),
            ],
            dim=1,
        )
        return self.out_layer(self.drop(last_hidden))
