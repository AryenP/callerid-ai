"""
AASIST (Jung et al., ICASSP 2022) as released by clovaai, for loading the
published weights unchanged.

Ported from clovaai/aasist models/AASIST.py; parameter names match the
reference so ``models/weights/AASIST.pth`` loads with ``strict=True``.
Copyright (c) 2021-present NAVER Corp.
MIT license

Output index convention: logits[:, 1] is the bona fide logit. The reference
trains with label 1 = bonafide (data_utils.py) and scores with
``batch_out[:, 1]`` (main.py), so no index swap is needed to meet the repo
convention ``score = logits[:, 1] - logits[:, 0]``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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

AASIST_DEFAULTS: dict = {
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


class SincConv(nn.Module):
    """Fixed (non-learnable) mel-spaced sinc band-pass filterbank, as in the reference ``CONV``."""

    def __init__(self, out_channels: int, kernel_size: int, sample_rate: int = 16000):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        nfft = 512
        f = int(sample_rate / 2) * np.linspace(0, 1, int(nfft / 2) + 1)
        fmel = 2595 * np.log10(1 + f / 700)
        edges_mel = np.linspace(fmel.min(), fmel.max(), out_channels + 1)
        edges_hz = 700 * (10 ** (edges_mel / 2595) - 1)
        # float32 support, as in the reference: the sinc argument is rounded to float32 before np.sinc,
        # which keeps the filterbank bit-identical to the one the released weights were trained with.
        hsupp = torch.arange(-(kernel_size - 1) / 2, (kernel_size - 1) / 2 + 1)
        window = torch.tensor(np.hamming(kernel_size), dtype=torch.float32)

        band_pass = torch.zeros(out_channels, kernel_size)
        for i in range(out_channels):
            fmin, fmax = edges_hz[i], edges_hz[i + 1]
            h_high = (2 * fmax / sample_rate) * np.sinc(2 * fmax * hsupp / sample_rate)
            h_low = (2 * fmin / sample_rate) * np.sinc(2 * fmin * hsupp / sample_rate)
            band_pass[i] = window * torch.tensor(np.asarray(h_high - h_low), dtype=torch.float32)
        self.register_buffer("band_pass", band_pass, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        return F.conv1d(x, self.band_pass.view(self.out_channels, 1, self.kernel_size))


class AASISTOriginal(nn.Module):
    def __init__(self, d_args: dict | None = None):
        super().__init__()
        d = {**AASIST_DEFAULTS, **(d_args or {})}
        filts, gat_dims = d["filts"], d["gat_dims"]
        pool_ratios, temps = d["pool_ratios"], d["temperatures"]
        self.nb_samp = d["nb_samp"]

        self.conv_time = SincConv(out_channels=filts[0], kernel_size=d["first_conv"])
        self.first_bn = nn.BatchNorm2d(1)
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.selu = nn.SELU()

        # Nested Sequential mirrors the reference so state-dict keys match (encoder.i.0.*).
        blocks = [filts[1], filts[2], filts[3], filts[4], filts[4], filts[4]]
        self.encoder = nn.Sequential(
            *[nn.Sequential(ResidualBlock(nb, first=(i == 0), pool=True)) for i, nb in enumerate(blocks)]
        )

        n_spec = filts[0] // 3
        self.pos_S = nn.Parameter(torch.randn(1, n_spec, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temps[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temperature=temps[1])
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

    def forward(self, wave: Tensor) -> Tensor:
        x = self.conv_time(wave.unsqueeze(1)).unsqueeze(1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.selu(self.first_bn(x))
        e = self.encoder(x)  # (B, C, n_spec, n_time)

        e_S = torch.abs(e).amax(dim=3).transpose(1, 2) + self.pos_S
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        e_T = torch.abs(e).amax(dim=2).transpose(1, 2)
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


def load_aasist_original(weights_path: Path | str, config_path: Path | str | None = None) -> AASISTOriginal:
    """Build the architecture from an AASIST ``.conf`` (``model_config`` block) and load released weights strictly."""
    d_args = AASIST_DEFAULTS
    if config_path is not None:
        with open(config_path) as f:
            d_args = json.load(f)["model_config"]
    model = AASISTOriginal(d_args)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
