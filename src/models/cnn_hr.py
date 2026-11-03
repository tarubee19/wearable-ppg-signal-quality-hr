"""Small 1D CNNs for HR regression (spec Baselines 5 and 6). Deliberately simple.

CNN1D:      PPG (B, 1, 200) -> 4 x [Conv-BN-ReLU-MaxPool] -> GAP -> FC -> HR
TwoBranch:  PPG branch and ACC branch (B, 3, 200), same block design, concatenated -> FC -> HR
Optional ``resid=True``: the network predicts a correction to an input FFT-HR estimate
(passed separately), mirroring the classical residual models.
"""
from __future__ import annotations

import torch
from torch import nn


def block(cin, cout, k=7, pool=2):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool1d(pool))


class Branch(nn.Module):
    def __init__(self, cin, widths=(32, 64, 64, 128)):
        super().__init__()
        layers, c = [], cin
        for w in widths:
            layers.append(block(c, w))
            c = w
        self.net = nn.Sequential(*layers)
        self.out_dim = c

    def forward(self, x):
        return self.net(x).mean(-1)  # global average pooling


class CNN1D(nn.Module):
    def __init__(self, in_ch=1, widths=(32, 64, 64, 128), dropout=0.2):
        super().__init__()
        self.b = Branch(in_ch, widths)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.b.out_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, ppg, acc=None):
        return self.head(self.b(ppg)).squeeze(-1)


class TwoBranchCNN(nn.Module):
    def __init__(self, ppg_ch=1, acc_ch=3, widths=(32, 64, 64, 128), acc_widths=(16, 32, 32, 64), dropout=0.2):
        super().__init__()
        self.p = Branch(ppg_ch, widths)
        self.a = Branch(acc_ch, acc_widths)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.p.out_dim + self.a.out_dim, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, ppg, acc):
        return self.head(torch.cat([self.p(ppg), self.a(acc)], -1)).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
