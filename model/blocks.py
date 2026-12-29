import torch
import torch.nn.functional as F
from torch import nn

from .stencil import StencilConv


class Step(nn.Module):
    """Stencil convolution, BatchNorm, then an MLP that widens to twice the channels."""

    def __init__(self, neighbors, channels, pad):
        super().__init__()

        self.conv = StencilConv(neighbors, channels, pad)
        self.norm = nn.BatchNorm1d(channels)
        self.up = nn.Linear(channels, 2 * channels, bias=True)
        self.down = nn.Linear(2 * channels, channels, bias=False)

    def forward(self, x):

        x = self.conv(x)
        x = self.norm(x.reshape(-1, x.shape[-1])).view_as(x)
        x = self.up(x)
        x = F.silu(x)
        x = self.down(x)

        return x


class Block(nn.Module):
    """Residual block on the checks: checks -> data qubits -> checks, scaled by a learned gamma."""

    def __init__(self, d2c, c2d, channels):
        super().__init__()

        self.step_checks_to_qbits = Step(c2d, channels, pad=0)
        self.step_qbits_to_checks = Step(d2c, channels, pad=1)
        self.norm = nn.BatchNorm1d(channels)
        self.gamma = nn.Parameter(torch.full((channels, ), 0.1))

    def forward(self, x):

        h = self.step_checks_to_qbits(x)
        m = self.step_qbits_to_checks(h)
        out = x + self.gamma * m

        return self.norm(out.reshape(-1, x.shape[-1])).view_as(x)
