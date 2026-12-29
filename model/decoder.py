import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Block, Step
from .stencil import neighbor_tables


class Decoder(nn.Module):
    """Syndrome frames (B, T, checks) -> one logit per logical qubit (B, K)."""

    def __init__(self, code, channels, depth):
        super().__init__()

        d2c, c2d = neighbor_tables(code)
        self.embed = nn.Embedding(3, channels)
        self.blocks = nn.ModuleList([Block(d2c, c2d, channels) for _ in range(depth)])
        self.head = Step(c2d, channels, pad=0)
        z = torch.from_numpy(code.z_logicals[code.z_basis]).float()
        pool = z / z.sum(1, keepdim=True).sqrt()
        self.register_buffer("pool", pool, persistent=False)
        self.linear = nn.Linear(channels, channels)
        self.gru = nn.GRU(channels, channels, batch_first=True)
        self.out = nn.Linear(channels, 1)

    def forward(self, x):

        h = self.embed(x)

        for block in self.blocks:
            h = block(h)

        # from the checks to the data qubits
        h = self.head(h)

        # normalized sum over the support of each logical qubit
        h = torch.einsum("ks,btsc->bktc", self.pool, h)

        h = F.silu(self.linear(h))

        # the GRU reads the rounds in order, with the same weights for every logical qubit
        B, K, T, C = h.shape
        h = h.reshape(B * K, T, C)
        _, h_n = self.gru(h)

        return self.out(h_n[-1]).view(B, K)
