import torch.nn.functional as F
from torch import nn
import torch

from .blocks import Block, Step
from .stencil import neighbor_tables

class Decoder(nn.Module):

    def __init__(self, code, channels, depth):
        super().__init__()

        d2c, c2d = neighbor_tables(code)
        self.embed = nn.Embedding(3, channels)
        self.blocks = nn.ModuleList([Block(d2c, c2d, channels) for l in range(depth)])
        self.head = Step(c2d, channels, pad=0)
        z = torch.from_numpy(code.z_logicals[code.z_basis]).float()
        pool = z / z.sum(1, keepdim=True).sqrt()
        self.register_buffer("pool", pool, persistent=False)
        self.linear = nn.Linear(channels, channels)
        self.gru = nn.GRU(channels, channels, batch_first=True)
        self.out = nn.Linear(channels, 1)

    def forward(self, x):

        # Embedding
        h = self.embed(x)

        # L residual blocks
        for block in self.blocks:
            h = block(h)

        h = self.head(h)

        # sum over each logical support
        h = torch.einsum("ks,btsc->bktc", self.pool, h)

        # linear + silu
        h = F.silu(self.linear(h))

        # GRU
        B, K, T, C = h.shape
        h = h.reshape(B * K, T, C)
        _, h_n = self.gru(h)

        return self.out(h_n[-1]).view(B, K)

        