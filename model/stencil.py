import torch.nn.functional as F
from torch import nn
import torch

import numpy as np


def neighbor_tables(code):

    a, b = code.a_terms, code.b_terms
    lm = code.l * code.m

    # d2c[c, k]: data qubit of check c on tap k.
    d2c_x = np.stack([*a, *(lm + bk for bk in b)], axis=1)
    d2c_z = np.stack([*(lm + np.argsort(ak) for ak in a), *(np.argsort(bk) for bk in b)], axis=1)
    d2c = np.concatenate([d2c_x, d2c_z])

    # c2d[q, k]: check of data qubit q on tap k.
    c2d_l = np.stack([*(np.argsort(ak) for ak in a), *(lm + bk for bk in b)], axis=1)
    c2d_r = np.stack([*(np.argsort(bk) for bk in b), *(lm + ak for ak in a)], axis=1)
    c2d = np.concatenate([c2d_l, c2d_r])

    return d2c, c2d


class StencilConv(nn.Module):

    def __init__(self, neighbors, channels, pad):
        super().__init__()

        self.register_buffer("neighbors", torch.from_numpy(neighbors), persistent=False)
        self.linear_a = nn.Linear(12 * channels, channels, bias=False)
        self.linear_b = nn.Linear(12 * channels, channels, bias=False)
        self.lm = len(neighbors) // 2
        self.pad = pad

    def forward(self, x):

        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
            
        x = F.pad(x, (0, 0, 0, 0, self.pad, self.pad))
        h = x[:, :, self.neighbors]                     # (B, 7, 72, 6, C)
        h = torch.cat([h[:, :-1], h[:, 1:]], dim=3)     # (B, 6, 72, 12, C)
        h = h.flatten(3)                                # (B, 6, 72, 12*C)
        left  = self.linear_a(h[:, :, :self.lm])
        right = self.linear_b(h[:, :, self.lm:])
        out = torch.cat([left, right], dim=2)           # (B, 6, 72, C)

        return out