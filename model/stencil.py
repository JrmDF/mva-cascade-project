import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def neighbor_tables(code):
    """The 6 data qubits of each check and the 6 checks of each data qubit, in a translation-invariant order."""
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


class Permute(torch.autograd.Function):
    """x[:, :, perm] for a permutation: the backward pass is the inverse permutation."""

    @staticmethod
    def forward(ctx, x, perm, inverse):
        ctx.inverse = inverse
        return x.index_select(2, perm)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(2, ctx.inverse), None, None


def message_order(neighbors):
    """perm[6 * site + k]: position, among all the sent messages, of the one `site` reads on tap k."""
    lm = len(neighbors) // 2
    site, k = np.indices(neighbors.shape)
    kind = site // lm * 6 + k                          # the rule: (output type, tap)
    source_half = neighbors // lm
    slot = np.zeros_like(neighbors)
    for half in (0, 1):
        mask = source_half == half
        kinds = np.unique(kind[mask])                  # the 6 rules that read this half
        slot[mask] = np.searchsorted(kinds, kind[mask])
    return (neighbors * 6 + slot).reshape(-1)


class StencilConv(nn.Module):
    """Each site sums messages from its 6 neighbors over 2 rounds. The weights depend on the tap, not on the site."""
    perm: torch.Tensor
    inverse: torch.Tensor

    def __init__(self, neighbors, channels, pad):
        super().__init__()
        perm = message_order(neighbors)
        self.register_buffer("perm", torch.from_numpy(perm), persistent=False)
        self.register_buffer("inverse", torch.from_numpy(np.argsort(perm)), persistent=False)
        self.linear_a = nn.Linear(2 * channels, 6 * channels, bias=False)
        self.linear_b = nn.Linear(2 * channels, 6 * channels, bias=False)
        self.lm = len(neighbors) // 2
        self.pad = pad

    def forward(self, x):
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = F.pad(x, (0, 0, 0, 0, self.pad, self.pad))
        x = torch.cat([x[:, :-1], x[:, 1:]], dim=3)                    # two rounds: (B, T, S, 2C)
        messages = torch.cat([self.linear_a(x[:, :, :self.lm]),
                              self.linear_b(x[:, :, self.lm:])], dim=2)   # (B, T, S, 6C)
        B, T, S, _ = messages.shape
        messages = messages.reshape(B, T, S * 6, -1)                   # one row per message
        messages = Permute.apply(messages, self.perm, self.inverse)    # deliver them
        return messages.view(B, T, S, 6, -1).sum(dim=3)                # (B, T, S, C)
