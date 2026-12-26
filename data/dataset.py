from torch.utils.data import IterableDataset, get_worker_info
import torch

from simulate.circuits import memory

import numpy as np


def to_frames(events, coords, code):
    
    x, y, t, _ = coords.T
    check = y * code.m + x

    frames = np.zeros((len(events), t.max() + 1, code.num_checks), dtype=np.int8)
    frames[:, t, check] = events + 1

    return frames


class SyndromeDataset(IterableDataset):

    def __init__(self, code, rounds, p, batch_size, seed=0):
        super().__init__()

        self.code = code
        self.rounds = rounds
        self.p = p
        self.batch_size = batch_size
        self.seed = seed
        self.circuit = memory(code, rounds, "depolarizing", p)

    def __iter__(self):

        info = get_worker_info()
        worker = 0 if info is None else info.id
        sample = self.circuit.sampler(1000 * self.seed + worker)

        while True:
            events, flips = sample(self.batch_size)
            x = torch.from_numpy(to_frames(events, self.circuit.detector_coords, self.code))
            y = torch.from_numpy(flips)

            yield x, y

