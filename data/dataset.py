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

    def __iter__(self):

        info = get_worker_info()
        worker = 0 if info is None else info.id
        current_p, builds = None, 0

        while True:

            if self.p != current_p:
                current_p = self.p
                circuit = memory(self.code, self.rounds, "depolarizing", current_p)
                sample = circuit.sampler(1_000_000 * self.seed + 1000 * worker + builds)
                builds += 1
            
            events, flips = sample(self.batch_size)
            x = torch.from_numpy(to_frames(events, circuit.detector_coords, self.code))
            y = torch.from_numpy(flips)
            
            yield x, y

