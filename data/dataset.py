import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from simulate.circuits import memory


def to_frames(events, coords, code):
    """Arrange the detection events as (shots, rounds + 1, checks): 0 = no detector, 1 = no event, 2 = event."""
    x, y, t, _ = coords.T
    check = y * code.m + x

    frames = np.zeros((len(events), t.max() + 1, code.num_checks), dtype=np.int8)
    frames[:, t, check] = events + 1

    return frames


class SyndromeDataset(IterableDataset):
    """Endless batches of simulated (syndrome frames, logical flips). Changing `p` rebuilds the circuit."""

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
